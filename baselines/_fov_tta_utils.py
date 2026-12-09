"""Shared utilities for FoV TTA across baselines.

Implements the gradient-based test-time adaptation (TTA) loop used in MoGe2:

  1. Inject LoRA adapters into the encoder QKV layers.
  2. Forward pass to obtain a camera-space point map.
  3. Recover per-image z-shift (so points → camera origin).
  4. Build pred_rays = normalize(points_shifted) and compute cosine loss
     against GT rays derived from GT FoV.
  5. Backprop through QKV → optimize LoRA params.
  6. After N steps, run a final inference with the adapted weights.

This module provides primitive helpers the per-baseline `_ours.py` wrappers
can compose around their forward-pass functions.
"""
from __future__ import annotations

import copy
import math
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from tqdm import tqdm

from moge.utils.geometry_torch import recover_focal_shift


def get_gt_rays(
    fov_x: torch.Tensor, height: int, width: int,
    device: torch.device, dtype: torch.dtype,
) -> torch.Tensor:
    """GT unit-rays at every pixel center, given horizontal FoV in degrees.

    Returns (1, H, W, 3) reshape-able to (H*W, 3).
    """
    focal_pixel = (width / 2.0) / torch.tan(torch.deg2rad(fov_x / 2.0))
    focal_pixel = focal_pixel.view(-1, 1, 1)
    rows, cols = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width,  device=device, dtype=dtype),
        indexing='ij',
    )
    dirs_x = (cols - width  / 2.0 + 0.5) / focal_pixel
    dirs_y = (rows - height / 2.0 + 0.5) / focal_pixel
    dirs_z = torch.ones_like(dirs_x)
    rays = torch.stack([dirs_x, dirs_y, dirs_z], dim=-1)   # (B?, H, W, 3)
    return F.normalize(rays, p=2, dim=-1)


def fov_to_focal_norm(fov_x_deg: torch.Tensor, aspect_ratio: float) -> torch.Tensor:
    """Half-diagonal-normalised focal length used by recover_focal_shift."""
    return aspect_ratio / (1.0 + aspect_ratio ** 2) ** 0.5 / torch.tan(
        torch.deg2rad(fov_x_deg / 2.0)
    )


def collect_qkv_modules(model: nn.Module) -> List[str]:
    """Find all attention QKV `Linear` modules anywhere in `model`.

    Used to build a LoRA target_modules list (PEFT matches dotted names that
    *end with* the entries we provide).
    """
    names: List[str] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name.endswith(".qkv"):
            names.append("qkv")
            break  # 'qkv' is enough for partial-name matching
    if not names:
        names.append("qkv")
    return names


def inject_lora(model: nn.Module, rank: int = 16, alpha: int = 32,
                target_modules: Optional[List[str]] = None):
    """In-place LoRA injection (mirrors `MoGeModel.inject_lora`).

    `get_peft_model` has a side effect: it replaces every matched `nn.Linear`
    in `model` with a LoraLinear (still an `nn.Linear` subclass, so the model's
    own .forward() works as-is, with LoRA branches active).

    We DO NOT route runtime forward through the returned PeftModel, because
    `PeftModelForFeatureExtraction.forward` injects keyword args
    (`input_ids`, `attention_mask`, …) that vision baselines like VGGT /
    MapAnything / UniDepthV2 don't accept.  Instead we keep the PeftModel only
    as a *handle* so that `peft_wrapper.base_model.unload()` can later restore
    the original `nn.Linear` modules in-place.

    Returns:
        peft_wrapper: a PeftModel referencing the same underlying model.  Keep
                      it for `reset()`; do not use it for forward passes.
    """
    if target_modules is None:
        target_modules = ["qkv"]
    cfg = LoraConfig(
        r=rank, lora_alpha=alpha,
        task_type=TaskType.FEATURE_EXTRACTION,
        target_modules=target_modules,
    )
    peft_wrapper = get_peft_model(model, cfg)
    return peft_wrapper


def freeze_all_enable_lora(model: nn.Module, encoder_filter_substr: Optional[str] = None) -> List[nn.Parameter]:
    """Freeze every parameter, then unfreeze parameters matching 'lora_'.

    If `encoder_filter_substr` is given, additionally restrict trainable LoRA
    params to those whose name contains this substring.

    Returns the list of trainable parameters.
    """
    for p in model.parameters():
        p.requires_grad = False
    trainable = []
    for name, p in model.named_parameters():
        if 'lora_' in name and (encoder_filter_substr is None or encoder_filter_substr in name):
            p.requires_grad = True
            trainable.append(p)
    return trainable


def make_optimizer(trainable_params: List[nn.Parameter], lr: float):
    optim = torch.optim.AdamW([{"params": trainable_params, "lr": lr}])
    optim.zero_grad()
    return optim


def make_lr_schedule(optimizer, schedule: str, total_steps: int):
    s = (schedule or 'constant').lower()
    if s in ('constant', 'const', 'none'):
        return None
    if s == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_steps, 1), eta_min=0.0,
        )
    raise ValueError(f"Unknown lr_schedule: {schedule}")


def cosine_fov_loss(pred_points_BHW3: torch.Tensor, gt_rays_HW3: torch.Tensor,
                    focal_norm_B: torch.Tensor,
                    mask_BHW: Optional[torch.Tensor] = None,
                    use_mask: bool = False) -> torch.Tensor:
    """Compute mean (1 - cosine_similarity) between predicted and GT rays.

    Predicted rays are obtained by:
        1. recovering a per-image z-shift from `pred_points_BHW3`,
        2. translating points so the camera sits at the origin,
        3. normalising to unit length.

    Args:
        pred_points_BHW3: (B, H, W, 3) predicted point map (camera-space, but
                          potentially with arbitrary z origin).
        gt_rays_HW3:      (H, W, 3) ground-truth ray map (single image, broadcast over batch).
        focal_norm_B:     (B,) half-diagonal-normalised focal length.
        mask_BHW:         optional (B, H, W) bool mask of valid pixels.
        use_mask:         apply mask before computing the cosine loss.

    Returns:
        scalar loss tensor with grad to `pred_points_BHW3`.
    """
    B, H, W, _ = pred_points_BHW3.shape
    pts = pred_points_BHW3.float()
    msk = mask_BHW
    if msk is not None and msk.dtype != torch.bool:
        msk = msk > 0.5

    _, shift, _ = recover_focal_shift(pts, msk, focal=focal_norm_B)
    pts_shift = pts.clone()
    pts_shift[..., 2] = pts_shift[..., 2] + shift[..., None, None]
    pred_rays = F.normalize(pts_shift.reshape(B * H * W, 3), p=2, dim=1)
    gt_rays_exp = gt_rays_HW3.reshape(H * W, 3).unsqueeze(0).expand(B, -1, -1).reshape(B * H * W, 3)

    if use_mask and msk is not None:
        m = msk.reshape(B * H * W)
        return 1.0 - F.cosine_similarity(pred_rays[m], gt_rays_exp[m], dim=1).mean()
    return 1.0 - F.cosine_similarity(pred_rays, gt_rays_exp, dim=1).mean()


def probe_grad_norm(model: nn.Module) -> float:
    """Sum |grad| of any LoRA-A parameter we can find."""
    total = 0.0
    found = False
    for name, p in model.named_parameters():
        if 'lora_A' in name and p.grad is not None:
            total += float(p.grad.abs().sum().item())
            found = True
    if found:
        return total
    # fall-back: any trainable param with a grad
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            return float(p.grad.abs().sum().item())
    return 0.0


def apply_shift_correction(
    pts: torch.Tensor,
    focal_norm: torch.Tensor,
) -> torch.Tensor:
    """Apply z-shift correction to align inference with training convention.

    During TTA training, ``cosine_fov_loss`` internally calls
    ``recover_focal_shift`` (with GT focal) to translate the camera to the
    origin before computing ray directions.  At inference time the raw
    predicted points still carry this unknown z-offset; this function
    replicates the same shift so the returned metric points and depths are
    consistent with the training supervision.

    Only meaningful when GT focal (oracle mode) is available, because the
    shift is solved with the same focal that was used during training.

    Args:
        pts:        ``(B, H, W, 3)`` or ``(H, W, 3)`` point map in camera space.
        focal_norm: ``(B,)`` or scalar half-diagonal-normalised focal length.

    Returns:
        Shifted points of the same shape as ``pts``.
    """
    squeeze = pts.ndim == 3
    if squeeze:
        pts = pts.unsqueeze(0)
    B = pts.shape[0]
    focal = focal_norm.float().view(-1)
    if focal.shape[0] == 1:
        focal = focal.expand(B)
    pts_f = pts.float()
    _, shift, _ = recover_focal_shift(pts_f, mask=None, focal=focal)
    pts_shifted = pts_f.clone()
    pts_shifted[..., 2] = pts_shifted[..., 2] + shift[..., None, None]
    pts_shifted = pts_shifted.to(pts.dtype)
    return pts_shifted.squeeze(0) if squeeze else pts_shifted


def cleanup(optimizer=None):
    import gc
    if optimizer is not None:
        del optimizer
    torch.cuda.empty_cache()
    gc.collect()


def empty_history() -> Dict[str, list]:
    return {
        'step': [], 'total_loss': [], 'fov_loss': [],
        'ori_pts_loss': [], 'ori_z_loss': [], 'grad_norm': [],
    }
