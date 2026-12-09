"""MapAnything inference and sequence-level intrinsic-guided LoRA adaptation."""
from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

# Ensure third-party MapAnything is importable.
_REPO = str(Path(__file__).resolve().parents[1] / "third_party" / "map-anything")
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from moge.test.baseline import MGEBaselineInterface

# Reuse helpers from the eval-only baseline.
from . import _fov_tta_utils as ftu
from ._mapanything_utils import (  # noqa: E402  (sibling baseline)
    _WINDOW, _build_view, _extract_outputs, _resize_hw,
)

def _intrinsics_to_fov_x_deg(intr_norm: torch.Tensor) -> torch.Tensor:
    """Normalised intrinsics (3, 3) → horizontal FoV in degrees (scalar tensor)."""
    fx_norm = intr_norm[..., 0, 0]
    return torch.rad2deg(2.0 * torch.atan(0.5 / fx_norm))


def _local_dinov2(repo_or_dir, model, *args, **kwargs):
    """Build the bundled encoder; the complete MapAnything checkpoint supplies weights."""
    assert repo_or_dir == 'facebookresearch/dinov2', repo_or_dir
    from mapanything.models.external.dinov2.hub import backbones
    kwargs.pop('force_reload', None)
    kwargs['pretrained'] = False
    return getattr(backbones, model)(*args, **kwargs)


class Baseline(MGEBaselineInterface):

    def __init__(self, pretrained_model_name_or_path: str, device: str = "cuda:0"):
        super().__init__()
        from mapanything.models.mapanything import MapAnything
        # UniCeption otherwise contacts torch.hub during construction even for
        # a local full checkpoint. Limit the replacement to this construction.
        with patch('torch.hub.load', new=_local_dinov2):
            model = MapAnything.from_pretrained(pretrained_model_name_or_path, strict=True)
        model.eval().to(torch.device(device))
        # Cache a CPU deepcopy for reset() – follows baselines/moge.py pattern.
        model.cpu()
        self._model_cpu = copy.deepcopy(model)
        model.to(torch.device(device))
        self.model = model
        self.device = torch.device(device)
        self._lora_injected = False
        # PeftModel handle kept *only* for potential .unload() use; runtime
        # forward never goes through it (see _fov_tta_utils.inject_lora).
        self._peft_wrapper = None


    # ── helpers ──────────────────────────────────────────────────────────────
    def _proc_hw(self, views_proc: list) -> tuple:
        img = views_proc[0]["img"]
        return int(img.shape[-2]), int(img.shape[-1])

    def _run_infer(self, views_proc: list) -> list:
        """Standard eval forward (no grad)."""
        return self.model.infer(
            views_proc,
            memory_efficient_inference=True,
            use_amp=True,
            amp_dtype="bf16",
            apply_mask=False,
            mask_edges=False,
            ignore_calibration_inputs=False,
        )

    def _ensure_lora(self, rank: int = 16, alpha: int = 32) -> None:
        """Inject LoRA in-place into self.model; keep PeftModel only as handle.

        After this call self.model is unchanged in identity – its qkv Linear
        modules are replaced in-place by LoraLinear (still nn.Linear subclass),
        so `self.model.infer(...)` and `self.model.forward(...)` work as before
        and route through the LoRA branches.
        """
        if self._lora_injected:
            return
        # Restrict LoRA injection to all 'qkv' modules; we filter trainable
        # params later via `encoder_filter_substr="encoder"`.
        self._peft_wrapper = ftu.inject_lora(
            self.model, rank=rank, alpha=alpha, target_modules=["qkv"])
        self.model.to(self.device)
        self._lora_injected = True
        self._lora_rank = rank
        self._lora_alpha = alpha

    # ── eval inference (no TTA) ──────────────────────────────────────────────
    def infer(self, image: torch.Tensor,
              intrinsics: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        return self.infer_for_evaluation(image, intrinsics)

    @torch.inference_mode()
    def infer_for_evaluation(
        self,
        image: torch.Tensor,
        intrinsics: Optional[torch.Tensor] = None,
        apply_shift_correction: bool = False,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        from mapanything.utils.image import preprocess_inputs
        if image.ndim == 4 and image.shape[0] == 1:
            image = image.squeeze(0)
        orig_H, orig_W = image.shape[-2:]
        view_raw = _build_view(image, intrinsics, self.device)
        views_proc = preprocess_inputs([view_raw], norm_type="dinov2", resolution_set=518)
        proc_hw = self._proc_hw(views_proc)
        preds = self._run_infer(views_proc)
        output = _extract_outputs(preds[0], (orig_H, orig_W), proc_hw, self.device)
        # Optionally apply z-shift correction to match the training convention in
        # cosine_fov_loss (which calls recover_focal_shift with GT focal).
        # Only meaningful when GT intrinsics are provided (oracle mode).
        if apply_shift_correction and intrinsics is not None and 'points_metric' in output:
            fov_x = _intrinsics_to_fov_x_deg(intrinsics.to(self.device).float()).view(-1)
            focal_norm = ftu.fov_to_focal_norm(fov_x, aspect_ratio=orig_W / orig_H)
            pts_shifted = ftu.apply_shift_correction(output['points_metric'], focal_norm)
            output['points_metric'] = pts_shifted
            output['depth_metric'] = pts_shifted[..., 2]
        return output

    # ── grad-enabled forward ─────────────────────────────────────────────────
    def _grad_forward_pts3d_cam(self, images_chw: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Run preprocess + model.forward without inference_mode/autocast.

        Args:
            images_chw: (N, 3, H, W) float in [0, 1] on CPU or device.

        Returns:
            pts3d_cam: (N, proc_H, proc_W, 3) point map at the model's processed
                       resolution.
            (proc_H, proc_W): for diagnostics.
        """
        from mapanything.utils.image import preprocess_inputs
        from mapanything.utils.inference import preprocess_input_views_for_inference
        N = images_chw.shape[0]
        # Build per-view dicts without intrinsics (= default mode).
        views_raw = [_build_view(images_chw[i], None, self.device) for i in range(N)]
        views_proc = preprocess_inputs(views_raw, norm_type="dinov2", resolution_set=518)
        # Move all tensors to device.
        for v in views_proc:
            for k, val in list(v.items()):
                if hasattr(val, "to") and not isinstance(val, list):
                    v[k] = val.to(self.device, non_blocking=True)
        # Configure geometric input (use_calibration=False so model freely predicts rays).
        self.model._configure_geometric_input_config(
            use_calibration=False, use_depth=False, use_pose=False,
            use_depth_scale=False, use_pose_scale=False,
        )
        processed_views = preprocess_input_views_for_inference(views_proc)
        # `self.model` is the original MapAnything; its qkv Linears were
        # replaced in-place by LoraLinear via `inject_lora`.  Call its native
        # forward directly – do NOT route through the PeftModel wrapper, whose
        # forward signature injects text-model kwargs (`input_ids`,
        # `attention_mask`, …) MapAnything cannot accept.
        preds = self.model.forward(processed_views, memory_efficient_inference=False)
        self.model._restore_original_geometric_input_config()
        # preds is a list of dicts with key 'pts3d_cam' of shape (B=1, H, W, 3) per view.
        pts_list = [p["pts3d_cam"] for p in preds]
        pts = torch.cat(pts_list, dim=0)              # (N, proc_H, proc_W, 3)
        proc_hw = (int(pts.shape[1]), int(pts.shape[2]))
        return pts, proc_hw


    # ── video FoV TTA (CAPA-style frame sampling) ────────────────────────────
    def infer_fov_tta_video(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor,
        fov_tta_lr: float = 3e-4,
        fov_tta_step: int = 50,
        ori_loss_weight: float = 0.0,
        ori_z_loss_weight: float = 0.0,
        use_mask: bool = False,
        fov_tta_final_projection: bool = True,
        fov_tta_fix_shift: bool = False,
        max_bs_optimize: int = 4,
        max_bs_infer: Optional[int] = 4,
        pct_random_key_frame: int = 100,
        tuning_mode: str = "lora",
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lr_schedule: str = "constant",
        **kwargs,
    ) -> List[Dict[str, torch.Tensor]]:
        assert intrinsics is not None
        N = images.shape[0]
        H, W = images.shape[-2:]
        images = images.to(self.device)
        fov_x = _intrinsics_to_fov_x_deg(intrinsics.to(self.device).float())
        if fov_x.ndim == 0:
            fov_x = fov_x.view(1)

        self._ensure_lora(rank=lora_rank, alpha=lora_alpha)
        trainable = ftu.freeze_all_enable_lora(self.model, encoder_filter_substr="encoder")
        if not trainable:
            trainable = ftu.freeze_all_enable_lora(self.model)
        optimizer = ftu.make_optimizer(trainable, fov_tta_lr)
        scheduler = ftu.make_lr_schedule(optimizer, lr_schedule, fov_tta_step)

        self.model.train()
        history = ftu.empty_history()
        rng = torch.Generator(device='cpu').manual_seed(42)
        gt_rays_proc: Optional[torch.Tensor] = None
        focal_norm: Optional[torch.Tensor] = None
        for step in tqdm(range(fov_tta_step), desc="Video FoV TTA"):
            n_sample = max(1, math.ceil(N * pct_random_key_frame / 100.0))
            n_sample = min(n_sample, N)
            frame_idxs = torch.randperm(N, generator=rng)[:n_sample].tolist()
            sub_batches = [frame_idxs[i: i + max_bs_optimize]
                           for i in range(0, len(frame_idxs), max_bs_optimize)]
            optimizer.zero_grad()
            step_loss = 0.0
            for sub in sub_batches:
                imgs_sub = images[sub].contiguous()
                pts, (pH, pW) = self._grad_forward_pts3d_cam(imgs_sub)
                if gt_rays_proc is None:
                    gt_rays_proc = ftu.get_gt_rays(fov_x, pH, pW, images.device, images.dtype)[0]
                    focal_norm = ftu.fov_to_focal_norm(fov_x, aspect_ratio=pW / pH).view(-1)
                focal_b = focal_norm.expand(len(sub))
                fov_loss = ftu.cosine_fov_loss(pts, gt_rays_proc, focal_b,
                                               mask_BHW=None, use_mask=False)
                (fov_loss / len(sub_batches)).backward()
                step_loss += float(fov_loss.item())
            grad = ftu.probe_grad_norm(self.model)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            history['step'].append(step)
            history['total_loss'].append(step_loss / len(sub_batches))
            history['fov_loss'].append(step_loss / len(sub_batches))
            history['ori_pts_loss'].append(0.0)
            history['ori_z_loss'].append(0.0)
            history['grad_norm'].append(grad)

        # Final per-frame inference – forward `intrinsics` (per-frame GT or
        # None) so the caller controls oracle/default mode.  See note in
        # `infer_fov_tta` above.
        self.model.eval()
        per_frame: List[Dict[str, torch.Tensor]] = []
        for i in range(N):
            intr_i = intrinsics[i] if (intrinsics is not None and intrinsics.ndim == 3) else intrinsics
            res = self.infer_for_evaluation(images[i], intrinsics=intr_i)
            res['fov_tta_history'] = history
            per_frame.append(res)
        ftu.cleanup(optimizer)
        return per_frame

    # ── multi-view evaluation (mirrors _mapanything_utils.py:infer_fov_tta_video) ─
    @torch.no_grad()
    def infer_for_evaluation_video(
        self,
        images: torch.Tensor,
        intrinsics: Optional[torch.Tensor] = None,
        apply_shift_correction: bool = False,
        **kwargs,
    ) -> List[Dict[str, torch.Tensor]]:
        """Multi-view sliding-window inference, mirroring baselines/_mapanything_utils.py.

        Used by FoV_TTA_generalize_video_test.py during the eval phase of
        generalize_1seq / generalize_multi so the only difference from the
        original baseline is whether LoRA modules carry adapted weights.
        """
        from mapanything.utils.image import preprocess_inputs

        N, _, orig_H, orig_W = images.shape
        per_frame: List[Optional[Dict[str, torch.Tensor]]] = [None] * N

        self.model.eval()
        for start in range(0, N, _WINDOW):
            chunk = images[start: start + _WINDOW]
            S = len(chunk)
            views_raw = [
                _build_view(chunk[i], intrinsics, self.device)
                for i in range(S)
            ]
            views_proc = preprocess_inputs(views_raw,
                                           norm_type="dinov2",
                                           resolution_set=518)
            proc_hw = self._proc_hw(views_proc)
            preds = self._run_infer(views_proc)
            for j in range(S):
                out_j = _extract_outputs(preds[j], (orig_H, orig_W), proc_hw, self.device)
                # Optionally apply z-shift correction (oracle mode only).
                if apply_shift_correction and intrinsics is not None and 'points_metric' in out_j:
                    fov_x = _intrinsics_to_fov_x_deg(
                        intrinsics.to(self.device).float()
                    ).view(-1)
                    focal_norm = ftu.fov_to_focal_norm(fov_x, aspect_ratio=orig_W / orig_H)
                    pts_shifted = ftu.apply_shift_correction(out_j['points_metric'], focal_norm)
                    out_j['points_metric'] = pts_shifted
                    out_j['depth_metric'] = pts_shifted[..., 2]
                per_frame[start + j] = out_j
        return per_frame

    # ── LoRA save / load ────────────────────────────────────────────────────
    def save_lora(self, path: str) -> None:
        assert self._lora_injected, "save_lora called but LoRA was never injected."
        os.makedirs(os.path.dirname(path), exist_ok=True)
        sd = self.model.state_dict()
        lora_sd = {k: v.detach().cpu() for k, v in sd.items() if 'lora_' in k}
        assert len(lora_sd) > 0, "save_lora: no 'lora_*' keys found in state_dict."
        torch.save({'lora_state_dict': lora_sd,
                    'rank': getattr(self, '_lora_rank', 16),
                    'alpha': getattr(self, '_lora_alpha', 32)}, path)

    def load_lora(self, path: str, rank: int = 16, alpha: int = 32) -> None:
        ckpt = torch.load(path, map_location='cpu')
        lora_sd = ckpt['lora_state_dict']
        self._ensure_lora(rank=rank, alpha=alpha)
        model_keys = set(self.model.state_dict().keys())
        for k in lora_sd.keys():
            assert k in model_keys, f"load_lora: key {k} not found in model."
        _, unexpected = self.model.load_state_dict(lora_sd, strict=False)
        assert len(unexpected) == 0, f"load_lora: unexpected keys {unexpected[:5]}"

    # ── reset ───────────────────────────────────────────────────────────────
    def reset(self):
        """Restore model to pretrained weights by replacing with a CPU deepcopy.

        Follows baselines/moge.py: free the current (possibly LoRA-injected)
        model and PeftModel handle first to avoid a transient 2x GPU peak,
        then restore from the cached CPU copy.
        """
        self.model = None
        self._peft_wrapper = None
        torch.cuda.empty_cache()
        self.model = copy.deepcopy(self._model_cpu).to(self.device)
        self._lora_injected = False
        self._lora_rank = None
        self._lora_alpha = None
