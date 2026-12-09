"""UniDepthV2 inference and sequence-level intrinsic-guided LoRA adaptation."""
from __future__ import annotations

import copy
import math
import os
import sys
import types
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from moge.test.baseline import MGEBaselineInterface

from . import _fov_tta_utils as ftu


# UniDepth imports wandb for training; inference does not use it.
def _stub_wandb():
    if 'wandb' not in sys.modules:
        stub = types.ModuleType('wandb')
        stub.log = lambda *a, **kw: None
        stub.init = lambda *a, **kw: None
        stub.finish = lambda *a, **kw: None
        sys.modules['wandb'] = stub

_stub_wandb()


UNIDEPTH_REPO = os.path.join(
    os.path.dirname(__file__), '..', 'third_party', 'UniDepth'
)


def _intrinsics_to_fov_x_deg(intrinsics_norm: torch.Tensor) -> torch.Tensor:
    """Normalised intrinsics → horizontal FoV in degrees."""
    fx_norm = intrinsics_norm[..., 0, 0]
    return torch.rad2deg(2.0 * torch.atan(0.5 / fx_norm))


def _denormalise_intrinsics(intr_norm: torch.Tensor, H: int, W: int) -> torch.Tensor:
    scale = torch.tensor(
        [W, H, 1.0],
        device=intr_norm.device, dtype=intr_norm.dtype,
    )
    return torch.diag(scale) @ intr_norm


class Baseline(MGEBaselineInterface):

    def __init__(
        self,
        pretrained_model_name_or_path: str,
        resolution_level: int,
        device: str,
        fp16: bool = False,
    ):
        super().__init__()
        _stub_wandb()

        repo_path = os.path.abspath(UNIDEPTH_REPO)
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        from unidepth.models import UniDepthV2

        model = UniDepthV2.from_pretrained(pretrained_model_name_or_path, strict=True)
        model.resolution_level = resolution_level
        model.eval().to(device)

        # Cache the original state_dict on CPU for reset().  Deepcopying the
        # whole module fails because UniDepth contains TorchScript functions
        # that cannot be pickled.
        self._sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        self.model = model
        self.device = torch.device(device)
        self.resolution_level = resolution_level
        self.use_fp16 = fp16
        self._lora_injected = False
        # PeftModel handle kept *only* so we can call .base_model.unload() in
        # reset(); never used for forward (see _fov_tta_utils.inject_lora).
        self._peft_wrapper = None


    # ── core forward (gradient-enabled) ──────────────────────────────────────
    def _forward_one(
        self,
        image_chw: torch.Tensor,
        camera=None,
    ) -> Dict[str, torch.Tensor]:
        """Run UniDepthV2.infer for a single (3, H, W) image, returning the
        original output dict.  When called inside a no_grad context this is the
        normal eval path; called inside a `train()`/no-no_grad context it is
        used as the gradient-enabled forward for FoV TTA.
        """
        rgb_u8 = (image_chw.clamp(0, 1) * 255.0).unsqueeze(0)  # (1,3,H,W)
        return self.model.infer(rgb_u8, camera=camera)

    @torch.inference_mode()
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
        """Standard eval (no TTA): optional `intrinsics` is the oracle camera."""
        squeeze = image.ndim == 3
        if squeeze:
            image = image.unsqueeze(0)
        B, _, H, W = image.shape
        image = image.to(self.device)
        rgb_u8 = (image.clamp(0, 1) * 255.0)

        camera_in = None
        if intrinsics is not None:
            intr = intrinsics.to(self.device)
            if intr.ndim == 2:
                intr = intr.unsqueeze(0).expand(B, -1, -1)
            camera_in = torch.stack(
                [_denormalise_intrinsics(intr[i], H, W) for i in range(B)], dim=0,
            )

        depths, ptss, intrs = [], [], []
        for i in range(B):
            cam_i = camera_in[i] if camera_in is not None else None
            out = self.model.infer(rgb_u8[i:i+1], camera=cam_i)
            depths.append(out['depth'])
            ptss.append(out['points'])
            intrs.append(out['intrinsics'])

        depth = torch.cat(depths, dim=0)[:, 0]              # (B, H, W)
        pts   = torch.cat(ptss,   dim=0).permute(0, 2, 3, 1)  # (B, H, W, 3)
        intrs = torch.cat(intrs,  dim=0)
        scale_inv = torch.tensor([1/W, 1/H, 1.0], device=intrs.device, dtype=intrs.dtype)
        intrs_norm = torch.diag(scale_inv).unsqueeze(0) @ intrs

        # Optionally apply z-shift correction to match the training convention in
        # cosine_fov_loss (which calls recover_focal_shift with GT focal).
        # Only meaningful when GT intrinsics are provided (oracle mode).
        if apply_shift_correction and intrinsics is not None:
            intr_b = intrinsics.to(self.device)
            if intr_b.ndim == 2:
                intr_b = intr_b.unsqueeze(0).expand(B, -1, -1)
            fov_x_b = _intrinsics_to_fov_x_deg(intr_b.float()).view(-1)
            if fov_x_b.shape[0] == 1:
                fov_x_b = fov_x_b.expand(B)
            focal_norm = ftu.fov_to_focal_norm(fov_x_b, aspect_ratio=W / H)
            pts = ftu.apply_shift_correction(pts, focal_norm)
            depth = pts[..., 2]

        if squeeze:
            depth = depth.squeeze(0)
            pts = pts.squeeze(0)
            intrs_norm = intrs_norm.squeeze(0)

        return {
            'depth_metric': depth,
            'points_metric': pts,
            'intrinsics': intrs_norm,
        }

    # ── gradient-enabled forward used inside FoV TTA ─────────────────────────
    def _grad_forward_points(
        self,
        rgb_u8: torch.Tensor,    # (B, 3, H, W) RGB in [0, 255]
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Run the encode_decode pipeline with grad enabled.

        Replicates the geometry-relevant portions of UniDepthV2.infer() but
        leaves out @torch.no_grad / @torch.autocast(fp16) decorators so the
        forward graph is preserved for backprop.

        Returns:
            points_BHW3: (B, orig_H, orig_W, 3) point map at original resolution.
            proc_hw: (proc_H, proc_W) the internal resolution actually used by
                     the encoder; useful for diagnostics.
        """
        from unidepth.models.unidepthv2.unidepthv2 import (
            get_paddings, get_resize_factor, IMAGENET_DATASET_MEAN,
            IMAGENET_DATASET_STD, _postprocess,
        )
        import torchvision.transforms.functional as TF
        from einops import rearrange

        m = self.model
        ratio_bounds = m.shape_constraints["ratio_bounds"]
        pmin = m.shape_constraints["pixels_min"]
        pmax = m.shape_constraints["pixels_max"]
        if hasattr(m, "resolution_level"):
            interval = (pmax - pmin) / 10
            new_lo = m.resolution_level * interval + pmin
            new_up = (m.resolution_level + 1) * interval + pmin
            pixels_bounds = (new_lo, new_up)
        else:
            pixels_bounds = (pmin, pmax)

        if rgb_u8.ndim == 3:
            rgb_u8 = rgb_u8.unsqueeze(0)
        B, _, H, W = rgb_u8.shape
        rgb_u8 = rgb_u8.to(m.device)

        paddings, (padded_H, padded_W) = get_paddings((H, W), ratio_bounds)
        pad_left, pad_right, pad_top, pad_bottom = paddings
        resize_factor, (new_H, new_W) = get_resize_factor(
            (padded_H, padded_W), pixels_bounds
        )

        rgb = TF.normalize(
            rgb_u8.float() / 255.0,
            mean=IMAGENET_DATASET_MEAN, std=IMAGENET_DATASET_STD,
        )
        rgb = F.pad(rgb, (pad_left, pad_right, pad_top, pad_bottom), value=0.0)
        rgb = F.interpolate(rgb, size=(new_H, new_W), mode="bilinear", align_corners=False)

        # encode_decode with grad
        _, model_outputs = m.encode_decode(
            inputs={"image": rgb, "camera": None}, image_metas=[]
        )
        points_proc = _postprocess(
            model_outputs["points"],
            (padded_H, padded_W),
            paddings=paddings,
            interpolation_mode=m.interpolation_mode,
        )                                                  # (B, 3, H, W)
        points_BHW3 = points_proc.permute(0, 2, 3, 1).contiguous()
        return points_BHW3, (new_H, new_W)

    def _ensure_lora(self, rank: int = 16, alpha: int = 32):
        """Inject LoRA in-place into self.model; keep PeftModel only as handle.

        After this call self.model is unchanged in identity – its qkv Linear
        modules are replaced in-place by LoraLinear (still nn.Linear subclass),
        so `self.model.infer(...)` and the encode_decode path keep working.
        We retain the PeftModel only so `reset()` can call `.unload()`.
        """
        if self._lora_injected:
            return
        # PEFT picks all Linears whose name ends in `.qkv`; we filter trainable
        # params later to `pixel_encoder.*` ones only.
        self._peft_wrapper = ftu.inject_lora(
            self.model, rank=rank, alpha=alpha, target_modules=["qkv"])
        self.model.to(self.device)
        self._lora_injected = True
        self._lora_rank = rank
        self._lora_alpha = alpha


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
        assert intrinsics is not None, "FoV TTA requires GT intrinsics (shared)."
        N = images.shape[0]
        H, W = images.shape[-2:]
        images = images.to(self.device)
        rgb_u8 = (images.clamp(0, 1) * 255.0)

        # Shared GT rays across the clip.
        fov_x = _intrinsics_to_fov_x_deg(intrinsics.to(self.device).float())
        if fov_x.ndim == 0:
            fov_x = fov_x.view(1)
        focal_scalar = ftu.fov_to_focal_norm(fov_x, aspect_ratio=W / H).view(-1)
        gt_rays = ftu.get_gt_rays(fov_x, H, W, images.device, images.dtype)[0]

        self._ensure_lora(rank=lora_rank, alpha=lora_alpha)
        trainable = ftu.freeze_all_enable_lora(self.model, encoder_filter_substr="pixel_encoder")
        if not trainable:
            trainable = ftu.freeze_all_enable_lora(self.model)
        optimizer = ftu.make_optimizer(trainable, fov_tta_lr)
        scheduler = ftu.make_lr_schedule(optimizer, lr_schedule, fov_tta_step)

        self.model.train()
        history = ftu.empty_history()
        rng = torch.Generator(device='cpu').manual_seed(42)

        for step in tqdm(range(fov_tta_step), desc="Video FoV TTA"):
            n_sample = max(1, math.ceil(N * pct_random_key_frame / 100.0))
            n_sample = min(n_sample, N)
            frame_idxs = torch.randperm(N, generator=rng)[:n_sample].tolist()
            sub_batches = [frame_idxs[i: i + max_bs_optimize]
                           for i in range(0, len(frame_idxs), max_bs_optimize)]

            optimizer.zero_grad()
            step_loss = 0.0
            for sub in sub_batches:
                bs = len(sub)
                rgb_sub = rgb_u8[sub].contiguous()           # (bs, 3, H, W)
                points_BHW3, _ = self._grad_forward_points(rgb_sub)
                focal_b = focal_scalar.expand(bs)
                fov_loss = ftu.cosine_fov_loss(
                    points_BHW3, gt_rays, focal_b,
                    mask_BHW=None, use_mask=False,
                )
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

        # Final per-frame inference – forward `intrinsics` so the caller
        # controls oracle/default mode (see note in `infer_fov_tta`).
        self.model.eval()
        per_frame: List[Dict[str, torch.Tensor]] = []
        infer_bs = max_bs_infer if max_bs_infer is not None else 1
        intr_is_3d = intrinsics is not None and intrinsics.ndim == 3
        for start in range(0, N, infer_bs):
            chunk = images[start: start + infer_bs]
            if intrinsics is None:
                intr_chunk = None
            elif intr_is_3d:
                intr_chunk = intrinsics[start: start + infer_bs]
            else:
                intr_chunk = intrinsics  # shared (3, 3), broadcast inside
            res = self.infer_for_evaluation(chunk, intrinsics=intr_chunk)
            # split batch into per-frame dicts
            B = chunk.shape[0]
            for b in range(B):
                d = {k: (v[b] if isinstance(v, torch.Tensor) and v.ndim > 0 else v)
                     for k, v in res.items()}
                d['fov_tta_history'] = history
                per_frame.append(d)

        ftu.cleanup(optimizer)
        return per_frame

    def reset(self):
        """Restore base weights (drop LoRA adapters & re-load original SD).

        UniDepth contains TorchScript functions, so `copy.deepcopy(self.model)`
        is unsafe.  Instead we keep a `_peft_wrapper` handle from
        `_ensure_lora()` and call `peft_wrapper.base_model.unload()` here:
        it walks the module tree and replaces every LoraLinear back with the
        original `nn.Linear` (in-place), returning a reference to the same
        underlying base model.  Then we reload the cached state dict so any
        non-LoRA fine-tuned weights (there shouldn't be any in our pipeline,
        but for safety) are also reset.
        """
        if self._lora_injected:
            # unload() restores LoraLinear → original Linear in-place, and
            # returns the same base model (we ignore the return value).
            self._peft_wrapper.base_model.unload()
            self._peft_wrapper = None
            self._lora_injected = False
            self._lora_rank = None
            self._lora_alpha = None
        sd = {k: v.to(self.device) for k, v in self._sd_cpu.items()}
        # strict=False because UniDepth may have buffers not in the original SD.
        self.model.load_state_dict(sd, strict=False)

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
        torch.cuda.empty_cache()
