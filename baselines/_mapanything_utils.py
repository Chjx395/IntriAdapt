"""MapAnything input preparation and metric output conversion."""
# Reference: https://github.com/facebookresearch/map-anything
from typing import Dict, Optional
import torch
import torch.nn.functional as F

_WINDOW = 32

def _resize_hw(x: torch.Tensor, hw: tuple) -> torch.Tensor:
    """Bilinear resize for (H, W) or (H, W, C) tensors."""
    if x.shape[-2] == hw[0] and x.shape[-1] == hw[1]:
        return x
    if x.dim() == 2:                        # (H, W)
        return F.interpolate(
            x[None, None], size=hw,
            mode='bilinear', align_corners=False, antialias=False,
        )[0, 0]
    elif x.dim() == 3:                      # (H, W, C)
        return F.interpolate(
            x.permute(2, 0, 1)[None], size=hw,
            mode='bilinear', align_corners=False, antialias=False,
        )[0].permute(1, 2, 0)
    raise ValueError(f"Unsupported tensor shape: {x.shape}")

def _build_view(img_chw: torch.Tensor,
                intrinsics_norm: Optional[torch.Tensor],
                device: torch.device) -> dict:
    """
    Build a single input-view dict for preprocess_inputs.

    Parameters
    ----------
    img_chw        : (3, H, W) float [0, 1]
    intrinsics_norm: (3, 3) normalised intrinsics, or None
    device         : model device (used to determine where tensors live after
                     preprocessing – MapAnything moves them in infer())
    """
    H, W = img_chw.shape[-2:]
    # MapAnything expects (H, W, 3) uint8 numpy
    img_hwc = (img_chw.cpu().float().clamp(0, 1) * 255).byte() \
                    .permute(1, 2, 0).numpy()                   # (H, W, 3)
    view = {"img": img_hwc}
    if intrinsics_norm is not None:
        # preprocess_inputs expects pixel-space (3, 3) at original resolution
        scale = torch.tensor([[W], [H], [1.0]], dtype=torch.float32)
        intr_px = (intrinsics_norm.cpu().float() * scale).numpy()  # (3, 3)
        view["intrinsics"] = intr_px
        view["is_metric_scale"] = torch.tensor([True])
    return view

def _extract_outputs(pred: dict,
                     orig_hw: tuple,
                     proc_hw: tuple,
                     device: torch.device) -> Dict[str, torch.Tensor]:
    """
    Convert one MapAnything prediction dict to MoGe output format.

    Parameters
    ----------
    pred    : one element of the list returned by model.infer()
    orig_hw : (orig_H, orig_W) – original image resolution
    proc_hw : (proc_H, proc_W) – processed (model) resolution
    device  : target device for output tensors
    """
    proc_H, proc_W = proc_hw
    orig_H, orig_W = orig_hw

    # ── depth_z: (B, H', W', 1) → (H, W) ────────────────────────────────────
    depth_proc = pred["depth_z"][0, :, :, 0]           # (H', W')
    depth = _resize_hw(depth_proc, orig_hw).to(device)

    # ── pts3d_cam: (B, H', W', 3) → (H, W, 3) ───────────────────────────────
    pts_proc = pred["pts3d_cam"][0]                     # (H', W', 3)
    pts = _resize_hw(pts_proc, orig_hw).to(device)

    # ── intrinsics: (B, 3, 3) pixel-space at proc res → normalised ───────────
    intr_px = pred["intrinsics"][0]                     # (3, 3) pixel-space @ proc
    scale_inv = torch.tensor([1.0 / proc_W, 1.0 / proc_H, 1.0],
                              device=intr_px.device)
    intr_norm = torch.diag(scale_inv) @ intr_px         # (3, 3) normalised

    return {
        "depth_metric":           depth,
        "depth_scale_invariant":  depth,
        "depth_affine_invariant": depth,
        "points_metric":          pts,
        "points_scale_invariant": pts,
        "points_affine_invariant": pts,
        "intrinsics":             intr_norm.to(device),
    }
