from typing import *
from numbers import Number
from functools import partial
from pathlib import Path
import warnings
import time
import os
import json
from tqdm import tqdm
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils
import torch.utils.checkpoint
import torch.amp
import torch.version
import utils3d
from huggingface_hub import hf_hub_download

from peft import LoraConfig, get_peft_model, TaskType

from ..utils.geometry_torch import normalized_view_plane_uv, recover_focal_shift, angle_diff_vec3
from .utils import wrap_dinov2_attention_with_sdpa, wrap_module_with_gradient_checkpointing, unwrap_module_with_gradient_checkpointing
from .modules import DINOv2Encoder, MLP, ConvStack


class MoGeModel(nn.Module):
    encoder: DINOv2Encoder
    neck: ConvStack
    points_head: ConvStack
    mask_head: ConvStack
    scale_head: MLP
    onnx_compatible_mode: bool

    def __init__(self,
        encoder: Dict[str, Any],
        neck: Dict[str, Any],
        points_head: Dict[str, Any] = None,
        mask_head: Dict[str, Any] = None,
        normal_head: Dict[str, Any] = None,
        scale_head: Dict[str, Any] = None,
        remap_output: Literal['linear', 'sinh', 'exp', 'sinh_exp'] = 'linear',
        num_tokens_range: List[int] = [1200, 3600],
        **deprecated_kwargs
    ):
        super(MoGeModel, self).__init__()
        if deprecated_kwargs:
            warnings.warn(f"The following deprecated/invalid arguments are ignored: {deprecated_kwargs}")

        self.remap_output = remap_output
        self.num_tokens_range = num_tokens_range

        self.encoder = DINOv2Encoder(**encoder)
        self.neck = ConvStack(**neck)
        if points_head is not None:
            self.points_head = ConvStack(**points_head)
        if mask_head is not None:
            self.mask_head = ConvStack(**mask_head)
        if normal_head is not None:
            self.normal_head = ConvStack(**normal_head)
        if scale_head is not None:
            self.scale_head = MLP(**scale_head)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    @property
    def onnx_compatible_mode(self) -> bool:
        return getattr(self, "_onnx_compatible_mode", False)

    @onnx_compatible_mode.setter
    def onnx_compatible_mode(self, value: bool):
        self._onnx_compatible_mode = value
        self.encoder.onnx_compatible_mode = value

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Union[str, Path, IO[bytes]], model_kwargs: Optional[Dict[str, Any]] = None, **hf_kwargs) -> 'MoGeModel':
        """
        Load a model from a checkpoint file.

        ### Parameters:
        - `pretrained_model_name_or_path`: path to the checkpoint file or repo id.
        - `compiled`
        - `model_kwargs`: additional keyword arguments to override the parameters in the checkpoint.
        - `hf_kwargs`: additional keyword arguments to pass to the `hf_hub_download` function. Ignored if `pretrained_model_name_or_path` is a local path.

        ### Returns:
        - A new instance of `MoGe` with the parameters loaded from the checkpoint.
        """
        if Path(pretrained_model_name_or_path).exists():
            checkpoint_path = pretrained_model_name_or_path
        else:
            checkpoint_path = hf_hub_download(
                repo_id=pretrained_model_name_or_path,
                repo_type="model",
                filename="model.pt",
                **hf_kwargs
            )
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)

        model_config = checkpoint['model_config']
        if model_kwargs is not None:
            model_config.update(model_kwargs)
        model = cls(**model_config)
        model.load_state_dict(checkpoint['model'], strict=False)

        return model

    def init_weights(self):
        self.encoder.init_weights()

    def enable_gradient_checkpointing(self):
        self.encoder.enable_gradient_checkpointing()
        self.neck.enable_gradient_checkpointing()
        for head in ['points_head', 'normal_head', 'mask_head']:
            if hasattr(self, head):
                getattr(self, head).enable_gradient_checkpointing()

    def enable_pytorch_native_sdpa(self):
        self.encoder.enable_pytorch_native_sdpa()

    def _remap_points(self, points: torch.Tensor) -> torch.Tensor:
        if self.remap_output == 'linear':
            pass
        elif self.remap_output =='sinh':
            points = torch.sinh(points)
        elif self.remap_output == 'exp':
            xy, z = points.split([2, 1], dim=-1)
            z = torch.exp(z)
            points = torch.cat([xy * z, z], dim=-1)
        elif self.remap_output =='sinh_exp':
            xy, z = points.split([2, 1], dim=-1)
            points = torch.cat([torch.sinh(xy), torch.exp(z)], dim=-1)
        else:
            raise ValueError(f"Invalid remap output type: {self.remap_output}")
        return points

    def forward(self, image: torch.Tensor, num_tokens: Union[int, torch.LongTensor]) -> Dict[str, torch.Tensor]:
        batch_size, _, img_h, img_w = image.shape
        device, dtype = image.device, image.dtype

        aspect_ratio = img_w / img_h
        base_h, base_w = (num_tokens / aspect_ratio) ** 0.5, (num_tokens * aspect_ratio) ** 0.5
        if isinstance(base_h, torch.Tensor):
            base_h, base_w = base_h.round().long(), base_w.round().long()
        else:
            base_h, base_w = round(base_h), round(base_w)

        # Backbones encoding
        features, cls_token = self.encoder(image, base_h, base_w, return_class_token=True)
        features = [features, None, None, None, None]

        # Concat UVs for aspect ratio input
        for level in range(5):
            uv = normalized_view_plane_uv(width=base_w * 2 ** level, height=base_h * 2 ** level, aspect_ratio=aspect_ratio, dtype=dtype, device=device)
            uv = uv.permute(2, 0, 1).unsqueeze(0).expand(batch_size, -1, -1, -1)
            if features[level] is None:
                features[level] = uv
            else:
                features[level] = torch.concat([features[level], uv], dim=1)

        # Shared neck
        features = self.neck(features)

        # Heads decoding
        points, normal, mask = (getattr(self, head)(features)[-1] if hasattr(self, head) else None for head in ['points_head', 'normal_head', 'mask_head'])
        metric_scale = self.scale_head(cls_token) if hasattr(self, 'scale_head') else None

        # Resize
        points, normal, mask = (F.interpolate(v, (img_h, img_w), mode='bilinear', align_corners=False, antialias=False) if v is not None else None for v in [points, normal, mask])

        # Remap output
        if points is not None:
            points = points.permute(0, 2, 3, 1)
            points = self._remap_points(points)     # slightly improves the performance in case of very large output values
        if normal is not None:
            normal = normal.permute(0, 2, 3, 1)
            normal = F.normalize(normal, dim=-1)
        if mask is not None:
            mask = mask.squeeze(1).sigmoid()
        if metric_scale is not None:
            metric_scale = metric_scale.squeeze(1).exp()

        return_dict = {
            'points': points,
            'normal': normal,
            'mask': mask,
            'metric_scale': metric_scale
        }
        return_dict = {k: v for k, v in return_dict.items() if v is not None}

        return return_dict

    @torch.inference_mode()
    def infer(
        self,
        image: torch.Tensor,
        num_tokens: int = None,
        resolution_level: int = 9,
        force_projection: bool = True,
        apply_mask: bool = True,
        fov_x: Optional[Union[Number, torch.Tensor]] = None,
        use_fp16: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        User-friendly inference function

        ### Parameters
        - `image`: input image tensor of shape (B, 3, H, W) or (3, H, W)
        - `num_tokens`: the number of base ViT tokens to use for inference, `'least'` or `'most'` or an integer. Suggested range: 1200 ~ 2500.
            More tokens will result in significantly higher accuracy and finer details, but slower inference time. Default: `'most'`.
        - `force_projection`: if True, the output point map will be computed using the actual depth map. Default: True
        - `apply_mask`: if True, the output point map will be masked using the predicted mask. Default: True
        - `fov_x`: the horizontal camera FoV in degrees. If None, it will be inferred from the predicted point map. Default: None
        - `use_fp16`: if True, use mixed precision to speed up inference. Default: True

        ### Returns

        A dictionary containing the following keys:
        - `points`: output tensor of shape (B, H, W, 3) or (H, W, 3).
        - `depth`: tensor of shape (B, H, W) or (H, W) containing the depth map.
        - `intrinsics`: tensor of shape (B, 3, 3) or (3, 3) containing the camera intrinsics.
        """
        if image.dim() == 3:
            omit_batch_dim = True
            image = image.unsqueeze(0)
        else:
            omit_batch_dim = False
        image = image.to(dtype=self.dtype, device=self.device)

        original_height, original_width = image.shape[-2:]
        area = original_height * original_width
        aspect_ratio = original_width / original_height

        # Determine the number of base tokens to use
        if num_tokens is None:
            min_tokens, max_tokens = self.num_tokens_range
            num_tokens = int(min_tokens + (resolution_level / 9) * (max_tokens - min_tokens))

        # Forward pass
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_fp16 and self.dtype != torch.float16):
            output = self.forward(image, num_tokens=num_tokens)
        points, normal, mask, metric_scale = (output.get(k, None) for k in ['points', 'normal', 'mask', 'metric_scale'])

        # Always process the output in fp32 precision
        points, normal, mask, metric_scale, fov_x = map(lambda x: x.float() if isinstance(x, torch.Tensor) else x, [points, normal, mask, metric_scale, fov_x])
        pts_head_points = points.clone() if points is not None else None
        with torch.autocast(device_type=self.device.type, dtype=torch.float32):
            if mask is not None:
                mask_binary = mask > 0.5
            else:
                mask_binary = None

            if points is not None:
                # Convert affine point map to camera-space. Recover depth and intrinsics from point map.
                # NOTE: Focal here is the focal length relative to half the image diagonal
                if fov_x is None:
                    # Recover focal and shift from predicted point map
                    # recover_focal_shift now returns (focal, shift, solution)
                    focal, shift, focal_shift_solution = recover_focal_shift(points, mask_binary)
                else:
                    # Focal is known, recover shift only
                    focal = aspect_ratio / (1 + aspect_ratio ** 2) ** 0.5 / torch.tan(torch.deg2rad(torch.as_tensor(fov_x, device=points.device, dtype=points.dtype) / 2))
                    if focal.ndim == 0:
                        focal = focal[None].expand(points.shape[0])
                    _, shift, focal_shift_solution = recover_focal_shift(points, mask_binary, focal=focal)
                fx, fy = focal / 2 * (1 + aspect_ratio ** 2) ** 0.5 / aspect_ratio, focal / 2 * (1 + aspect_ratio ** 2) ** 0.5
                intrinsics = utils3d.pt.intrinsics_from_focal_center(fx, fy, torch.tensor(0.5, device=points.device, dtype=points.dtype), torch.tensor(0.5, device=points.device, dtype=points.dtype))
                points[..., 2] += shift[..., None, None]
                if mask_binary is not None:
                    mask_binary &= points[..., 2] > 0        # in case depth is contains negative values (which should never happen in practice)
                depth = points[..., 2].clone()
            else:
                depth, intrinsics = None, None

            # If projection constraint is forced, recompute the point map using the actual depth map & intrinsics
            if force_projection and depth is not None:
                points = utils3d.pt.depth_map_to_point_map(depth, intrinsics=intrinsics)

            # Apply metric scale
            if metric_scale is not None:
                if points is not None:
                    points *= metric_scale[:, None, None, None]
                if depth is not None:
                    depth *= metric_scale[:, None, None]

            # Apply mask
            if apply_mask and mask_binary is not None:
                points = torch.where(mask_binary[..., None], points, torch.inf) if points is not None else None
                depth = torch.where(mask_binary, depth, torch.inf) if depth is not None else None
                normal = torch.where(mask_binary[..., None], normal, torch.zeros_like(normal)) if normal is not None else None

        return_dict = {
            'points': points,
            'intrinsics': intrinsics,
            'depth': depth,
            'mask': mask_binary,
            'normal': normal,
            'metric_scale': metric_scale,
            'shift': shift,
            'focal_shift_solution': focal_shift_solution if 'focal_shift_solution' in locals() else None,
            'pts_head_points': pts_head_points,
        }
        return_dict = {k: v for k, v in return_dict.items() if v is not None}

        if omit_batch_dim:
            return_dict = {k: v.squeeze(0) if isinstance(v, torch.Tensor) else v
                           for k, v in return_dict.items()}

        return return_dict

    def inject_lora(self, rank: int, alpha: int, target_modules: list[str]) -> None:
        self._tuning_mode = "lora"
        self._lora_rank = rank
        self._lora_alpha = alpha
        self._lora_targets = list(target_modules)
        peft_config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            task_type=TaskType.FEATURE_EXTRACTION,
            target_modules=target_modules,
        )

        print(f"\nLoRA injected (rank={rank}, alpha={alpha}, targets={target_modules})")
        self = get_peft_model(self, peft_config)


    def get_optimizer(self, lr: float) -> torch.optim.Optimizer:
        for param in self.parameters():
            param.requires_grad = False

        trainable = []
        assert self._tuning_mode == "lora"
        for name, param in self.named_parameters():
            if "lora_" in name and "encoder.backbone" in name:
                param.requires_grad = True
                trainable.append(param)

        n_trainable = sum(p.numel() for p in trainable)
        n_total = sum(p.numel() for p in self.parameters())
        print((f"Trainable: {n_trainable:,} / {n_total:,} ({n_trainable / n_total:.4%})"))
        param_groups = [{"params": trainable, "lr": lr}]

        optimizer = torch.optim.AdamW(param_groups)
        optimizer.zero_grad()
        return optimizer

    def _probe_grad_norm(self) -> float:
        """Robustly probe a representative gradient magnitude regardless of tuning_mode.
        Returns 0.0 if no trainable param has a gradient yet."""
        try:
            blk0 = self.encoder.backbone.blocks[0].attn.qkv
            if hasattr(blk0, 'lora_A'):
                g = blk0.lora_A['default'].weight.grad
            else:
                g = blk0.weight.grad
            if g is None:
                return 0.0
            return float(g.abs().sum().item())
        except Exception:
            return 0.0

    def _make_lr_schedule(self, optimizer: torch.optim.Optimizer, schedule: str, total_steps: int):
        """Return an optional LR scheduler. `schedule` ∈ {'constant', 'cosine'}."""
        s = (schedule or "constant").lower()
        if s in ("constant", "const", "none"):
            return None
        if s == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=0.0)
        raise ValueError(f"Unknown lr_schedule: {schedule}")

    def get_gt_rays(self, fov_x, height, width, device, dtype):
        """
        根据水平 FOV 生成像素中心指向 3D 空间的单位射线场。
        """
        # 1. 计算焦距 (以像素为单位)
        focal_pixel = (width / 2.0) / torch.tan(torch.deg2rad(fov_x / 2.0))
        focal_pixel = focal_pixel.view(-1, 1, 1)

        # 2. 生成像素坐标网格
        # y: [0, H-1], x: [0, W-1]
        rows, cols = torch.meshgrid(
            torch.arange(height, device=device, dtype=dtype),
            torch.arange(width, device=device, dtype=dtype),
            indexing='ij'
        )

        # 3. 像素坐标转相机空间射线 (假设光心在图像中心)
        # x 方向由左向右，y 方向由上向下，z 向前
        dirs_x = (cols - width / 2.0 + 0.5) / focal_pixel
        dirs_y = (rows - height / 2.0 + 0.5) / focal_pixel
        dirs_z = torch.ones_like(dirs_x)

        rays = torch.stack([dirs_x, dirs_y, dirs_z], dim=-1) # (H, W, 3)
        return torch.nn.functional.normalize(rays, p=2, dim=-1).unsqueeze(0)  # (1, H, W, 3)


    def infer_fov_tta_video(
        self,
        images: torch.Tensor,
        fov_x: Union[Number, torch.Tensor],
        num_tokens: int = None,
        resolution_level: int = 9,
        apply_mask: bool = True,
        use_fp16: bool = True,
        # Video-TTA optimisation settings (CAPA-style frame sampling)
        fov_tta_lr: float = 3e-4,
        fov_tta_step: int = 50,
        max_bs_optimize: int = 4,
        max_bs_infer: Optional[int] = 4,
        pct_random_key_frame: int = 100,
        ori_loss_weight: float = 0.0,
        ori_z_loss_weight: float = 0.0,
        use_mask: bool = False,
        fov_tta_final_projection: bool = True,
        fov_tta_fix_shift: bool = False,
        # ablation: tuning method / hyperparams
        tuning_mode: str = "lora",
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lr_schedule: str = "constant",
    ) -> Tuple[List[Dict[str, torch.Tensor]], Dict]:
        """
        Video-level FoV TTA: share a single LoRA optimisation across all N frames
        from the same video clip, exploiting the fact that all frames share the
        same camera intrinsics (same FoV).

        Inspired by CAPA (protocol.py): at each optimisation step a random
        sub-batch of frames is sampled so that the LoRA parameters generalise
        across the full clip rather than over-fitting a single frame.

        Args:
            images:  (N, 3, H, W) float tensor, all frames from one video clip.
            fov_x:   Horizontal FoV in degrees, shared by all frames (scalar).

        Returns:
            results:  List[Dict] – one result dict per frame (same format as infer).
            history:  Dict       – optimisation loss history.
        """
        N = images.shape[0]
        images = images.to(dtype=self.dtype, device=self.device)
        H, W = images.shape[-2:]
        aspect_ratio = W / H

        assert tuning_mode == "lora"
        self.inject_lora(rank=lora_rank, alpha=lora_alpha, target_modules=["qkv"])
        optimizer = self.get_optimizer(fov_tta_lr)
        scheduler = self._make_lr_schedule(optimizer, lr_schedule, fov_tta_step)

        # ── 2. Pre-compute shared GT rays and focal ──────────────────────────
        fov_x_val = float(fov_x.item() if isinstance(fov_x, torch.Tensor) else fov_x)
        fov_x_t = torch.tensor([fov_x_val], device=images.device, dtype=images.dtype)
        focal_scalar = (aspect_ratio / (1 + aspect_ratio ** 2) ** 0.5
                        / torch.tan(torch.deg2rad(fov_x_t / 2)))
        # GT rays are the same for every frame (shared camera)
        gt_rays = self.get_gt_rays(
            fov_x_t, H, W, images.device, images.dtype
        ).reshape(-1, 3)  # (H*W, 3)

        if num_tokens is None:
            mn, mx = self.num_tokens_range
            num_tokens = int(mn + (resolution_level / 9) * (mx - mn))

        # ── 3. Optimisation loop (CAPA-style sub-batch frame sampling) ───────
        frame_rng = torch.Generator(device='cpu').manual_seed(42)
        self.encoder.train()
        history: Dict[str, list] = {
            'step': [], 'total_loss': [], 'fov_loss': [],
            'ori_pts_loss': [], 'ori_z_loss': [], 'grad_norm': [],
        }

        for step in tqdm(range(fov_tta_step), desc='Video FoV TTA'):
            # Sample frames for this step
            n_sample = max(1, math.ceil(N * pct_random_key_frame / 100.0))
            n_sample = min(n_sample, N)
            frame_idxs = torch.randperm(N, generator=frame_rng)[:n_sample].tolist()

            # Split sampled frames into sub-batches
            sub_batches = [frame_idxs[i: i + max_bs_optimize]
                           for i in range(0, len(frame_idxs), max_bs_optimize)]

            optimizer.zero_grad()
            step_fov_loss = 0.0

            for sub_idxs in sub_batches:
                bs = len(sub_idxs)
                img_sub = images[sub_idxs].contiguous()
                focal_sub = focal_scalar.expand(bs)  # (bs,)

                with torch.autocast(device_type=self.device.type,
                                    dtype=torch.float16,
                                    enabled=use_fp16 and self.dtype != torch.float16):
                    out_sub = self.forward(img_sub, num_tokens=num_tokens)

                pts_sub = out_sub['points'].float()   # (bs, H, W, 3)
                msk_sub = out_sub.get('mask', None)
                if msk_sub is not None:
                    msk_sub_bin = msk_sub.float() > 0.5   # (bs, H, W)
                else:
                    msk_sub_bin = None

                # Recover per-frame z-shift (breaks gradient intentionally via numpy)
                _, shift_sub, _ = recover_focal_shift(pts_sub, msk_sub_bin, focal=focal_sub)

                pts_shifted = pts_sub.clone()
                pts_shifted[..., 2] += shift_sub[..., None, None]

                # FoV loss: cosine similarity between predicted rays and GT rays
                pred_rays = F.normalize(pts_shifted.reshape(bs * H * W, 3), p=2, dim=1)
                gt_exp = gt_rays.unsqueeze(0).expand(bs, -1, -1).reshape(bs * H * W, 3)

                if use_mask and msk_sub_bin is not None:
                    m_flat = msk_sub_bin.reshape(bs * H * W)
                    fov_loss = 1 - F.cosine_similarity(
                        pred_rays[m_flat], gt_exp[m_flat], dim=1).mean()
                else:
                    fov_loss = 1 - F.cosine_similarity(pred_rays, gt_exp, dim=1).mean()

                (fov_loss / len(sub_batches)).backward()
                step_fov_loss += fov_loss.item()

            grad_norm = self._probe_grad_norm()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            history['step'].append(step)
            history['total_loss'].append(step_fov_loss / len(sub_batches))
            history['fov_loss'].append(step_fov_loss / len(sub_batches))
            history['ori_pts_loss'].append(0.0)
            history['ori_z_loss'].append(0.0)
            history['grad_norm'].append(grad_norm)

        self._cleanup_fov_tta(optimizer)
        self.encoder.eval()

        # ── 4. Final per-frame inference ─────────────────────────────────────
        infer_bs = max_bs_infer if max_bs_infer is not None else N

        # results 是list[Dict]，每个dict包含一个batch的结果，需要拆分
        def split_batch_result(res: dict):
            """
            res: Dict[str, Tensor] with shape (B, ...)
            return: List[Dict[str, Tensor]] length B
            """
            import torch

            # 找 batch size
            B = None
            for v in res.values():
                if isinstance(v, torch.Tensor):
                    B = v.shape[0]
                    break

            assert B is not None, "No tensor found in result dict"

            out = []
            for i in range(B):
                item = {}
                for k, v in res.items():
                    if isinstance(v, torch.Tensor):
                        item[k] = v[i]
                    else:
                        item[k] = v  # 非 tensor（比如标量/None）直接共享
                out.append(item)

            return out

        results: List[Dict] = []
        for start in range(0, N, infer_bs):
            batch = images[start: start + infer_bs]
            res = self.infer(
                image=batch,
                num_tokens=num_tokens,
                resolution_level=resolution_level,
                force_projection=fov_tta_final_projection,
                apply_mask=apply_mask,
                fov_x=fov_x,
                use_fp16=use_fp16,
            )
            results.extend(split_batch_result(res))

        return results, history

    def _cleanup_fov_tta(self, optimizer=None):
        import gc
        import torch

        # 1. optimizer
        if optimizer is not None:
            del optimizer

        # 2. clear lora grads (important)
        for p in self.parameters():
            if p.grad is not None:
                p.grad = None

        # 3. clear cache
        torch.cuda.empty_cache()
        gc.collect()
