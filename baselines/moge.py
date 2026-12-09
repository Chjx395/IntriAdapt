"""MoGe2 inference and intrinsic-guided sequence adaptation."""
import copy
from typing import Optional

import torch
import utils3d

from moge.test.baseline import MGEBaselineInterface


class Baseline(MGEBaselineInterface):
    def __init__(self, num_tokens: Optional[int], resolution_level: int,
                 pretrained_model_name_or_path: str, use_fp16: bool,
                 device: str = 'cuda:0', version: str = 'v2'):
        super().__init__()
        assert version == 'v2', 'This release supports MoGe2.'
        from moge.model.v2 import MoGeModel
        self.model = MoGeModel.from_pretrained(pretrained_model_name_or_path).to(device).eval()
        self.model.cpu()
        self._model_cpu = copy.deepcopy(self.model)
        self.model.to(device)
        self.device = torch.device(device)
        self.num_tokens = num_tokens
        self.resolution_level = resolution_level
        self.use_fp16 = use_fp16

    @torch.inference_mode()
    def infer_for_evaluation(self, image: torch.Tensor,
                             intrinsics: Optional[torch.Tensor] = None,
                             force_projection: bool = False,
                             apply_shift_correction: bool = False):
        assert not apply_shift_correction
        fov_x = None if intrinsics is None else torch.rad2deg(utils3d.pt.intrinsics_to_fov(intrinsics)[0])
        result = self.model.infer(image, fov_x=fov_x, apply_mask=False,
                                  num_tokens=self.num_tokens, use_fp16=self.use_fp16,
                                  force_projection=force_projection)
        return self._outputs(result)

    def infer_fov_tta_video(self, images: torch.Tensor, intrinsics: torch.Tensor,
                            fov_tta_lr: float = 3e-5, fov_tta_step: int = 20,
                            max_bs_optimize: int = 4, max_bs_infer: int = 4,
                            pct_random_key_frame: int = 50,
                            fov_tta_final_projection: bool = True,
                            tuning_mode: str = 'lora', lora_rank: int = 16,
                            lora_alpha: int = 32, lr_schedule: str = 'constant'):
        assert tuning_mode == 'lora'
        fov_x = torch.rad2deg(utils3d.pt.intrinsics_to_fov(intrinsics)[0])
        results, history = self.model.infer_fov_tta_video(
            images=images, fov_x=fov_x, apply_mask=False,
            num_tokens=self.num_tokens, use_fp16=self.use_fp16,
            fov_tta_lr=fov_tta_lr, fov_tta_step=fov_tta_step,
            max_bs_optimize=max_bs_optimize, max_bs_infer=max_bs_infer,
            pct_random_key_frame=pct_random_key_frame,
            fov_tta_final_projection=fov_tta_final_projection,
            tuning_mode=tuning_mode, lora_rank=lora_rank, lora_alpha=lora_alpha,
            lr_schedule=lr_schedule,
        )
        return [dict(self._outputs(result), fov_tta_history=history) for result in results]

    @staticmethod
    def _outputs(result: dict) -> dict:
        return {'points_metric': result['points'], 'depth_metric': result['depth'],
                'intrinsics': result['intrinsics'], 'metric_scale': result.get('metric_scale'),
                'shift': result.get('shift'), 'pts_head_points': result.get('pts_head_points'),
                'focal_shift_solution': result.get('focal_shift_solution')}

    def save_lora(self, path: str) -> None:
        state = {key: value.cpu() for key, value in self.model.state_dict().items() if 'lora_' in key}
        assert state, 'Adapt the model before saving LoRA weights.'
        torch.save({'tuning_mode': 'lora', 'state': state}, path)

    def load_lora(self, path: str, rank: int = 16, alpha: int = 32) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        assert checkpoint.get('tuning_mode', 'lora') == 'lora'
        state = checkpoint.get('state', checkpoint)
        self.model.inject_lora(rank=rank, alpha=alpha, target_modules=['qkv'])
        _, unexpected = self.model.load_state_dict(state, strict=False)
        assert not unexpected, f'Unexpected adapter tensors: {unexpected}'

    def reset(self) -> None:
        self.model = None
        torch.cuda.empty_cache()
        self.model = copy.deepcopy(self._model_cpu).to(self.device)
