"""A common RGB + known-intrinsics interface for the three paper backbones."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import random

import numpy as np
import torch

MODEL_IDS = {
    'moge2': 'Ruicheng/moge-2-vitl-normal',
    'unidepthv2': 'lpiccinelli/unidepth-v2-vitl14',
    'mapanything': 'facebook/map-anything',
}


@dataclass(frozen=True)
class AdaptConfig:
    steps: int = 20
    learning_rate: float = 3e-5
    frame_percent: int = 50
    batch_size: int = 4
    rank: int = 16
    alpha: int = 32
    seed: int = 42

    def __post_init__(self) -> None:
        assert self.steps > 0 and self.learning_rate > 0
        assert 0 < self.frame_percent <= 100 and self.batch_size > 0
        assert self.rank > 0 and self.alpha > 0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_inputs(images: torch.Tensor, intrinsics: torch.Tensor) -> None:
    assert images.ndim == 4 and images.shape[1] == 3 and len(images) > 0
    assert images.is_floating_point() and torch.isfinite(images).all()
    assert images.min() >= 0 and images.max() <= 1, 'RGB must be in [0, 1]'
    assert intrinsics.shape == (3, 3) and torch.isfinite(intrinsics).all()
    assert intrinsics[0, 0] > 0 and intrinsics[1, 1] > 0
    expected = torch.tensor([0., 0., 1.], device=intrinsics.device)
    assert torch.allclose(intrinsics[2].float(), expected, atol=1e-6)
    assert abs(float(intrinsics[0, 1])) < 1e-6 and abs(float(intrinsics[1, 0])) < 1e-6


def check_adaptation_camera(images: torch.Tensor, intrinsics: torch.Tensor) -> None:
    """The paper ray objective assumes a centered pinhole camera and square pixels."""
    check_inputs(images, intrinsics)
    height, width = images.shape[-2:]
    assert torch.allclose(intrinsics[:2, 2], torch.full_like(intrinsics[:2, 2], .5), atol=1e-4), (
        'Paper adaptation requires a centered principal point. Rectify/crop images and update K first.'
    )
    fx, fy = float(intrinsics[0, 0]) * width, float(intrinsics[1, 1]) * height
    assert abs(fx - fy) / max(fx, fy) < 1e-3, 'Paper adaptation requires square pixels'


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class IntriAdapt:
    """Known-intrinsics baseline, sequence adaptation, and held-out inference.

    Images: float RGB [N,3,H,W], [0,1]. K: shared normalized [3,3] matrix.
    Depth is camera Z in meters; points are [H,W,3] in camera coordinates.
    """

    def __init__(self, model: str, checkpoint: str | None = None,
                 device: str = 'cuda:0', resolution_level: int = 9) -> None:
        assert model in MODEL_IDS, f'Unknown backbone: {model}'
        self.name = model
        self.checkpoint = checkpoint or MODEL_IDS[model]
        self.device = torch.device(device)
        self.resolution_level = resolution_level
        self.adapt_config: AdaptConfig | None = None
        self.adapter_path: Path | None = None
        self.baseline = self._load()

    def _load(self):
        if self.name == 'moge2':
            from baselines.moge import Baseline
            # Historical MoGe wrapper leaves num_tokens=None (model default 2500).
            return Baseline(None, self.resolution_level, self.checkpoint, False, str(self.device), 'v2')
        if self.name == 'unidepthv2':
            from baselines.unidepth_v2_ours import Baseline
            return Baseline(self.checkpoint, self.resolution_level, str(self.device), False)
        from baselines.mapanything_ours import Baseline
        return Baseline(self.checkpoint, str(self.device))

    def reset(self) -> None:
        self.baseline.reset()
        self.adapt_config = None
        self.adapter_path = None

    def adapt(self, images: torch.Tensor, intrinsics: torch.Tensor,
              config: AdaptConfig = AdaptConfig()) -> dict:
        check_adaptation_camera(images, intrinsics)
        self.reset()
        seed_everything(config.seed)
        outputs = self.baseline.infer_fov_tta_video(
            images=images.to(self.device), intrinsics=intrinsics.to(self.device),
            fov_tta_lr=config.learning_rate, fov_tta_step=config.steps,
            pct_random_key_frame=config.frame_percent, max_bs_optimize=config.batch_size,
            max_bs_infer=4, lora_rank=config.rank, lora_alpha=config.alpha,
            tuning_mode='lora', lr_schedule='constant', fov_tta_final_projection=True,
        )
        self.adapt_config = config
        history = outputs[0].get('fov_tta_history', {})
        if history:
            assert np.isfinite(history['total_loss']).all(), 'Adaptation produced nonfinite loss'
        return history

    @torch.inference_mode()
    def predict(self, images: torch.Tensor, intrinsics: torch.Tensor,
                force_projection: bool = False) -> list[dict[str, torch.Tensor]]:
        check_inputs(images, intrinsics)
        images, intrinsics = images.to(self.device), intrinsics.to(self.device)
        if self.name == 'mapanything':
            outputs = self.baseline.infer_for_evaluation_video(images, intrinsics=intrinsics)
        else:
            outputs = [self.baseline.infer_for_evaluation(
                frame, intrinsics=intrinsics, force_projection=force_projection,
                apply_shift_correction=False) for frame in images]
        assert len(outputs) == len(images)
        for output in outputs:
            assert output['depth_metric'].shape == images.shape[-2:]
            assert output['points_metric'].shape == (*images.shape[-2:], 3)
            assert torch.isfinite(output['depth_metric']).all(), 'Nonfinite predicted depth'
            assert torch.isfinite(output['points_metric']).all(), 'Nonfinite predicted points'
        return outputs

    def save_adapter(self, path: Path) -> None:
        assert self.adapt_config is not None, 'Adapt before saving an adapter'
        path.parent.mkdir(parents=True, exist_ok=True)
        assert not path.exists(), f'Refusing to overwrite adapter: {path}'
        self.baseline.save_lora(str(path))
        metadata = {'model': self.name, 'base_checkpoint': self.checkpoint,
                    'adaptation': asdict(self.adapt_config), 'sha256': file_sha256(path)}
        path.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')

    def load_adapter(self, path: Path) -> None:
        assert path.is_file(), path
        metadata_path = path.with_suffix('.json')
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
            assert metadata['model'] == self.name, 'Adapter backbone mismatch'
            assert metadata['sha256'] == file_sha256(path), 'Adapter checksum mismatch'
            config = AdaptConfig(**metadata['adaptation'])
        else:
            # Original paper adapters have no adjacent release-format metadata.
            config = AdaptConfig()
        supplied = torch.load(path, map_location='cpu', weights_only=True)
        if self.name == 'moge2':
            supplied = supplied.get('state', supplied)
        else:
            assert supplied['rank'] == config.rank and supplied['alpha'] == config.alpha
            supplied = supplied['lora_state_dict']
        assert supplied and all('lora_' in key for key in supplied), 'Not a LoRA checkpoint'
        self.baseline.load_lora(str(path), rank=config.rank, alpha=config.alpha)
        expected = {key for key in self.baseline.model.state_dict() if 'lora_' in key}
        assert set(supplied) == expected, 'Adapter must contain every LoRA tensor for this backbone'
        self.adapt_config = config
        self.adapter_path = path
