"""
VideoEvalDataLoaderPipeline: Groups individual frames from a benchmark index
into video sequences by parent directory, then provides batch access per sequence.

Design principles:
- High cohesion: this module only handles video-sequence grouping and loading.
- Low coupling: reuses EvalDataLoaderPipeline's frame processing via composition
  (no inheritance, no pipeline threads started).
- The video dataloader does NOT start any background pipeline threads.
"""

import os
from typing import *
from pathlib import Path
from collections import defaultdict
import math

import numpy as np
import torch

from .dataloader import EvalDataLoaderPipeline


class VideoEvalDataLoaderPipeline:
    """
    Groups frames from an existing benchmark index (.index.txt) into video
    sequences by their parent directory, then loads and processes all frames
    in a sequence synchronously as a single batch.

    Args:
        path: Dataset root directory.
        width: Target image width for each frame.
        height: Target image height for each frame.
        split: Index file name relative to `path` (default: '.index.txt').
        max_frames_per_seq: Cap the number of frames used per sequence.
        frame_stride: Sample every Nth frame from each sequence (default: 1).
        **frame_kwargs: Any additional kwargs forwarded to EvalDataLoaderPipeline
            (e.g. depth_unit, apply_fov_trans, infer_fov, tgt_fov,
            fov_transform_mode, drop_max_depth).
    """

    def __init__(
        self,
        path: str,
        width: int,
        height: int,
        split: str = '.index.txt',
        max_frames_per_seq: Optional[int] = None,
        frame_stride: int = 1,
        sequence_sample_mode: str = "prefix",
        check_processed_intrinsics: bool = True,
        **frame_kwargs,
    ):
        self.path = Path(path)
        self.width = width
        self.height = height
        self.check_processed_intrinsics = check_processed_intrinsics
        assert sequence_sample_mode in ("prefix", "uniform")

        # Create a single-frame loader for per-frame processing.
        # We intentionally do NOT call start() so no background threads run.
        # video-specific keys are stripped before forwarding to the frame loader.
        _frame_kwargs = {k: v for k, v in frame_kwargs.items()
                         if k not in ('max_frames_per_seq', 'frame_stride')}
        self._frame_loader = EvalDataLoaderPipeline(
            path=path,
            width=width,
            height=height,
            split=split,
            # Disable all composite modes – video loader handles them at sequence level
            eval_outpainted=False,
            eval_copy=False,
            eval_blend=False,
            eval_stereo=False,
            eval_crop=False,
            eval_whitefilled=False,
            eval_outpainted_ori=False,
            **_frame_kwargs,
        )

        # Build filename -> index mapping for fast look-up
        self._fn_to_idx: Dict[str, int] = {
            fn: i for i, fn in enumerate(self._frame_loader.filenames)
        }

        # Group frames by their parent directory (= one video sequence)
        seq_dict: Dict[str, List[str]] = defaultdict(list)
        for fn in self._frame_loader.filenames:
            seq_key = str(Path(fn).parent)
            seq_dict[seq_key].append(fn)

        # Sort sequences and frames; apply stride and frame cap
        raw_sequences = [sorted(fns) for fns in seq_dict.values()]
        raw_sequences = sorted(raw_sequences, key=lambda x: x[0])

        self.sequences: List[List[str]] = []
        for fns in raw_sequences:
            strided = fns[::frame_stride]
            if max_frames_per_seq:
                if sequence_sample_mode == "uniform" and len(strided) > max_frames_per_seq:
                    inds = np.linspace(0, len(strided) - 1, num=max_frames_per_seq, dtype=np.int64)
                    strided = [strided[int(i)] for i in inds]
                else:
                    strided = strided[:max_frames_per_seq]
            self.sequences.append(strided)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Number of video sequences."""
        return len(self.sequences)

    def get_sequence(self, seq_idx: int) -> Optional[Dict[str, Any]]:
        """
        Synchronously load and process all frames in sequence `seq_idx`.

        Returns a dict with keys:
            images        (N, 3, H, W) float32 tensor in [0, 1]
            depths        (N, H, W)    float32 tensor (metric if depth_unit set)
            depth_masks   (N, H, W)    bool tensor
            points        (N, H, W, 3) float32 tensor in camera space
            intrinsics    (3, 3)       float32 tensor (shared across frames)
            is_metric     bool
            has_sharp_boundary bool
            filenames     List[str]
            sequence_id   str
            frame_samples List[Dict]  (per-frame dicts for compute_metrics)
        Returns None if no valid frames could be loaded.
        """
        seq_fns = self.sequences[seq_idx]
        frames: List[Dict] = []

        for fn in seq_fns:
            idx = self._fn_to_idx.get(fn)
            if idx is None:
                continue
            raw = self._frame_loader._load_instance(idx)
            if raw is None:
                continue
            processed = self._frame_loader._process_instance(raw)
            if processed is None:
                continue
            frames.append(processed)

        if not frames:
            return None

        # Stack individual frame tensors into a batch
        def _stack(key: str) -> Optional[torch.Tensor]:
            vals = [f[key] for f in frames if key in f]
            return torch.stack(vals) if vals else None

        images = _stack('image')          # (N, 3, H, W)
        depths = _stack('depth')          # (N, H, W)
        depth_masks = _stack('depth_mask')  # (N, H, W)
        points = _stack('points')         # (N, H, W, 3)
        pose_keys = ('extrinsics', 'extrinsic', 'pose', 'camera_pose', 'cam2world', 'world2cam', 'c2w', 'w2c')
        sequence_pose_key = next((k for k in pose_keys if k in frames[0]), None)
        if sequence_pose_key is not None:
            poses = _stack(sequence_pose_key)
            assert poses is not None, f"Failed to stack pose key {sequence_pose_key} for sequence {seq_idx}"
            for frame in frames:
                assert sequence_pose_key in frame, (
                    f"Inconsistent pose key {sequence_pose_key} across frames in sequence {seq_idx}"
                )
        else:
            poses = None

        # TODO：验证frames中 intrinsics、is_metric、has_sharp_boundary等共享字段是否一致，是否需要assert
        def is_equal(a, b, key=''):
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                if key == 'intrinsics':
                    return torch.allclose(a.float(), b.float(), atol=0.005)
                return torch.equal(a, b)
            return a == b      
          
        def assert_consistent(vals, key, seq_idx):
            if len(vals) <= 1:
                return
            ref = vals[0]
            if not all(is_equal(ref, v, key=key) for v in vals[1:]):
                raise ValueError(f"Inconsistent '{key}' across frames in sequence {seq_idx}") 
            
        for key in ['intrinsics', 'is_metric', 'has_sharp_boundary']:
            if key == 'intrinsics' and not self.check_processed_intrinsics:
                continue
            vals = [f[key] for f in frames if key in f]
            assert_consistent(vals, key, seq_idx)

        result = {
            'images': images,
            'depths': depths,
            'depth_masks': depth_masks,
            'points': points,
            'intrinsics': frames[0]['intrinsics'],   # (3, 3) shared
            'is_metric': frames[0].get('is_metric', False),
            'has_sharp_boundary': frames[0].get('has_sharp_boundary', False),
            'filenames': [f['filename'] for f in frames],
            'sequence_id': str(Path(seq_fns[0]).parent),
            'frame_samples': frames,  # used by compute_metrics
        }
        if sequence_pose_key is not None:
            result['poses'] = poses
            result['pose_key'] = sequence_pose_key
        return result
