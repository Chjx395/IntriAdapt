"""Rebuild the ETH3D camera-consistent index from calibration metadata only."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import utils3d

ROOT = Path(__file__).resolve().parents[1]


def rectified_intrinsics(intrinsics: np.ndarray, width: int, height: int) -> np.ndarray:
    """Camera-only part of EvalDataLoaderPipeline._process_instance.

    The result depends on K and target aspect ratio, not RGB or depth values.
    Keep float32 operations consistent with the benchmark loader.
    """
    intrinsics = np.asarray(intrinsics, dtype=np.float32)
    aspect = width / height
    horizontal, vertical = abs(1 / intrinsics[0, 0]), abs(1 / intrinsics[1, 1])
    target_horizontal = min(horizontal, vertical * aspect)
    target_vertical = target_horizontal / aspect
    direction = utils3d.np.unproject_cv(
        np.array([[.5, .5]], dtype=np.float32), np.array([1.], dtype=np.float32),
        intrinsics=intrinsics,
    )[0]
    rotation = utils3d.np.rotation_matrix_from_vectors(
        direction, np.array([0, 0, 1], dtype=np.float32),
    )
    corners = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.float32)
    corners = np.concatenate([corners, np.ones((4, 1), dtype=np.float32)], axis=1)
    corners = corners @ (np.linalg.inv(intrinsics).T @ rotation.T)
    corners = corners[:, :2] / corners[:, 2:3]
    for i in range(4):
        intersection, _ = utils3d.np.ray_intersection(
            np.array([0., 0.]), np.array([[aspect, 1.], [aspect, -1.]]),
            corners[i - 1], corners[i] - corners[i - 1],
        )
        horizontal = min(horizontal, 2 * np.abs(intersection[:, 0]).min())
        vertical = min(vertical, 2 * np.abs(intersection[:, 1]).min())
    fx = 1 / min(target_horizontal, horizontal)
    fy = 1 / min(target_vertical, vertical)
    return utils3d.np.intrinsics_from_focal_center(fx, fy, .5, .5).astype(np.float32)


def filter_frames(data_root: Path, frames: list[str], width: int, height: int) -> tuple[list[str], dict]:
    sequences = defaultdict(list)
    for frame in frames:
        if frame.strip():
            sequences[str(Path(frame.strip()).parent)].append(frame.strip())
    kept, audit = [], {}
    for sequence, frames in sorted(sequences.items()):
        frames = sorted(frames)
        cameras = [rectified_intrinsics(
            json.loads((data_root / frame / 'meta.json').read_text())['intrinsics'],
            width, height,
        ) for frame in frames]
        # torch.allclose(a, b, atol=.005) in the historical video loader.
        # np.allclose uses the same reference-side relative tolerance here.
        selected = [frame for frame, camera in zip(frames, cameras)
                    if np.allclose(cameras[0], camera, atol=.005, rtol=1e-5)]
        kept.extend(selected)
        audit[sequence] = {'input_frames': len(frames), 'kept_frames': len(selected),
                           'removed': sorted(set(frames) - set(selected))}
    return kept, audit


def rebuild(data_root: Path, index: Path, width: int, height: int) -> tuple[list[str], dict]:
    return filter_frames(data_root, index.read_text().splitlines(), width, height)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True, help='ETH3D frame directory')
    parser.add_argument('--index', type=Path, required=True, help='Source frame index before the processed-camera filter')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), f'Output exists: {args.output}'
    frames, audit = rebuild(args.data_root, args.index, 2048, 1365)
    raw = ('\n'.join(frames) + '\n').encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(raw)
    report = {'rule': 'Processed K vs first frame per sequence; atol=0.005, rtol=1e-5.',
              'selection_inputs': ['normalized camera intrinsics', 'target image dimensions'],
              'input_sha256': hashlib.sha256(args.index.read_bytes()).hexdigest(),
              'output_sha256': hashlib.sha256(raw).hexdigest(), 'frame_count': len(frames),
              'sequence_count': len(audit), 'sequences': audit}
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'sequences'}, indent=2))


if __name__ == '__main__':
    main()
