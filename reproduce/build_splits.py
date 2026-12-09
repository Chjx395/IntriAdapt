#!/usr/bin/env python3
"""Build intrinsic-consistent sequence indices for FoV-TTA generalization.

Protocol:
1. Group frames into candidate sequences by the parent directory used by
   VideoEvalDataLoaderPipeline.
2. Inside each candidate sequence, keep the largest frame cluster whose
   normalized 3x3 intrinsics agree within absolute tolerance `atol`.
3. Across sequences, retain the largest camera cluster. ScanNet uses a running
   mean camera; other datasets use the first camera as the representative.
4. For ETH3D, apply the processed-camera consistency check within each sequence.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    root_name: str
    source_index: str
    output_index: str
    require_prefix: str | None = None
    force_drop_sequences: tuple[str, ...] = ()
    cluster_reference: str = "first"


SPECS: dict[str, DatasetSpec] = {
    "7scenes": DatasetSpec(
        name="7scenes",
        root_name="7scenes",
        source_index=".index.txt",
        output_index=".index_intrinsic_g1.txt",
    ),
    "scannet": DatasetSpec(
        name="ScanNet_v2",
        root_name="ScanNet",
        source_index=".index_video.txt",
        output_index=".index_video_g1.txt",
        cluster_reference="mean",
    ),
    "metropolis": DatasetSpec(
        name="Metropolis",
        root_name="Metropolis",
        source_index=".index.txt",
        output_index=".index_filtered.txt",
    ),
    "kitti": DatasetSpec(
        name="KITTI_09_26",
        root_name="KITTI",
        source_index=".index.txt",
        output_index=".index_09_26.txt",
        require_prefix="2011_09_26_drive_",
    ),
    "eth3d": DatasetSpec(
        name="ETH3D",
        root_name="ETH3D",
        source_index=".index.txt",
        output_index=".index_filtered.txt",
        force_drop_sequences=("office",),
    ),
    "diode": DatasetSpec(
        name="DIODE",
        root_name="DIODE",
        source_index=".index.txt",
        output_index=".index_intrinsic_g1.txt",
    ),
    "hammer": DatasetSpec(
        name="HAMMER",
        root_name="HAMMER",
        source_index=".index.txt",
        output_index=".index_intrinsic_g1.txt",
    ),
}


def _read_index(path: Path) -> list[str]:
    assert path.exists(), f"Index file not found: {path}"
    lines = [line.strip() for line in path.read_text().splitlines()]
    return [line for line in lines if line]


def _read_intrinsics(dataset_root: Path, rel: str) -> np.ndarray | None:
    meta_path = dataset_root / rel / "meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    assert "intrinsics" in meta, f"Missing intrinsics in {meta_path}"
    return np.asarray(meta["intrinsics"], dtype=np.float64)


def _same_intrinsics(a: np.ndarray, b: np.ndarray, atol: float) -> bool:
    return bool(np.allclose(a, b, atol=atol, rtol=0.0))


def _cluster_by_intrinsics(
    items: list[tuple[str, np.ndarray]],
    atol: float,
    reference: str = "first",
) -> list[list[tuple[str, np.ndarray]]]:
    assert reference in {"first", "mean"}
    clusters: list[list[tuple[str, np.ndarray]]] = []
    reps: list[np.ndarray] = []
    for rel, intr in items:
        matched = False
        for i, rep in enumerate(reps):
            if _same_intrinsics(intr, rep, atol=atol):
                clusters[i].append((rel, intr))
                if reference == "mean":
                    reps[i] = np.mean([camera for _, camera in clusters[i]], axis=0)
                matched = True
                break
        if not matched:
            clusters.append([(rel, intr)])
            reps.append(intr)
    return clusters


def _sequence_key(rel: str) -> str:
    parent = str(Path(rel).parent)
    assert parent != ".", f"Index entry has no sequence parent: {rel}"
    return parent


def _write_index(path: Path, lines: list[str], overwrite: bool) -> None:
    assert overwrite or not path.exists(), (
        f"Refusing to overwrite existing index: {path}. "
        "Pass --overwrite if this is intentional."
    )
    path.write_text("\n".join(lines) + "\n")


def _fov_deg(intr: np.ndarray) -> tuple[float, float]:
    fx = intr[0, 0]
    fy = intr[1, 1]
    return (
        float(np.degrees(2.0 * np.arctan(0.5 / fx))),
        float(np.degrees(2.0 * np.arctan(0.5 / fy))),
    )


def build_one(spec: DatasetSpec, eval_root: Path, output_root: Path, atol: float, overwrite: bool) -> None:
    dataset_root = eval_root / spec.root_name
    source_index = dataset_root / spec.source_index
    output_index = output_root / f"{spec.name}.txt"

    lines = _read_index(source_index)
    if spec.require_prefix is not None:
        lines = [line for line in lines if line.startswith(spec.require_prefix)]
    if spec.force_drop_sequences:
        drop = set(spec.force_drop_sequences)
        lines = [line for line in lines if _sequence_key(line) not in drop]
    assert lines, f"No source lines left for {spec.name}"

    by_sequence: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    missing_meta = 0
    for rel in lines:
        intr = _read_intrinsics(dataset_root, rel)
        if intr is None:
            missing_meta += 1
            continue
        by_sequence[_sequence_key(rel)].append((rel, intr))
    assert by_sequence, f"No valid frames with meta.json left for {spec.name}"

    sequence_reps: list[tuple[str, np.ndarray, list[str], int, int]] = []
    dropped_frames = 0
    dropped_unstable_sequences = 0
    for seq_key, items in sorted(by_sequence.items()):
        clusters = _cluster_by_intrinsics(items, atol=atol)
        clusters.sort(key=len, reverse=True)
        main = clusters[0]
        if len(main) == 0:
            dropped_unstable_sequences += 1
            continue
        dropped_frames += len(items) - len(main)
        kept_lines = [rel for rel, _ in main]
        rep = main[0][1]
        sequence_reps.append((seq_key, rep, kept_lines, len(items), len(main)))

    dataset_items = [(seq_key, rep) for seq_key, rep, _, _, _ in sequence_reps]
    dataset_clusters = _cluster_by_intrinsics(dataset_items, atol=atol, reference=spec.cluster_reference)
    dataset_clusters.sort(key=len, reverse=True)
    keep_seq_keys = {seq_key for seq_key, _ in dataset_clusters[0]}
    kept_sequence_reps = [x for x in sequence_reps if x[0] in keep_seq_keys]
    kept_lines = [
        rel
        for _, _, seq_lines, _, _ in kept_sequence_reps
        for rel in seq_lines
    ]

    if spec.name == "ETH3D":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from reproduce.rebuild_camera_split import filter_frames
        kept_lines, _ = filter_frames(dataset_root, kept_lines, 2048, 1365)

    _write_index(output_index, kept_lines, overwrite=overwrite)

    rep = dataset_clusters[0][0][1]
    fov_x, fov_y = _fov_deg(rep)
    print(f"\n{spec.name}")
    print(f"  source: {source_index}")
    print(f"  output: {output_index}")
    print(f"  sequences: {len(by_sequence)} -> {len(kept_sequence_reps)}")
    print(f"  frames: {len(lines)} -> {len(kept_lines)}")
    print(f"  dataset intrinsic groups: {[len(c) for c in dataset_clusters]}")
    if missing_meta:
        print(f"  skipped frames missing meta.json: {missing_meta}")
    print(f"  dropped frames inside sequences: {dropped_frames}")
    if spec.force_drop_sequences:
        print(f"  forced dropped sequences: {', '.join(spec.force_drop_sequences)}")
    if dropped_unstable_sequences:
        print(f"  fully dropped unstable sequences: {dropped_unstable_sequences}")
    print(f"  representative FoV: x={fov_x:.3f} deg, y={fov_y:.3f} deg")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate intrinsic-consistent sequence indices."
    )
    parser.add_argument("--root", type=Path, default=Path("data/eval"))
    parser.add_argument("--output", type=Path, default=Path("outputs/rebuilt_splits"))
    parser.add_argument("--atol", type=float, default=0.005)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(SPECS),
        default=sorted(SPECS),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    assert args.root.exists(), f"Eval root not found: {args.root}"
    args.output.mkdir(parents=True, exist_ok=True)
    for key in args.datasets:
        build_one(SPECS[key], args.root, args.output, atol=args.atol, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
