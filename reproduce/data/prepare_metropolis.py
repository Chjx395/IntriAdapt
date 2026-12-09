#!/usr/bin/env python3
"""
Mapillary Metropolis val split → MoGe eval format converter.

Reads the extracted Metropolis data (metadata JSON + image/depth files) and
produces a MoGe-compatible eval directory:

    <output_root>/
        .index.txt
        <scene_name>/
            <sample_token>_<camera>/
                image.jpg     (copied from source)
                depth.png     (MoGe log-scale 16-bit PNG, metres)
                meta.json     (normalised 3×3 camera intrinsics)

Camera channels processed: CAM_FRONT, CAM_BACK, CAM_LEFT, CAM_RIGHT
Paired with:               DEPTH_FRONT, DEPTH_BACK, DEPTH_LEFT, DEPTH_RIGHT

Depth encoding:
    raw_uint16 / 256.0 = depth in metres   (0 → invalid → NaN)

Camera intrinsics (same for all four perspective cameras):
    fx = fy = 512,  cx = cy = 512,  image size 1024×1024
    normalised:  K_norm[0,0]=0.5, K_norm[1,1]=0.5, K_norm[0,2]=0.5, K_norm[1,2]=0.5

Usage
-----
    python reproduce/data/prepare_metropolis.py \\
        --dataroot  minitest/data/mapillary \\
        --output    data/eval/Metropolis

    # Limit to N samples per scene (for quick sanity checks)
    python reproduce/data/prepare_metropolis.py \\
        --dataroot  minitest/data/mapillary \\
        --output    data/eval/Metropolis \\
        --max_samples_per_scene 10
"""

import sys
from pathlib import Path

# Allow importing MoGe utilities from the repo root
if (_repo_root := str(Path(__file__).absolute().parents[2])) not in sys.path:
    sys.path.insert(0, _repo_root)

import argparse
import json
import shutil
from typing import Optional

import numpy as np
from PIL import Image

from moge.utils.io import write_depth


# ── Constants ─────────────────────────────────────────────────────────────────

IMG_SIZE = 1024   # both width and height
FX = FY = 512.0
CX = CY = 512.0

# Normalised intrinsics (pixel / image_size)
K_NORM: list[list[float]] = [
    [FX / IMG_SIZE, 0.0,           CX / IMG_SIZE],
    [0.0,           FY / IMG_SIZE, CY / IMG_SIZE],
    [0.0,           0.0,           1.0          ],
]

# Which perspective cameras to process
CAMERAS = ["FRONT", "BACK", "LEFT", "RIGHT"]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _load_json(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def _convert_depth(src_png: Path, dst_png: Path, dry_run: bool=False) -> bool:
    """
    Read a Metropolis 16-bit depth PNG, convert to MoGe log-scale 16-bit PNG.

    Metropolis encoding:  depth_metres = raw_uint16 / 256.0   (0 = invalid)
    MoGe encoding:        write_depth() takes float32 metres with NaN for invalid.

    Returns True on success, False if all pixels are invalid (skipped).
    """
    raw = np.array(Image.open(str(src_png)))   # uint16, (H, W)
    depth_m = raw.astype(np.float32) / 256.0
    depth_m[raw == 0] = np.nan
    # Skip frames where no valid depth exists
    if not np.any(np.isfinite(depth_m)):
        return False
    if dry_run:
        return True
    write_depth(str(dst_png), depth_m)
    return True


# ── Core conversion ────────────────────────────────────────────────────────────

def prepare_metropolis_val(
    dataroot: Path,
    output_root: Path,
    max_samples_per_scene: Optional[int] = None,
) -> None:
    """Convert Metropolis val split to MoGe eval format."""

    val_dir = dataroot / "val"
    if not val_dir.is_dir():
        print(f"ERROR: {val_dir} not found. Extract the official validation archive first.", file=sys.stderr)
        sys.exit(1)

    # Load metadata tables
    scenes      = _load_json(val_dir / "scene.json")
    samples     = _load_json(val_dir / "sample.json")
    sample_data = _load_json(val_dir / "sample_data.json")

    # scene_token → scene_name (fall back to token if name is generic)
    def _scene_dir_name(sc: dict) -> str:
        name = sc.get("name", "").strip()
        if not name or name.lower() in ("not defined", "undefined", ""):
            return sc["token"]
        return name
    scene_name: dict[str, str] = {sc["token"]: _scene_dir_name(sc) for sc in scenes}

    # sample_token → scene_token
    sample_scene: dict[str, str] = {s["token"]: s["scene_token"] for s in samples}

    # (sample_token, channel) → relative filename
    sd_map: dict[tuple[str, str], str] = {}
    for sd in sample_data:
        fname   = sd["filename"]           # e.g. "sample_data/CAM_FRONT/..."
        channel = fname.split("/")[1]      # inferred from path
        sd_map[(sd["sample_token"], channel)] = fname

    # Group samples by scene (preserve order within each scene)
    from collections import defaultdict
    scene_samples: dict[str, list[str]] = defaultdict(list)
    for s in samples:
        scene_samples[s["scene_token"]].append(s["token"])

    output_root.mkdir(parents=True, exist_ok=True)
    index_path = output_root / ".index.txt"
    existing_entries: list[str] = (
        index_path.read_text().splitlines() if index_path.exists() else []
    )
    new_entries: list[str] = []

    total_written = 0
    total_skipped = 0
    total_missing = 0

    for scene in scenes:
        s_token = scene["token"]
        s_name  = scene_name[s_token]   # token-based dir name when name is generic
        s_tokens = scene_samples.get(s_token, [])
        if max_samples_per_scene is not None:
            s_tokens = s_tokens[:max_samples_per_scene]

        print(f"  Scene {s_name}: {len(s_tokens)} samples", flush=True)

        for samp_token in s_tokens:
            for cam in CAMERAS:
                img_ch   = f"CAM_{cam}"
                depth_ch = f"DEPTH_{cam}"

                img_rel   = sd_map.get((samp_token, img_ch))
                depth_rel = sd_map.get((samp_token, depth_ch))

                if img_rel is None or depth_rel is None:
                    total_missing += 1
                    continue

                img_src   = dataroot / img_rel
                depth_src = dataroot / depth_rel

                if not img_src.exists() or not depth_src.exists():
                    total_missing += 1
                    continue

                # Output directory: <scene_name>/<sample_token>_<cam>/
                rel_path   = f"{s_name}/{samp_token}_{cam}"
                frame_dir  = output_root / rel_path
                img_dst    = frame_dir / "image.jpg"
                depth_dst  = frame_dir / "depth.png"
                meta_dst   = frame_dir / "meta.json"

                if img_dst.exists() and depth_dst.exists() and meta_dst.exists():
                    total_skipped += 1
                    new_entries.append(rel_path)
                    continue

                frame_dir.mkdir(parents=True, exist_ok=True)

                # Depth: raw uint16/256 → MoGe log-scale 16-bit PNG
                ok = _convert_depth(depth_src, depth_dst)
                if not ok:
                    # All-invalid depth map — skip this frame entirely
                    frame_dir.rmdir()
                    total_missing += 1
                    continue

                # Image: straight copy (already 1024×1024 JPEG)
                shutil.copy2(img_src, img_dst)

                # Intrinsics meta.json
                with open(meta_dst, "w") as mf:
                    json.dump({"intrinsics": K_NORM}, mf)

                new_entries.append(rel_path)
                total_written += 1

    # Append new entries to .index.txt (avoid duplicates)
    existing_set = set(existing_entries)
    to_add = [e for e in new_entries if e not in existing_set]
    all_entries = existing_entries + to_add
    index_path.write_text("\n".join(all_entries) + "\n")

    print(f"\nDone.")
    print(f"  Written:  {total_written}")
    print(f"  Skipped (already exist): {total_skipped}")
    print(f"  Missing source files:    {total_missing}")
    print(f"  Index: {index_path}  ({len(all_entries)} total entries)")



# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Mapillary Metropolis val split to MoGe eval format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataroot", required=True,
                        help="Path to extracted Metropolis data root "
                             "(must contain val/ and sample_data/)")
    parser.add_argument("--output", required=True,
                        help="Output root directory (e.g. data/eval/Metropolis)")
    parser.add_argument("--max_samples_per_scene", type=int, default=None,
                        help="Limit samples per scene (for quick sanity checks)")
    args = parser.parse_args()

    print(f"Mapillary Metropolis val → MoGe eval")
    print(f"  dataroot : {args.dataroot}")
    print(f"  output   : {args.output}")
    if args.max_samples_per_scene:
        print(f"  max_samples_per_scene: {args.max_samples_per_scene}")
    print()

    prepare_metropolis_val(
        dataroot=Path(args.dataroot),
        output_root=Path(args.output),
        max_samples_per_scene=args.max_samples_per_scene,
    )


if __name__ == "__main__":
    main()
