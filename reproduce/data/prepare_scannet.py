#!/usr/bin/env python3
"""
ScanNet scans_test (pre-extracted, stride-3, 100 frames/scene) → MoGe eval format.

Source layout  (extract_sens.py  frame_len=300, frame_skip=3):
    <dataroot>/
        <scene_id>/
            extracted/
                color/       ← 100 JPEG frames  (0.jpg, 3.jpg, …, 297.jpg)  1296×968
                depth/       ← 100 16-bit PNGs   (0.png, 3.png, …, 297.png)  640×480  mm
                intrinsic/
                    intrinsic_depth.txt   (4×4 matrix, depth-camera K)

Processing:
- Sort frames numerically (filenames are NOT zero-padded)
- Resize RGB 1296×968 → depth resolution 640×480
- Depth: uint16 / 1000.0 = metres, 0 = invalid → NaN
- Intrinsics: depth-camera K, normalised to [0,1]

Output layout (data/eval/ScanNet/):
    <output_root>/
        .index_video.txt
        <scene_id>/
            color/
                <frame_id_6digit>/     e.g.  000000, 000003, …, 000297
                    image.jpg
                    depth.png
                    meta.json
"""

import sys
from pathlib import Path

if (_repo := str(Path(__file__).absolute().parents[2])) not in sys.path:
    sys.path.insert(0, _repo)

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image

from moge.utils.io import write_depth

DEPTH_W, DEPTH_H = 640, 480


def _parse_K(txt_path: Path) -> np.ndarray:
    rows = []
    for line in txt_path.read_text().splitlines():
        vals = line.split()
        if vals:
            rows.append([float(v) for v in vals])
    return np.array(rows, dtype=np.float64)


def _norm_K(K: np.ndarray, w: int, h: int) -> list:
    return [
        [K[0, 0] / w, 0.0,         K[0, 2] / w],
        [0.0,         K[1, 1] / h, K[1, 2] / h],
        [0.0,         0.0,         1.0         ],
    ]


def _process_frame(color_src, depth_src, out_dir, k_norm_json):
    img_dst   = out_dir / "image.jpg"
    depth_dst = out_dir / "depth.png"
    meta_dst  = out_dir / "meta.json"
    if img_dst.exists() and depth_dst.exists() and meta_dst.exists():
        return "skip"
    raw = np.array(Image.open(str(depth_src)), dtype=np.uint16)
    if not (raw > 0).any():
        return "invalid"
    depth_m = np.where(raw > 0, raw.astype(np.float32) / 1000.0, np.nan)
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.open(str(color_src)).convert("RGB").resize(
        (DEPTH_W, DEPTH_H), Image.LANCZOS).save(str(img_dst), quality=95)
    write_depth(str(depth_dst), depth_m)
    meta_dst.write_text(k_norm_json)
    return "written"


def prepare_scannet_video(dataroot, output_root, index_name=".index_video.txt", workers=4):
    output_root = Path(output_root)
    dataroot    = Path(dataroot)
    output_root.mkdir(parents=True, exist_ok=True)
    index_path = output_root / index_name
    existing = set(index_path.read_text().splitlines()) if index_path.exists() else set()

    scene_dirs = sorted(d for d in dataroot.iterdir()
                        if d.is_dir() and (d / "extracted").is_dir())
    print(f"  Scenes with extracted data: {len(scene_dirs)}")

    tasks = []
    for scene_dir in scene_dirs:
        ext_dir   = scene_dir / "extracted"
        color_dir = ext_dir / "color"
        depth_dir = ext_dir / "depth"
        k_txt     = ext_dir / "intrinsic" / "intrinsic_depth.txt"

        if not color_dir.is_dir() or not k_txt.exists():
            print(f"  [WARN] incomplete: {scene_dir.name}")
            continue

        K      = _parse_K(k_txt)
        k_norm = _norm_K(K, DEPTH_W, DEPTH_H)
        k_json = json.dumps({"intrinsics": k_norm})

        # Sort numerically (filenames like 0.jpg, 3.jpg, … are NOT zero-padded)
        color_files = sorted(color_dir.glob("*.jpg"), key=lambda p: int(p.stem))
        for cf in color_files:
            df = depth_dir / f"{cf.stem}.png"
            if not df.exists():
                continue
            fid_6     = f"{int(cf.stem):06d}"          # zero-pad for deterministic order
            rel_entry = f"{scene_dir.name}/color/{fid_6}"
            out_dir   = output_root / scene_dir.name / "color" / fid_6
            tasks.append((cf, df, out_dir, rel_entry, k_json))

    print(f"  Total frames to process: {len(tasks)}")

    written = skipped = invalid = 0
    new_entries = []

    def _worker(args):
        cf, df, od, entry, kj = args
        return entry, _process_frame(cf, df, od, kj)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_worker, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            entry, status = fut.result()
            if status == "written":
                written += 1; new_entries.append(entry)
            elif status == "skip":
                skipped += 1; new_entries.append(entry)
            else:
                invalid += 1
            if i % 500 == 0:
                print(f"    {i}/{len(tasks)} …", flush=True)

    all_entries = sorted(set(existing) | set(new_entries))
    index_path.write_text("\n".join(all_entries) + "\n")
    print(f"\nDone.  Written={written}  Skipped={skipped}  Invalid={invalid}")
    print(f"  Index: {index_path}  ({len(all_entries)} entries)")


def main():
    p = argparse.ArgumentParser(
        description="Convert ScanNet scans_test (stride-3 extracted) to MoGe eval format.")
    p.add_argument("--dataroot", required=True, help="Directory containing extracted ScanNet test scenes")
    p.add_argument("--output",   default="data/eval/ScanNet")
    p.add_argument("--index_name", default=".index_video.txt")
    p.add_argument("--workers",  type=int, default=4)
    args = p.parse_args()

    print(f"ScanNet scans_test → MoGe eval")
    print(f"  dataroot : {args.dataroot}")
    print(f"  output   : {args.output}")
    print(f"  index    : {args.index_name}\n")

    prepare_scannet_video(args.dataroot, args.output, args.index_name, args.workers)


if __name__ == "__main__":
    main()
