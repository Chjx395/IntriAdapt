#!/usr/bin/env python3
"""
7-Scenes → MoGe eval format converter.

Source layout:
    <dataroot>/<scene>/<seq>/
        frame-XXXXXX.color.png   (640×480 RGB)
        frame-XXXXXX.depth.png   (640×480 uint16, mm, 0/65535=invalid)
        frame-XXXXXX.pose.txt    (ignored)

Camera intrinsics (fixed for ALL 7-Scenes recordings, KinectFusion defaults):
    fx = fy = 585,  cx = 320,  cy = 240,  image size 640×480
    Normalised: K_norm[0,0]=585/640, K_norm[1,1]=585/480

Output layout:
    <output_root>/
        .index.txt
        <scene>/
            <seq>/
                frame-XXXXXX/
                    image.jpg   (copied from source color.png)
                    depth.png   (MoGe log-scale 16-bit PNG, metres)
                    meta.json   (normalised 3×3 intrinsics)

Notes:
- 65535 and 0 are treated as invalid depth.
- The first 300 frames are subsampled at stride 3 (100 frames per sequence).
"""

import sys
from pathlib import Path

if (_repo := str(Path(__file__).absolute().parents[2])) not in sys.path:
    sys.path.insert(0, _repo)

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import numpy as np
from PIL import Image

from moge.utils.io import write_depth

# ── Constants ─────────────────────────────────────────────────────────────────

W, H = 640, 480
FX, FY, CX, CY = 585.0, 585.0, 320.0, 240.0
K_NORM = [
    [FX / W, 0.0,    CX / W],
    [0.0,    FY / H, CY / H],
    [0.0,    0.0,    1.0   ],
]
META_JSON = json.dumps({"intrinsics": K_NORM})

SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _convert_frame(
    color_src: Path,
    depth_src: Path,
    out_dir: Path,
) -> Optional[str]:
    """
    Convert one frame pair.  Returns the relative index entry on success, None
    if the depth is fully invalid or the frame already exists.
    """
    img_dst   = out_dir / "image.jpg"
    depth_dst = out_dir / "depth.png"
    meta_dst  = out_dir / "meta.json"

    if img_dst.exists() and depth_dst.exists() and meta_dst.exists():
        return None  # already done

    # Depth: uint16 mm → float32 metres, mask invalid
    raw = np.array(Image.open(str(depth_src)), dtype=np.uint16)
    valid = (raw > 0) & (raw < 65535)
    if not valid.any():
        return None

    depth_m = np.where(valid, raw.astype(np.float32) / 1000.0, np.nan)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Image: PNG → JPEG
    Image.open(str(color_src)).convert("RGB").save(str(img_dst), quality=95)

    # Depth: MoGe log-scale 16-bit PNG
    write_depth(str(depth_dst), depth_m)

    # Intrinsics
    meta_dst.write_text(META_JSON)

    return None  # success flag; caller tracks via entry list


# ── Core ──────────────────────────────────────────────────────────────────────

def prepare_7scenes(
    dataroot: Path,
    output_root: Path,
    head: int = 300,
    stride: int = 3,
    workers: int = 4,
    scenes: Optional[list] = None,
) -> None:
    """
    head  : take the first `head` frames from each sequence
    stride: then subsample at this stride  → head/stride frames per sequence
    Default: head=300, stride=3 → exactly 100 frames per sequence
    """
    output_root.mkdir(parents=True, exist_ok=True)
    index_path = output_root / ".index.txt"
    existing = set(index_path.read_text().splitlines()) if index_path.exists() else set()

    scene_list = scenes or SCENES
    tasks = []   # (color_src, depth_src, out_dir, rel_entry)

    for scene_name in scene_list:
        scene_dir = dataroot / scene_name
        if not scene_dir.is_dir():
            print(f"  [WARN] scene not found: {scene_dir}")
            continue

        # Read TestSplit.txt → set of seq dir names to include
        # Format: "sequenceN"  →  directory name "seq-{N:02d}"
        test_split_file = scene_dir / "TestSplit.txt"
        if test_split_file.exists():
            test_seqs = set()
            for line in test_split_file.read_text().splitlines():
                line = line.strip()
                if line.lower().startswith("sequence"):
                    n = int(line[len("sequence"):])
                    test_seqs.add(f"seq-{n:02d}")
            print(f"  {scene_name}: test seqs = {sorted(test_seqs)}")
        else:
            test_seqs = None  # no filter → use all
            print(f"  {scene_name}: no TestSplit.txt, using all seqs")

        for seq_dir in sorted(scene_dir.iterdir()):
            if not seq_dir.is_dir():
                continue
            if test_seqs is not None and seq_dir.name not in test_seqs:
                continue   # skip non-test sequences
            color_files = sorted(seq_dir.glob("frame-*.color.png"))
            selected = color_files[:head:stride]   # first `head` frames, stride `stride`
            for cf in selected:
                fid = cf.stem.replace(".color", "")   # frame-XXXXXX
                depth_f = cf.with_name(f"{fid}.depth.png")
                if not depth_f.exists():
                    continue
                rel_entry = f"{scene_name}/{seq_dir.name}/{fid}"
                out_dir   = output_root / scene_name / seq_dir.name / fid
                tasks.append((cf, depth_f, out_dir, rel_entry))

    print(f"  Total frames to process: {len(tasks)}")

    written  = 0
    skipped  = 0
    new_entries: list[str] = []

    def _worker(args):
        cf, df, od, entry = args
        img_dst   = od / "image.jpg"
        depth_dst = od / "depth.png"
        meta_dst  = od / "meta.json"
        if img_dst.exists() and depth_dst.exists() and meta_dst.exists():
            return entry, "skip"
        raw = np.array(Image.open(str(df)), dtype=np.uint16)
        valid = (raw > 0) & (raw < 65535)
        if not valid.any():
            return entry, "invalid"
        depth_m = np.where(valid, raw.astype(np.float32) / 1000.0, np.nan)
        od.mkdir(parents=True, exist_ok=True)
        Image.open(str(cf)).convert("RGB").save(str(od / "image.jpg"), quality=95)
        write_depth(str(depth_dst), depth_m)
        meta_dst.write_text(META_JSON)
        return entry, "written"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_worker, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            entry, status = fut.result()
            if status == "written":
                written += 1
                new_entries.append(entry)
            elif status == "skip":
                skipped += 1
                new_entries.append(entry)
            if i % 500 == 0:
                print(f"    {i}/{len(tasks)} frames processed …", flush=True)

    # Merge with existing index
    all_entries = sorted(set(existing) | set(new_entries))
    index_path.write_text("\n".join(all_entries) + "\n")

    print(f"\nDone.")
    print(f"  Written:  {written}")
    print(f"  Skipped (already exist / invalid): {skipped}")
    print(f"  Index: {index_path}  ({len(all_entries)} total entries)")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert 7-Scenes dataset to MoGe eval format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataroot", required=True,
        help="Path to 7-Scenes dataset root (contains chess/, fire/, …)",
    )
    parser.add_argument(
        "--output", default="data/eval/7scenes",
        help="Output root directory",
    )
    parser.add_argument(
        "--head", type=int, default=300,
        help="Use only the first N frames of each sequence (default: 300)",
    )
    parser.add_argument(
        "--stride", type=int, default=3,
        help="Temporal stride for subsampling (default: 3 → 300/3=100 frames/seq)",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Parallel worker threads (default: 4)",
    )
    parser.add_argument(
        "--scenes", nargs="+", default=None,
        help="Subset of scenes to process (default: all)",
    )
    args = parser.parse_args()

    print(f"7-Scenes → MoGe eval")
    print(f"  dataroot : {args.dataroot}")
    print(f"  output   : {args.output}")
    print(f"  stride   : {args.stride}")
    print()

    prepare_7scenes(
        dataroot=Path(args.dataroot),
        output_root=Path(args.output),
        head=args.head,
        stride=args.stride,
        workers=args.workers,
        scenes=args.scenes,
    )


if __name__ == "__main__":
    main()
