#!/usr/bin/env python3
"""
Metropolis (already MoGe-formatted) → data/eval/Metropolis  [FRONT only]

The source data was already converted to MoGe eval format by prepare_eval.py,
but it contains all four cameras (FRONT, BACK, LEFT, RIGHT).  This script:
  1. Symlinks each sequence directory from <source_root>/<seq>/<frame>_FRONT/
     into <output_root>/<seq>/<frame>_FRONT/  (skipping non-FRONT frames).
  2. Writes a FRONT-only .index.txt (and .index_video.txt = same content).

If source and output are the same directory, only the index files are rewritten.

Usage
-----
    python reproduce/data/metropolis_front.py \\
        --source  minitest/data/eval/Metropolis \\
        --output  data/eval/Metropolis
"""

import sys
from pathlib import Path

if (_repo := str(Path(__file__).absolute().parents[2])) not in sys.path:
    sys.path.insert(0, _repo)

import argparse
import os


# ── Core ──────────────────────────────────────────────────────────────────────

def prepare_metropolis_front(
    source_root: Path,
    output_root: Path,
) -> None:
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    same_dir    = (source_root == output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    front_entries: list[str] = []
    linked = 0
    skipped = 0

    seq_dirs = sorted(d for d in source_root.iterdir()
                      if d.is_dir() and not d.name.startswith("."))

    for seq_dir in seq_dirs:
        seq_name  = seq_dir.name
        out_seq   = output_root / seq_name

        # Collect FRONT frames from source, sorted
        front_frames = sorted(
            d for d in seq_dir.iterdir()
            if d.is_dir() and d.name.endswith("_FRONT")
        )

        for frame_dir in front_frames:
            frame_name = frame_dir.name
            rel_entry  = f"{seq_name}/{frame_name}"
            front_entries.append(rel_entry)

            if same_dir:
                # Nothing to link; data already in place
                skipped += 1
                continue

            dst = out_seq / frame_name
            if dst.exists() or dst.is_symlink():
                skipped += 1
                continue

            out_seq.mkdir(parents=True, exist_ok=True)
            # Use relative symlink so the tree is portable
            rel_target = os.path.relpath(str(frame_dir), str(out_seq))
            dst.symlink_to(rel_target)
            linked += 1

    # Write FRONT-only index files
    index_text = "\n".join(sorted(front_entries)) + "\n"
    (output_root / ".index.txt").write_text(index_text)
    (output_root / ".index_video.txt").write_text(index_text)

    print(f"\nDone.")
    print(f"  Sequences : {len(seq_dirs)}")
    print(f"  FRONT frames : {len(front_entries)}")
    if not same_dir:
        print(f"  Symlinked : {linked}")
        print(f"  Skipped (already exist): {skipped}")
    print(f"  Index written: {output_root / '.index.txt'}")
    print(f"  Index written: {output_root / '.index_video.txt'}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build FRONT-only MoGe eval index for Metropolis.",
    )
    parser.add_argument(
        "--source",
        default="minitest/data/eval/Metropolis",
        help="Source directory (already in MoGe format, all cameras present)",
    )
    parser.add_argument(
        "--output",
        default="data/eval/Metropolis",
        help="Output directory for FRONT-only eval data",
    )
    args = parser.parse_args()

    print(f"Metropolis FRONT-only → MoGe eval")
    print(f"  source : {args.source}")
    print(f"  output : {args.output}")
    print()

    prepare_metropolis_front(
        source_root=Path(args.source),
        output_root=Path(args.output),
    )


if __name__ == "__main__":
    main()
