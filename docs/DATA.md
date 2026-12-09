# Data preparation

Place the prepared datasets under one root:

```text
data/eval/
  7scenes/  ScanNet/  Metropolis/  KITTI/  ETH3D/  DIODE/  HAMMER/
```

Each line in `reproduce/splits/<dataset>.txt` names a frame directory relative to its dataset root. Each directory contains `image.jpg`, `depth.png`, and `meta.json` with a normalized 3×3 `intrinsics` matrix. Depth uses MoGe's encoded PNG format; use `moge.utils.io.write_depth` to create it and `read_depth` to read it.

## Convert sequence datasets

```bash
python reproduce/data/prepare_7scenes.py --dataroot /path/to/7scenes \
  --output data/eval/7scenes --head 300 --stride 3
python reproduce/data/prepare_scannet.py --dataroot /path/to/scans_test \
  --output data/eval/ScanNet
python reproduce/data/prepare_metropolis.py --dataroot /path/to/metropolis \
  --output data/metropolis_all_cameras
python reproduce/data/metropolis_front.py --source data/metropolis_all_cameras \
  --output data/eval/Metropolis
```

- **7-Scenes:** use each scene's `TestSplit.txt`; sample every third frame among the first 300.
- **ScanNet:** the converter expects `scans_test/<scene>/extracted/{color,depth,intrinsic}`. Extract sensor frames 0, 3, …, 297 from each test scene's `.sens` file. RGB is resized to 640×480; depth is converted from millimeters to meters using the depth camera's intrinsics.
- **Metropolis:** use the extracted validation metadata and `sample_data/`. Depth is stored as uint16/256 meters; the second command selects the FRONT camera.
- **KITTI, ETH3D, DIODE, HAMMER:** download the prepared benchmarks from [MoGe's evaluation dataset](https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation), extract them under `data/eval`, then use this repository's fixed indices. See the [upstream download instructions](https://github.com/microsoft/MoGe/blob/main/docs/eval.md#benchmarks).

The evaluator applies camera rectification, RGB resampling, depth remapping, and masks. Preserve the original normalized intrinsics in `meta.json`; resizing alone does not implement this evaluation preprocessing.

## Fixed benchmark splits

| Dataset | Sequences | Frames | Test sequences |
|---|---:|---:|---:|
| 7-Scenes | 18 | 1800 | 13 |
| ScanNet | 52 | 5200 | 47 |
| Metropolis | 35 | 3332 | 30 |
| KITTI | 21 | 487 | 16 |
| ETH3D | 12 | 404 | 7 |
| DIODE | 20 | 771 | 15 |
| HAMMER | 29 | 775 | 24 |

Use the committed indices for evaluation. Sequence 0 is used for adaptation; the first five sequences are reserved and excluded from testing.

To rebuild indices from prepared camera metadata:

```bash
python reproduce/build_splits.py --root /path/to/data/eval --output outputs/rebuilt_splits
```

The grouping tolerance is 0.005 on normalized intrinsics. ScanNet compares each sorted sequence with the running mean of its camera group and retains the largest group (52 sequences). Other datasets use the group's first camera. ETH3D additionally checks each frame's rectified camera against its sequence's first frame, retaining 18 frames in `terrains` and 404 overall. Rebuilding reads camera metadata only and writes to a separate output directory.

To validate the installed data before inference:

```bash
python reproduce/evaluate.py --model moge2 --data-root /path/to/data/eval \
  --output outputs/preflight --preflight-only
```
