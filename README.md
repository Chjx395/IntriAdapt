# IntriAdapt

### Generalizable Intrinsic-Guided Test-Time Adaptation for Metric Geometry Estimation

[Jiaxing Chen](https://chjx395.github.io/), [Zizheng Yan](https://scholar.google.com/citations?user=Dt5LAqcAAAAJ&hl=en), [Jingyu Zhuang](https://scholar.google.com/citations?user=xuljwP8AAAAJ&hl=en), [Jinwei Chen](https://scholar.google.com/citations?user=Pcsml4oAAAAJ&hl=en), [Shuguang Cui](https://sse.cuhk.edu.cn/faculty/cuishuguang), [Guanying Chen](https://guanyingc.github.io/), [Qingnan Fan](https://fqnchina.github.io/)

**[Paper](https://arxiv.org/abs/2610.24607) · [Project Page](https://chjx395.github.io/IntriAdapt/)**

<p align="center"><img src="assets/teaser.webp" width="850" alt="IntriAdapt: adapt with known camera intrinsics and generalize to unseen sequences."></p>

IntriAdapt adapts geometry models using **RGB images and known camera intrinsics**, improving metric geometry on unseen sequences from the same camera. Supports **MoGe2, UniDepthV2, and MapAnything**.

## Installation

Tested with Python 3.12, PyTorch 2.9.1, and CUDA 12.8.

```bash
git clone https://github.com/Chjx395/IntriAdapt.git
cd IntriAdapt
python -m venv .venv
source .venv/bin/activate
pip install -c constraints.txt -e .
python reproduce/setup_backbones.py
pip install --no-deps -r requirements-backbones.txt
python reproduce/download_models.py --model all
```

## Quick Start

Create `K.json` with your camera intrinsics in pixels:

```json
{"convention": "pixels", "K": [[600, 0, 320], [0, 600, 240], [0, 0, 1]]}
```

Adapt on a sequence from your camera, then run inference on unseen frames:

```bash
python -m intriadapt.cli adapt --model moge2 \
  --checkpoint checkpoints/moge2/model.pt \
  --images path/to/adaptation_frames --intrinsics K.json \
  --output outputs/my_camera

python -m intriadapt.cli infer --model moge2 \
  --checkpoint checkpoints/moge2/model.pt \
  --images path/to/test_frames --intrinsics K.json \
  --adapter outputs/my_camera/adapter.pt --output outputs/predictions
```

Use `--model unidepthv2` or `--model mapanything` with its checkpoint to switch backbones. Omit `--adapter` for the known-intrinsics baseline. Outputs contain metric depth, camera-space points, and intrinsics. Adaptation expects a centered pinhole camera with square pixels.

## Evaluation

We provide **21 pretrained LoRA adapters**, benchmark splits, and evaluation scripts for all six variants in Appendix Table XI.

Prepare the datasets following [Data Preparation](docs/DATA.md), then evaluate each backbone:

```bash
python reproduce/evaluate.py --model moge2 --variant both \
  --checkpoint checkpoints/moge2/model.pt --adapter-dir adapters/moge2 \
  --data-root path/to/data/eval --output outputs/table11
# Repeat with unidepthv2 / mapanything and their checkpoints and adapter directories.
python reproduce/table11.py --results outputs/table11
```

Omit `--adapter-dir` to adapt from scratch.

## Citation

```bibtex
@misc{chen2026intriadapt,
  title={IntriAdapt: Generalizable Intrinsic-Guided Test-Time Adaptation for Metric Geometry Estimation},
  author={Chen, Jiaxing and Yan, Zizheng and Zhuang, Jingyu and Chen, Jinwei and Cui, Shuguang and Chen, Guanying and Fan, Qingnan},
  year={2026},
  eprint={2610.24607},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2610.24607}
}
```

## Acknowledgements

Built on [MoGe](https://github.com/microsoft/MoGe), [UniDepth](https://github.com/lpiccinelli-eth/UniDepth), and [MapAnything](https://github.com/facebookresearch/map-anything). Integration code is MIT licensed; upstream code, models, and adapters retain their respective [licenses](THIRD_PARTY_NOTICES.md).
