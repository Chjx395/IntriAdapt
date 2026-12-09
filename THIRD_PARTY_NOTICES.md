# Third-party notices

- **MoGe**: model and evaluation components under `moge/`, originally https://github.com/microsoft/MoGe, retain Microsoft's MIT license in `licenses/MoGe-MIT.txt`. This release includes IntriAdapt research modifications; it does not claim those changes are upstream MoGe.
- **DINOv2**: bundled components under `moge/model/dinov2/` retain Meta's copyright and Apache-2.0 headers. The full license is in `licenses/Apache-2.0.txt`.
- **UniDepth**: retrieved separately from https://github.com/lpiccinelli-eth/UniDepth. Its upstream code license is CC-BY-NC-4.0, reproduced in `licenses/CC-BY-NC-4.0.txt`. Consult that repository and its model cards before using the UniDepth backend or derived adapters.
- **MapAnything**: retrieved separately from https://github.com/facebookresearch/map-anything. Its code is Apache-2.0. The `facebook/map-anything` checkpoint used here is CC-BY-NC-4.0 (full text in `licenses/CC-BY-NC-4.0.txt`); it is not the separate Apache model variant. Dependency terms are provided upstream. Its original source tree and licenses are preserved by the setup script.
- **utils3d**, **pipeline**, and the other Python dependencies retain their own licenses. Their exact source references are declared in `pyproject.toml` and the environment files.

The root MIT license applies to the new integration code, not to relicensing external models, datasets, or their weights. The adapter files contain only LoRA tensors, without the base checkpoints. Original backbone/model terms remain applicable to their use.
