
# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - 2026-12-03

Repository audit and professionalization. **No notebook was modified** and no experimental result was
re-run or changed; the results in the README are the ones recorded in the notebooks' saved outputs.

### Added
- `src/brain_tumor/` package extracted from the notebooks: preprocessing and augmentation, dataset loading, patient-level
  split, ANN / CNN / hybrid / transfer-learning / U-Net models with a model registry, a shared training and evaluation engine,
  segmentation losses and metrics, Grad-CAM with localization metrics, configuration management.
- Command-line tools `scripts/prepare_data.py`, `scripts/train.py`, `scripts/evaluate.py` (also installable as
  `btdl-prepare-data`, `btdl-train`, `btdl-evaluate`).
- `configs/default.yaml` holding every experiment's hyper-parameters as run in the notebooks; `.env.example` for path overrides.
- Reproducibility: `seed_everything`, seeded DataLoader shuffling, per-checkpoint JSON metadata, saved split summary,
  patient-leakage assertion, dataset download with MD5 verification.
- `tests/` (pytest) covering preprocessing, splits, datasets, model output shapes, checkpoints, Grad-CAM, config, losses, training,
  CLI, download and the Streamlit app, using synthetic data only.
- `requirements.txt`, `requirements-tested.txt` (exact versions), `requirements-dev.txt`, `pyproject.toml` (packaging, pytest, ruff).
- Rewritten `README.md`; this `CHANGELOG.md`.
- `.gitignore`: added `*.npz`, `*.mat`, `models/`, `artifacts/`.
- MIT `LICENSE` file for the project's original code.

### Changed
- **Streamlit app** now uses the package, shows a checkpoint-status panel, and prefers explicit 3-channel input for the ResNet34 U-Net
  (numerically identical to the previous implicit broadcast, verified). Existing functionality (model selection, classification,
  Grad-CAM, segmentation, disclaimer) is preserved.
- `app/requirements.txt` now points at the root `requirements.txt`.
- Checkpoint loading uses `torch.load(weights_only=True)`.
- `st.image` uses `width="stretch"` (with a fallback), since `use_container_width` is deprecated in current Streamlit.
- `ResNetUNet` now raises a clear error for non-3-channel input instead of relying on broadcasting.

### Fixed
- **CNN-ANN Hybrid in the app loaded the wrong layer names.** The app declared the convolution layers as `features.*`, while
  notebook 05 saves them as `encoder.features.*`. Because the app loaded with `strict=False` and ignored the result, the hybrid ran
  with randomly initialized convolution layers and no error. The model now matches notebook 05, and loading refuses any
  mismatch (missing or unexpected keys) with an explanatory error.
- **Silent partial loading in general**: all models are now loaded through `load_checkpoint`, which only tolerates the harmless
  duplicate `head.*` alias keys written by notebook 04.
- **Checkpoint name mismatch**: the app expected `custom_cnn_v2.pt`, which no committed notebook produces (notebook 03 saves
  `custom_cnn.pt`). The app now accepts both (`custom_cnn_v2.pt` first, as before).
- **Missing checkpoints crashed the app** with a stack trace; it now shows which file it looked for and where.
- **Grad-CAM hook leak**: each call registered forward/backward hooks that were never removed, so hooks accumulated on the cached model
  on every Streamlit rerun. Hooks are now removed after use (verified by tests); output matches the original implementation exactly.
- **Corrupt or non-image uploads** crashed the app; they now produce an error message. Uploads over 20 MB are rejected.
- **Divergence went undetected**: training selected the best epoch by validation macro-F1, which stays finite even when the loss is
  NaN, so a diverged run could be saved as if it had succeeded. The loop now stops when the training loss is NaN/inf, keeps the best
  earlier weights if any, and raises otherwise.
- **README**: corrected references to notebook files that did not exist (`01_Data_Pipeline.ipynb`, `09_Robustness_and_Efficiency.ipynb`),
  removed a "headline finding" attributed to notebook 09 that it does not contain (EfficientNet-B0 was not cross-validated), and
  marked the explanation of the pituitary Grad-CAM result as an untested hypothesis.

### Known issues (not changed)
- The notebooks still contain Google Drive paths, duplicated helper code and duplicated cells. They are kept as the experimental record.
- The notebooks' results table has two "Custom CNN v2" rows whose training code is not in any committed notebook.
- Notebook 09 (cross-validation, ONNX export, scalability) is not ported to the package.
- Real-dataset training and GPU execution have not been independently verified as part of this repository audit.
- Third-party datasets and dependencies remain subject to their own licenses and usage restrictions. The MIT License applies to the project's original code.
