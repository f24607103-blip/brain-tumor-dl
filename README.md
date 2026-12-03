# Hybrid Deep Learning Framework for Brain Tumor MRI Analysis

University project (Neural Networks and Deep Learning) that compares an ANN, a custom CNN,
ImageNet transfer learning and a CNN-ANN hybrid for **brain tumor classification**, and adds
**U-Net tumor segmentation** and **Grad-CAM explainability**.

> **Research prototype, not a medical device.** Nothing here has been clinically validated and it
> must not be used for diagnosis or treatment decisions.

## Contents

1. [Features](#features) · 2. [Architecture](#architecture) · 3. [Repository structure](#repository-structure)
4. [Dataset](#dataset) · 5. [Installation](#installation) · 6. [Dataset setup](#dataset-setup)
7. [Training](#training) · 8. [Evaluation](#evaluation) · 9. [Checkpoints](#checkpoints)
10. [Streamlit app](#streamlit-app) · 11. [Reproducibility](#reproducibility) · 12. [Results](#results)
13. [Testing](#testing-and-verification-status) · 14. [Limitations](#limitations) · 15. [References](#references)

## Features

- **Classification** of three tumor types (meningioma, glioma, pituitary) with five model families:
  ANN baseline, custom CNN, ResNet50 / EfficientNet-B0 / MobileNetV2 (transfer learning), CNN-ANN hybrid.
- **Segmentation** with a from-scratch U-Net and a U-Net with a pretrained ResNet34 encoder.
- **Grad-CAM** heat maps, plus localization metrics against the ground-truth tumor masks
  (IoU, pointing game, chance baselines, bootstrap confidence intervals).
- **Leak-free evaluation**: the train/validation/test split is done per *patient*, never per image.
- **Reusable package** (`src/brain_tumor/`) with command-line tools, YAML configuration, seeded and
  checkpointed training, and a test suite.
- **Streamlit demo app** with model selection, Grad-CAM, segmentation and clear errors when a checkpoint is missing.
- The **original notebooks are preserved unchanged** in `notebooks/` as the experimental record.

## Architecture

```
                         ┌───────────────────────── data ──────────────────────────┐
 Figshare .mat files ──► │ read_case → minmax → resize 224 → uint8 cache (.npz)     │
                         │ patient-level split (GroupShuffleSplit, seed 42)         │
                         └──────────────┬──────────────────────────┬────────────────┘
                                        │ images + labels          │ images + masks
                      ┌─────────────────▼──────────────┐   ┌───────▼──────────────────┐
                      │ Classifiers                    │   │ Segmentation             │
                      │  ann · custom_cnn              │   │  unet (from scratch)     │
                      │  cnn_ann_hybrid                │   │  unet_resnet34           │
                      │  resnet50 · efficientnet_b0    │   └───────┬──────────────────┘
                      │  mobilenet_v2                  │           │ tumor mask
                      └───────┬────────────────────────┘           │
                              │ class probabilities                │
                      ┌───────▼────────────┐                       │
                      │ Grad-CAM heat map  │───────────────────────┤
                      └────────────────────┘                       ▼
                                                        Streamlit app / evaluation reports
```

| Model key | Input | Notes |
|---|---|---|
| `ann` | 1×224×224 | Flatten → 512 → 256 → 3 (batch-norm, dropout 0.5) |
| `custom_cnn` | 1×224×224 | 4 conv blocks (32-64-128-256), global average pool, dense head |
| `cnn_ann_hybrid` | 1×224×224 | CNN encoder → deep feature vector → ANN head (256-128) |
| `resnet50`, `efficientnet_b0`, `mobilenet_v2` | 3×224×224 | ImageNet weights, new 3-class head, two-phase training (head, then fine-tune) |
| `unet` | 1×224×224 | 4-level U-Net, 7.76 M parameters, BCE + Dice loss |
| `unet_resnet34` | 3×224×224 | ResNet34 encoder + decoder, 24.35 M parameters, 0.5·BCE + focal Tversky loss |

Grayscale slices are mapped to `[-1, 1]`; the 3-channel models repeat the channel and convert to ImageNet
statistics internally.

## Repository structure

```
brain-tumor-dl/
├── src/brain_tumor/          Reusable package
│   ├── config.py             YAML config + environment overrides
│   ├── constants.py          Class names, image size, seed
│   ├── utils.py              Seeding, device, checkpoint save/load
│   ├── inference.py          Load/classify/explain/segment helpers (used by the app)
│   ├── visualization.py      Heat-map and mask overlays
│   ├── data/                 preprocessing, augmentation, datasets, patient split, download, synthetic test data
│   ├── models/               ann, cnn, hybrid, transfer, unet, registry
│   ├── training/             engine (fit/evaluate), losses, metrics, results CSV
│   ├── explain/              Grad-CAM and localization metrics
│   └── cli/                  prepare_data, train, evaluate
├── scripts/                  Thin launchers: prepare_data.py, train.py, evaluate.py
├── configs/default.yaml      Every experiment's hyper-parameters (copied from the notebooks)
├── app/app.py                Streamlit application
├── tests/                    pytest suite
├── notebooks/                Original experiment notebooks (unchanged)
├── docs/                     Project proposal
├── requirements.txt          Dependencies (ranges)
├── requirements-tested.txt   Exact versions the tests were run against
├── requirements-dev.txt      + pytest, ruff
├── pyproject.toml            Packaging, pytest and ruff configuration
├── .env.example              Path overrides
├── CHANGELOG.md
└── (created locally, git-ignored)  data/  models/  results/
```

### Notebooks (experimental record)

| File in `notebooks/` | What it does | Package equivalent |
|---|---|---|
| `Load_Figshare_Brain_Tumor_Dataset (1).ipynb` | Download, patient-level split, caching, augmentation | `scripts/prepare_data.py`, `brain_tumor.data` |
| `02_ANN_Baseline_(1).ipynb` | Dense-network classifier | `--experiment ann_baseline` |
| `03_Custom_CNN (1).ipynb` | From-scratch CNN (± class weights) | `custom_cnn`, `custom_cnn_weighted` |
| `04_Transfer_Learning (3).ipynb` | ResNet50, EfficientNet-B0, MobileNetV2 | `resnet50`, `efficientnet_b0`, `mobilenet_v2` |
| `05_CNN_ANN_Hybrid_(2).ipynb` | CNN encoder + ANN head | `cnn_ann_hybrid` |
| `06_UNet_Segmentation (1).ipynb` | From-scratch U-Net | `unet` |
| `07_UNet_v2_Pretrained_Encoder (1).ipynb` | ResNet34-encoder U-Net, focal Tversky loss | `unet_resnet34` |
| `08_GradCAM_Explainability_(1).ipynb` | Earlier Grad-CAM version (ResNet50, last layer) | `evaluate.py --gradcam` |
| `08_GradCAM_Explainability.ipynb` | Grad-CAM v2.1 (layer × threshold comparison, bootstrap CIs) | `evaluate.py --gradcam` (resnet50) |
| `09_Robustness_and_Efficiency (1).ipynb` | 5-fold patient-level CV, ONNX export, data-scalability test | **Not ported**, notebook only |

The notebooks still contain Google Colab / Drive paths (`/content/drive/MyDrive/brain_tumor_project`) and are
kept exactly as they were run. The package and app do not depend on any Drive path.

## Dataset

[Figshare Brain Tumor Dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) (Cheng et al.):
**3,064** T1-weighted contrast-enhanced MRI slices from **233 patients**, with tumor-border masks.

| Class | Images |
|---|---|
| glioma | 1,426 |
| pituitary | 930 |
| meningioma | 708 |

Most slices are 512×512 (3,049); 15 are 256×256 (as recorded by the data notebook). The dataset
is **not** stored in this repository. Please check the Figshare page for its license and terms before use.

### Train / validation / test split (patient-level)

All slices of one patient go into the same subset, so no patient appears in more than one subset (this prevents
near-duplicate neighboring slices from leaking between training and testing). `GroupShuffleSplit` first holds out
15 % of the patients for testing, then 15 % of the total for validation, with `random_state=42`.
`prepare_data` asserts that no patient is shared between subsets.

| Subset | Images | Patients | glioma | pituitary | meningioma |
|---|---|---|---|---|---|
| train | 2,144 | 163 | 968 | 620 | 556 |
| validation | 449 | 35 | 205 | 164 | 80 |
| test | 471 | 35 | 253 | 146 | 72 |

These figures are the ones recorded in the data notebook's output. `prepare_data` rewrites them to
`data/split_summary.json` on your machine; the split code reproduces the notebook's arithmetic exactly
(see `tests/test_split.py`). The split of *your* run depends on the file order of the downloaded data, which is
sorted for determinism.

## Installation

Requires Python ≥ 3.10 (tested on 3.12). A GPU is optional but strongly recommended for training.

```bash
git clone https://github.com/f24607103-blip/brain-tumor-dl.git
cd brain-tumor-dl
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt            # flexible version ranges
# or, for the exact versions the tests were run against:
pip install -r requirements-tested.txt
pip install -e .                           # optional: installs the btdl-* commands
```

For a CUDA build of PyTorch, install `torch`/`torchvision` first following
<https://pytorch.org/get-started/locally/>, then the requirements. Optionally copy `.env.example` to `.env`
to change where data, checkpoints and results live (defaults: `./data`, `./models`, `./results`).

## Dataset setup

**Option A: automatic** (downloads about 0.9 GB from Figshare, verifies MD5 checksums when Figshare provides them):

```bash
python scripts/prepare_data.py --download
```

**Option B: manual.** Download the zip files from the Figshare page, put them in `data/raw/`, unzip them into
`data/mats/` (so `data/mats/**/*.mat` exists), then run:

```bash
python scripts/prepare_data.py
```

Both options write `data/train.csv`, `val.csv`, `test.csv`, `split_summary.json` and the preprocessed cache
`data/preprocessed_224.npz`. **If you already ran the data notebook**, its `preprocessed_224.npz` and CSVs use
the same file names and array keys (`train_X`, `train_M`, `train_y`, …), so copying them into `data/` should work
without re-running anything (format verified from the notebook code; not tested against your actual Drive files).

## Training

```bash
python scripts/train.py --list                      # show experiments
python scripts/train.py --experiment custom_cnn
python scripts/train.py --experiment resnet50       # phase 1: frozen backbone; phase 2: fine-tune
python scripts/train.py --experiment unet_resnet34
python scripts/train.py --experiment resnet50 --seed 7 --device cuda
```

Hyper-parameters come from `configs/default.yaml` and were copied from the notebooks. Pretrained weights are
downloaded by torchvision on first use. Each phase saves its best checkpoint (best validation macro-F1, or Dice for
segmentation) to `models/<name>.pt` with a `.json` sidecar (seed, config, best score, library versions). Test-set
metrics are printed, written to `results/<experiment>/`, and appended to `results/results.csv` (classification) or
`results/seg_results.csv` (segmentation). If the training loss becomes NaN/inf the run stops and keeps the best
earlier weights (or fails with a clear message if there were none).

Runs started with `--synthetic` or `--epochs N` are smoke tests: they are labeled as such and **never recorded** in the
results tables.

## Evaluation

```bash
python scripts/evaluate.py --experiment resnet50                  # test-set metrics + confusion matrix
python scripts/evaluate.py --experiment resnet50 --split val
python scripts/evaluate.py --experiment resnet50 --gradcam        # + Grad-CAM localization report
python scripts/evaluate.py --experiment unet --checkpoint models/unet_v1.pt
```

Evaluation loads the checkpoint **strictly**: a checkpoint that does not match the architecture is refused with an
explanatory error rather than silently running with random layers. Output is written to `results/eval/`.

## Checkpoints

Weights are never committed (`*.pt` is git-ignored). Place them in `models/` (or set `BTDL_MODELS_DIR`).
Checkpoints saved by the notebooks are plain `state_dict` files and are interchangeable with the ones this package writes.

| Experiment | File the app looks for |
|---|---|
| `custom_cnn` | `custom_cnn_v2.pt` if present (the name the original app used), otherwise `custom_cnn.pt` (what notebook 03 saves) |
| `cnn_ann_hybrid` | `cnn_ann_hybrid.pt` |
| `resnet50` / `efficientnet_b0` / `mobilenet_v2` | `<name>_ft.pt` (the fine-tuned phase; `<name>_head.pt` is the head-only phase) |
| `unet` | `unet_v1.pt` |
| `unet_resnet34` | `unet_resnet34_ft.pt` |

`scripts/evaluate.py` uses the file named after the experiment's final phase (for example `custom_cnn.pt`) unless you pass `--checkpoint`.

## Streamlit app

```bash
streamlit run app/app.py
```

Upload a PNG/JPG MRI slice, then choose a classifier and a segmentation model in the sidebar. The app shows the predicted
class with probabilities, the Grad-CAM overlay, and the predicted tumor mask. The sidebar's *Checkpoint status* panel shows
which models are available. If a checkpoint is missing or incompatible, or the uploaded file is not an image, the app shows an
explanatory message instead of crashing. Without trained checkpoints, the model panels stay empty.

## Reproducibility

- **Seeds**: `seed_everything` seeds Python, NumPy and PyTorch (CPU and CUDA) and requests deterministic kernels
  (`--no-deterministic` trades that for speed). DataLoader shuffling and worker seeds are derived from the seed.
  Default seed: 42, as in the notebooks. Override with `--seed`.
- **Configuration**: all hyper-parameters live in `configs/default.yaml` (validated at load time). Paths are overridable
  with `BTDL_DATA_DIR`, `BTDL_MODELS_DIR`, `BTDL_RESULTS_DIR` or command-line flags. No Google Drive paths.
- **Dependencies**: `requirements.txt` (ranges), `requirements-tested.txt` (exact versions that were run).
- **Splits**: patient-level, seeded, leakage-checked, summary saved to `data/split_summary.json`.
- **Checkpoints**: best-validation weights plus a JSON sidecar recording how they were produced.
- Identical seeds give identical results on the same hardware and library versions. Bit-exact results across different
  GPUs or PyTorch builds are not guaranteed, and **results you obtain may differ slightly from the recorded ones below**.

## Results

All numbers below are copied from the **saved outputs of the original notebooks** (run on Google Colab). They were not
re-run for this repository and nothing was estimated or invented. They come from **one fixed patient-level split with seed 42**
(test set: 471 images from 35 patients), so differences of a few points between models are within what a single split
can show. Latency and training time depend on the Colab hardware.

### Classification: test set (single split)

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | ROC-AUC (OvR) | Params (M) |
|---|---|---|---|---|---|---|
| ANN baseline | 0.826 | 0.778 | 0.778 | 0.777 | 0.941 | 25.824 |
| Custom CNN | 0.860 | 0.822 | 0.816 | 0.817 | 0.957 | 1.206 |
| Custom CNN + class weights | 0.892 | 0.856 | 0.856 | 0.856 | 0.962 | 1.206 |
| CNN-ANN hybrid | 0.902 | 0.873 | 0.871 | 0.868 | 0.975 | 1.272 |
| MobileNetV2 (fine-tuned) | 0.909 | 0.873 | 0.924 | 0.887 | 0.979 | 2.228 |
| ResNet50 (fine-tuned) | 0.928 | 0.899 | 0.909 | 0.904 | 0.970 | 23.514 |
| EfficientNet-B0 (fine-tuned) | 0.928 | 0.893 | 0.924 | 0.905 | 0.985 | 4.011 |

The notebooks' results table also contains rows named *Custom CNN v2* and *Custom CNN v2 + class weights*
(accuracy 0.885 / 0.883, macro F1 0.853 / 0.851). **The code that produced those two rows is not in any committed notebook**, so they
are not listed above and cannot currently be reproduced from this repository. The `custom_cnn_v2.pt` file name the original
app expected most likely refers to that run, but this is an inference, not something the repository proves.

What the recorded table supports: the fine-tuned ImageNet models scored higher than the from-scratch ANN, CNN and hybrid;
EfficientNet-B0 matched ResNet50's accuracy (0.928) with about 5.9× fewer parameters (4.0 M vs 23.5 M).

### Patient-level 5-fold cross-validation (notebook 09; Custom CNN vs ResNet50 only)

Pool of 2,593 images (the train and validation images together); the notebook checked that no patient leaks across folds.
Mean ± SD over 5 folds:

| Model | Accuracy | Macro F1 | Macro precision | Macro recall | ROC-AUC |
|---|---|---|---|---|---|
| Custom CNN | 0.913 ± 0.052 | 0.900 ± 0.060 | 0.897 ± 0.070 | 0.909 ± 0.047 | 0.977 ± 0.024 |
| ResNet50 | 0.946 ± 0.041 | 0.937 ± 0.051 | 0.934 ± 0.055 | 0.945 ± 0.044 | 0.987 ± 0.014 |

Paired t-test on macro F1 across folds: t = 8.280, p = 0.0012. With only 5 folds this is a small sample, so treat it as
indicative. EfficientNet-B0, MobileNetV2, the ANN and the hybrid were **not** cross-validated.

### Segmentation: test set

| Model | Dice | IoU | Pixel precision | Pixel recall | Params (M) |
|---|---|---|---|---|---|
| U-Net (from scratch) | 0.757 | 0.668 | 0.780 | 0.803 | 7.76 |
| U-Net (ResNet34 encoder) | 0.768 | 0.677 | 0.772 | 0.830 | 24.35 |

### Grad-CAM localization (ResNet50, test set; notebook 08)

Heat map vs. ground-truth tumor mask on the 437 of 471 test images that were classified correctly. The chance-level
pointing-game rate (tumor area fraction) was 0.014.

| Layer | Pointing-game accuracy (95 % CI) | Mean IoU, threshold 0.5 (95 % CI) | Chance IoU |
|---|---|---|---|
| layer4 (last, 7×7) | 0.105 (0.080–0.137) | 0.085 (0.076–0.095) | 0.011 |
| layer3 (earlier, 14×14) | 0.199 (0.165–0.236) | 0.107 (0.093–0.121) | 0.010 |

Per class (layer4, threshold 0.5): mean heat-map IoU was 0.131 for meningioma, 0.103 for glioma and 0.037 for pituitary,
and the pituitary pointing-game hit rate was 0.007 (earlier notebook version). With layer3, pituitary IoU was 0.012, only about
1.7× chance. Heat maps overlap the tumor far above chance level for meningioma and glioma, but absolute overlap is low
everywhere (IoU around 0.1) and the model largely fails to point at pituitary tumors. The original README attributed this to
pituitary tumors being smaller and deeper; **no experiment in this repository tested that explanation**, so it is only a hypothesis.
The notebook also cautions that the "best" layer depends on the metric: layer3 wins at a fixed 0.5 threshold, layer4 wins with a
top-10 % percentile threshold.

### Efficiency and data scalability (notebook 09, ResNet50)

| Setting | Latency (ms) | Speed-up vs PyTorch CPU |
|---|---|---|
| PyTorch (CPU) | 129.263 | 1.000 |
| ONNX Runtime (CPU) | 98.499 | 1.312 |
| PyTorch (GPU) | 12.171 | 10.620 |

ONNX file 94.0 MB vs 94.4 MB for the `.pt`. (ONNX export is notebook-only.)

| Training-set fraction | Train images | Test accuracy | Test macro F1 | Time (min) |
|---|---|---|---|---|
| 0.25 | 536 | 0.881 | 0.844 | 1.8 |
| 0.50 | 1,072 | 0.898 | 0.864 | 3.0 |
| 1.00 | 2,144 | 0.928 | 0.899 | 5.6 |

(The full-data row, F1 0.899, is a separate run from the 0.904 in the main table.)

## Testing and verification status

```bash
pip install -r requirements-dev.txt
pytest                      # whole suite, CPU only, no dataset needed
ruff check src app scripts tests
```

The suite uses a tiny **synthetic** dataset (random blobs, not MRI) and fake `.mat` files, so it needs neither the real dataset
nor a GPU. It covers preprocessing, the leak-free split, datasets/augmentation, output shapes of every model, strict checkpoint
loading, Grad-CAM (including equivalence with the original notebook implementation), losses/metrics, the training loop
(early stopping, divergence handling, reproducibility with a fixed seed), the command-line tools, dataset download (network mocked),
and the Streamlit app (headless). The full run takes a couple of minutes on CPU.

**What has been verified:** the code paths above, on CPU, with Python 3.12 and the versions in `requirements-tested.txt`.
**What has not been verified:** training on the real dataset, GPU runs, the live Figshare download, and loading your actual
trained checkpoints (no weights are in the repository). The package reproduces the notebooks' training recipes as written,
but no model was re-trained here, so **the Results above are the notebooks' recorded results, not new measurements**.

## Limitations

- Research prototype, not clinically validated; one public dataset, one imaging protocol (T1-weighted contrast-enhanced), 233 patients.
- Results come from a single fixed split and seed. Only Custom CNN vs ResNet50 was cross-validated.
- Grad-CAM overlap with the tumor mask is low, and it is near chance for pituitary tumors.
- Two "Custom CNN v2" result rows have no committed training code.
- The original ANN/CNN notebooks (02, 03) used constant learning rates without gradient clipping, while later notebooks
  (04, 05) used a cosine schedule and clipping. The configs reproduce each as it was run, so the model comparison is not a perfectly
  controlled one.
- The app's input is a PNG/JPG slice, which is not identical to the raw `.mat` intensities the models were trained on.
- Notebook 09's cross-validation, ONNX export and scalability study are not ported to the package.
- No license has been chosen yet; a `LICENSE` file still needs to be added by the repository owner.

## References

- Cheng, J., et al. *Brain Tumor Dataset.* Figshare. <https://figshare.com/articles/dataset/brain_tumor_dataset/1512427>
- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI.
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* ICCV.
- He, K., et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML.
- Sandler, M., et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR.
- Salehi, S. S. M., Erdogmus, D., & Gholipour, A. (2017). *Tversky loss function for image segmentation using 3D fully convolutional deep networks.* MLMI.
- Abraham, N., & Khan, N. M. (2019). *A Novel Focal Tversky Loss Function with Improved Attention U-Net for Lesion Segmentation.* ISBI.
