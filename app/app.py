"""
Brain Tumor MRI Analysis — Research Prototype

Streamlit demo for the classification, Grad-CAM and segmentation models trained in this
project. This is a research prototype, NOT a clinical diagnostic tool.

Run from the repository root::

    pip install -r requirements.txt
    streamlit run app/app.py

Model checkpoints (*.pt) are not part of the repository. Put them in ``models/`` (or point
``BTDL_MODELS_DIR`` at the folder). The sidebar shows which checkpoints were found; models whose
checkpoint is missing show an explanatory message instead of crashing.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `streamlit run app/app.py` from a fresh clone without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import io  # noqa: E402

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

from brain_tumor.constants import CLASS_NAMES  # noqa: E402
from brain_tumor.data.preprocessing import preprocess_pil_image  # noqa: E402
from brain_tumor.exceptions import CheckpointMismatchError, CheckpointNotFoundError  # noqa: E402
from brain_tumor.inference import (  # noqa: E402
    APP_CLASSIFIERS,
    APP_SEGMENTERS,
    available_checkpoint,
    classify,
    explain,
    load_trained_model,
    models_search_dirs,
    segment,
)
from brain_tumor.models import get_spec  # noqa: E402
from brain_tumor.utils import get_device  # noqa: E402
from brain_tumor.visualization import overlay_heatmap, overlay_mask  # noqa: E402

MAX_UPLOAD_MB = 20
device = get_device()


def show_image(image, caption: str) -> None:
    """``st.image`` stretched to the column width (``use_container_width`` is deprecated)."""
    try:
        st.image(image, caption=caption, width="stretch")
    except Exception:  # older Streamlit without width="stretch"
        st.image(image, caption=caption, use_container_width=True)


@st.cache_resource(show_spinner=False)
def load_cached_model(registry_key: str, candidates: tuple[str, ...]):
    """Load (and cache) a model + checkpoint path. Errors propagate to the caller."""
    return load_trained_model(registry_key, candidates, device)


def try_load(display_name: str, table: dict):
    """Return ``(model, registry_key)`` or show a friendly error and return ``None``."""
    registry_key, candidates = table[display_name]
    try:
        model, _path = load_cached_model(registry_key, candidates)
        return model, registry_key
    except CheckpointNotFoundError:
        searched = "\n".join(f"- `{d}`" for d in models_search_dirs())
        st.error(
            f"**Checkpoint for “{display_name}” not found.**\n\n"
            f"Expected one of: {', '.join(f'`{c}`' for c in candidates)}\n\n"
            f"Searched in:\n{searched}\n\n"
            "Train the model (`python scripts/train.py --experiment <name>`) or copy your trained "
            "`.pt` file into the `models/` folder, then reload. See the README (“Checkpoints”)."
        )
    except CheckpointMismatchError as exc:
        st.error(f"**Checkpoint for “{display_name}” is not compatible with this model.**\n\n{exc}")
    except Exception as exc:  # unexpected failure: show it instead of a raw stack trace
        st.error(f"Could not load “{display_name}”: {exc}")
    return None


# ----------------------------------------------------------------------------
# Streamlit UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Brain Tumor MRI Analysis — Research Prototype", layout="wide")

st.title("Brain Tumor MRI Analysis")
st.warning(
    "**Research prototype only.** This tool is part of a university deep learning project. "
    "It is **not** a medical device and must **not** be used for real diagnosis, treatment "
    "decisions, or in place of a qualified radiologist or clinician.",
    icon="⚠️",
)

with st.sidebar:
    st.header("Settings")
    clf_name = st.selectbox("Classification model", list(APP_CLASSIFIERS.keys()))
    seg_name = st.selectbox("Segmentation model", list(APP_SEGMENTERS.keys()))
    show_gradcam = st.checkbox("Show Grad-CAM explanation", value=True)
    show_seg = st.checkbox("Show tumor segmentation", value=True)
    st.caption(f"Device: {device}")
    with st.expander("Checkpoint status"):
        for label, table in (("Classifiers", APP_CLASSIFIERS), ("Segmenters", APP_SEGMENTERS)):
            st.markdown(f"**{label}**")
            for name, (_key, candidates) in table.items():
                st.markdown(f"{'✅' if available_checkpoint(candidates) else '❌'} {name}")

uploaded = st.file_uploader("Upload a brain MRI slice (PNG/JPG)", type=["png", "jpg", "jpeg"])

if uploaded is None:
    st.info(
        "Upload an MRI image to run the models. For best results, use an axial "
        "T1-weighted contrast-enhanced slice similar to the Figshare training data."
    )
    st.stop()

raw = uploaded.getvalue()
if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
    st.error(f"The file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller image.")
    st.stop()
try:
    display_img = preprocess_pil_image(Image.open(io.BytesIO(raw)))
except (UnidentifiedImageError, OSError, ValueError) as exc:
    st.error(f"Could not read this file as an image ({exc}). Please upload a valid PNG or JPG.")
    st.stop()

col_input, col_pred = st.columns([1, 1.4])
with col_input:
    st.subheader("Input")
    show_image(display_img, "Preprocessed (224x224, normalized)")

loaded = None
with st.spinner("Running classification..."):
    loaded = try_load(clf_name, APP_CLASSIFIERS)
    if loaded is not None:
        model, clf_key = loaded
        probs = classify(model, display_img, clf_key, device)
        pred_idx = int(probs.argmax())

with col_pred:
    st.subheader("Prediction")
    if loaded is not None:
        st.metric("Predicted class", CLASS_NAMES[pred_idx], f"{probs[pred_idx] * 100:.1f}% confidence")
        st.bar_chart({"probability": {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}})

st.divider()
col_cam, col_seg = st.columns(2)

if show_gradcam:
    with col_cam:
        st.subheader("Grad-CAM: where the model looked")
        if loaded is None:
            st.caption("Unavailable until the classification model's checkpoint is found.")
        elif get_spec(clf_key).gradcam_layer is None:
            st.caption("Grad-CAM is not available for this model (no convolutional layers).")
        else:
            cam = explain(model, display_img, clf_key, pred_idx, device)
            show_image(overlay_heatmap(display_img, cam), "Red/yellow = regions that most influenced the prediction")

if show_seg:
    with col_seg:
        st.subheader("Tumor segmentation")
        seg_loaded = try_load(seg_name, APP_SEGMENTERS)
        if seg_loaded is not None:
            seg_model, seg_key = seg_loaded
            with st.spinner("Running segmentation..."):
                mask = segment(seg_model, display_img, seg_key, device)
            mask_bin = (mask > 0.5).astype(np.float32)
            show_image(
                overlay_mask(display_img, mask_bin),
                f"Predicted tumor region (~{100 * mask_bin.mean():.1f}% of image area)",
            )

st.divider()
with st.expander("About this prototype"):
    st.markdown(
        "- Trained on the Figshare Brain Tumor Dataset (meningioma, glioma, pituitary), "
        "patient-level split.\n"
        "- Classification, segmentation, and Grad-CAM outputs are experimental and have not "
        "been clinically validated.\n"
        "- Model confidence is **not** equivalent to medical certainty. See the README for the "
        "recorded results, limitations, and known weaknesses (e.g. pituitary tumors "
        "are harder to localize than meningioma or glioma in this system)."
    )
