"""Headless Streamlit tests (``streamlit.testing.v1.AppTest``)."""

import io
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from brain_tumor.models import build_model  # noqa: E402
from brain_tumor.utils import save_checkpoint  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")
FILES = {
    "custom_cnn": "custom_cnn.pt",
    "cnn_ann_hybrid": "cnn_ann_hybrid.pt",
    "resnet50": "resnet50_ft.pt",
    "efficientnet_b0": "efficientnet_b0_ft.pt",
    "mobilenet_v2": "mobilenet_v2_ft.pt",
    "unet": "unet_v1.pt",
    "unet_resnet34": "unet_resnet34_ft.pt",
}


def png(synthetic_data):
    buf = io.BytesIO()
    Image.fromarray(synthetic_data["train"][0][0]).save(buf, format="PNG")
    return buf.getvalue()


def run_app(monkeypatch, models_dir, content=None):
    monkeypatch.setenv("BTDL_MODELS_DIR", str(models_dir))
    at = AppTest.from_file(APP, default_timeout=240).run()
    if content is not None:
        at.file_uploader[0].upload("mri.png", content, "image/png")
        at.run()
    return at


def test_app_loads_without_upload(monkeypatch, tmp_path):
    at = run_app(monkeypatch, tmp_path)
    assert not at.exception and at.title[0].value == "Brain Tumor MRI Analysis"
    assert [len(s.options) for s in at.selectbox] == [5, 2]
    assert any("medical device" in w.value and "Research prototype only" in w.value for w in at.warning)


def test_missing_checkpoints_show_friendly_errors_not_crashes(monkeypatch, tmp_path, synthetic_data):
    at = run_app(monkeypatch, tmp_path, png(synthetic_data))
    assert not at.exception
    assert len(at.error) == 2 and "not found" in at.error[0].value and "custom_cnn" in at.error[0].value


def test_corrupt_upload_shows_error(monkeypatch, tmp_path):
    at = run_app(monkeypatch, tmp_path, b"not an image")
    assert not at.exception and "Could not read this file as an image" in at.error[0].value


def test_incompatible_checkpoint_shows_error(monkeypatch, tmp_path, synthetic_data):
    save_checkpoint(build_model("custom_cnn"), tmp_path / "cnn_ann_hybrid.pt")  # wrong architecture
    at = run_app(monkeypatch, tmp_path, png(synthetic_data))
    at.selectbox[0].select("CNN-ANN Hybrid").run()
    assert not at.exception and any("not compatible" in e.value for e in at.error)


def test_full_pipeline_with_checkpoints_present(monkeypatch, tmp_path, synthetic_data):
    """Plumbing test with RANDOM weights: proves the app wiring, says nothing about accuracy."""
    for key, fname in FILES.items():
        save_checkpoint(build_model(key), tmp_path / fname)
    at = run_app(monkeypatch, tmp_path, png(synthetic_data))
    assert not at.exception and not at.error
    assert {"Prediction", "Grad-CAM: where the model looked", "Tumor segmentation"} <= {s.value for s in at.subheader}
    for clf in ("CNN-ANN Hybrid", "EfficientNet-B0"):  # the hybrid was silently broken before the refactor
        at.selectbox[0].select(clf)
        at.selectbox[1].select("U-Net (ResNet34 encoder)")
        at.run()
        assert not at.exception and not at.error and len(at.metric) == 1
