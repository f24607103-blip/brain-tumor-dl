import numpy as np
import pytest

from brain_tumor import inference
from brain_tumor.exceptions import CheckpointMismatchError, CheckpointNotFoundError
from brain_tumor.models import build_model
from brain_tumor.utils import save_checkpoint
from brain_tumor.visualization import overlay_heatmap, overlay_mask


@pytest.fixture()
def image(synthetic_data):
    return synthetic_data["test"][0][0]


def test_app_tables_reference_registered_models():
    from brain_tumor.models import MODEL_REGISTRY

    for table, task in ((inference.APP_CLASSIFIERS, "classification"), (inference.APP_SEGMENTERS, "segmentation")):
        for name, (key, candidates) in table.items():
            assert MODEL_REGISTRY[key].task == task and candidates, name


def test_custom_cnn_accepts_notebook_filename_and_legacy_alias():
    cands = inference.APP_CLASSIFIERS["Custom CNN"][1]
    assert "custom_cnn.pt" in cands and "custom_cnn_v2.pt" in cands  # notebook 03 name + legacy name


def test_load_trained_model_missing_and_present(tmp_path):
    with pytest.raises(CheckpointNotFoundError):
        inference.load_trained_model("custom_cnn", ("custom_cnn.pt",), search_dirs=[tmp_path])
    save_checkpoint(build_model("custom_cnn"), tmp_path / "custom_cnn.pt")
    model, path = inference.load_trained_model(
        "custom_cnn", ("custom_cnn_v2.pt", "custom_cnn.pt"), search_dirs=[tmp_path]
    )
    assert path.name == "custom_cnn.pt" and not model.training


def test_load_trained_model_wrong_architecture(tmp_path):
    save_checkpoint(build_model("custom_cnn"), tmp_path / "cnn_ann_hybrid.pt")
    with pytest.raises(CheckpointMismatchError):
        inference.load_trained_model("cnn_ann_hybrid", ("cnn_ann_hybrid.pt",), search_dirs=[tmp_path])


def test_env_var_adds_models_dir_first(monkeypatch, tmp_path):
    monkeypatch.setenv("BTDL_MODELS_DIR", str(tmp_path))
    assert inference.models_search_dirs()[0] == tmp_path
    (tmp_path / "x.pt").write_bytes(b"1")
    assert inference.available_checkpoint(("x.pt",)) == tmp_path / "x.pt"
    assert inference.available_checkpoint(("nope.pt",)) is None


@pytest.mark.parametrize("key", ["custom_cnn", "cnn_ann_hybrid", "mobilenet_v2"])
def test_classify_and_explain(key, image):
    model = build_model(key).eval()
    probs = inference.classify(model, image, key)
    assert probs.shape == (3,) and probs.sum() == pytest.approx(1.0, abs=1e-5)
    cam = inference.explain(model, image, key, int(probs.argmax()))
    assert cam.shape == (224, 224) and 0 <= cam.min() and cam.max() <= 1
    layer = __import__("brain_tumor.models", fromlist=["get_spec"]).get_spec(key).gradcam_layer(model)
    assert len(layer._forward_hooks) == 0  # no hook left behind after the app-style call


def test_explain_refuses_ann(image):
    with pytest.raises(ValueError, match="no convolutional"):
        inference.explain(build_model("ann").eval(), image, "ann", 0)


@pytest.mark.parametrize("key", ["unet", "unet_resnet34"])
def test_segment(key, image):
    mask = inference.segment(build_model(key).eval(), image, key)
    assert mask.shape == (224, 224) and 0 <= mask.min() and mask.max() <= 1


def test_overlays(image):
    cam = np.random.default_rng(0).random((224, 224))
    a, b = overlay_heatmap(image, cam), overlay_mask(image, (cam > 0.5).astype(float))
    for o in (a, b):
        assert o.shape == (224, 224, 3) and 0 <= o.min() and o.max() <= 1
