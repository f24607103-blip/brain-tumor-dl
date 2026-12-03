import pytest
import torch

from brain_tumor.models import (
    ANN,
    MODEL_REGISTRY,
    CNNANNHybrid,
    CustomCNN,
    ResNetUNet,
    TransferModel,
    UNet,
    build_model,
    get_spec,
)

CLASSIFIERS = [k for k, s in MODEL_REGISTRY.items() if s.task == "classification"]
SEGMENTERS = [k for k, s in MODEL_REGISTRY.items() if s.task == "segmentation"]


@pytest.mark.parametrize("key", CLASSIFIERS)
def test_classifier_output_shape(key):
    spec = get_spec(key)
    model = build_model(key).eval()
    with torch.no_grad():
        out = model(torch.randn(2, spec.input_channels, 224, 224))
    assert out.shape == (2, 3) and torch.isfinite(out).all()


@pytest.mark.parametrize("key", SEGMENTERS)
def test_segmenter_output_shape(key):
    spec = get_spec(key)
    model = build_model(key).eval()
    with torch.no_grad():
        out = model(torch.randn(1, spec.input_channels, 224, 224))
    assert out.shape == (1, 1, 224, 224) and torch.isfinite(out).all()


def test_registry_contains_every_required_model():
    assert {
        "ann",
        "custom_cnn",
        "cnn_ann_hybrid",
        "resnet50",
        "efficientnet_b0",
        "mobilenet_v2",
        "unet",
        "unet_resnet34",
    } <= set(MODEL_REGISTRY)


def test_unknown_model_message():
    with pytest.raises(ValueError, match="Available models"):
        build_model("vgg")
    with pytest.raises(ValueError, match="Unknown architecture"):
        TransferModel("vgg", pretrained=False)


def test_ann_and_cnn_flexible_sizes():
    m = ANN(in_features=16 * 16).eval()
    assert m(torch.randn(2, 1, 16, 16)).shape == (2, 3)
    assert CustomCNN(in_ch=3).eval()(torch.randn(1, 3, 64, 64)).shape == (1, 3)


def test_transfer_head_alias_matches_notebook_checkpoint_layout():
    """Notebook 04 checkpoints contain duplicate ``head.*`` keys; the alias must be kept."""
    keys = set(TransferModel("resnet50", pretrained=False).state_dict())
    assert "head.1.weight" in keys and "net.fc.1.weight" in keys


def test_hybrid_parameter_names_match_notebook_05():
    keys = set(CNNANNHybrid().state_dict())
    assert any(k.startswith("encoder.features.") for k in keys)
    assert any(k.startswith("head.net.") for k in keys)
    assert not any(k.startswith("features.") for k in keys)  # the old app's (wrong) layout


def test_freezing_helpers():
    t = TransferModel("mobilenet_v2", pretrained=False)
    t.set_backbone_trainable(False)
    assert all(p.requires_grad for p in t.head.parameters())
    assert not t.net.features[0][0].weight.requires_grad
    t.set_backbone_trainable(True)
    assert t.net.features[0][0].weight.requires_grad
    u = ResNetUNet(pretrained=False)
    u.set_encoder_trainable(False)
    assert not u.layer1[0].conv1.weight.requires_grad and u.dec4.up.weight.requires_grad


def test_resnet_unet_rejects_single_channel():
    with pytest.raises(ValueError, match="3-channel"):
        ResNetUNet(pretrained=False)(torch.randn(1, 1, 64, 64))


def test_unet_works_on_smaller_input():
    assert UNet().eval()(torch.randn(1, 1, 64, 64)).shape == (1, 1, 64, 64)
