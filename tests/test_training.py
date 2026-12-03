import numpy as np
import pytest
import torch

from brain_tumor.data.dataset import build_classification_loaders, build_segmentation_loaders, compute_class_weights
from brain_tumor.models import CustomCNN, ResNetUNet, UNet, build_model
from brain_tumor.training import (
    bce_dice_loss,
    evaluate_classifier,
    evaluate_segmenter,
    fit_classifier,
    fit_segmenter,
    measure_latency_ms,
)
from brain_tumor.utils import load_checkpoint, seed_everything

CPU = torch.device("cpu")
quiet = lambda s: None  # noqa: E731


@pytest.fixture()
def cls_loaders(synthetic_data):
    return build_classification_loaders(synthetic_data, channels=1, batch_size=6, num_workers=0, seed=0)


def test_fit_classifier_saves_best_checkpoint_and_sidecar(cls_loaders, synthetic_data, tmp_path):
    seed_everything(0)
    model = CustomCNN()
    res = fit_classifier(
        model,
        cls_loaders["train"],
        cls_loaders["val"],
        epochs=2,
        lr=1e-3,
        device=CPU,
        class_weights=compute_class_weights(synthetic_data["train"][2]),
        scheduler="cosine",
        grad_clip=1.0,
        checkpoint_path=tmp_path / "m.pt",
        metadata={"seed": 0},
        log=quiet,
    )
    assert res.checkpoint.is_file() and res.checkpoint.with_suffix(".json").is_file()
    assert 1 <= res.best_epoch <= 2 and len(res.history["train_loss"]) == 2
    assert {"val_f1", "val_acc", "train_acc"} <= set(res.history)
    load_checkpoint(CustomCNN(), res.checkpoint)  # the saved file loads strictly


def test_early_stopping_triggers(cls_loaders):
    res = fit_classifier(
        CustomCNN(), cls_loaders["train"], cls_loaders["val"], epochs=10, lr=1e-9, device=CPU, patience=1, log=quiet
    )
    assert res.stopped_early and res.epochs_run < 10


def test_patience_none_runs_all_epochs(cls_loaders):
    res = fit_classifier(
        CustomCNN(), cls_loaders["train"], cls_loaders["val"], epochs=2, lr=1e-9, device=CPU, patience=None, log=quiet
    )
    assert res.epochs_run == 2 and not res.stopped_early


def test_training_is_reproducible_with_same_seed(synthetic_data):
    def run():
        seed_everything(123)
        loaders = build_classification_loaders(synthetic_data, 1, batch_size=6, num_workers=0, seed=123)
        res = fit_classifier(CustomCNN(), loaders["train"], loaders["val"], epochs=2, lr=1e-3, device=CPU, log=quiet)
        return res.history["train_loss"]

    assert run() == run()


def test_fit_validation_errors(cls_loaders):
    with pytest.raises(ValueError, match="epochs"):
        fit_classifier(CustomCNN(), cls_loaders["train"], cls_loaders["val"], epochs=0, lr=1e-3, device=CPU, log=quiet)
    with pytest.raises(ValueError, match="scheduler"):
        fit_classifier(
            CustomCNN(),
            cls_loaders["train"],
            cls_loaders["val"],
            epochs=1,
            lr=1e-3,
            device=CPU,
            scheduler="warp",
            log=quiet,
        )
    frozen = CustomCNN()
    for p in frozen.parameters():
        p.requires_grad = False
    with pytest.raises(ValueError, match="no trainable"):
        fit_classifier(frozen, cls_loaders["train"], cls_loaders["val"], epochs=1, lr=1e-3, device=CPU, log=quiet)


def test_divergence_before_any_valid_epoch_raises(cls_loaders):
    """Regression: macro-F1 stays finite even when the loss is NaN, so the loss must be checked."""
    with pytest.raises(RuntimeError, match="diverged"):
        fit_classifier(CustomCNN(), cls_loaders["train"], cls_loaders["val"], epochs=2, lr=1e12, device=CPU, log=quiet)


def test_divergence_after_good_epochs_keeps_best_weights(cls_loaders, monkeypatch):
    from brain_tumor.training import engine

    real, calls = engine.run_classification_epoch, {"n": 0}

    def flaky(model, loader, criterion, device, optimizer=None, grad_clip=None):
        out = real(model, loader, criterion, device, optimizer, grad_clip)
        if optimizer is not None:
            calls["n"] += 1
            if calls["n"] == 2:
                out["loss"] = float("nan")  # second training epoch "blows up"
        return out

    monkeypatch.setattr(engine, "run_classification_epoch", flaky)
    logs = []
    res = fit_classifier(
        CustomCNN(), cls_loaders["train"], cls_loaders["val"], epochs=4, lr=1e-3, device=CPU, log=logs.append
    )
    assert res.diverged and res.epochs_run == 2 and res.best_epoch == 1
    assert any("WARNING" in line for line in logs)


def test_evaluate_classifier_outputs(cls_loaders):
    ev = evaluate_classifier(CustomCNN(), cls_loaders["test"], CPU, latency_input_shape=(1, 1, 224, 224))
    assert {"accuracy", "f1_macro", "roc_auc_ovr", "params_M", "latency_ms"} <= set(ev["metrics"])
    assert ev["confusion_matrix"].shape == (3, 3) and ev["confusion_matrix"].sum() == 12
    assert ev["probs"].shape == (12, 3) and np.allclose(ev["probs"].sum(1), 1, atol=1e-5)
    assert "meningioma" in ev["report"]


def test_latency_positive():
    assert measure_latency_ms(CustomCNN(), (1, 1, 64, 64), CPU, runs=2, warmup=1) > 0


def test_segmentation_fit_and_evaluate(synthetic_data, tmp_path):
    loaders = build_segmentation_loaders(synthetic_data, channels=1, batch_size=6, num_workers=0, seed=0)
    model = UNet(widths=(4, 8, 16, 32, 64))
    res = fit_segmenter(
        model,
        loaders["train"],
        loaders["val"],
        bce_dice_loss,
        epochs=2,
        lr=1e-3,
        device=CPU,
        checkpoint_path=tmp_path / "u.pt",
        log=quiet,
    )
    assert res.checkpoint.is_file() and {"val_dice", "val_iou"} <= set(res.history)
    m = evaluate_segmenter(model, loaders["test"], bce_dice_loss, CPU)
    assert 0 <= m["dice"] <= 1 and 0 <= m["iou"] <= 1 and m["params_M"] > 0


def test_two_phase_transfer_flow_freezes_then_unfreezes(synthetic_data):
    loaders = build_classification_loaders(synthetic_data, channels=3, batch_size=6, num_workers=0, seed=0)
    model = build_model("mobilenet_v2")
    model.set_backbone_trainable(False)
    before = model.net.features[0][0].weight.detach().clone()
    fit_classifier(model, loaders["train"], loaders["val"], epochs=1, lr=1e-3, device=CPU, log=quiet)
    assert torch.equal(before, model.net.features[0][0].weight)  # frozen backbone untouched
    model.set_backbone_trainable(True)
    fit_classifier(model, loaders["train"], loaders["val"], epochs=1, lr=1e-2, device=CPU, log=quiet)
    assert not torch.equal(before, model.net.features[0][0].weight)  # now it moves


def test_resnet_unet_trains_one_step(synthetic_data):
    loaders = build_segmentation_loaders(synthetic_data, channels=3, batch_size=4, num_workers=0, seed=0)
    model = ResNetUNet(pretrained=False)
    model.set_encoder_trainable(False)
    res = fit_segmenter(
        model, loaders["train"], loaders["val"], bce_dice_loss, epochs=1, lr=1e-3, device=CPU, log=quiet
    )
    assert np.isfinite(res.history["train_loss"][0])
