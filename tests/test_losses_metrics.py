import numpy as np
import pytest
import torch

from brain_tumor.training import (
    bce_dice_loss,
    classification_metrics,
    combined_loss,
    confusion,
    dice_loss,
    focal_tversky_loss,
    seg_metrics,
    update_results_csv,
)


def logits_for(mask, hi=10.0):
    return (mask * 2 - 1) * hi  # +hi where mask==1, -hi elsewhere


def test_perfect_prediction_has_dice_one_and_zero_loss():
    m = torch.zeros(2, 1, 8, 8)
    m[:, :, 2:6, 2:6] = 1
    lg = logits_for(m)
    assert dice_loss(lg, m).item() == pytest.approx(0.0, abs=1e-3)
    assert focal_tversky_loss(lg, m).item() == pytest.approx(0.0, abs=1e-3)
    d, i, p, r = seg_metrics(lg, m)
    assert d == pytest.approx(1.0, abs=1e-4) and i == pytest.approx(1.0, abs=1e-4)
    assert p == pytest.approx(1.0, abs=1e-4) and r == pytest.approx(1.0, abs=1e-4)


def test_inverted_prediction_is_bad():
    m = torch.zeros(1, 1, 8, 8)
    m[:, :, 2:6, 2:6] = 1
    d, *_ = seg_metrics(logits_for(1 - m), m)
    assert d < 0.05
    assert dice_loss(logits_for(1 - m), m).item() > 0.9


def test_losses_are_finite_and_differentiable():
    lg = torch.randn(2, 1, 16, 16, requires_grad=True)
    m = (torch.rand(2, 1, 16, 16) > 0.7).float()
    for fn in (bce_dice_loss, combined_loss):
        loss = fn(lg, m)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(lg.grad).all()


def test_tversky_penalises_false_negatives_more():
    m = torch.zeros(1, 1, 10, 10)
    m[:, :, :5] = 1
    miss = logits_for(torch.zeros_like(m))  # predicts nothing: all false negatives
    extra = logits_for(torch.ones_like(m))  # predicts everything: false positives
    assert focal_tversky_loss(miss, m) > focal_tversky_loss(extra, m)  # beta (0.7) > alpha (0.3)


def test_classification_metrics_perfect_and_degenerate():
    y = np.array([0, 1, 2, 0, 1, 2])
    probs = np.eye(3)[y]
    m = classification_metrics(y, probs)
    assert m["accuracy"] == m["f1_macro"] == m["roc_auc_ovr"] == 1.0
    assert (confusion(y, probs) == np.diag([2, 2, 2])).all()
    only_two = classification_metrics(np.array([0, 0, 1]), np.eye(3)[[0, 0, 1]])
    assert np.isnan(only_two["roc_auc_ovr"])  # undefined, but no crash


def test_update_results_csv_replaces_same_model(tmp_path):
    path = tmp_path / "sub" / "results.csv"
    update_results_csv(path, {"model": "A", "f1": 0.5})
    update_results_csv(path, {"model": "B", "f1": 0.6})
    table = update_results_csv(path, {"model": "A", "f1": 0.9})
    assert list(table.model) == ["B", "A"] and table.set_index("model").loc["A", "f1"] == 0.9
