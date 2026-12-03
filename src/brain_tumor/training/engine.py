"""Training and evaluation loops.

One shared fit loop implements the protocol used throughout the notebooks:
AdamW, optional cosine learning-rate schedule, optional gradient clipping, keep the
weights with the best validation score (macro-F1 for classification, Dice for
segmentation), and optional early stopping.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader

from ..constants import CLASS_NAMES
from ..utils import count_parameters, save_checkpoint
from .metrics import classification_metrics, confusion, seg_metrics

LogFn = Callable[[str], None]


@dataclass
class FitResult:
    """Outcome of one :func:`fit_classifier` / :func:`fit_segmenter` call."""

    model: nn.Module
    history: dict[str, list[float]]
    train_time_s: float
    best_score: float
    best_epoch: int
    epochs_run: int
    stopped_early: bool
    checkpoint: Path | None = None
    #: True if the training loss became NaN/inf and training was stopped (best earlier weights kept).
    diverged: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Generic fit loop
# --------------------------------------------------------------------------- #
def _fit_loop(
    model: nn.Module,
    train_fn: Callable[[torch.optim.Optimizer], dict[str, float]],
    val_fn: Callable[[], dict[str, float]],
    *,
    score_key: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int | None,
    scheduler: str,
    checkpoint_path: str | Path | None,
    metadata: dict[str, Any] | None,
    log: LogFn,
    fmt: Callable[[int, dict[str, float], dict[str, float]], str],
) -> FitResult:
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if scheduler not in ("none", "cosine"):
        raise ValueError(f"scheduler must be 'none' or 'cosine', got '{scheduler}'")
    patience = epochs if patience is None else patience  # never stop early by default
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("The model has no trainable parameters (everything is frozen)")

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if scheduler == "cosine" else None

    history: dict[str, list[float]] = {}
    best_score, best_state, best_epoch, wait = -float("inf"), None, 0, 0
    stopped_early = diverged = False
    t0 = time.time()
    ep = 0
    for ep in range(1, epochs + 1):
        tr = train_fn(optimizer)
        if not math.isfinite(tr["loss"]):
            # Validation scores such as macro-F1 stay finite even when the loss has blown up,
            # so the training loss is the reliable divergence signal.
            log(f"WARNING: training loss is {tr['loss']} at epoch {ep}; stopping (try a lower learning rate)")
            diverged = True
            break
        va = val_fn()
        if sched is not None:
            sched.step()
        for k, v in tr.items():
            history.setdefault(f"train_{k}", []).append(v)
        for k, v in va.items():
            history.setdefault(f"val_{k}", []).append(v)
        log(fmt(ep, tr, va))

        score = va[score_key]
        if score > best_score:  # NaN never compares greater, so a NaN epoch is never "best"
            best_score, best_state, best_epoch, wait = score, deepcopy(model.state_dict()), ep, 0
        else:
            wait += 1
            if wait >= patience:
                log("Early stopping")
                stopped_early = True
                break
    train_time = time.time() - t0

    if best_state is None:
        raise RuntimeError(
            f"Training diverged before producing any valid epoch (loss became NaN/inf, validation "
            f"'{score_key}' never improved). Try a lower learning rate."
        )
    model.load_state_dict(best_state)
    saved = None
    if checkpoint_path is not None:
        meta = {
            "best_val_" + score_key: best_score,
            "best_epoch": best_epoch,
            "epochs_run": ep,
            "train_time_s": train_time,
            "lr": lr,
            "weight_decay": weight_decay,
            "scheduler": scheduler,
            "patience": patience,
            "diverged": diverged,
            **(metadata or {}),
        }
        saved = save_checkpoint(model, checkpoint_path, meta)
    log(f"Best val {score_key}: {best_score:.3f} (epoch {best_epoch}) | training time: {train_time / 60:.1f} min")
    return FitResult(model, history, train_time, best_score, best_epoch, ep, stopped_early, saved, diverged)


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def run_classification_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float | None = None,
) -> dict[str, float]:
    """One pass over ``loader``. Trains if ``optimizer`` is given, else evaluates.

    Returns ``{"loss", "acc", "f1"}`` (loss is the sample-weighted mean; ``f1`` is macro).
    """
    training = optimizer is not None
    model.train(training)
    total, preds, ys = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total += loss.item() * len(y)
            preds.append(out.argmax(1).cpu())
            ys.append(y.cpu())
    preds_np, ys_np = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return {
        "loss": total / len(ys_np),
        "acc": float((preds_np == ys_np).mean()),
        "f1": float(f1_score(ys_np, preds_np, average="macro", zero_division=0)),
    }


def fit_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    device: torch.device,
    weight_decay: float = 1e-4,
    patience: int | None = None,
    class_weights: torch.Tensor | None = None,
    scheduler: str = "none",
    grad_clip: float | None = None,
    checkpoint_path: str | Path | None = None,
    metadata: dict[str, Any] | None = None,
    log: LogFn = print,
) -> FitResult:
    """Train a classifier, keeping the weights with the best validation macro-F1.

    Args:
        patience: stop after this many epochs without improvement (``None`` = never).
        class_weights: optional per-class loss weights (see ``compute_class_weights``).
        scheduler: ``"none"`` or ``"cosine"`` (annealed over ``epochs``).
        grad_clip: max gradient norm, or ``None`` for no clipping.
        checkpoint_path: if given, the best weights are saved there (plus a ``.json`` sidecar).
    """
    model.to(device)
    weight = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weight)

    def train_fn(opt: torch.optim.Optimizer) -> dict[str, float]:
        return run_classification_epoch(model, train_loader, criterion, device, opt, grad_clip)

    def val_fn() -> dict[str, float]:
        return run_classification_epoch(model, val_loader, criterion, device)

    def fmt(ep: int, tr: dict, va: dict) -> str:
        return (
            f"Epoch {ep:02d} | train loss {tr['loss']:.3f} acc {tr['acc']:.3f} | "
            f"val loss {va['loss']:.3f} acc {va['acc']:.3f} macro-F1 {va['f1']:.3f}"
        )

    return _fit_loop(
        model,
        train_fn,
        val_fn,
        score_key="f1",
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        scheduler=scheduler,
        checkpoint_path=checkpoint_path,
        metadata=metadata,
        log=log,
        fmt=fmt,
    )


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Run a classifier over ``loader``; returns ``(y_true, softmax_probabilities)``."""
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(probs).numpy()


@torch.no_grad()
def measure_latency_ms(
    model: nn.Module, input_shape: tuple[int, ...], device: torch.device, runs: int = 50, warmup: int = 5
) -> float:
    """Mean single-batch forward latency in milliseconds (random input of ``input_shape``)."""
    model.eval()
    x = torch.randn(*input_shape).to(device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000


def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: list[str] | None = None,
    latency_input_shape: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Evaluate a classifier on ``loader``.

    Returns a dict with ``metrics`` (accuracy, macro precision/recall/F1, ROC-AUC OvR,
    ``params_M`` and, if ``latency_input_shape`` is given, ``latency_ms``), the
    ``confusion_matrix``, a text ``report``, and the raw ``y_true``/``probs``.
    """
    names = class_names or CLASS_NAMES
    y, probs = predict(model, loader, device)
    metrics = classification_metrics(y, probs)
    metrics["params_M"] = count_parameters(model)
    if latency_input_shape is not None:
        metrics["latency_ms"] = measure_latency_ms(model, latency_input_shape, device)
    report = classification_report(
        y, probs.argmax(1), labels=list(range(len(names))), target_names=names, digits=3, zero_division=0
    )
    return {
        "metrics": metrics,
        "confusion_matrix": confusion(y, probs, len(names)),
        "report": report,
        "y_true": y,
        "probs": probs,
    }


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
def run_segmentation_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float | None = None,
) -> dict[str, float]:
    """One pass over a segmentation loader. Returns ``{"loss", "dice", "iou", "precision", "recall"}``."""
    training = optimizer is not None
    model.train(training)
    total_loss, dices, ious, precs, recs, n = 0.0, 0.0, 0.0, 0.0, 0.0, 0
    with torch.set_grad_enabled(training):
        for x, m in loader:
            x, m = x.to(device), m.to(device)
            logits = model(x)
            loss = loss_fn(logits, m)
            if training:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            d, i, p, r = seg_metrics(logits, m)
            bs = x.size(0)
            total_loss += loss.item() * bs
            dices += d * bs
            ious += i * bs
            precs += p * bs
            recs += r * bs
            n += bs
    return {"loss": total_loss / n, "dice": dices / n, "iou": ious / n, "precision": precs / n, "recall": recs / n}


def fit_segmenter(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    epochs: int,
    lr: float,
    device: torch.device,
    weight_decay: float = 1e-4,
    patience: int | None = None,
    scheduler: str = "cosine",
    grad_clip: float | None = 1.0,
    checkpoint_path: str | Path | None = None,
    metadata: dict[str, Any] | None = None,
    log: LogFn = print,
) -> FitResult:
    """Train a segmentation model, keeping the weights with the best validation Dice."""
    model.to(device)

    def train_fn(opt: torch.optim.Optimizer) -> dict[str, float]:
        return run_segmentation_epoch(model, train_loader, loss_fn, device, opt, grad_clip)

    def val_fn() -> dict[str, float]:
        return run_segmentation_epoch(model, val_loader, loss_fn, device)

    def fmt(ep: int, tr: dict, va: dict) -> str:
        return (
            f"Epoch {ep:02d} | train loss {tr['loss']:.3f} dice {tr['dice']:.3f} | "
            f"val loss {va['loss']:.3f} dice {va['dice']:.3f} iou {va['iou']:.3f}"
        )

    return _fit_loop(
        model,
        train_fn,
        val_fn,
        score_key="dice",
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        scheduler=scheduler,
        checkpoint_path=checkpoint_path,
        metadata=metadata,
        log=log,
        fmt=fmt,
    )


@torch.no_grad()
def evaluate_segmenter(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: torch.device,
) -> dict[str, float]:
    """Test-set Dice, IoU, pixel precision/recall (and loss) plus ``params_M``."""
    model.eval()
    res = run_segmentation_epoch(model, loader, loss_fn, device)
    return {
        "dice": res["dice"],
        "iou": res["iou"],
        "pixel_precision": res["precision"],
        "pixel_recall": res["recall"],
        "loss": res["loss"],
        "params_M": count_parameters(model),
    }
