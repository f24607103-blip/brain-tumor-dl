"""Static plots written by the command-line tools (headless-safe, no display needed)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: works on servers/CI without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_confusion_matrix(
    cm: np.ndarray, class_names: list[str], path: str | Path, title: str = "Confusion matrix"
) -> Path:
    """Save a labelled confusion-matrix image (rows = true, columns = predicted)."""
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xticks(range(len(class_names)), class_names, rotation=30)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_history(history: dict[str, list[float]], path: str | Path) -> Path:
    """Save train/validation curves for every metric that has both a ``train_`` and ``val_`` series."""
    metrics = sorted(
        {k[len("val_") :] for k in history if k.startswith("val_") and f"train_{k[len('val_') :]}" in history}
    )
    val_only = sorted(k for k in history if k.startswith("val_") and k[len("val_") :] not in metrics)
    n = max(len(metrics) + len(val_only), 1)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 3.6), squeeze=False)
    axes = axes[0]
    i = 0
    for m in metrics:
        axes[i].plot(history[f"train_{m}"], label="train")
        axes[i].plot(history[f"val_{m}"], label="val")
        axes[i].set_title(m)
        axes[i].set_xlabel("epoch")
        axes[i].legend()
        i += 1
    for k in val_only:
        axes[i].plot(history[k], label=k)
        axes[i].set_title(k)
        axes[i].set_xlabel("epoch")
        i += 1
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
