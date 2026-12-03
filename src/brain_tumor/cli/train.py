"""Train one experiment defined in the YAML config.

Examples::

    python scripts/train.py --list
    python scripts/train.py --experiment custom_cnn
    python scripts/train.py --experiment resnet50 --seed 7 --models-dir /tmp/ckpts

Checkpoints are written to ``<models_dir>/<name>.pt`` (plus a ``.json`` sidecar with the seed,
hyper-parameters and best validation score). Test-set metrics are appended to
``<results_dir>/results.csv`` (classification) or ``seg_results.csv`` (segmentation).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys

import torch
import torchvision

from ..config import Config, ExperimentConfig
from ..constants import CLASS_NAMES
from ..data.dataset import build_classification_loaders, build_segmentation_loaders, compute_class_weights
from ..exceptions import BrainTumorError, ConfigError
from ..models import build_model, get_spec
from ..plots import plot_confusion_matrix, plot_history
from ..training import (
    SEGMENTATION_LOSSES,
    evaluate_classifier,
    evaluate_segmenter,
    fit_classifier,
    fit_segmenter,
    update_results_csv,
)
from ..utils import checkpoint_path, get_device, seed_everything
from .common import add_common_args, banner, load_data, resolve_config


def _set_trainable(model: torch.nn.Module, trainable: bool, exp: ExperimentConfig) -> None:
    """Freeze/unfreeze the backbone or encoder, whichever the model provides."""
    if hasattr(model, "set_backbone_trainable"):
        model.set_backbone_trainable(trainable)
    elif hasattr(model, "set_encoder_trainable"):
        model.set_encoder_trainable(trainable)
    elif not trainable:
        raise ConfigError(f"Experiment '{exp.name}': model '{exp.model}' has no backbone to freeze")


def run_experiment(
    cfg: Config,
    exp: ExperimentConfig,
    *,
    seed: int,
    device: torch.device,
    synthetic: bool = False,
    epochs_override: int | None = None,
    pretrained: bool = True,
    deterministic: bool = True,
    plots: bool = True,
    num_workers: int | None = None,
) -> dict:
    """Run every phase of ``exp`` and evaluate on the test split. Returns the metrics dict."""
    spec = get_spec(exp.model)
    data = load_data(cfg, synthetic)
    workers = cfg.data.num_workers if num_workers is None else num_workers
    seed_everything(seed, deterministic=deterministic)

    is_seg = exp.task == "segmentation"
    build_loaders = build_segmentation_loaders if is_seg else build_classification_loaders
    loaders = build_loaders(
        data, channels=spec.input_channels, batch_size=exp.batch_size, num_workers=workers, seed=seed
    )
    class_weights = compute_class_weights(data["train"][2]) if (exp.class_weights and not is_seg) else None
    if class_weights is not None:
        print(f"Class weights: {class_weights.tolist()}")

    model = build_model(exp.model, pretrained=pretrained and spec.uses_pretrained_weights)
    results_recordable = not synthetic and epochs_override is None
    total_time = 0.0
    full_history: dict[str, list[float]] = {}
    for idx, phase in enumerate(exp.phases):
        epochs = epochs_override or phase.epochs
        if phase.freeze_backbone:
            _set_trainable(model, False, exp)
        elif idx > 0:
            _set_trainable(model, True, exp)
        print(
            f"\n===== {exp.name}: phase {idx + 1}/{len(exp.phases)} '{phase.name}' "
            f"({epochs} epochs, lr={phase.lr}) ====="
        )
        meta = {
            "experiment": exp.name,
            "phase": phase.name,
            "model": exp.model,
            "seed": seed,
            "synthetic_data": synthetic,
            "epochs_overridden": epochs_override is not None,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "config": dataclasses.asdict(exp),
        }
        ckpt = checkpoint_path(cfg.paths.models_dir, phase.checkpoint)
        common = dict(
            epochs=epochs,
            lr=phase.lr,
            device=device,
            weight_decay=phase.weight_decay,
            patience=phase.patience,
            scheduler=exp.scheduler,
            grad_clip=exp.grad_clip,
            checkpoint_path=ckpt,
            metadata=meta,
        )
        if is_seg:
            res = fit_segmenter(model, loaders["train"], loaders["val"], SEGMENTATION_LOSSES[exp.loss], **common)
        else:
            res = fit_classifier(model, loaders["train"], loaders["val"], class_weights=class_weights, **common)
        print(f"Saved checkpoint: {res.checkpoint}")
        total_time += res.train_time_s
        for k, v in res.history.items():
            full_history.setdefault(k, []).extend(v)

    out_dir = cfg.paths.results_dir / exp.name
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_seg:
        metrics = evaluate_segmenter(model, loaders["test"], SEGMENTATION_LOSSES[exp.loss], device)
        print("\nTEST | " + " | ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
        row = {
            "model": exp.display_name,
            "dice": metrics["dice"],
            "iou": metrics["iou"],
            "pixel_precision": metrics["pixel_precision"],
            "pixel_recall": metrics["pixel_recall"],
            "params_M": metrics["params_M"],
            "train_time_min": total_time / 60,
        }
        table_name = "seg_results.csv"
    else:
        ev = evaluate_classifier(
            model,
            loaders["test"],
            device,
            CLASS_NAMES,
            latency_input_shape=(1, spec.input_channels, cfg.data.img_size, cfg.data.img_size),
        )
        metrics = ev["metrics"]
        print("\n" + ev["report"])
        print("TEST | " + " | ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
        row = {
            "model": exp.display_name,
            **{
                k: metrics[k]
                for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr", "params_M")
            },
            "train_time_min": total_time / 60,
            "latency_ms": metrics["latency_ms"],
        }
        table_name = "results.csv"
        (out_dir / "confusion_matrix.csv").write_text(
            "\n".join(",".join(str(int(v)) for v in r) for r in ev["confusion_matrix"]), encoding="utf-8"
        )
        (out_dir / "classification_report.txt").write_text(ev["report"], encoding="utf-8")
        if plots:
            plot_confusion_matrix(
                ev["confusion_matrix"], CLASS_NAMES, out_dir / "confusion_matrix.png", f"{exp.display_name} (test)"
            )
    if plots and full_history:
        plot_history(full_history, out_dir / "history.png")

    payload = {
        "experiment": exp.name,
        "seed": seed,
        "metrics": metrics,
        "synthetic_data": synthetic,
        "epochs_overridden": epochs_override is not None,
        "train_time_min": total_time / 60,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    if results_recordable:
        update_results_csv(cfg.paths.results_dir / table_name, row)
        print(f"Recorded in {cfg.paths.results_dir / table_name}")
    else:
        banner("This run used synthetic data or an --epochs override, so it was NOT added to the results table.")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--experiment", "-e", help="experiment name from the config (see --list)")
    parser.add_argument("--list", action="store_true", help="list available experiments and exit")
    parser.add_argument("--seed", type=int, default=None, help="override the config seed")
    parser.add_argument("--device", default=None, help="e.g. cpu or cuda (default: cuda if available)")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default: from config)")
    parser.add_argument("--no-pretrained", action="store_true", help="do not download ImageNet weights (smoke tests)")
    parser.add_argument("--no-deterministic", action="store_true", help="allow non-deterministic (faster) GPU kernels")
    parser.add_argument("--no-plots", action="store_true", help="skip writing PNG plots")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="SMOKE TEST ONLY: override the epochs of every phase; the run is not recorded",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="SMOKE TEST ONLY: use tiny random synthetic data instead of the real dataset",
    )
    args = parser.parse_args(argv)

    try:
        cfg = resolve_config(args)
        if args.list:
            for name, e in cfg.experiments.items():
                print(f"{name:22s} {e.task:15s} model={e.model:16s} notebook={e.notebook}")
            return 0
        if not args.experiment:
            parser.error("--experiment is required (use --list to see the options)")
        exp = cfg.experiment(args.experiment)
        run_experiment(
            cfg,
            exp,
            seed=cfg.seed if args.seed is None else args.seed,
            device=get_device(args.device),
            synthetic=args.synthetic,
            epochs_override=args.epochs,
            pretrained=not args.no_pretrained,
            deterministic=not args.no_deterministic,
            plots=not args.no_plots,
            num_workers=args.num_workers,
        )
    except BrainTumorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
