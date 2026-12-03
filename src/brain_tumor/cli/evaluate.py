"""Evaluate a trained checkpoint on the validation or test split.

Examples::

    python scripts/evaluate.py --experiment resnet50
    python scripts/evaluate.py --experiment resnet50 --gradcam      # + Grad-CAM localisation report
    python scripts/evaluate.py --experiment unet --checkpoint models/unet_v1.pt --split val

The checkpoint defaults to ``<models_dir>/<final checkpoint of the experiment>.pt``. Loading is
strict: a checkpoint that does not match the architecture is refused instead of silently
running with random layers. Results are printed and written to ``<results_dir>/eval/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..config import Config, ExperimentConfig
from ..constants import CLASS_NAMES
from ..data.dataset import build_classification_loaders, build_segmentation_loaders
from ..data.preprocessing import to_model_input
from ..exceptions import BrainTumorError, ConfigError
from ..explain import GradCAM, bootstrap_ci, heatmap_metrics
from ..models import build_model, get_spec
from ..plots import plot_confusion_matrix
from ..training import SEGMENTATION_LOSSES, evaluate_classifier, evaluate_segmenter
from ..utils import checkpoint_path, get_device, load_checkpoint, seed_everything
from .common import add_common_args, load_data, resolve_config


def gradcam_report(model, exp: ExperimentConfig, data, split: str, device: torch.device, channels: int) -> dict:
    """Grad-CAM heat map vs. tumour mask localisation metrics (as in notebook 08 v2.1).

    For each target layer the heat maps are computed once, then summarised for the
    ``correct_only`` and ``all_predictions`` subsets with a fixed 0.5 threshold and with a
    per-image top-10 % (percentile 90) threshold. Pointing-game accuracy does not depend on the
    threshold. Bootstrap 95 % CIs and the chance-level baselines are included.
    """
    spec = get_spec(exp.model)
    layers = {"default (last conv block)": spec.gradcam_layer(model)}
    if exp.model == "resnet50":  # notebook 08 v2.1 also compared the earlier layer3
        layers = {"layer4 (last, 7x7)": model.net.layer4[-1], "layer3 (earlier, 14x14)": model.net.layer3[-1]}
    X, M, y = data[split]
    chance_pointing = float((M > 0).mean())
    report: dict = {"split": split, "n_images": int(len(X)), "chance_pointing_rate": chance_pointing, "layers": {}}
    model.eval()
    for layer_name, layer in layers.items():
        cams, preds = [], []
        with GradCAM(model, layer) as cam_fn:
            for i in range(len(X)):
                cam, _, pred = cam_fn(to_model_input(X[i], channels).unsqueeze(0).to(device))
                cams.append(cam[0].numpy())
                preds.append(int(pred.item()))
        preds_arr = np.array(preds)
        subsets = {"correct_only": np.where(preds_arr == y)[0], "all_predictions": np.arange(len(X))}
        layer_out: dict = {}
        for subset_name, idxs in subsets.items():
            hits = np.array([float(M[i][np.unravel_index(cams[i].argmax(), cams[i].shape)] > 0) for i in idxs])
            lo, hi = bootstrap_ci(hits)
            entry = {
                "n": int(len(idxs)),
                "pointing_game_accuracy": float(hits.mean()) if len(hits) else float("nan"),
                "pointing_ci95": [lo, hi],
            }
            for mode_name, kwargs in (
                ("fixed_0.5", {"mode": "fixed", "threshold": 0.5}),
                ("percentile_90", {"mode": "percentile", "percentile": 90}),
            ):
                vals = [heatmap_metrics(cams[i], M[i], **kwargs) for i in idxs]
                ious = np.array([v[0] for v in vals])
                chance = np.array([v[1] for v in vals])
                ilo, ihi = bootstrap_ci(ious)
                entry[mode_name] = {
                    "mean_iou": float(ious.mean()) if len(ious) else float("nan"),
                    "iou_ci95": [ilo, ihi],
                    "mean_chance_iou": float(chance.mean()) if len(chance) else float("nan"),
                    "mean_area_fraction": float(np.mean([v[3] for v in vals])) if vals else float("nan"),
                }
            layer_out[subset_name] = entry
        report["layers"][layer_name] = layer_out
    return report


def evaluate_experiment(
    cfg: Config,
    exp: ExperimentConfig,
    *,
    split: str,
    checkpoint: Path | None,
    device: torch.device,
    synthetic: bool = False,
    do_gradcam: bool = False,
    seed: int | None = None,
    num_workers: int | None = None,
) -> dict:
    """Load the checkpoint and evaluate it. Returns (and writes) the metrics."""
    if split not in ("val", "test"):
        raise ConfigError("--split must be 'val' or 'test'")
    spec = get_spec(exp.model)
    seed = cfg.seed if seed is None else seed
    seed_everything(seed)
    data = load_data(cfg, synthetic)
    workers = cfg.data.num_workers if num_workers is None else num_workers

    ckpt = checkpoint or checkpoint_path(cfg.paths.models_dir, exp.final_checkpoint)
    model = build_model(exp.model, pretrained=False)
    load_checkpoint(model, ckpt, device)
    model.to(device).eval()
    print(f"Loaded {ckpt}")

    out_dir = cfg.paths.results_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{exp.name}_{split}"
    if exp.task == "segmentation":
        loaders = build_segmentation_loaders(data, spec.input_channels, exp.batch_size, workers, seed)
        metrics = evaluate_segmenter(model, loaders[split], SEGMENTATION_LOSSES[exp.loss], device)
        print(f"{split.upper()} | " + " | ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
        result = {"experiment": exp.name, "split": split, "checkpoint": str(ckpt), "metrics": metrics}
    else:
        loaders = build_classification_loaders(data, spec.input_channels, exp.batch_size, workers, seed)
        ev = evaluate_classifier(
            model,
            loaders[split],
            device,
            CLASS_NAMES,
            latency_input_shape=(1, spec.input_channels, cfg.data.img_size, cfg.data.img_size),
        )
        print(ev["report"])
        print(f"{split.upper()} | " + " | ".join(f"{k} {v:.3f}" for k, v in ev["metrics"].items()))
        plot_confusion_matrix(
            ev["confusion_matrix"],
            CLASS_NAMES,
            out_dir / f"{tag}_confusion_matrix.png",
            f"{exp.display_name} ({split})",
        )
        result = {
            "experiment": exp.name,
            "split": split,
            "checkpoint": str(ckpt),
            "metrics": ev["metrics"],
            "confusion_matrix": ev["confusion_matrix"].tolist(),
        }
        if do_gradcam:
            if spec.gradcam_layer is None:
                raise ConfigError(f"Model '{exp.model}' has no convolutional layers, so Grad-CAM is not available")
            result["gradcam"] = gradcam_report(model, exp, data, split, device, spec.input_channels)
            print("Grad-CAM localisation report:\n" + json.dumps(result["gradcam"], indent=2))
    result["synthetic_data"] = synthetic
    (out_dir / f"{tag}.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    print(f"Wrote {out_dir / (tag + '.json')}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--experiment", "-e", required=True, help="experiment name from the config")
    parser.add_argument(
        "--checkpoint", type=Path, default=None, help="checkpoint file (default: models_dir/<experiment>.pt)"
    )
    parser.add_argument(
        "--split", default="test", choices=["val", "test"], help="which split to evaluate (default: test)"
    )
    parser.add_argument(
        "--gradcam",
        action="store_true",
        help="also compute Grad-CAM localisation metrics (classifiers with conv layers)",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true", help="SMOKE TEST ONLY: evaluate on synthetic data")
    args = parser.parse_args(argv)
    try:
        cfg = resolve_config(args)
        evaluate_experiment(
            cfg,
            cfg.experiment(args.experiment),
            split=args.split,
            checkpoint=args.checkpoint,
            device=get_device(args.device),
            synthetic=args.synthetic,
            do_gradcam=args.gradcam,
            seed=args.seed,
            num_workers=args.num_workers,
        )
    except BrainTumorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
