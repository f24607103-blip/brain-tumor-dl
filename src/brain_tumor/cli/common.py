"""Helpers shared by the command-line tools."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from ..config import Config, load_config, load_dotenv
from ..data.dataset import cache_path, load_cache
from ..data.synthetic import make_synthetic_data


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Options understood by every tool."""
    parser.add_argument("--config", type=Path, default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--data-dir", type=Path, default=None, help="override paths.data_dir (or BTDL_DATA_DIR)")
    parser.add_argument("--models-dir", type=Path, default=None, help="override paths.models_dir (or BTDL_MODELS_DIR)")
    parser.add_argument(
        "--results-dir", type=Path, default=None, help="override paths.results_dir (or BTDL_RESULTS_DIR)"
    )


def resolve_config(args: argparse.Namespace) -> Config:
    """Load ``.env`` (if present), the YAML config, then apply command-line path overrides."""
    load_dotenv(".env")
    cfg = load_config(args.config)
    paths = cfg.paths
    paths = dataclasses.replace(
        paths,
        data_dir=args.data_dir.resolve() if args.data_dir else paths.data_dir,
        models_dir=args.models_dir.resolve() if args.models_dir else paths.models_dir,
        results_dir=args.results_dir.resolve() if args.results_dir else paths.results_dir,
    )
    return dataclasses.replace(cfg, paths=paths)


def load_data(cfg: Config, synthetic: bool):
    """Load the real cached dataset, or tiny synthetic data when ``synthetic`` is true."""
    if synthetic:
        banner(
            "SYNTHETIC DATA: random blobs, NOT MRI. For smoke-testing code paths only; "
            "results are meaningless and will not be recorded."
        )
        return make_synthetic_data(n_per_split=12, size=cfg.data.img_size, seed=cfg.seed)
    return load_cache(cache_path(cfg.paths.data_dir, cfg.data.img_size))


def banner(message: str) -> None:
    """Print a visible warning line to stderr."""
    print(f"\n*** {message}\n", file=sys.stderr)
