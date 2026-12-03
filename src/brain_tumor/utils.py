"""Reproducibility, device selection and checkpoint helpers."""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .exceptions import CheckpointMismatchError, CheckpointNotFoundError


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all CUDA devices).

    Args:
        seed: the random seed.
        deterministic: also ask PyTorch/cuDNN for deterministic kernels. This can be
            slower on GPU. ``warn_only=True`` means operations without a deterministic
            implementation emit a warning instead of raising.

    Note:
        Identical seeds give identical results on the *same* hardware and library
        versions. Bit-exact reproduction across different GPUs/PyTorch builds is not
        guaranteed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """``DataLoader`` ``worker_init_fn``: derive NumPy/``random`` seeds from PyTorch's."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """A seeded ``torch.Generator`` for reproducible ``DataLoader`` shuffling."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def get_device(prefer: str | None = None) -> torch.device:
    """Return CUDA when available (or the explicitly preferred device), else CPU."""
    if prefer:
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: nn.Module) -> float:
    """Number of parameters in millions (counts each tensor once, as the notebooks did)."""
    return sum(p.numel() for p in model.parameters()) / 1e6


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def checkpoint_path(models_dir: str | os.PathLike, name: str) -> Path:
    """Path of ``<models_dir>/<name>.pt``."""
    return Path(models_dir) / f"{name}.pt"


def find_checkpoint(search_dirs: Iterable[str | os.PathLike], candidates: Iterable[str]) -> Path:
    """Return the first existing ``<dir>/<candidate>`` over ``search_dirs`` x ``candidates``.

    Raises:
        CheckpointNotFoundError: listing every location that was tried.
    """
    tried: list[Path] = []
    dirs = [Path(d) for d in search_dirs]
    names = list(candidates)
    for directory in dirs:
        for name in names:
            path = directory / name
            tried.append(path)
            if path.is_file():
                return path
    listing = "\n  ".join(str(p) for p in tried)
    raise CheckpointNotFoundError(f"No checkpoint found. Looked in:\n  {listing}")


def save_checkpoint(
    model: nn.Module,
    path: str | os.PathLike,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save ``model.state_dict()`` to ``path`` (plain state dict, notebook-compatible).

    If ``metadata`` is given it is written next to the weights as ``<name>.json``
    (seed, hyper-parameters, best validation score, library versions, ...). The
    ``.pt`` file itself stays a bare ``state_dict`` so that checkpoints produced by the
    original notebooks and by this package are interchangeable.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    if metadata is not None:
        out.with_suffix(".json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return out


def load_checkpoint(
    model: nn.Module,
    path: str | os.PathLike,
    device: torch.device | str = "cpu",
    ignore_unexpected_prefixes: tuple[str, ...] = ("head.",),
) -> nn.Module:
    """Load weights into ``model``, refusing silent partial loads.

    The original notebooks/app loaded with ``strict=False``, which silently skips keys
    that do not match, so a mismatched architecture ran with randomly initialised
    layers and gave meaningless output without any error. This function still allows
    the harmless duplicate ``head.*`` alias keys written by the transfer-learning
    notebook (present or absent), but **any other missing or unexpected key raises**.

    Raises:
        CheckpointNotFoundError: the file does not exist.
        CheckpointMismatchError: the file cannot be read, or its keys do not fit the model.
    """
    ckpt = Path(path)
    if not ckpt.is_file():
        raise CheckpointNotFoundError(f"Checkpoint not found: {ckpt}")
    try:
        # weights_only=True refuses to unpickle arbitrary Python objects.
        state = torch.load(ckpt, map_location=device, weights_only=True)
    except Exception as exc:  # corrupt/truncated file, wrong format, ...
        raise CheckpointMismatchError(f"Could not read checkpoint {ckpt}: {exc}") from exc
    if isinstance(state, dict):
        for wrapper_key in ("state_dict", "model_state_dict"):
            if wrapper_key in state and isinstance(state[wrapper_key], dict):
                state = state[wrapper_key]
                break
    if not isinstance(state, dict):
        raise CheckpointMismatchError(f"Checkpoint {ckpt} does not contain a state dict")

    missing, unexpected = model.load_state_dict(state, strict=False)
    # Keys the model itself declares as pure aliases of other parameters are harmless either way.
    aliases = tuple(getattr(model, "ALIAS_STATE_PREFIXES", ()))
    if aliases:
        missing = [k for k in missing if not k.startswith(aliases)]
    real_unexpected = [k for k in unexpected if not k.startswith(ignore_unexpected_prefixes + aliases)]
    if missing or real_unexpected:

        def _fmt(keys: list[str]) -> str:
            shown = ", ".join(keys[:5])
            return shown + (f", ... (+{len(keys) - 5} more)" if len(keys) > 5 else "")

        parts = []
        if missing:
            parts.append(f"missing keys: {_fmt(missing)}")
        if real_unexpected:
            parts.append(f"unexpected keys: {_fmt(real_unexpected)}")
        raise CheckpointMismatchError(
            f"Checkpoint {ckpt.name} does not match {type(model).__name__} ({'; '.join(parts)}). "
            "It was probably trained with a different architecture."
        )
    return model
