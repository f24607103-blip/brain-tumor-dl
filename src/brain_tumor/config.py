"""Configuration management.

All experiment hyper-parameters live in ``configs/default.yaml`` (copied from the
values hard-coded in the original notebooks). Filesystem locations can be changed
without editing any file via environment variables (see ``.env.example``):

========================  ==============================================
``BTDL_DATA_DIR``          raw ``.mat`` files, split CSVs, cached ``.npz``
``BTDL_MODELS_DIR``        model checkpoints (``*.pt``)
``BTDL_RESULTS_DIR``       metrics CSV/JSON files and plots
========================  ==============================================
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .constants import DEFAULT_SEED, IMG_SIZE
from .exceptions import ConfigError

#: Repository root (``.../brain-tumor-dl``), resolved from this file's location.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"

ENV_DATA_DIR = "BTDL_DATA_DIR"
ENV_MODELS_DIR = "BTDL_MODELS_DIR"
ENV_RESULTS_DIR = "BTDL_RESULTS_DIR"

_VALID_TASKS = ("classification", "segmentation")
_VALID_SCHEDULERS = ("none", "cosine")
_VALID_LOSSES = ("ce", "bce_dice", "bce_focal_tversky")


def load_dotenv(path: str | os.PathLike = ".env", override: bool = False) -> dict[str, str]:
    """Load ``KEY=VALUE`` lines from a ``.env`` file into ``os.environ``.

    A deliberately tiny parser (no extra dependency): blank lines and ``#`` comments
    are skipped, surrounding quotes are stripped. Variables already present in the
    environment win unless ``override`` is true. Returns the variables that were set.
    A missing file is not an error.
    """
    env_path = Path(path)
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and (override or key not in os.environ):
            os.environ[key] = value
            loaded[key] = value
    return loaded


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem locations. Relative paths are resolved against the repository root."""

    data_dir: Path
    models_dir: Path
    results_dir: Path


@dataclass(frozen=True)
class DataConfig:
    """Dataset preprocessing and split settings (mirrors the data-pipeline notebook)."""

    img_size: int = IMG_SIZE
    test_size: float = 0.15
    val_size: float = 0.15
    split_seed: int = DEFAULT_SEED
    num_workers: int = 2


@dataclass(frozen=True)
class PhaseConfig:
    """One optimisation phase (e.g. 'train the head only', then 'fine-tune everything')."""

    name: str
    epochs: int
    lr: float
    checkpoint: str
    weight_decay: float = 1e-4
    #: Early-stopping patience in epochs. ``None`` means "never stop early".
    patience: int | None = None
    #: Freeze the pretrained backbone/encoder during this phase.
    freeze_backbone: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    """A complete training recipe for one model."""

    name: str
    model: str
    task: str
    phases: tuple[PhaseConfig, ...]
    batch_size: int = 32
    scheduler: str = "none"
    grad_clip: float | None = None
    class_weights: bool = False
    loss: str = "ce"
    #: Name of the CSV row written to the results table.
    display_name: str = ""
    #: Notebook that holds the original run of this experiment.
    notebook: str = ""

    @property
    def final_checkpoint(self) -> str:
        """Checkpoint name of the last phase (the one to evaluate/serve)."""
        return self.phases[-1].checkpoint


@dataclass(frozen=True)
class Config:
    """Top-level configuration object."""

    seed: int
    paths: PathsConfig
    data: DataConfig
    experiments: dict[str, ExperimentConfig] = field(default_factory=dict)

    def experiment(self, name: str) -> ExperimentConfig:
        """Return the named experiment or raise :class:`ConfigError` listing valid names."""
        try:
            return self.experiments[name]
        except KeyError:
            valid = ", ".join(sorted(self.experiments)) or "(none defined)"
            raise ConfigError(f"Unknown experiment '{name}'. Available experiments: {valid}") from None


def _resolve_path(value: str | os.PathLike, env_var: str) -> Path:
    """Environment variable beats the YAML value; relative paths are repo-relative."""
    raw = os.environ.get(env_var) or str(value)
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"Missing required key '{key}' in {where}")
    return mapping[key]


def _parse_phase(raw: dict[str, Any], exp_name: str) -> PhaseConfig:
    where = f"experiment '{exp_name}' phase"
    try:
        phase = PhaseConfig(
            name=str(raw.get("name", "train")),
            epochs=int(_require(raw, "epochs", where)),
            lr=float(_require(raw, "lr", where)),
            checkpoint=str(_require(raw, "checkpoint", where)),
            weight_decay=float(raw.get("weight_decay", 1e-4)),
            patience=None if raw.get("patience") is None else int(raw["patience"]),
            freeze_backbone=bool(raw.get("freeze_backbone", False)),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid value in {where}: {exc}") from exc
    if phase.epochs < 1:
        raise ConfigError(f"{where}: 'epochs' must be >= 1 (got {phase.epochs})")
    if phase.lr <= 0:
        raise ConfigError(f"{where}: 'lr' must be > 0 (got {phase.lr})")
    return phase


def _parse_experiment(name: str, raw: dict[str, Any]) -> ExperimentConfig:
    where = f"experiment '{name}'"
    phases_raw = _require(raw, "phases", where)
    if not isinstance(phases_raw, list) or not phases_raw:
        raise ConfigError(f"{where}: 'phases' must be a non-empty list")
    task = str(_require(raw, "task", where))
    scheduler = str(raw.get("scheduler", "none"))
    loss = str(raw.get("loss", "ce"))
    if task not in _VALID_TASKS:
        raise ConfigError(f"{where}: 'task' must be one of {_VALID_TASKS} (got '{task}')")
    if scheduler not in _VALID_SCHEDULERS:
        raise ConfigError(f"{where}: 'scheduler' must be one of {_VALID_SCHEDULERS} (got '{scheduler}')")
    if loss not in _VALID_LOSSES:
        raise ConfigError(f"{where}: 'loss' must be one of {_VALID_LOSSES} (got '{loss}')")
    grad_clip = raw.get("grad_clip")
    return ExperimentConfig(
        name=name,
        model=str(_require(raw, "model", where)),
        task=task,
        phases=tuple(_parse_phase(p, name) for p in phases_raw),
        batch_size=int(raw.get("batch_size", 32)),
        scheduler=scheduler,
        grad_clip=None if grad_clip is None else float(grad_clip),
        class_weights=bool(raw.get("class_weights", False)),
        loss=loss,
        display_name=str(raw.get("display_name", name)),
        notebook=str(raw.get("notebook", "")),
    )


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load and validate a YAML configuration file.

    Args:
        path: YAML file to load. Defaults to ``configs/default.yaml``.

    Raises:
        ConfigError: if the file is missing, is not valid YAML, or fails validation.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        raise ConfigError(f"Config file not found: {cfg_path}")
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file {cfg_path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Config file {cfg_path} must contain a YAML mapping at the top level")

    paths_raw = raw.get("paths", {}) or {}
    paths = PathsConfig(
        data_dir=_resolve_path(paths_raw.get("data_dir", "data"), ENV_DATA_DIR),
        models_dir=_resolve_path(paths_raw.get("models_dir", "models"), ENV_MODELS_DIR),
        results_dir=_resolve_path(paths_raw.get("results_dir", "results"), ENV_RESULTS_DIR),
    )

    data_raw = raw.get("data", {}) or {}
    try:
        data = DataConfig(
            img_size=int(data_raw.get("img_size", IMG_SIZE)),
            test_size=float(data_raw.get("test_size", 0.15)),
            val_size=float(data_raw.get("val_size", 0.15)),
            split_seed=int(data_raw.get("split_seed", DEFAULT_SEED)),
            num_workers=int(data_raw.get("num_workers", 2)),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid value in 'data' section: {exc}") from exc
    if not (0 < data.test_size < 1 and 0 < data.val_size < 1 and data.test_size + data.val_size < 1):
        raise ConfigError("'data.test_size' and 'data.val_size' must be in (0, 1) and sum to < 1")

    experiments_raw = raw.get("experiments", {}) or {}
    if not isinstance(experiments_raw, dict):
        raise ConfigError("'experiments' must be a mapping of name -> recipe")
    experiments = {name: _parse_experiment(name, body) for name, body in experiments_raw.items()}

    try:
        seed = int(raw.get("seed", DEFAULT_SEED))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"'seed' must be an integer: {exc}") from exc
    return Config(seed=seed, paths=paths, data=data, experiments=experiments)
