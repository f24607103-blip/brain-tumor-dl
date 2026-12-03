import textwrap

import pytest

from brain_tumor.config import DEFAULT_CONFIG_PATH, REPO_ROOT, load_config, load_dotenv
from brain_tumor.exceptions import ConfigError
from brain_tumor.models import MODEL_REGISTRY


def write(tmp_path, body):
    p = tmp_path / "c.yaml"
    p.write_text(textwrap.dedent(body), encoding="utf-8")
    return p


def test_default_config_is_valid_and_consistent_with_registry():
    cfg = load_config()
    assert cfg.seed == 42 and cfg.data.img_size == 224
    assert (cfg.data.test_size, cfg.data.val_size) == (0.15, 0.15)
    for name, exp in cfg.experiments.items():
        assert exp.model in MODEL_REGISTRY, name
        assert MODEL_REGISTRY[exp.model].task == exp.task, name
        assert exp.final_checkpoint


def test_default_config_matches_notebook_hyperparameters():
    """Guards against accidental edits: values below were read from the notebooks."""
    e = load_config().experiments
    assert [(p.epochs, p.lr, p.patience) for p in e["resnet50"].phases] == [(5, 1e-3, 5), (20, 1e-4, 7)]
    assert e["resnet50"].phases[0].freeze_backbone and e["resnet50"].class_weights
    assert e["resnet50"].scheduler == "cosine" and e["resnet50"].grad_clip == 1.0
    assert e["custom_cnn"].scheduler == "none" and e["custom_cnn"].grad_clip is None
    assert (e["ann_baseline"].phases[0].epochs, e["ann_baseline"].phases[0].patience) == (30, 7)
    assert e["unet_resnet34"].loss == "bce_focal_tversky" and e["unet"].loss == "bce_dice"
    assert e["cnn_ann_hybrid"].phases[0].lr == 3e-4 and e["cnn_ann_hybrid"].phases[0].patience == 30


def test_env_var_overrides_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("BTDL_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("BTDL_MODELS_DIR", str(tmp_path / "m"))
    cfg = load_config()
    assert cfg.paths.data_dir == tmp_path / "d" and cfg.paths.models_dir == tmp_path / "m"


def test_relative_paths_resolve_against_repo_root(monkeypatch):
    for v in ("BTDL_DATA_DIR", "BTDL_MODELS_DIR", "BTDL_RESULTS_DIR"):
        monkeypatch.delenv(v, raising=False)
    assert load_config().paths.models_dir == (REPO_ROOT / "models").resolve()


@pytest.mark.parametrize(
    "body, match",
    [
        ("seed: 1\nexperiments: {a: {model: x, task: bogus, phases: [{epochs: 1, lr: 0.1, checkpoint: c}]}}", "task"),
        ("experiments: {a: {model: x, task: classification, phases: []}}", "phases"),
        ("experiments: {a: {model: x, task: classification, phases: [{epochs: 0, lr: 0.1, checkpoint: c}]}}", "epochs"),
        ("experiments: {a: {model: x, task: classification, phases: [{epochs: 1, lr: -1, checkpoint: c}]}}", "lr"),
        ("experiments: {a: {model: x, task: classification, phases: [{epochs: 1, checkpoint: c}]}}", "lr"),
        (
            "experiments: {a: {model: x, task: classification, scheduler: warp, phases: [{epochs: 1, lr: 1, checkpoint: c}]}}",
            "scheduler",
        ),
        ("data: {test_size: 0.7, val_size: 0.5}", "sum"),
        ("seed: abc", "seed"),
        ("- just\n- a list", "mapping"),
    ],
)
def test_invalid_configs_raise_clear_errors(tmp_path, body, match):
    with pytest.raises(ConfigError, match=match):
        load_config(write(tmp_path, body))


def test_missing_and_malformed_files(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(write(tmp_path, "a: [unclosed"))


def test_unknown_experiment_lists_options():
    with pytest.raises(ConfigError, match="Available experiments"):
        load_config().experiment("nope")


def test_dotenv_loader(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("# comment\nBTDL_TEST_A=hello\nBTDL_TEST_B='quoted value'\n\nbadline\n")
    monkeypatch.delenv("BTDL_TEST_A", raising=False)
    monkeypatch.delenv("BTDL_TEST_B", raising=False)
    monkeypatch.setenv("BTDL_TEST_C", "keep")
    loaded = load_dotenv(env)
    assert loaded == {"BTDL_TEST_A": "hello", "BTDL_TEST_B": "quoted value"}
    (tmp_path / "e2").write_text("BTDL_TEST_C=overwritten\n")
    assert load_dotenv(tmp_path / "e2") == {}  # existing env wins
    assert load_dotenv(tmp_path / "missing") == {}
    import os

    for k in ("BTDL_TEST_A", "BTDL_TEST_B"):
        os.environ.pop(k, None)


def test_default_config_path_exists():
    assert DEFAULT_CONFIG_PATH.is_file()
