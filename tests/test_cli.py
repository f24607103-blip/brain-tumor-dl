import json

import pytest

from brain_tumor.cli import evaluate, prepare_data, train
from helpers import make_fake_dataset


def common(tmp_path):
    return [
        "--data-dir",
        str(tmp_path / "d"),
        "--models-dir",
        str(tmp_path / "m"),
        "--results-dir",
        str(tmp_path / "r"),
    ]


def test_prepare_data_end_to_end_on_fake_mats(tmp_path, capsys):
    make_fake_dataset(tmp_path / "d" / "mats", n_patients=20, slices_per_patient=3, size=48)
    assert prepare_data.main(common(tmp_path)) == 0
    d = tmp_path / "d"
    assert all(
        (d / f).is_file() for f in ("train.csv", "val.csv", "test.csv", "split_summary.json", "preprocessed_224.npz")
    )
    summary = json.loads((d / "split_summary.json").read_text())
    assert sum(v["images"] for v in summary.values()) == 60
    assert "no patient appears" in capsys.readouterr().out.lower()
    # the real cache it wrote can be trained on with the real (non-synthetic) code path
    assert (
        train.main(
            [
                "-e",
                "custom_cnn",
                "--epochs",
                "1",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--no-plots",
                *common(tmp_path),
            ]
        )
        == 0
    )
    assert (tmp_path / "m" / "custom_cnn.pt").is_file()
    assert not (tmp_path / "r" / "results.csv").exists()  # --epochs override is never recorded


def test_prepare_data_without_data_gives_actionable_error(tmp_path, capsys):
    assert prepare_data.main(common(tmp_path)) == 2
    assert "No .mat files" in capsys.readouterr().err


def test_train_list_and_unknown_experiment(tmp_path, capsys):
    assert train.main(["--list", *common(tmp_path)]) == 0
    assert "resnet50" in capsys.readouterr().out
    assert train.main(["-e", "nope", *common(tmp_path)]) == 2
    assert "Available experiments" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # argparse: --experiment missing
        train.main(common(tmp_path))


def test_train_missing_dataset_message(tmp_path, capsys):
    assert train.main(["-e", "custom_cnn", "--num-workers", "0", *common(tmp_path)]) == 2
    assert "prepare_data.py" in capsys.readouterr().err


def test_synthetic_run_trains_evaluates_and_is_not_recorded(tmp_path, capsys):
    args = ["--synthetic", "--num-workers", "0", "--device", "cpu", *common(tmp_path)]
    assert train.main(["-e", "custom_cnn", "--epochs", "1", "--no-plots", *args]) == 0
    assert (tmp_path / "m" / "custom_cnn.pt").is_file()
    assert not (tmp_path / "r" / "results.csv").exists()
    payload = json.loads((tmp_path / "r" / "custom_cnn" / "metrics.json").read_text())
    assert payload["synthetic_data"] is True and payload["epochs_overridden"] is True

    assert evaluate.main(["-e", "custom_cnn", "--gradcam", *args]) == 0
    out = json.loads((tmp_path / "r" / "eval" / "custom_cnn_test.json").read_text())
    assert out["synthetic_data"] is True and "gradcam" in out
    assert {"correct_only", "all_predictions"} <= set(next(iter(out["gradcam"]["layers"].values())))


def test_evaluate_missing_checkpoint_and_mismatch(tmp_path, capsys):
    args = ["--synthetic", "--num-workers", "0", "--device", "cpu", *common(tmp_path)]
    assert evaluate.main(["-e", "resnet50", *args]) == 2
    assert "Checkpoint not found" in capsys.readouterr().err
    # a CNN checkpoint offered for a hybrid experiment must be refused, not silently loaded
    train.main(["-e", "custom_cnn", "--epochs", "1", "--no-plots", *args])
    capsys.readouterr()
    rc = evaluate.main(["-e", "cnn_ann_hybrid", "--checkpoint", str(tmp_path / "m" / "custom_cnn.pt"), *args])
    assert rc == 2 and "does not match" in capsys.readouterr().err


def test_gradcam_flag_rejected_for_ann(tmp_path, capsys):
    args = ["--synthetic", "--num-workers", "0", "--device", "cpu", *common(tmp_path)]
    train.main(["-e", "ann_baseline", "--epochs", "1", "--no-plots", *args])
    capsys.readouterr()
    assert evaluate.main(["-e", "ann_baseline", "--gradcam", *args]) == 2
    assert "no convolutional layers" in capsys.readouterr().err
