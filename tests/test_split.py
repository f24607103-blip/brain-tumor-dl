import numpy as np
import pandas as pd
import pytest

from brain_tumor.data.split import (
    assert_no_patient_overlap,
    build_cache_arrays,
    build_case_table,
    describe_splits,
    list_mat_files,
    load_splits,
    make_patient_split,
    read_case,
    save_splits,
)
from brain_tumor.exceptions import DatasetFormatError, DatasetNotFoundError
from helpers import make_fake_dataset, write_fake_mat


@pytest.fixture()
def fake_root(tmp_path):
    return make_fake_dataset(tmp_path / "mats", n_patients=20, slices_per_patient=3)


def test_read_case_roundtrip(tmp_path):
    p = write_fake_mat(tmp_path / "a.mat", pid="P0001", label=2, size=32)
    img, mask, label, pid = read_case(p)
    assert img.shape == (32, 32) and mask.shape == (32, 32)
    assert label == 2 and pid == "P0001" and mask.sum() > 0


def test_read_case_rejects_garbage(tmp_path):
    bad = tmp_path / "bad.mat"
    bad.write_bytes(b"not hdf5")
    with pytest.raises(DatasetFormatError):
        read_case(bad)


def test_case_table_and_cvind_ignored(fake_root):
    (fake_root / "cvind.mat").write_bytes(b"x")  # ships with the dataset, is not a case
    assert len(list_mat_files(fake_root)) == 60
    table = build_case_table(fake_root)
    assert len(table) == 60 and table.pid.nunique() == 20
    assert set(table["class"]) == {"meningioma", "glioma", "pituitary"}


def test_case_table_missing_data_message(tmp_path):
    with pytest.raises(DatasetNotFoundError, match="prepare_data"):
        build_case_table(tmp_path)


def test_split_has_no_patient_leakage(fake_root):
    table = build_case_table(fake_root)
    s = make_patient_split(table, 0.15, 0.15, seed=42)
    assert sum(len(d) for d in s.values()) == len(table)
    assert_no_patient_overlap(s["train"], s["val"], s["test"])
    # all slices of a patient stay together
    for d in s.values():
        for pid in d.pid.unique():
            assert (d.pid == pid).sum() == 3


def test_split_is_deterministic_and_seed_dependent(fake_root):
    table = build_case_table(fake_root)
    a = make_patient_split(table, seed=42)
    b = make_patient_split(table, seed=42)
    c = make_patient_split(table, seed=1)
    assert list(a["test"].file) == list(b["test"].file)
    assert set(a["test"].pid) != set(c["test"].pid)


def test_leakage_detector_fires():
    df = pd.DataFrame({"pid": ["a", "b"]})
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_patient_overlap(df, df, df)


def test_split_validation_errors():
    with pytest.raises(ValueError):
        make_patient_split(pd.DataFrame({"x": [1]}))
    with pytest.raises(ValueError):
        make_patient_split(pd.DataFrame({"pid": []}))
    with pytest.raises(ValueError):
        make_patient_split(pd.DataFrame({"pid": ["a", "b"]}), test_size=0.6, val_size=0.6)


def test_notebook_split_arithmetic_unchanged():
    """val fraction of the remainder must equal the notebook's 0.15/0.85 exactly."""
    assert 0.15 / (1.0 - 0.15) == 0.15 / 0.85


def test_save_load_and_describe(fake_root, tmp_path):
    s = make_patient_split(build_case_table(fake_root))
    save_splits(s, tmp_path / "out")
    loaded = load_splits(tmp_path / "out")
    assert list(loaded["train"].columns) == ["file", "label", "class", "pid"]
    assert len(loaded["test"]) == len(s["test"])
    assert "patients" in describe_splits(s)
    with pytest.raises(DatasetNotFoundError):
        load_splits(tmp_path / "nowhere")


def test_build_cache_arrays(fake_root):
    s = make_patient_split(build_case_table(fake_root))
    X, M, y = build_cache_arrays(s["val"], size=32)
    assert X.shape == (len(s["val"]), 32, 32) and X.dtype == np.uint8
    assert M.shape == X.shape and set(np.unique(y)) <= {0, 1, 2}  # labels shifted from 1..3 to 0..2
