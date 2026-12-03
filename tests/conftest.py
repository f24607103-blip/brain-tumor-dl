"""Shared fixtures. Lets the tests run from a fresh clone without ``pip install -e .``."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))


@pytest.fixture(scope="session")
def synthetic_data():
    """Tiny synthetic stand-in dataset (random blobs, NOT MRI): 12 images per split."""
    from brain_tumor.data.synthetic import make_synthetic_data

    return make_synthetic_data(n_per_split=12, size=224, seed=0)


@pytest.fixture()
def rng():
    return np.random.default_rng(0)
