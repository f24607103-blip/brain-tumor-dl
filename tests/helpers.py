"""Test helpers: write fake Figshare-style ``.mat`` (HDF5) case files."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np


def write_fake_mat(path: Path, pid: str, label: int, size: int = 64, seed: int = 0) -> Path:
    """Create a ``.mat`` file with the same ``cjdata`` layout as the real dataset."""
    rng = np.random.default_rng(seed)
    image = rng.normal(500, 100, (size, size)).astype(np.float32)
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[size // 4 : size // 2, size // 4 : size // 2] = 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        g = f.create_group("cjdata")
        g["image"] = image.T  # MATLAB stores column-major; read_case transposes back
        g["tumorMask"] = mask.T
        g["label"] = np.array([[label]], dtype=np.float64)
        g["PID"] = np.array([[ord(c)] for c in pid], dtype=np.uint16)
    return path


def make_fake_dataset(root: Path, n_patients: int = 20, slices_per_patient: int = 3, size: int = 64) -> Path:
    """``n_patients`` patients x ``slices_per_patient`` slices; labels cycle through 1, 2, 3."""
    k = 0
    for p in range(n_patients):
        for _ in range(slices_per_patient):
            k += 1
            write_fake_mat(root / f"{k}.mat", pid=f"P{p:04d}", label=(p % 3) + 1, size=size, seed=k)
    return root
