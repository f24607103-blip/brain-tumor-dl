"""Append-or-replace rows in a results CSV (the notebooks' ``results.csv`` behaviour)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def update_results_csv(path: str | Path, row: dict[str, Any], key: str = "model") -> pd.DataFrame:
    """Insert ``row`` into the CSV at ``path``, replacing any existing row with the same ``key``.

    The file (and its parent directory) is created if needed. Returns the updated table.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if path.is_file() and path.stat().st_size > 0:
        old = pd.read_csv(path)
        if key in old.columns:
            old = old[old[key] != row[key]]
        table = pd.concat([old, new], ignore_index=True)
    else:
        table = new
    table.to_csv(path, index=False)
    return table
