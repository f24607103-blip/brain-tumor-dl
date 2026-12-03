#!/usr/bin/env python
"""Thin wrapper so the tool runs from a fresh clone without `pip install`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain_tumor.cli.prepare_data import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
