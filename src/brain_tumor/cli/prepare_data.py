"""Download the Figshare dataset, build the patient-level split and cache preprocessed arrays.

Examples::

    python scripts/prepare_data.py --download     # download + unzip + split + cache
    python scripts/prepare_data.py                # data already unpacked in <data_dir>/mats
"""

from __future__ import annotations

import argparse
import json
import sys

from ..data.dataset import cache_path, save_cache
from ..data.download import download_figshare, extract_archives
from ..data.split import build_cache_arrays, build_case_table, describe_splits, make_patient_split, save_splits
from ..exceptions import BrainTumorError
from .common import add_common_args, resolve_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument(
        "--download", action="store_true", help="download and unzip the dataset from Figshare first (~0.9 GB)"
    )
    parser.add_argument("--skip-cache", action="store_true", help="only write the split CSVs, skip the .npz cache")
    args = parser.parse_args(argv)

    try:
        cfg = resolve_config(args)
        data_dir = cfg.paths.data_dir
        raw_dir, mats_dir = data_dir / "raw", data_dir / "mats"

        if args.download:
            print(f"Downloading dataset to {raw_dir} ...")
            download_figshare(raw_dir)
            n = extract_archives(raw_dir, mats_dir)
            print(f"Extracted {n} .mat files into {mats_dir} (expected 3064)")

        print(f"Scanning cases in {mats_dir} ...")
        table = build_case_table(mats_dir)
        print(f"Cases: {len(table)} | patients: {table.pid.nunique()}")
        print(table["class"].value_counts().to_string())

        splits = make_patient_split(table, cfg.data.test_size, cfg.data.val_size, cfg.data.split_seed)
        print("\nPatient-level split (no patient appears in more than one subset):")
        print(describe_splits(splits))
        save_splits(splits, data_dir)
        summary = {
            name: {
                "images": int(len(d)),
                "patients": int(d.pid.nunique()),
                "classes": d["class"].value_counts().to_dict(),
            }
            for name, d in splits.items()
        }
        (data_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote train.csv / val.csv / test.csv and split_summary.json to {data_dir}")

        if not args.skip_cache:
            print(f"\nPreprocessing to {cfg.data.img_size}x{cfg.data.img_size} (takes a few minutes) ...")
            arrays = {name: build_cache_arrays(d, cfg.data.img_size) for name, d in splits.items()}
            out = save_cache(cache_path(data_dir, cfg.data.img_size), arrays)
            print(f"Cached preprocessed data to {out}")
    except BrainTumorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
