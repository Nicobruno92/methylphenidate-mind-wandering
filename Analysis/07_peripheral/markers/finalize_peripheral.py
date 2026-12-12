"""
finalize_peripheral.py
======================
Merges pseudo-BIDS feature TSVs produced by feature_extraction.py into
combined files used by downstream analysis scripts.

Expected inputs (pseudo-BIDS):
    data/features/sub-XX/ses-Y/peripheral/
      sub-XX_ses-Y_task-T_desc-aggregated_features.tsv
      sub-XX_ses-Y_task-T_desc-timeseries_features.tsv

Outputs:
    data/features/peripheral/features_aggregated.csv
    data/features/peripheral/features_timeseries.csv

Usage
-----
python finalize_peripheral.py [--features_root data/features]
"""

import argparse
import os
import glob
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge pseudo-BIDS peripheral feature TSVs.")
    p.add_argument(
        "--features_root",
        default=os.path.join(project_root, "data", "features"),
        help="Root of pseudo-BIDS features tree. Default: data/features",
    )
    p.add_argument(
        "--output_dir",
        default=None,
        help="Directory for merged CSVs. Default: <features_root>/peripheral",
    )
    p.add_argument(
        "--skip_timeseries", action="store_true",
        help="Skip merging timeseries features (very large files).",
    )
    return p.parse_args()


def merge_tsvs(pattern: str, out_path: str, label: str) -> int:
    """Concatenate all TSVs matching *pattern* and write a combined CSV."""
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"  [WARN] No files matching {pattern}")
        return 0

    dfs = []
    for f in files:
        df = pd.read_csv(f, sep="\t")
        dfs.append(df)
        print(f"  {os.path.relpath(f)}: {len(df):,} rows")

    combined = pd.concat(dfs, ignore_index=True)
    combined.to_csv(out_path, index=False)
    print(f"  → {label}: {len(combined):,} rows × {len(combined.columns)} cols → {out_path}")
    return len(combined)


def main() -> None:
    args = parse_args()
    features_root = args.features_root
    output_dir = args.output_dir or os.path.join(features_root, "peripheral")
    os.makedirs(output_dir, exist_ok=True)

    print("=== Finalize peripheral features ===")
    print(f"Features root : {features_root}")
    print(f"Output dir    : {output_dir}")

    bids_glob = os.path.join(features_root, "sub-*", "ses-*", "peripheral")

    # Aggregated features
    agg_pattern = os.path.join(bids_glob, "*_desc-aggregated_features.tsv")
    agg_out     = os.path.join(output_dir, "features_aggregated.csv")
    n_agg = merge_tsvs(agg_pattern, agg_out, "features_aggregated.csv")

    # Timeseries features
    if not args.skip_timeseries:
        ts_pattern = os.path.join(bids_glob, "*_desc-timeseries_features.tsv")
        ts_out     = os.path.join(output_dir, "features_timeseries.csv")
        merge_tsvs(ts_pattern, ts_out, "features_timeseries.csv")
    else:
        print("  [SKIP] features_timeseries merge (--skip_timeseries)")

    if n_agg == 0:
        print("\n[ERROR] No aggregated TSVs found — check that feature_extraction.py completed.")
        sys.exit(1)

    print("\n✅ Finalization complete.")


if __name__ == "__main__":
    main()
