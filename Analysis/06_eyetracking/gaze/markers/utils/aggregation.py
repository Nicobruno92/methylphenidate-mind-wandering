"""
Probe-level aggregation for evoked-epoch features.

Mirrors the EEG aggregate_probes pipeline:
  - For each probe, select the last N go trials (distance ≤ N-1).
  - Aggregate feature columns using trimmed mean (or mean/median).
  - Carry through probe-level metadata (ontask, confidence, depth, …).

The `distance` column in the evoked metadata encodes how many trials
separate each trial from the next probe (distance=0 is the trial
immediately before the probe).

Public API
----------
aggregate_by_probe   – main aggregation function
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.stats


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def _trimmean(series: pd.Series, trim_pct: float) -> float:
    vals = series.dropna().values
    if len(vals) == 0:
        return float("nan")
    prop = trim_pct / 100.0 / 2.0  # trim from each tail
    return float(scipy.stats.trim_mean(vals, prop))


def _aggregate_values(series: pd.Series, method: str, trim_pct: float) -> float:
    if method == "trimmean":
        return _trimmean(series, trim_pct)
    elif method == "mean":
        return float(series.mean())
    elif method == "median":
        return float(series.median())
    else:
        raise ValueError(f"Unknown aggregation method: {method!r}")


def _aggregate_sd(series: pd.Series) -> float:
    """
    Sample SD (ddof=1) of a per-probe trial group.  Returned as an auxiliary
    column alongside each feature so the per-probe dispersion is preserved
    and available as a covariate / for weighted downstream models.  NaN when
    fewer than 2 valid trials are available.
    """
    vals = series.dropna().values
    if len(vals) < 2:
        return float("nan")
    return float(np.std(vals, ddof=1))


# ---------------------------------------------------------------------------
# Probe metadata extractor
# ---------------------------------------------------------------------------

_PROBE_META_COLS = [
    "probe_id", "ontask", "content", "probe_response",
    "confidence", "confidence_label",
    "depth", "depth_label",
]


def _extract_probe_meta(row: pd.Series) -> dict:
    """Extract probe-level metadata from a single evoked metadata row."""
    meta = {}
    for col in _PROBE_META_COLS:
        if col in row.index:
            meta[col] = row[col]
    return meta


# ---------------------------------------------------------------------------
# Main aggregation
# ---------------------------------------------------------------------------

def aggregate_by_probe(
    evoked_features: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    """
    Aggregate evoked-epoch features into one row per probe.

    Selection logic
    ---------------
    1. Keep only go trials  (if filter_go_only=True).
    2. Keep only correct trials (if filter_correct_only=True).
    3. Select trials with distance < n_trials_before_probe.
    4. Skip probe if fewer than min_required_trials pass.
    5. Aggregate numeric feature columns using the configured method.

    Parameters
    ----------
    evoked_features : pd.DataFrame from feature_extraction.extract_all_features()
                      Must contain a 'distance' column and a 'probe_id' column.
    cfg             : full pipeline config dict

    Returns
    -------
    pd.DataFrame  — one row per probe.
    Columns: all probe-level metadata + aggregated feature columns.
    """
    agg_cfg = cfg.get("aggregation", {})
    n_trials       = agg_cfg.get("n_trials_before_probe", 5)
    min_trials     = agg_cfg.get("min_required_trials", 3)
    go_only        = agg_cfg.get("filter_go_only", True)
    correct_only   = agg_cfg.get("filter_correct_only", False)
    method         = agg_cfg.get("method", "trimmean")
    trim_pct       = agg_cfg.get("trimmean_percent", 20)
    # Per-trial quality rejection before aggregation (METHODS §2.0 deviation 4).
    # Epochs with tracking_ratio below min_tracking_ratio are dropped *before*
    # the min_required_trials check, so probes that survive only because of
    # low-quality epochs are correctly excluded (<3 valid epochs → drop probe).
    min_tracking_ratio = agg_cfg.get("min_tracking_ratio", 0.50)

    required_cols = {"probe_id", "distance"}
    missing = required_cols - set(evoked_features.columns)
    if missing:
        raise ValueError(
            f"evoked_features is missing required columns: {missing}. "
            "Make sure the evoked epochs have metadata with 'probe_id' and 'distance'."
        )

    df = evoked_features.copy()

    # Apply trial filters
    if go_only and "condition" in df.columns:
        df = df[df["condition"] == "go"]
    if correct_only and "accuracy" in df.columns:
        df = df[df["accuracy"] == "correct"]

    # Per-trial quality rejection: drop epochs whose tracking_ratio is below
    # min_tracking_ratio.  This happens before the distance window so that the
    # "last N trials" selection sees only clean epochs.
    n_total_before_qc = len(df)
    if "tracking_ratio" in df.columns and min_tracking_ratio > 0:
        df = df[df["tracking_ratio"] >= min_tracking_ratio]
    n_dropped_qc = n_total_before_qc - len(df)
    if n_dropped_qc > 0:
        warnings.warn(
            f"Dropped {n_dropped_qc} epochs with tracking_ratio < "
            f"{min_tracking_ratio} before probe aggregation.",
            UserWarning, stacklevel=2,
        )

    # Select by distance (0 = closest to probe, N-1 = N-th closest)
    df = df[df["distance"] < n_trials]

    # Identify feature columns (numeric, not metadata)
    meta_cols = set(_PROBE_META_COLS) | {
        "trial_type", "condition", "accuracy", "probe_id",
        "trial_number", "trial_num", "distance", "epoch_idx",
        "recording_fs_hz",
    }
    feature_cols = [
        c for c in df.columns
        if c not in meta_cols and pd.api.types.is_numeric_dtype(df[c])
    ]

    rows = []
    for probe_id, group in df.groupby("probe_id"):
        if len(group) < min_trials:
            warnings.warn(
                f"Probe {probe_id}: only {len(group)} valid trials "
                f"(< min_required={min_trials}). Skipping.",
                UserWarning,
                stacklevel=2,
            )
            continue

        row = {"probe_id": probe_id, "n_trials_aggregated": len(group)}

        # Carry probe-level metadata from any row in the group
        # (all trials in same probe share the same probe metadata)
        sample_row = group.iloc[0]
        meta = _extract_probe_meta(sample_row)
        meta.pop("probe_id", None)  # already set above
        row.update(meta)

        # Aggregate features: central tendency + trial-level SD per feature
        # (mean+SD aggregation — proposal §1.8).  The SD captures per-probe
        # dispersion so downstream models can down-weight noisy probes.
        for col in feature_cols:
            row[col] = _aggregate_values(group[col], method, trim_pct)
            row[f"{col}_sd"] = _aggregate_sd(group[col])

        rows.append(row)

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    # Reorder: probe metadata first, then features
    front_cols = ["probe_id", "n_trials_aggregated"] + [
        c for c in _PROBE_META_COLS if c in result.columns and c != "probe_id"
    ]
    other_cols = [c for c in result.columns if c not in front_cols]
    return result[front_cols + other_cols].reset_index(drop=True)
