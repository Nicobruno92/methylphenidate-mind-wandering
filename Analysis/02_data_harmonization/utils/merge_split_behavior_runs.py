"""Merge split behavioral runs for a single session and check against XDF.

This script is intended for cases where a behavioral task was interrupted and
restarted, producing multiple behavioral CSV files but a single continuous
physio/XDF recording.

Configuration is done via the variables in the CONFIGURATION section below.
Simply modify the paths there and run the script.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


# =============================================================================
# CONFIGURATION
# =============================================================================

# Behavior CSV files to merge (in the desired temporal order)
BEHAVIOR_FILE_1 = Path(
    "<PATH_TO_REPO>/results/"
    "sub-05/ses-a/beh/sub-05_ses-a_task-sartvisual_beh.csv"
)
BEHAVIOR_FILE_2 = Path(
    "<PATH_TO_REPO>/results/"
    "sub-05/ses-a/beh/sub-05_ses-a_task-sartvisual_beh1.csv"
)

# Optional XDF / physio file for duration sanity check
XDF_FILE: Optional[Path] = Path(
    "<PATH_TO_REPO>/results/"
    "sub-05/ses-a/physio/sub-05_ses-a_task-sartvisual_physio.xdf"
)

# Output merged behavioral CSV
OUTPUT_FILE = Path(
    "<PATH_TO_REPO>/results/"
    "sub-05/ses-a/beh/sub-05_ses-a_task-sartvisual_beh_merged.csv"
)

# Whether to try to read the XDF file and report duration compatibility
CHECK_WITH_XDF: bool = True


# =============================================================================
# FUNCTIONS
# =============================================================================


def load_behavior_file(path: Path, run_index: int) -> pd.DataFrame:
    """Load a behavioral CSV and add a run index column.

    Parameters
    ----------
    path : Path
        Path to the behavioral CSV file.
    run_index : int
        Integer identifier of the run (e.g., 1 for first attempt, 2 for second).

    Returns
    -------
    pd.DataFrame
        Loaded dataframe with an added ``run_index`` column.
    """
    if not path.exists():
        raise FileNotFoundError(f"Behavioral file not found: {path}")

    df = pd.read_csv(path)
    df["run_index"] = run_index
    return df


def compute_behavior_duration(df: pd.DataFrame) -> Optional[float]:
    """Estimate run duration from behavioral dataframe.

    The function first looks for a ``total_experiment_duration`` column. If it
    is not present, it falls back to the maximum of ``recording_dur``.

    Parameters
    ----------
    df : pd.DataFrame
        Behavioral dataframe for a single run.

    Returns
    -------
    Optional[float]
        Estimated duration in seconds, or ``None`` if it cannot be inferred.
    """
    if "total_experiment_duration" in df.columns:
        vals = df["total_experiment_duration"].dropna().values
        if vals.size > 0:
            return float(np.nanmax(vals))

    if "recording_dur" in df.columns:
        vals = df["recording_dur"].dropna().values
        if vals.size > 0:
            return float(np.nanmax(vals))

    return None


def get_xdf_eeg_duration(xdf_path: Path) -> float:
    """Get EEG/physio stream duration from an XDF file.

    This uses :mod:`pyxdf` directly to avoid extra dependencies.

    Parameters
    ----------
    xdf_path : Path
        Path to the XDF file.

    Returns
    -------
    float
        Duration of the selected stream in seconds.

    Raises
    ------
    FileNotFoundError
        If the XDF file does not exist.
    RuntimeError
        If no suitable stream with timestamps is found.
    """
    if not xdf_path.exists():
        raise FileNotFoundError(f"XDF file not found: {xdf_path}")

    import pyxdf  # local import to keep dependency optional at import time

    streams, _ = pyxdf.load_xdf(str(xdf_path))

    # Prefer EEG-type streams, otherwise fall back to the longest stream
    candidate_streams = [
        s for s in streams if s.get("info", {}).get("type", [None])[0] == "EEG"
    ]
    if not candidate_streams:
        candidate_streams = streams

    best_duration = -1.0
    for stream in candidate_streams:
        stamps = np.asarray(stream.get("time_stamps", []), dtype=float)
        if stamps.size < 2:
            continue
        dur = float(stamps[-1] - stamps[0])
        if dur > best_duration:
            best_duration = dur

    if best_duration <= 0:
        raise RuntimeError("No valid time stamps found in XDF streams.")

    return best_duration


def merge_behavior_runs(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
) -> pd.DataFrame:
    """Merge two behavioral runs into a single dataframe.

    The function performs a simple vertical concatenation, preserving all
    columns present in either dataframe and their original order as much as
    possible.

    Parameters
    ----------
    df1 : pd.DataFrame
        Data from the first run.
    df2 : pd.DataFrame
        Data from the second run.

    Returns
    -------
    pd.DataFrame
        Concatenated dataframe with both runs.
    """
    # Ensure both dataframes share the same set of columns. Columns missing in
    # one of them will be filled with NaN by pandas during concatenation.
    all_columns = list(dict.fromkeys(list(df1.columns) + list(df2.columns)))
    df1_aligned = df1.reindex(columns=all_columns)
    df2_aligned = df2.reindex(columns=all_columns)

    merged = pd.concat([df1_aligned, df2_aligned], axis=0, ignore_index=True)
    return merged


def adjust_segment_indices(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    """Adjust ``segment`` values in the second run to avoid duplicates.

    For each ``block``, the maximum ``segment`` value from ``df1`` is used as
    an offset for ``df2``. This ensures that, within a given block, segment
    numbers are unique across both runs while keeping the original values of
    the first run untouched.

    If either ``block`` or ``segment`` is missing, the data is returned
    unchanged.

    Parameters
    ----------
    df1 : pd.DataFrame
        First run dataframe.
    df2 : pd.DataFrame
        Second run dataframe.

    Returns
    -------
    pd.DataFrame
        Copy of ``df2`` with adjusted ``segment`` values.
    """
    if "segment" not in df1.columns or "segment" not in df2.columns:
        return df2
    if "block" not in df1.columns or "block" not in df2.columns:
        return df2

    df1_seg = df1[["block", "segment"]].copy()
    df1_seg = df1_seg[df1_seg["segment"].notna()]
    if df1_seg.empty:
        return df2

    max_per_block = df1_seg.groupby("block")["segment"].max()
    offsets = (max_per_block + 1).to_dict()

    df2_adj = df2.copy()
    mask = df2_adj["segment"].notna()
    if not mask.any():
        return df2_adj

    offset_series = df2_adj["block"].map(offsets).fillna(0)
    df2_adj.loc[mask, "segment"] = (
        df2_adj.loc[mask, "segment"].astype(float)
        + offset_series.loc[mask].astype(float)
    )

    return df2_adj


def count_trials_and_probes(df: pd.DataFrame) -> Tuple[int, int]:
    """Count trials and probes in a behavioral dataframe.

    Trials are defined as rows where ``condition`` is not missing. Probes are
    defined as rows where ``probe`` is not missing.

    Parameters
    ----------
    df : pd.DataFrame
        Behavioral dataframe.

    Returns
    -------
    Tuple[int, int]
        Number of trials and number of probes.
    """
    n_trials = int(df["condition"].notna().sum()) if "condition" in df.columns else 0
    n_probes = int(df["probe"].notna().sum()) if "probe" in df.columns else 0
    return n_trials, n_probes


def summarize_trials_and_probes(df1: pd.DataFrame, df2: pd.DataFrame) -> None:
    """Print a summary of trial and probe counts for both runs.

    Parameters
    ----------
    df1 : pd.DataFrame
        First run dataframe.
    df2 : pd.DataFrame
        Second run dataframe.
    """
    n_trials_1, n_probes_1 = count_trials_and_probes(df1)
    n_trials_2, n_probes_2 = count_trials_and_probes(df2)

    print("\nTrial / probe summary:")
    print("----------------------")
    print(f"Run 1 - trials: {n_trials_1}, probes: {n_probes_1}")
    print(f"Run 2 - trials: {n_trials_2}, probes: {n_probes_2}")
    print(
        f"Total  - trials: {n_trials_1 + n_trials_2}, "
        f"probes: {n_probes_1 + n_probes_2}"
    )


def add_global_indices(merged: pd.DataFrame) -> pd.DataFrame:
    """Add global trial and probe indices to merged dataframe.

    This function does **not** modify the original PsychoPy columns
    (e.g., ``.thisTrialN``, ``.thisN``, ``block``, ``probe``). Instead, it
    creates new columns that provide continuous indices across both runs:

    - ``global_trial_index``: increases by 1 for each trial row
      (``condition`` not missing).
    - ``global_probe_index``: increases by 1 for each probe row
      (``probe`` not missing).

    Parameters
    ----------
    merged : pd.DataFrame
        Concatenated dataframe containing both runs.

    Returns
    -------
    pd.DataFrame
        Dataframe with additional global index columns.
    """
    df = merged.copy()

    if "condition" in df.columns:
        is_trial = df["condition"].notna()
        df.loc[is_trial, "global_trial_index"] = (
            np.arange(is_trial.sum(), dtype=int)
        )

    if "probe" in df.columns:
        is_probe = df["probe"].notna()
        df.loc[is_probe, "global_probe_index"] = (
            np.arange(is_probe.sum(), dtype=int)
        )

    return df


def summarize_durations(
    dur1: Optional[float], dur2: Optional[float], xdf_dur: Optional[float]
) -> None:
    """Print a small summary of run and XDF durations.

    Parameters
    ----------
    dur1 : Optional[float]
        Estimated duration of run 1 in seconds.
    dur2 : Optional[float]
        Estimated duration of run 2 in seconds.
    xdf_dur : Optional[float]
        Duration of the XDF EEG/physio recording in seconds, if available.
    """
    print("\nDuration summary (seconds):")
    print("--------------------------")
    print(f"Run 1 (behavior): {dur1:.2f}" if dur1 is not None else "Run 1: N/A")
    print(f"Run 2 (behavior): {dur2:.2f}" if dur2 is not None else "Run 2: N/A")

    if dur1 is not None and dur2 is not None:
        print(f"Runs 1+2 (behavior sum): {dur1 + dur2:.2f}")

    if xdf_dur is not None:
        print(f"XDF EEG/physio duration: {xdf_dur:.2f}")
        if dur1 is not None and dur2 is not None:
            diff = abs((dur1 + dur2) - xdf_dur)
            print(f"Absolute difference (XDF - sum behavior): {diff:.2f} s")


def main() -> int:
    """Run the merging procedure using the configured paths.

    Returns
    -------
    int
        Exit status code (0 for success, 1 for failure).
    """
    try:
        print("Loading behavioral runs...")
        df1 = load_behavior_file(BEHAVIOR_FILE_1, run_index=1)
        df2 = load_behavior_file(BEHAVIOR_FILE_2, run_index=2)

        df2 = adjust_segment_indices(df1, df2)

        summarize_trials_and_probes(df1, df2)

        dur1 = compute_behavior_duration(df1)
        dur2 = compute_behavior_duration(df2)

        xdf_dur: Optional[float] = None
        if CHECK_WITH_XDF and XDF_FILE is not None:
            try:
                print("Loading XDF file for duration check...")
                xdf_dur = get_xdf_eeg_duration(XDF_FILE)
            except Exception as exc:  # noqa: BLE001
                print(f"Warning: could not read XDF duration ({exc})")

        summarize_durations(dur1, dur2, xdf_dur)

        print("\nMerging behavioral dataframes...")
        merged = merge_behavior_runs(df1, df2)
        merged = add_global_indices(merged)
        print(f"Merged shape: {merged.shape[0]} rows, {merged.shape[1]} columns")

        output_dir = OUTPUT_FILE.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        merged.to_csv(OUTPUT_FILE, index=False)

        print(f"\nMerged behavioral file saved to:\n  {OUTPUT_FILE}")
        return 0

    except Exception as exc:  # noqa: BLE001
        print(f"Error during merge: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
