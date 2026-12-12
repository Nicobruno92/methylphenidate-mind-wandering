"""
Data loading and preprocessing utilities for the behavioral analysis pipeline.
"""

import os
from typing import List, Tuple, Optional, Dict, Sequence

import numpy as np
import pandas as pd

from .config import DEPTH_MAP, CONFIDENCE_MAP


def propagate_probes(df_beh: pd.DataFrame, task: str = "sart_visual") -> pd.DataFrame:
    """
    Propagate probe-level information (response, depth, confidence) to
    the Go/NoGo trials that precede each probe within the same block.

    Also computes ``distance_to_segment_end`` (number of Go/NoGo trials
    between the current trial and its associated probe) and ``is_correct``.

    Parameters
    ----------
    df_beh : pd.DataFrame
        Raw behavioral data for one subject-session-task file.
    task : str, optional
        Task identifier. Currently only SART tasks are supported.

    Returns
    -------
    pd.DataFrame
        Data frame with probe information propagated to trial rows.
    """
    # Ensure block column exists
    if "block" not in df_beh.columns:
        df_beh["block"] = "block0"

    # Skip files without condition column (probe-only files like narrative)
    if "condition" not in df_beh.columns:
        return df_beh

    # Masks for trial rows and probe rows
    trial_mask = df_beh["condition"].notna()
    probe_mask = df_beh["probe_response"].notna()

    # Process each block: map every trial to its *next* probe
    for block in df_beh["block"].unique():
        block_mask = df_beh["block"] == block
        trial_indices = df_beh.index[block_mask & trial_mask].tolist()
        probe_indices = df_beh.index[block_mask & probe_mask].tolist()

        if not probe_indices:
            continue

        for trial_idx in trial_indices:
            subsequent_probes = [p for p in probe_indices if p > trial_idx]
            if not subsequent_probes:
                continue

            target_probe_idx = subsequent_probes[0]

            # Propagate values from the probe row to the trial row
            for col in ["probe_response", "confidence_key", "depth_key", "probe"]:
                if col in df_beh.columns:
                    df_beh.loc[trial_idx, col] = df_beh.loc[target_probe_idx, col]

            # Distance = number of Go/NoGo trials between this trial and the probe
            trials_between = sum(1 for t in trial_indices if trial_idx < t < target_probe_idx)
            df_beh.loc[trial_idx, "distance_to_segment_end"] = trials_between

    # Compute correctness based on key_response
    # Go trial: correct if responded (key_response == "space")
    # NoGo trial: correct if did NOT respond (key_response is empty/NaN)
    if "key_response" in df_beh.columns:
        has_response = df_beh["key_response"].notna() & (df_beh["key_response"] != "")
        
        df_beh["is_correct"] = np.where(
            df_beh["condition"] == "go",
            has_response,
            np.where(
                df_beh["condition"] == "nogo",
                ~has_response,
                np.nan,
            ),
        )
        
        # Compute error_type: omission (Go trial, no response) or commission (NoGo trial, response)
        df_beh["error_type"] = np.where(
            (df_beh["condition"] == "go") & ~has_response,
            "omission",
            np.where(
                (df_beh["condition"] == "nogo") & has_response,
                "commission",
                None,
            ),
        )
    else:
        df_beh["is_correct"] = np.nan
        df_beh["error_type"] = None

    return df_beh


def load_unified_trial_data() -> pd.DataFrame:
    """Load the preprocessed unified trial-level dataset."""
    from .config import REPO_ROOT
    path = os.path.join(REPO_ROOT, "data", "processed", "valid_trial_data.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Unified dataset not found at {path}. Run 00_prepare_dataset.py first.")
    df = pd.read_csv(path)
    if "session" in df.columns:
        df["session"] = df["session"].astype(str).str.lower()
    return df

def load_unified_probe_data() -> pd.DataFrame:
    """Load the preprocessed unified probe-level dataset."""
    from .config import REPO_ROOT
    path = os.path.join(REPO_ROOT, "data", "processed", "valid_probe_data.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Unified dataset not found at {path}. Run 00_prepare_dataset.py first.")
    df = pd.read_csv(path)
    if "session" in df.columns:
        df["session"] = df["session"].astype(str).str.lower()
    return df

def load_beh_data(
    repo_root: str,
    results_folder: str,
    subjects: List[str],
    sessions: List[str],
    tasks: List[str],
    data_type: str = "beh",
) -> pd.DataFrame:
    """
    Load and concatenate behavioral CSV files for multiple subjects/sessions/tasks.

    Parameters
    ----------
    repo_root : str
        Absolute path to the repository root.
    results_folder : str
        Name of the results folder under repo root.
    subjects : List[str]
        Subject IDs (e.g. ``["03", "04", ..., "40"]``).
    sessions : List[str]
        Session labels (e.g. ``["a", "b"]``).
    tasks : List[str]
        Task names (e.g. ``["sartvisual", "sartauditiva"]``).
    data_type : str, optional
        Data type suffix in the filename, by default ``"beh"``.

    Returns
    -------
    pd.DataFrame
        Concatenated data frame with propagated probes and category columns.
    """
    data_list = []
    missing_files = []
    subjects_with_data = set()

    for subject in subjects:
        for session in sessions:
            for task in tasks:
                file_name = f"sub-{subject}_ses-{session}_task-{task}_{data_type}.csv"
                file_path = os.path.join(
                    repo_root, results_folder,
                    f"sub-{subject}", f"ses-{session}", "beh", file_name,
                )

                if not os.path.exists(file_path):
                    missing_files.append((subject, file_name))
                    continue

                df = pd.read_csv(file_path)
                
                # Add metadata columns from filename
                df["ID"] = subject
                df["session"] = session
                df["task"] = task
                
                # Standardize column names (Spanish to English)
                rename_map = {}
                if "Tarea" in df.columns:
                    rename_map["Tarea"] = "task_original"
                if "Sesion" in df.columns:
                    rename_map["Sesion"] = "session_original"
                if rename_map:
                    df = df.rename(columns=rename_map)
                
                # Convert RT_space to numeric if it exists
                if "RT_space" in df.columns:
                    df["RT_space"] = pd.to_numeric(df["RT_space"], errors="coerce")

                df = propagate_probes(df, task)

                # Map depth and confidence keys to categories using config (if columns exist)
                if "depth_key" in df.columns:
                    df["depth_category"] = df["depth_key"].map(DEPTH_MAP)
                    df["depth_category"] = pd.Categorical(
                        df["depth_category"], categories=["low", "high"], ordered=True
                    )
                
                if "confidence_key" in df.columns:
                    df["confidence_category"] = df["confidence_key"].map(CONFIDENCE_MAP)
                    df["confidence_category"] = pd.Categorical(
                        df["confidence_category"], categories=["low", "high"], ordered=True
                    )

                data_list.append(df)
                subjects_with_data.add(subject)

    # Print summary of missing files and subjects
    if missing_files:
        print("\n--- Missing Data Summary ---")
        from collections import defaultdict
        missing_by_sub = defaultdict(list)
        for sub, fname in missing_files:
            missing_by_sub[sub].append(fname)
        
        totally_missing = [s for s in subjects if s not in subjects_with_data]
        partially_missing = [s for s in missing_by_sub.keys() if s in subjects_with_data]
        
        if totally_missing:
            print(f"Subjects completely missing data (all {len(sessions)*len(tasks)} files):")
            for sub in totally_missing:
                print(f"  - sub-{sub}")
        
        if partially_missing:
            print("Subjects with partially missing data:")
            for sub in partially_missing:
                print(f"  - sub-{sub}: missing {len(missing_by_sub[sub])} files -> {', '.join(missing_by_sub[sub])}")
        print("----------------------------\n")

    if not data_list:
        return pd.DataFrame()

    return pd.concat(data_list, ignore_index=True)


def compute_outlier(df: pd.DataFrame, method: str = "IQR") -> pd.DataFrame:
    """
    Flag RT outliers per participant and session.

    Parameters
    ----------
    df : pd.DataFrame
        Behavioral data frame with ``'ID'``, ``'Sesion'`` (or ``'session'``),
        ``'RT_space'``, and ``'condition'`` columns.
    method : str, optional
        ``'IQR'`` or ``'Z-score'``, by default ``'IQR'``.

    Returns
    -------
    pd.DataFrame
        Input frame with added ``'is_outlier'``, ``'z_score'``, and
        (for IQR) bound columns.
    """
    grouping_cols = ["ID", "Sesion"] if "Sesion" in df.columns else ["ID", "session"]

    # Per-participant/session mean and std
    group_stats = (
        df.groupby(grouping_cols)["RT_space"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "subj_RT_mean", "std": "subj_RT_sd"})
    )
    df = df.merge(group_stats, on=grouping_cols, how="left")
    df["z_score"] = (df["RT_space"] - df["subj_RT_mean"]) / df["subj_RT_sd"]

    if method == "Z-score":
        df["is_outlier"] = np.where(
            df["condition"] == "go", np.abs(df["z_score"]) > 3, False
        )

    elif method == "IQR":
        q1 = df.groupby(grouping_cols)["RT_space"].transform(lambda x: x.quantile(0.25))
        q3 = df.groupby(grouping_cols)["RT_space"].transform(lambda x: x.quantile(0.75))
        iqr = q3 - q1

        df["Q1"] = q1
        df["Q3"] = q3
        df["IQR"] = iqr
        df["lower_bound"] = q1 - 1.5 * iqr
        df["upper_bound"] = q3 + 1.5 * iqr

        df["is_outlier"] = np.where(
            df["condition"] == "go",
            (df["RT_space"] < df["lower_bound"]) | (df["RT_space"] > df["upper_bound"]),
            False,
        )

    return df


def load_treatment_data() -> pd.DataFrame:
    """
    Load actual treatment assignment from the canonical metadata file.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns ``['ID', 'session', 'treatment']``.
        treatment values: ``'Methylphenidate'`` or ``'Placebo'``.
    """
    from .config import METADATA_FILE

    meta = pd.read_csv(METADATA_FILE)
    treatment_long = (
        meta[["subject_id", "session", "treatment"]]
        .rename(columns={"subject_id": "ID"})
    )
    treatment_long["ID"] = pd.to_numeric(treatment_long["ID"], errors="coerce")
    treatment_long["session"] = treatment_long["session"].str.lower()
    # metadata stores lowercase ("methylphenidate"); capitalize to match pipeline convention
    treatment_long["treatment"] = treatment_long["treatment"].str.capitalize()
    return treatment_long


def load_belief_data() -> pd.DataFrame:
    """
    Load participant belief/expectation from the canonical metadata file.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns ``['ID', 'session', 'belief']``.
        belief values: ``'Methylphenidate'`` or ``'Placebo'``.
    """
    from .config import METADATA_FILE

    meta = pd.read_csv(METADATA_FILE)
    belief_long = (
        meta[["subject_id", "session", "belief"]]
        .rename(columns={"subject_id": "ID"})
    )
    belief_long["ID"] = pd.to_numeric(belief_long["ID"], errors="coerce")
    belief_long["session"] = belief_long["session"].str.lower()
    # metadata stores lowercase ("methylphenidate"); capitalize to match pipeline convention
    belief_long["belief"] = belief_long["belief"].str.capitalize()
    return belief_long


def merge_treatment_and_belief(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge treatment assignment and participant belief into a behavioural dataframe.

    Expects ``df`` to have ``'ID'`` and ``'session'`` columns (lowercase).

    Parameters
    ----------
    df : pd.DataFrame
        Behavioural data frame.

    Returns
    -------
    pd.DataFrame
        Data frame with ``'treatment'`` and ``'belief'`` columns added.
        Also adds ``'sequence'`` (drug order: MPH-PLA or PLA-MPH).
    """
    treatment_long = load_treatment_data()
    belief_long = load_belief_data()
    
    # Ensure ID column is numeric for consistent merging
    if "ID" in df.columns:
        df["ID"] = pd.to_numeric(df["ID"], errors="coerce")

    df = df.merge(treatment_long, on=["ID", "session"], how="left")
    df = df.merge(belief_long, on=["ID", "session"], how="left")
    
    # Compute sequence (drug order) from session A assignment
    session_a_treatment = treatment_long[treatment_long["session"] == "a"][["ID", "treatment"]].copy()
    session_a_treatment["sequence"] = session_a_treatment["treatment"].map({
        "Methylphenidate": "MPH-PLA",
        "Placebo": "PLA-MPH"
    })
    session_a_treatment = session_a_treatment[["ID", "sequence"]]
    df = df.merge(session_a_treatment, on="ID", how="left")
    
    return df


def standardize_session_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename ``'Sesion'`` to ``'session'`` and lowercase values.

    Parameters
    ----------
    df : pd.DataFrame
        Data frame potentially containing a ``'Sesion'`` column.

    Returns
    -------
    pd.DataFrame
        Data frame with standardised ``'session'`` column.
    """
    if "Sesion" in df.columns:
        df = df.dropna(subset=["Sesion"])
        df["Sesion"] = df["Sesion"].str.lower()
        df = df.rename(columns={"Sesion": "session"})
    
    # Also lowercase existing 'session' column if it exists
    if "session" in df.columns:
        df["session"] = df["session"].astype(str).str.lower()
    
    return df


# =============================================================================
# Probe-level behavioral aggregation
# =============================================================================

def propagate_probe_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Propagate probe-level labels to all trials of that probe.

    Uses ('subject_id','session_id','task','segment') as grouping key.
    Forward/backward fill to label all trials.

    Parameters
    ----------
    df : pd.DataFrame
        Trial-level data with probe labels.

    Returns
    -------
    pd.DataFrame
        Data with probe labels propagated to all trials.
    """
    if df is None or df.empty:
        return df

    label_cols = [c for c in ["probe_response", "depth_category", "confidence_category"] if c in df.columns]
    if not label_cols:
        return df

    required_keys = ["subject_id", "session_id", "task", "segment"]
    if not all(k in df.columns for k in required_keys):
        return df

    sort_cols = ["subject_id", "session_id", "task"]
    if "block" in df.columns:
        sort_cols.append("block")
    sort_cols.append("segment")
    if "trial" in df.columns:
        sort_cols.append("trial")
    df = df.sort_values(sort_cols)

    group_keys = ["subject_id", "session_id", "task"]
    if "block" in df.columns:
        group_keys.append("block")
    group_keys.append("segment")
    df[label_cols] = df.groupby(group_keys, observed=True)[label_cols].ffill()
    df[label_cols] = df.groupby(group_keys, observed=True)[label_cols].bfill()
    return df


def add_probe_numbers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create continuous probe_number index per subject/session/task.

    Also preserves probe_number_block from 'segment'.

    Parameters
    ----------
    df : pd.DataFrame
        Data with 'segment' column.

    Returns
    -------
    pd.DataFrame
        Data with probe_number and probe_number_block columns.
    """
    if df is None or df.empty or "segment" not in df.columns:
        return df

    df = df.copy()
    df["probe_number_block"] = df["segment"]

    key_base = [c for c in ["subject_id", "session_id", "task"] if c in df.columns]
    if not key_base:
        df["probe_number"] = df["segment"]
        return df

    have_block = "block" in df.columns
    uniq_cols = key_base + (["block"] if have_block else []) + ["segment"]
    unique_probes = df[uniq_cols].drop_duplicates()

    sort_cols = key_base.copy()
    if have_block:
        tmp_block = pd.to_numeric(unique_probes["block"], errors="coerce")
        if tmp_block.isna().any():
            unique_probes["_block_sort"] = unique_probes["block"].astype(str)
        else:
            unique_probes["_block_sort"] = tmp_block
        sort_cols.append("_block_sort")
    sort_cols.append("segment")

    unique_probes = unique_probes.sort_values(sort_cols)
    unique_probes["probe_number"] = unique_probes.groupby(key_base, observed=True).cumcount()

    if "_block_sort" in unique_probes.columns:
        unique_probes = unique_probes.drop(columns=["_block_sort"])

    df = df.merge(unique_probes, on=uniq_cols, how="left")
    df["probe_number"] = pd.to_numeric(df["probe_number"], errors="coerce")
    return df


def remove_outliers_modified_zscore(values: pd.Series, threshold: float = 3.5) -> pd.Series:
    """
    Return boolean mask for inliers using modified z-score (MAD-based).

    Parameters
    ----------
    values : pd.Series
        Values to check for outliers.
    threshold : float
        Modified z-score threshold.

    Returns
    -------
    pd.Series
        Boolean mask (True = inlier).
    """
    x = values.dropna().astype(float)
    if x.size < 3:
        return pd.Series([True] * len(values), index=values.index)
    median = np.median(x)
    mad = np.median(np.abs(x - median))
    if mad == 0:
        return pd.Series([True] * len(values), index=values.index)
    mz = 0.6745 * (values - median) / mad
    return mz.abs() < threshold


def detect_outliers(
    series: pd.Series,
    method: str,
    threshold: float,
) -> pd.Series:
    """Return a boolean mask (True = outlier) for a numeric Series.

    Parameters
    ----------
    series : pd.Series
        1-D numeric series to inspect.
    method : str
        One of ``"iqr"``, ``"zscore"``, ``"modified_zscore"``.
    threshold : float
        IQR multiplier (for ``"iqr"``) or SD/MAD units (for z-score methods).

    Returns
    -------
    pd.Series of bool, same index as input.
    """
    if method == "iqr":
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        return (series < q1 - threshold * iqr) | (series > q3 + threshold * iqr)

    if method == "zscore":
        z = (series - series.mean()) / series.std(ddof=1)
        return z.abs() > threshold

    if method == "modified_zscore":
        median = series.median()
        mad = (series - median).abs().median()
        if mad == 0:
            return pd.Series(False, index=series.index)
        mz = 0.6745 * (series - median) / mad
        return mz.abs() > threshold

    raise ValueError(
        f"Unknown outlier method: {method!r}. Use iqr, zscore, or modified_zscore."
    )


def remove_probe_outliers(
    df: pd.DataFrame,
    marker_name: str,
    method: str,
    threshold: float,
    scope: str = "global",
    subject_col: str = "ID",
) -> Tuple[pd.DataFrame, int]:
    """Remove probe-level marker outliers using the specified scope.

    Parameters
    ----------
    df : pd.DataFrame
        Probe-level analysis dataframe.
    marker_name : str
        Column name of the marker to filter.
    method : str
        Outlier detection method (``"iqr"``, ``"zscore"``, ``"modified_zscore"``, ``"none"``).
    threshold : float
        Outlier threshold (IQR multiplier if method=iqr, SD/MAD units otherwise).
    scope : str
        ``"global"`` — statistics computed over the full sample.
        ``"within_subject"`` — statistics computed per subject independently.
    subject_col : str
        Column name identifying subjects (default ``"ID"``).

    Returns
    -------
    (filtered_df, n_removed) — dataframe without outlier rows, count removed.
    """
    if method == "none":
        return df, 0

    if scope == "global":
        is_outlier = detect_outliers(df[marker_name], method, threshold)
    elif scope == "within_subject":
        is_outlier = df.groupby(subject_col)[marker_name].transform(
            lambda s: detect_outliers(s, method, threshold)
        )
    else:
        raise ValueError(
            f"Unknown outlier scope: {scope!r}. Use 'global' or 'within_subject'."
        )

    n_removed = int(is_outlier.sum())
    return df[~is_outlier].copy(), n_removed


def remove_participant_outliers(
    df: pd.DataFrame,
    marker_name: str,
    exclusion_sd: Optional[float],
    min_probes: int,
    subject_col: str = "ID",
) -> Tuple[pd.DataFrame, List]:
    """Exclude participants with extreme mean marker values or too few probes.

    Parameters
    ----------
    df : pd.DataFrame
        Probe-level dataframe (after probe-level outlier removal).
    marker_name : str
        Column name of the marker.
    exclusion_sd : float or None
        Exclude participants whose subject-mean deviates more than this many
        SDs from the grand mean. ``None`` disables this SD-based exclusion
        entirely — only the ``min_probes`` floor below is still applied.
    min_probes : int
        Minimum number of probes required to keep a participant.
    subject_col : str
        Column name identifying subjects (default ``"ID"``).

    Returns
    -------
    (filtered_df, excluded_subjects)
    """
    subj_stats = (
        df.groupby(subject_col)[marker_name]
        .agg(["mean", "count"])
        .reset_index()
    )
    subj_stats.columns = [subject_col, "subj_mean", "probe_count"]

    excluded: List = []

    low_count = subj_stats[subj_stats["probe_count"] < min_probes][subject_col].tolist()
    excluded.extend(low_count)

    remaining = subj_stats[~subj_stats[subject_col].isin(excluded)]
    if exclusion_sd is not None and len(remaining) > 1:
        grand_mean = remaining["subj_mean"].mean()
        grand_sd = remaining["subj_mean"].std(ddof=1)
        if grand_sd > 0:
            extremes = remaining[
                (remaining["subj_mean"] - grand_mean).abs() > exclusion_sd * grand_sd
            ][subject_col].tolist()
            excluded.extend(extremes)

    df_filtered = df[~df[subject_col].isin(excluded)].copy()
    return df_filtered, excluded


def apply_manual_exclusions(
    markers: pd.DataFrame,
    exclusions_cfg: Optional[Dict],
    match_keys: Sequence[str] = ("ID", "session", "task"),
) -> Tuple[pd.DataFrame, List[Dict]]:
    """Blank manually flagged per-cell marker observations.

    Each exclusion in ``exclusions_cfg['cells']`` targets a single
    ``subject × session × task`` cell for ONE ``measure`` and is applied by
    setting that measure's column to ``NaN`` for the matching rows. Because every
    downstream model drops ``NaN`` rows for its own measure, the cell is removed
    from that measure only — the other measures in the same cell are untouched.

    This is the single Python source of truth for the per-cell error-marker
    exclusions. It is config-driven and reversible: ``exclusions_cfg['apply']``
    set to ``False`` reproduces the data WITHOUT any exclusion, which is the
    transparency requirement for reporting analyses with and without removed
    observations.

    Parameters
    ----------
    markers : pd.DataFrame
        Probe-level marker table containing the ``match_keys`` columns plus one
        column per excluded ``measure``.
    exclusions_cfg : dict or None
        The ``manual_exclusions`` config block. Expected keys: ``apply`` (bool)
        and ``cells`` (list of dicts with ``measure`` and the ``match_keys``).
        When ``None``, falsy, or ``apply`` is ``False`` the table is returned
        unchanged.
    match_keys : sequence of str
        Columns used to identify a cell. Compared as strings so integer subject
        IDs and YAML-typed config values match regardless of dtype.

    Returns
    -------
    (markers, log) : (pd.DataFrame, list of dict)
        A copy of ``markers`` with the flagged cells blanked, and a log with one
        entry per applied exclusion (``measure``, the cell keys, ``reason`` and
        ``n_blanked`` rows) for reporting. ``log`` is empty when nothing applied.
    """
    if not exclusions_cfg or not exclusions_cfg.get("apply", False):
        return markers, []

    out = markers.copy()
    log: List[Dict] = []
    for cell in exclusions_cfg.get("cells", []):
        measure = cell["measure"]
        if measure not in out.columns:
            continue
        mask = pd.Series(True, index=out.index)
        for key in match_keys:
            mask &= out[key].astype(str) == str(cell[key])
        n_blanked = int(mask.sum())
        out.loc[mask, measure] = np.nan
        log.append({
            "measure": measure,
            **{key: cell[key] for key in match_keys},
            "reason": cell.get("reason", ""),
            "n_blanked": n_blanked,
        })
    return out, log


def apply_rt_outlier_removal(
    df: pd.DataFrame,
    method: str = "modified_zscore",
    threshold: float = 3.5
) -> pd.DataFrame:
    """
    Remove RT outliers within groups (subject_id, session_id, task).

    Parameters
    ----------
    df : pd.DataFrame
        Data with RT_space column.
    method : str
        Outlier removal method: modified_zscore, zscore, iqr, percentile, none.
    threshold : float
        Threshold for outlier detection.

    Returns
    -------
    pd.DataFrame
        Data with outliers removed.
    """
    if df is None or df.empty or "RT_space" not in df.columns:
        return df

    if method == "none":
        return df

    group_cols = []
    if "subject_id" in df.columns: group_cols.append("subject_id")
    elif "ID" in df.columns: group_cols.append("ID")
    if "session_id" in df.columns: group_cols.append("session_id")
    elif "session" in df.columns: group_cols.append("session")
    if "task" in df.columns: group_cols.append("task")

    def _clean(group: pd.DataFrame) -> pd.DataFrame:
        if group["RT_space"].notna().sum() < 5:
            return group
        if method == "modified_zscore":
            mask = remove_outliers_modified_zscore(group["RT_space"], threshold)
            return group[mask]
        elif method == "zscore":
            x = group["RT_space"].astype(float)
            z = (x - x.mean()) / (x.std(ddof=0) if x.std(ddof=0) else 1.0)
            return group[z.abs() < threshold]
        elif method == "iqr":
            x = group["RT_space"].dropna().astype(float)
            if x.size < 4:
                return group
            q1, q3 = x.quantile(0.25), x.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr
            return group[(group["RT_space"] >= lower) & (group["RT_space"] <= upper)]
        elif method == "percentile":
            x = group["RT_space"].dropna().astype(float)
            if x.size < 10:
                return group
            lower, upper = x.quantile(0.01), x.quantile(0.99)
            return group[(group["RT_space"] >= lower) & (group["RT_space"] <= upper)]
        return group

    if group_cols:
        cleaned = [_clean(g) for _, g in df.groupby(group_cols, observed=True)]
        return pd.concat(cleaned, ignore_index=True) if cleaned else df
    return _clean(df)


def filter_last_trials(df: pd.DataFrame, trials_before_probe: int) -> pd.DataFrame:
    """
    Keep only the last N trials before probe.

    Uses distance_to_segment_end as the distance to probe.

    Parameters
    ----------
    df : pd.DataFrame
        Trial-level data.
    trials_before_probe : int
        Number of trials to keep before probe.

    Returns
    -------
    pd.DataFrame
        Filtered data.
    """
    if df is None or df.empty or "distance_to_segment_end" not in df.columns:
        return df

    mask_valid = df["distance_to_segment_end"].notna()
    mask_window = df["distance_to_segment_end"] < trials_before_probe
    return df[mask_valid & mask_window].copy()


def compute_rt_markers(
    window_df: pd.DataFrame,
    filter_correct_only: bool = False,
) -> pd.DataFrame:
    """
    Compute RT-based markers for Go trials.

    Outputs: rt_mean, rt_std, rtcv, rt_median, rt_count per probe.

    Parameters
    ----------
    window_df : pd.DataFrame
        Windowed trial data.
    filter_correct_only : bool
        When True, restrict to correct Go trials only.
        When False (default), include all Go trials with a valid RT.

    Returns
    -------
    pd.DataFrame
        Aggregated RT markers.
    """
    if window_df is None or window_df.empty:
        return pd.DataFrame()

    df = window_df.copy()
    go_mask = (df.get("condition") == "go") if "condition" in df.columns else True
    correct_mask = (df.get("is_correct").astype(bool)) if (filter_correct_only and "is_correct" in df.columns) else True
    rt_mask = (df.get("RT_space").astype(float) > 0.200) if "RT_space" in df.columns else True
    df = df[go_mask & correct_mask & rt_mask]

    if df.empty:
        return pd.DataFrame()

    group_cols = [
        c for c in [
            "subject_id", "session_id", "task", "block", "segment", "probe_number",
            "probe_response", "depth_category", "confidence_category"
        ] if c in df.columns
    ]

    def _agg(group: pd.DataFrame) -> pd.Series:
        rt_values = pd.to_numeric(group["RT_space"], errors="coerce").dropna()
        if rt_values.size == 0:
            return pd.Series({"rt_mean": np.nan, "rt_std": np.nan, "rtcv": np.nan,
                              "rt_median": np.nan, "rt_count": 0})
        rt_mean = rt_values.mean()
        rt_std = rt_values.std(ddof=1)  # sample SD (ddof=1) consistent with 05_rt_markers
        rtcv = (rt_std / rt_mean) if rt_mean > 0 else np.nan
        return pd.Series({
            "rt_mean": rt_mean, "rt_std": rt_std, "rtcv": rtcv,
            "rt_median": rt_values.median(), "rt_count": int(rt_values.size)
        })

    return df.groupby(group_cols, observed=True, sort=False).apply(_agg).reset_index()


def compute_error_markers(window_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute omission/commission error rates.

    Outputs: omission_rate, commission_rate, total_error_rate, go/nogo/total trials.

    Parameters
    ----------
    window_df : pd.DataFrame
        Windowed trial data.

    Returns
    -------
    pd.DataFrame
        Aggregated error markers.
    """
    if window_df is None or window_df.empty:
        return pd.DataFrame()

    df = window_df.copy()
    group_cols = [
        c for c in [
            "subject_id", "session_id", "task", "block", "segment", "probe_number",
            "probe_response", "depth_category", "confidence_category"
        ] if c in df.columns
    ]

    def _agg(group: pd.DataFrame) -> pd.Series:
        condition = group.get("condition")
        error_type = group.get("error_type")

        go_total = int((condition == "go").sum()) if condition is not None else 0
        nogo_total = int((condition == "nogo").sum()) if condition is not None else 0
        omissions = int((error_type == "omission").sum()) if error_type is not None else 0
        commissions = int((error_type == "commission").sum()) if error_type is not None else 0

        omission_rate = (omissions / go_total) if go_total > 0 else np.nan
        commission_rate = (commissions / nogo_total) if nogo_total > 0 else np.nan
        total_trials = go_total + nogo_total
        total_error_rate = ((omissions + commissions) / total_trials) if total_trials > 0 else np.nan

        return pd.Series({
            "omission_rate": omission_rate, "commission_rate": commission_rate,
            "total_error_rate": total_error_rate, "go_trials": go_total,
            "nogo_trials": nogo_total, "total_trials": total_trials,
            "omissions": omissions, "commissions": commissions
        })

    return df.groupby(group_cols, observed=True, sort=False).apply(_agg).reset_index()


def aggregate_behavior_by_probe(
    df: pd.DataFrame,
    trials_before_probe: int = 5,
    rt_outlier_method: str = "modified_zscore",
    rt_outlier_threshold: float = 3.5,
    rt_min_threshold: float = 0.200,
    filter_correct_only: bool = False,
) -> pd.DataFrame:
    """
    Execute full probe-level aggregation flow on trial-level behavioral data.

    Parameters
    ----------
    df : pd.DataFrame
        Trial-level behavioral data.
    trials_before_probe : int
        Number of trials before probe to aggregate.
    rt_outlier_method : str
        Method for RT outlier removal.
    rt_outlier_threshold : float
        Threshold for outlier detection.
    rt_min_threshold : float
        Minimum RT for valid Go trials.
    filter_correct_only : bool
        When True, restrict RT markers to correct Go trials only.
        When False (default), include all Go trials with a valid RT.

    Returns
    -------
    pd.DataFrame
        Probe-level aggregated markers.
    """
    if df is None or df.empty:
        print("Empty DataFrame provided to aggregate_behavior_by_probe")
        return pd.DataFrame()

    # Standardize columns
    rename_map = {}
    if "ID" in df.columns:
        rename_map["ID"] = "subject_id"
    if "Sesion" in df.columns:
        rename_map["Sesion"] = "session_id"
    if "session" in df.columns and "session_id" not in df.columns:
        rename_map["session"] = "session_id"
    df = df.rename(columns=rename_map)

    # Consolidate session_id column
    session_cols_mask = (df.columns == "session_id")
    if session_cols_mask.sum() > 1:
        dup_df = df.loc[:, session_cols_mask]
        combined = dup_df.bfill(axis=1).iloc[:, 0]
        df = df.loc[:, ~session_cols_mask]
        df["session_id"] = combined
    elif "session_id" not in df.columns and "session" in df.columns:
        df["session_id"] = df["session"]

    if "session_id" in df.columns:
        df["session_id"] = df["session_id"].astype(str).str.lower()

    # Check required columns
    required = ["subject_id", "session_id", "task", "segment", "distance_to_segment_end"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"Warning: Missing required columns: {missing}")
        return pd.DataFrame()

    # Propagate labels from probe to trials
    df = propagate_probe_labels(df)

    # Keep only last N trials before probe
    df_window = filter_last_trials(df, trials_before_probe)
    if df_window is None or df_window.empty:
        print("No trials in the specified peri-probe window.")
        return pd.DataFrame()

    # Add continuous and per-block probe numbers
    df_window = add_probe_numbers(df_window)

    # Compute error markers on all trials in window
    error_agg = compute_error_markers(df_window)

    # For RT: apply RT bounds and outlier removal
    rt_df = df_window.copy()
    if "RT_space" in rt_df.columns:
        rt_df.loc[:, "RT_space"] = pd.to_numeric(rt_df["RT_space"], errors="coerce")
    rt_df = apply_rt_outlier_removal(rt_df, method=rt_outlier_method, threshold=rt_outlier_threshold)
    rt_agg = compute_rt_markers(rt_df, filter_correct_only=filter_correct_only)

    # Merge RT and error aggregates
    on_cols = [
        c for c in [
            "subject_id", "session_id", "task", "block", "segment", "probe_number",
            "probe_response", "depth_category", "confidence_category"
        ] if c in error_agg.columns or c in rt_agg.columns
    ]

    if not rt_agg.empty and not error_agg.empty:
        merged = pd.merge(rt_agg, error_agg, on=on_cols, how="outer")
    elif not rt_agg.empty:
        merged = rt_agg
    elif not error_agg.empty:
        merged = error_agg
    else:
        print("No aggregates computed (empty rt_agg and error_agg).")
        return pd.DataFrame()

    # Rename segment -> probe_number_block
    if "segment" in merged.columns:
        merged = merged.rename(columns={"segment": "probe_number_block"})

    # Order columns
    desired_order = [
        "subject_id", "session_id", "task", "block", "probe_number", "probe_number_block",
        "probe_response", "depth_category", "confidence_category",
        "rt_mean", "rt_std", "rtcv", "rt_median", "rt_count",
        "omission_rate", "commission_rate", "total_error_rate",
        "go_trials", "nogo_trials", "total_trials", "omissions", "commissions"
    ]
    cols = [c for c in desired_order if c in merged.columns]
    other_cols = [c for c in merged.columns if c not in cols]
    merged = merged[cols + other_cols]

    return merged


# =============================================================================
# SART Order and Time-on-Task Functions
# =============================================================================

def load_sart_order() -> pd.DataFrame:
    """
    Load SART order mapping from the experiment tracking Excel file.
    
    Extracts which task (visual/auditivo) was SART 1 vs SART 2 for each
    subject and session from the experiment tracking spreadsheet.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: ID, session, task, sart_order
        Where sart_order is 1 or 2 indicating the order within that session.
    """
    from .config import REPO_ROOT
    
    excel_path = os.path.join(REPO_ROOT, "results", "Tareas exp mind-wandering.xlsx")
    if not os.path.exists(excel_path):
        print(f"Warning: SART order Excel file not found: {excel_path}")
        return pd.DataFrame(columns=["ID", "session", "task", "sart_order"])
    
    df = pd.read_excel(excel_path, header=1)
    
    # Extract subject IDs from first column (format: "S01", "S02", etc.)
    df["ID"] = df.iloc[:, 0].str.extract(r"S(\d+)").astype(float)
    
    # Session A: SART 1 is col 18, SART 2 is col 23
    # Session B: SART 1 is col 34 (SART 1.1)
    # Need to find SART 2 for session B - it's the task column near col 40
    
    records = []
    for _, row in df.iterrows():
        if pd.isna(row["ID"]):
            continue
        subject_id = int(row["ID"])
        
        # Session A
        sart1_a = row.iloc[18] if pd.notna(row.iloc[18]) else None
        sart2_a = row.iloc[23] if pd.notna(row.iloc[23]) else None
        
        if sart1_a:
            task_a1 = "sartvisual" if "visual" in str(sart1_a).lower() else "sartauditiva"
            records.append({"ID": subject_id, "session": "a", "task": task_a1, "sart_order": 1})
        if sart2_a:
            task_a2 = "sartvisual" if "visual" in str(sart2_a).lower() else "sartauditiva"
            records.append({"ID": subject_id, "session": "a", "task": task_a2, "sart_order": 2})
        
        # Session B
        sart1_b = row.iloc[34] if len(row) > 34 and pd.notna(row.iloc[34]) else None
        # SART 2 for session B - find the task column (should be around col 39-41)
        sart2_b = None
        for col_idx in [39, 40, 41]:
            if len(row) > col_idx:
                val = row.iloc[col_idx]
                if pd.notna(val) and isinstance(val, str) and ("visual" in val.lower() or "audit" in val.lower()):
                    sart2_b = val
                    break
        
        if sart1_b:
            task_b1 = "sartvisual" if "visual" in str(sart1_b).lower() else "sartauditiva"
            records.append({"ID": subject_id, "session": "b", "task": task_b1, "sart_order": 1})
        if sart2_b:
            task_b2 = "sartvisual" if "visual" in str(sart2_b).lower() else "sartauditiva"
            records.append({"ID": subject_id, "session": "b", "task": task_b2, "sart_order": 2})
    
    result = pd.DataFrame(records)
    print(f"Loaded SART order for {result['ID'].nunique()} subjects")
    return result


def merge_sart_order(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge SART order information into behavioral data.
    
    Adds a 'sart_order' column (1 or 2) indicating whether each trial
    belongs to the first or second SART of that session.
    
    Parameters
    ----------
    df : pd.DataFrame
        Behavioral data with ID, session, and task columns.
    
    Returns
    -------
    pd.DataFrame
        Data with sart_order column added.
    """
    sart_order_df = load_sart_order()
    
    if sart_order_df.empty:
        df["sart_order"] = np.nan
        return df
    
    # Standardize column names for merging
    df_copy = df.copy()
    
    # Ensure ID is numeric
    if "ID" in df_copy.columns:
        df_copy["ID"] = pd.to_numeric(df_copy["ID"], errors="coerce")
    
    # Standardize task names
    if "task" in df_copy.columns:
        df_copy["task_clean"] = df_copy["task"].str.lower().str.replace("_", "")
        df_copy["task_clean"] = df_copy["task_clean"].replace({
            "sartvisual": "sartvisual",
            "visual": "sartvisual",
            "sartauditiva": "sartauditiva",
            "auditiva": "sartauditiva",
            "sartauditivo": "sartauditiva",
            "auditivo": "sartauditiva",
        })
    elif "Tarea" in df_copy.columns:
        df_copy["task_clean"] = df_copy["Tarea"].str.lower()
        df_copy["task_clean"] = df_copy["task_clean"].replace({
            "visual": "sartvisual",
            "auditiva": "sartauditiva",
            "auditivo": "sartauditiva",
        })
    else:
        df_copy["sart_order"] = np.nan
        return df_copy
    
    # Standardize session
    session_col = "session" if "session" in df_copy.columns else "Sesion"
    if session_col in df_copy.columns:
        df_copy["session_clean"] = df_copy[session_col].astype(str).str.lower()
    else:
        df_copy["sart_order"] = np.nan
        return df_copy
    
    # Merge
    sart_order_df["task_clean"] = sart_order_df["task"]
    sart_order_df["session_clean"] = sart_order_df["session"]
    
    df_merged = df_copy.merge(
        sart_order_df[["ID", "session_clean", "task_clean", "sart_order"]],
        on=["ID", "session_clean", "task_clean"],
        how="left"
    )
    
    # Clean up temporary columns
    df_merged = df_merged.drop(columns=["task_clean", "session_clean"], errors="ignore")
    
    n_with_order = df_merged["sart_order"].notna().sum()
    print(f"Merged SART order: {n_with_order} / {len(df_merged)} observations")
    
    return df_merged


def compute_time_on_task(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute continuous time-on-task index within each session.
    
    Creates a 'time_on_task' column that is a continuous counter of trials
    within each session, starting from the first trial of SART 1 and
    continuing through the last trial of SART 2.
    
    The counter resets for each subject-session combination.
    Order: SART1_Block0_Segment0_Trial0 → ... → SART2_BlockN_SegmentN_TrialN
    
    Parameters
    ----------
    df : pd.DataFrame
        Behavioral data with ID, session, sart_order, block, segment,
        and trial number columns.
    
    Returns
    -------
    pd.DataFrame
        Data with time_on_task column added.
    """
    df_copy = df.copy()
    
    # Ensure sart_order exists
    if "sart_order" not in df_copy.columns:
        df_copy = merge_sart_order(df_copy)
    
    # Identify relevant columns
    id_col = "ID" if "ID" in df_copy.columns else "subject_id"
    session_col = "session" if "session" in df_copy.columns else "Sesion"
    
    # Get block column
    block_col = "block" if "block" in df_copy.columns else None
    
    # Get segment column
    segment_col = "segment" if "segment" in df_copy.columns else None
    
    # Get trial number column (.thisTrialN resets per segment)
    trial_col = None
    for col in [".thisTrialN", "thisTrialN", ".thisN", "thisN"]:
        if col in df_copy.columns:
            trial_col = col
            break
    
    if id_col not in df_copy.columns or session_col not in df_copy.columns:
        print("Warning: Cannot compute time_on_task - missing ID or session columns")
        df_copy["time_on_task"] = np.nan
        return df_copy
    
    # Standardize session
    df_copy["_session_std"] = df_copy[session_col].astype(str).str.lower()
    
    # Create sort keys for proper ordering
    df_copy["_sart_order"] = pd.to_numeric(df_copy.get("sart_order", 1), errors="coerce").fillna(1)
    df_copy["_block"] = pd.to_numeric(df_copy.get(block_col, 0), errors="coerce").fillna(0) if block_col else 0
    df_copy["_segment"] = pd.to_numeric(df_copy.get(segment_col, 0), errors="coerce").fillna(0) if segment_col else 0
    df_copy["_trial"] = pd.to_numeric(df_copy.get(trial_col, 0), errors="coerce").fillna(0) if trial_col else 0
    
    # Sort by subject, session, sart_order, block, segment, trial
    sort_cols = [id_col, "_session_std", "_sart_order", "_block", "_segment", "_trial"]
    df_copy = df_copy.sort_values(sort_cols).reset_index(drop=True)
    
    # Compute cumulative trial index within each subject-session
    # Only count actual trials (rows with condition)
    if "condition" in df_copy.columns:
        is_trial = df_copy["condition"].notna()
    else:
        is_trial = pd.Series([True] * len(df_copy))
    
    df_copy["time_on_task"] = np.nan
    df_copy["time_on_sart"] = np.nan

    
    for (subj, sess), group in df_copy.groupby([id_col, "_session_std"]):
        trial_mask = is_trial.loc[group.index]
        trial_indices = group.index[trial_mask]
        
        # Assign continuous index starting from 1
        df_copy.loc[trial_indices, "time_on_task"] = range(1, len(trial_indices) + 1)
        
    for (subj, sess, sart_num), group in df_copy.groupby([id_col, "_session_std", "_sart_order"]):
        trial_mask = is_trial.loc[group.index]
        trial_indices = group.index[trial_mask]
        
        # Assign continuous index starting from 1 per SART block
        df_copy.loc[trial_indices, "time_on_sart"] = range(1, len(trial_indices) + 1)

    
    # Clean up temporary columns
    df_copy = df_copy.drop(columns=["_session_std", "_sart_order", "_block", "_segment", "_trial"], errors="ignore")
    
    n_with_tot = df_copy["time_on_task"].notna().sum()
    print(f"Computed time_on_task: {n_with_tot} trials indexed")
    
    return df_copy


# =============================================================================
# Sleep-Related Data Loading Functions
# =============================================================================

def propagate_kss(df: pd.DataFrame) -> pd.DataFrame:
    """
    Propagate KSS (sleep_key) values within each block.

    The sleep_key column appears once per block (in the header row with no
    stim/condition). This function forward-fills the value to all trials
    and probes within the same block for each subject-session-task.

    Parameters
    ----------
    df : pd.DataFrame
        Behavioral data with ``sleep_key`` and ``block`` columns.

    Returns
    -------
    pd.DataFrame
        Data with ``kss`` column propagated within each block.
    """
    df_copy = df.copy()

    if "sleep_key" not in df_copy.columns:
        print("Warning: sleep_key column not found in data")
        df_copy["kss"] = np.nan
        return df_copy

    # Convert sleep_key to numeric
    df_copy["kss"] = pd.to_numeric(df_copy["sleep_key"], errors="coerce")

    # Ensure block column exists
    if "block" not in df_copy.columns:
        df_copy["block"] = 0

    # Determine grouping columns
    id_col = "ID" if "ID" in df_copy.columns else "subject_id"
    session_col = "session" if "session" in df_copy.columns else "Sesion"
    task_col = "task" if "task" in df_copy.columns else "Tarea"

    group_cols = [c for c in [id_col, session_col, task_col, "block"] if c in df_copy.columns]

    if group_cols:
        df_copy["kss"] = df_copy.groupby(group_cols, sort=False)["kss"].ffill()
        df_copy["kss"] = df_copy.groupby(group_cols, sort=False)["kss"].bfill()

    n_with_kss = df_copy["kss"].notna().sum()
    print(f"Propagated KSS: {n_with_kss} / {len(df_copy)} observations with KSS values")

    return df_copy


def propagate_drug_key(df: pd.DataFrame) -> pd.DataFrame:
    """
    Propagate perceived drug effect (drug_key) values within each block.

    The drug_key column appears once per block (in the header row before any
    trials, same row pattern as sleep_key). This function forward-fills the
    value to all trials and probes within the same subject-session-task-block
    and renames the result to ``perceived_drug`` for analysis use.

    Parameters
    ----------
    df : pd.DataFrame
        Behavioral data with ``drug_key`` and ``block`` columns.

    Returns
    -------
    pd.DataFrame
        Data with ``perceived_drug`` column propagated within each block.
    """
    df_copy = df.copy()

    if "drug_key" not in df_copy.columns:
        print("Warning: drug_key column not found in data")
        df_copy["perceived_drug"] = np.nan
        return df_copy

    df_copy["perceived_drug"] = pd.to_numeric(df_copy["drug_key"], errors="coerce")

    if "block" not in df_copy.columns:
        df_copy["block"] = 0

    id_col = "ID" if "ID" in df_copy.columns else "subject_id"
    session_col = "session" if "session" in df_copy.columns else "Sesion"
    task_col = "task" if "task" in df_copy.columns else "Tarea"

    group_cols = [c for c in [id_col, session_col, task_col, "block"] if c in df_copy.columns]

    if group_cols:
        df_copy["perceived_drug"] = df_copy.groupby(group_cols, sort=False)["perceived_drug"].ffill()
        df_copy["perceived_drug"] = df_copy.groupby(group_cols, sort=False)["perceived_drug"].bfill()

    n_with_drug = df_copy["perceived_drug"].notna().sum()
    print(f"Propagated perceived_drug: {n_with_drug} / {len(df_copy)} observations with drug_key values")

    return df_copy


def _parse_sleep_hours(value) -> float:
    """
    Parse sleep hours from various formats to decimal hours.

    Handles formats like: 7, 7.0, "7", "7:30", "8:30", "6:45".

    Parameters
    ----------
    value : any
        Raw sleep hours value.

    Returns
    -------
    float
        Sleep hours in decimal format, or NaN if unparseable.
    """
    if pd.isna(value):
        return np.nan

    value_str = str(value).strip()
    if not value_str:
        return np.nan

    # Format "H:MM" (e.g., "7:30" → 7.5)
    if ":" in value_str:
        parts = value_str.split(":")
        try:
            hours = float(parts[0])
            minutes = float(parts[1])
            return hours + minutes / 60.0
        except (ValueError, IndexError):
            return np.nan

    # Plain number
    try:
        return float(value_str)
    except ValueError:
        return np.nan


def load_sleep_hours() -> pd.DataFrame:
    """
    Load self-reported sleep hours from the canonical metadata file.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns: ``ID``, ``session``, ``sleep_hours``.
    """
    from .config import METADATA_FILE

    meta = pd.read_csv(METADATA_FILE)
    sleep_long = (
        meta[["subject_id", "session", "sleep_hours"]]
        .rename(columns={"subject_id": "ID"})
    )
    sleep_long["ID"] = pd.to_numeric(sleep_long["ID"], errors="coerce")
    sleep_long["session"] = sleep_long["session"].str.lower()
    result = sleep_long.dropna(subset=["sleep_hours"]).copy()
    print(f"Loaded sleep hours for {result['ID'].nunique()} subjects, {len(result)} observations")
    return result


def load_gsqs() -> pd.DataFrame:
    """
    Load Groningen Sleep Quality Scale (GSQS-15) scores from the canonical metadata file.

    GSQS-15 is a session-level baseline questionnaire (one value per subject × session).
    Higher scores indicate poorer sleep quality (range 15–90 for this dataset).

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns: ``ID``, ``session``, ``GSQS_15``.
    """
    from .config import METADATA_FILE

    meta = pd.read_csv(METADATA_FILE)
    if "GSQS_15" not in meta.columns:
        print("  WARNING: GSQS_15 column not found in metadata — no GSQS data available")
        return pd.DataFrame(columns=["ID", "session", "GSQS_15"])
    gsqs_long = (
        meta[["subject_id", "session", "GSQS_15"]]
        .rename(columns={"subject_id": "ID"})
    )
    gsqs_long["ID"] = pd.to_numeric(gsqs_long["ID"], errors="coerce")
    gsqs_long["session"] = gsqs_long["session"].str.lower()
    result = gsqs_long.dropna(subset=["GSQS_15"]).copy()
    print(f"Loaded GSQS-15 for {result['ID'].nunique()} subjects, {len(result)} observations")
    return result


def merge_gsqs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge GSQS-15 scores into behavioral data.

    Parameters
    ----------
    df : pd.DataFrame
        Behavioral data with ``ID`` and ``session`` columns.

    Returns
    -------
    pd.DataFrame
        Data with ``GSQS_15`` column added.
    """
    gsqs_df = load_gsqs()

    if gsqs_df.empty:
        df["GSQS_15"] = np.nan
        return df

    df_copy = df.copy()

    if "ID" in df_copy.columns:
        df_copy["ID"] = pd.to_numeric(df_copy["ID"], errors="coerce")

    session_col = "session" if "session" in df_copy.columns else "Sesion"
    if session_col in df_copy.columns:
        df_copy["_session_merge"] = df_copy[session_col].astype(str).str.lower()
    else:
        df_copy["GSQS_15"] = np.nan
        return df_copy

    gsqs_df["_session_merge"] = gsqs_df["session"]

    df_merged = df_copy.merge(
        gsqs_df[["ID", "_session_merge", "GSQS_15"]],
        on=["ID", "_session_merge"],
        how="left"
    )
    df_merged = df_merged.drop(columns=["_session_merge"], errors="ignore")

    n_with_gsqs = df_merged["GSQS_15"].notna().sum()
    print(f"Merged GSQS-15: {n_with_gsqs} / {len(df_merged)} observations")

    return df_merged


def load_pharmacokinetic_columns() -> pd.DataFrame:
    """
    Load anthropometric and dose-timing variables from the canonical metadata file.

    Returns a subject × session table with the columns expected by the
    pharmacokinetic modulators analysis script.

    Returns
    -------
    pd.DataFrame
        Columns: ``ID`` (int), ``session`` (lowercase), ``peso_kg``,
        ``altura_m``, ``bmi``, ``hora_dosis_h`` (decimal hour of pill intake),
        ``tiempo_dosis_sart1_min``, ``tiempo_dosis_sart2_min``.
    """
    from .config import METADATA_FILE

    meta = pd.read_csv(METADATA_FILE)

    def _hhmm_to_decimal(val) -> float:
        """Parse 'HH:MM' string to decimal hours."""
        if pd.isna(val):
            return np.nan
        parts = str(val).strip().split(":")
        if len(parts) != 2:
            return np.nan
        return int(parts[0]) + int(parts[1]) / 60.0

    pharma = meta[[
        "subject_id", "session", "weight_kg", "height_m", "bmi",
        "dose_time", "delta_min_dose_to_sart1", "delta_min_dose_to_sart2",
    ]].copy()
    pharma["hora_dosis_h"] = pharma["dose_time"].apply(_hhmm_to_decimal)
    pharma = pharma.rename(columns={
        "subject_id":              "ID",
        "weight_kg":               "peso_kg",
        "height_m":                "altura_m",
        "delta_min_dose_to_sart1": "tiempo_dosis_sart1_min",
        "delta_min_dose_to_sart2": "tiempo_dosis_sart2_min",
    })
    pharma["ID"] = pd.to_numeric(pharma["ID"], errors="coerce")
    pharma["session"] = pharma["session"].str.lower()
    return pharma[[
        "ID", "session", "peso_kg", "altura_m", "bmi",
        "hora_dosis_h", "tiempo_dosis_sart1_min", "tiempo_dosis_sart2_min",
    ]]


def merge_sleep_hours(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge self-reported sleep hours into behavioral data.

    Parameters
    ----------
    df : pd.DataFrame
        Behavioral data with ``ID`` and ``session`` columns.

    Returns
    -------
    pd.DataFrame
        Data with ``sleep_hours`` column added.
    """
    sleep_df = load_sleep_hours()

    if sleep_df.empty:
        df["sleep_hours"] = np.nan
        return df

    df_copy = df.copy()

    # Ensure ID is numeric
    if "ID" in df_copy.columns:
        df_copy["ID"] = pd.to_numeric(df_copy["ID"], errors="coerce")

    # Standardize session for merging
    session_col = "session" if "session" in df_copy.columns else "Sesion"
    if session_col in df_copy.columns:
        df_copy["_session_merge"] = df_copy[session_col].astype(str).str.lower()
    else:
        df_copy["sleep_hours"] = np.nan
        return df_copy

    sleep_df["_session_merge"] = sleep_df["session"]

    df_merged = df_copy.merge(
        sleep_df[["ID", "_session_merge", "sleep_hours"]],
        on=["ID", "_session_merge"],
        how="left"
    )
    df_merged = df_merged.drop(columns=["_session_merge"], errors="ignore")

    n_with_hours = df_merged["sleep_hours"].notna().sum()
    print(f"Merged sleep hours: {n_with_hours} / {len(df_merged)} observations")

    return df_merged


# =============================================================================
# CONFIDENCE SENSITIVITY HELPERS
# =============================================================================

def merge_confidence_into_markers(
    markers: pd.DataFrame,
    probe_df: pd.DataFrame,
    join_keys: List[str],
    confidence_col: str = "confidence_key",
    normalize: str = "global",
) -> pd.DataFrame:
    """
    Merge probe-level confidence rating into a probe-aggregated markers DataFrame.

    Each probe has a single confidence value; this function propagates it into
    the markers DataFrame (where rows are one per probe × mental-state) so that
    ``confidence_z`` can be used as a covariate in the sensitivity LMM.

    Parameters
    ----------
    markers : pd.DataFrame
        Probe-level aggregated markers (e.g. rt_markers, error_markers, vtc_markers).
        Must contain the columns listed in ``join_keys``.
    probe_df : pd.DataFrame
        Raw probe-level data from ``load_unified_probe_data()``.
        Must contain ``join_keys`` and ``confidence_col``.
    join_keys : List[str]
        Column names to join on (e.g. ``["ID", "session", "task", "segment", "block"]``).
        Only keys present in *both* DataFrames are used.
    confidence_col : str
        Column in ``probe_df`` that holds the confidence rating (default: ``"confidence_key"``).
    normalize : str
        ``"global"`` → global z-score across all observations.
        ``"none"``   → raw values copied as-is into ``confidence_z``.

    Returns
    -------
    pd.DataFrame
        Copy of ``markers`` with ``confidence_raw`` and ``confidence_z`` columns added.
        Rows where ``confidence_z`` is NaN (no matching probe) are **dropped** so that
        they do not cause rank-deficiency in the LMM fit.
    """
    from scipy.stats import zscore as scipy_zscore

    # Resolve join keys to those present in both DataFrames
    valid_keys = [k for k in join_keys if k in markers.columns and k in probe_df.columns]
    if not valid_keys:
        raise ValueError(
            f"No common join keys found between markers and probe_df. "
            f"Requested: {join_keys}"
        )

    # One confidence value per probe — take first() to collapse duplicate rows
    conf = (
        probe_df.groupby(valid_keys, observed=True)[confidence_col]
        .first()
        .reset_index()
        .rename(columns={confidence_col: "confidence_raw"})
    )

    merged = markers.merge(conf, on=valid_keys, how="left")

    n_missing = merged["confidence_raw"].isna().sum()
    if n_missing > 0:
        print(
            f"    [confidence sensitivity] {n_missing} / {len(merged)} rows "
            f"had no matching confidence — dropped"
        )
    merged = merged.dropna(subset=["confidence_raw"]).copy()

    if normalize == "global":
        merged["confidence_z"] = scipy_zscore(merged["confidence_raw"], nan_policy="omit")
    else:
        merged["confidence_z"] = merged["confidence_raw"]

    return merged

    return df_merged
