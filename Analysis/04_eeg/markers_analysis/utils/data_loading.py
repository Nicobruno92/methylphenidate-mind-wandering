"""
Data loading utilities for the EEG markers analysis pipeline.

Handles:
- Globbing and reading *_agg.csv files from data/features/
- Parsing subject/session/task/probe metadata from filenames
- Joining EEG data with treatment assignment (from blinding.csv)
- Extracting a single scalar value per probe per marker
- Probe-level and participant-level outlier detection/removal
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Treatment loading (mirrors behavioral/utils/data_loading.py::load_treatment_data)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Filename parsing
# ---------------------------------------------------------------------------

_FILENAME_RE = re.compile(
    r"^sub-(?P<subject>\d+)"
    r"_ses-(?P<session>[ab])"
    r"_task-(?P<task>[^_]+)"
    r"_probe-(?P<probe_number>\d+)"
    r"_(?P<file_label>[^_]+)"
    r"_(?P<epoch_type>evoked|state|sleep)_agg\.csv$"
)


def _parse_filename(filename: str) -> Optional[Dict[str, str]]:
    """Extract metadata fields from an *_agg.csv filename.

    Parameters
    ----------
    filename:
        Bare filename (not full path).

    Returns
    -------
    dict with keys subject, session, task, probe_number, file_label, epoch_type,
    or None if the filename does not match the expected pattern.
    """
    m = _FILENAME_RE.match(filename)
    if m is None:
        return None
    return m.groupdict()


# ---------------------------------------------------------------------------
# Loading aggregated EEG data
# ---------------------------------------------------------------------------

def load_eeg_aggregated_data(
    features_dir: Path,
    epoch_type: str,
    subjects: Optional[List[str]] = None,
    sessions: Optional[List[str]] = None,
    tasks: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load all *_{epoch_type}_agg.csv files and return a concatenated DataFrame.

    Each file contains one row (one probe observation) with ROI-aggregated EEG
    features. Files are globbed from::

        features_dir/sub-*/ses-*/eeg/junifer_aggregated/*_{epoch_type}_agg.csv

    Parameters
    ----------
    features_dir:
        Root data features directory (e.g., ``data/features``).
    epoch_type:
        One of ``"evoked"``, ``"state"``, or ``"sleep"``.
    subjects:
        If provided, restrict to these subject IDs (zero-padded strings, e.g. ``["05"]``).
        If None, load all.
    sessions:
        If provided, restrict to these session labels (``["a", "b"]``).
    tasks:
        If provided, restrict to these task names.

    Returns
    -------
    pd.DataFrame
        Concatenated data with an added ``subject`` column (zero-padded string)
        and ``mental_state`` column derived from the ``content`` column.
    """
    pattern = f"sub-*/ses-*/eeg/junifer_aggregated/*_{epoch_type}_agg.csv"
    files = sorted(features_dir.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No *_{epoch_type}_agg.csv files found under {features_dir}. "
            "Check that the junifer aggregation pipeline has been run."
        )

    chunks: List[pd.DataFrame] = []
    n_skipped = 0

    for fpath in files:
        meta = _parse_filename(fpath.name)
        if meta is None:
            n_skipped += 1
            continue

        # Subject / session / task filters
        if subjects and meta["subject"] not in subjects:
            continue
        if sessions and meta["session"] not in sessions:
            continue
        if tasks and meta["task"] not in tasks:
            continue

        chunk = pd.read_csv(fpath)

        # Attach metadata parsed from filename (override any duplicates in CSV)
        chunk["subject"] = meta["subject"]
        chunk["session"] = meta["session"]
        chunk["task"] = meta["task"]
        chunk["probe_number"] = int(meta["probe_number"])
        chunk["file_label"] = meta["file_label"]
        chunk["epoch_type"] = epoch_type

        chunks.append(chunk)

    if not chunks:
        raise RuntimeError(
            f"No files passed the subject/session/task filters for epoch_type={epoch_type!r}."
        )

    df = pd.concat(chunks, ignore_index=True)

    if n_skipped:
        print(f"  [data_loading] Skipped {n_skipped} files with unexpected name format.")

    print(
        f"  [data_loading] Loaded {len(df)} rows from {len(chunks)} "
        f"*_{epoch_type}_agg.csv files."
    )
    return df


# ---------------------------------------------------------------------------
# Treatment merging
# ---------------------------------------------------------------------------

def _load_treatment(treatment_file: Path) -> pd.DataFrame:
    """Load blinding.csv and return long-format treatment table.

    Mirrors ``behavioral/utils/data_loading.py::load_treatment_data`` but
    accepts an explicit path to avoid the relative-import chain in that module.

    Parameters
    ----------
    treatment_file:
        Absolute path to ``data/data_collection/blinding.csv``.

    Returns
    -------
    pd.DataFrame
        Columns: ``ID`` (int), ``session`` (str "a"/"b"), ``treatment`` (str).
    """
    raw = pd.read_csv(treatment_file)
    raw["ID"] = raw["Sujeto"].str.extract(r"(\d+)").astype(int)
    clean = raw[["ID", "Sobre A", "Sobre B"]].rename(columns={"Sobre A": "A", "Sobre B": "B"})
    clean = clean.replace("Dosis", "Methylphenidate").replace("Control", "Placebo")
    long = clean.melt(id_vars=["ID"], value_vars=["A", "B"],
                      var_name="session", value_name="treatment")
    long["session"] = long["session"].str.lower()
    return long


def join_treatment(df: pd.DataFrame, treatment_file: Optional[Path] = None) -> pd.DataFrame:
    """Merge treatment assignment into EEG dataframe.

    Parameters
    ----------
    df:
        EEG aggregated data with at least ``subject`` and ``session`` columns.
    treatment_file:
        Path to blinding.csv. If None, read from config.

    Returns
    -------
    pd.DataFrame
        Input dataframe with an added ``treatment`` column.
    """
    from .config import TREATMENT_FILE
    tfile = treatment_file or TREATMENT_FILE
    treatment = _load_treatment(tfile)
    treatment = treatment.rename(columns={"ID": "_id_int"})

    df = df.copy()
    df["_id_int"] = df["subject"].astype(int)

    df = df.merge(treatment, on=["_id_int", "session"], how="left")
    df = df.drop(columns=["_id_int"])

    n_missing = df["treatment"].isna().sum()
    if n_missing:
        print(
            f"  [data_loading] Warning: {n_missing} rows have no treatment assignment "
            "(subject/session not found in blinding.csv)."
        )

    return df


# ---------------------------------------------------------------------------
# QA filter (preprocessing pass/fail)
# ---------------------------------------------------------------------------

_QA_EXCLUDE_ANY_TOKENS = {"any", "all", "*", "exclude"}

# Map fail-reason tokens (the language of the user-facing config) to the
# boolean columns stored in qa_summary.csv. These columns are computed
# per-(subject, session, task, epoch_type) from the underlying numeric
# metrics, so they are safer than parsing the fail_reasons string.
_REASON_TO_BOOL_COL: Dict[str, str] = {
    "max_bad_channels_ratio":         "too_many_bad_channels",
    "max_bad_epochs_ratio":           "too_many_bad_epochs",
    "variance_budget_exceeded":       "variance_budget_exceeded",
    "max_ica_excluded_ratio":         "too_many_ica_excluded",
    "min_line_noise_db_improvement":  "low_line_noise_suppression",
    "ocular_ic_required":             "no_ocular_ic_detected_with_eog",
    "min_epochs_kept":                "too_few_epochs",
}


def apply_qa_filter(
    df: pd.DataFrame,
    epoch_type: str,
    qa_summary_file: Path,
    exclude_on: Any = "none",
    on_missing: str = "exclude",
) -> pd.DataFrame:
    """Drop probes whose preprocessing run was flagged in qa_summary.csv.

    QA records are matched on (subject, session, task, epoch_type). Rejection
    is decided from the per-epoch_type boolean columns (``too_many_bad_epochs``,
    ``too_many_bad_channels``, ``variance_budget_exceeded``,
    ``too_many_ica_excluded``, ``low_line_noise_suppression``,
    ``no_ocular_ic_detected_with_eog``) rather than parsing the
    ``fail_reasons`` string — the booleans come straight from the underlying
    numeric metrics so they are robust to historical inconsistencies in the
    string column.

    Parameters
    ----------
    df:
        Probe-level dataframe (must contain ``subject``, ``session``, ``task``).
    epoch_type:
        Marker's epoch type (``"evoked"``, ``"state"`` or ``"sleep"``); QA is
        recorded separately per epoch type so we filter the QA table first.
    qa_summary_file:
        Absolute path to ``qa_summary.csv``.
    exclude_on:
        Controls which runs are dropped.

        - ``"none"`` — no QA filtering, return ``df`` unchanged.
        - ``"any"`` (or ``"all"``/``"exclude"``) — drop every run with
          ``passed == False`` regardless of reason.
        - ``list[str]`` — drop only runs that trip at least one of the listed
          fail-reason tokens (mapped to the corresponding boolean column in
          ``qa_summary.csv``). Other failure reasons are ignored.
    on_missing:
        ``"exclude"`` → drop probes with no matching QA record (strict).
        ``"include"`` → keep them (permissive).
        Ignored when ``exclude_on == "none"``.

    Returns
    -------
    pd.DataFrame
        Filtered probe-level dataframe.
    """
    # ── No-op short-circuit ──────────────────────────────────────────────
    if exclude_on is None or (
        isinstance(exclude_on, str) and exclude_on.lower() == "none"
    ) or (isinstance(exclude_on, (list, tuple)) and len(exclude_on) == 0):
        print(f"  [qa_filter] epoch_type={epoch_type}: disabled (exclude_on=none).")
        return df

    if on_missing not in {"exclude", "include"}:
        raise ValueError(
            f"on_missing must be 'exclude' or 'include', got {on_missing!r}."
        )

    # Decide rejection mode
    if isinstance(exclude_on, str):
        token = exclude_on.lower()
        if token in _QA_EXCLUDE_ANY_TOKENS:
            mode = "any"
            reason_tokens: List[str] = []
        else:
            mode = "reasons"
            reason_tokens = [exclude_on]
    elif isinstance(exclude_on, (list, tuple)):
        mode = "reasons"
        reason_tokens = [str(t) for t in exclude_on]
    else:
        raise TypeError(
            f"exclude_on must be 'none', 'any', or a list of fail-reason "
            f"tokens; got {type(exclude_on).__name__}."
        )

    if mode == "reasons":
        unknown = [t for t in reason_tokens if t not in _REASON_TO_BOOL_COL]
        if unknown:
            raise ValueError(
                f"Unknown fail-reason token(s): {unknown}. "
                f"Allowed: {sorted(_REASON_TO_BOOL_COL)}."
            )
        bool_cols = [_REASON_TO_BOOL_COL[t] for t in reason_tokens]
    else:
        bool_cols = []

    qa = pd.read_csv(qa_summary_file)
    qa = qa[qa["epoch_type"] == epoch_type].copy()

    # Normalise keys (df.subject is zero-padded string, qa.subject is integer;
    # qa.session may be NaN for legacy rows — drop those to avoid spurious
    # matches and the resulting cross-session collapse).
    qa["subject"] = qa["subject"].astype(int)
    qa = qa.dropna(subset=["session"]).copy()
    qa["session"] = qa["session"].astype(str).str.lower()

    # Compute per-row rejection flag from the relevant boolean columns
    if mode == "any":
        qa["_rejected"] = ~qa["passed"].astype("boolean").fillna(False)
    else:
        missing_cols = [c for c in bool_cols if c not in qa.columns]
        if missing_cols:
            raise KeyError(
                f"qa_summary.csv missing expected columns {missing_cols}. "
                "Re-run preprocessing or regenerate the summary."
            )
        qa["_rejected"] = qa[bool_cols].astype("boolean").fillna(False).any(axis=1)

    # qa_summary.csv accumulates one row per preprocessing run, so the same
    # (subject, session, task, epoch_type) may appear multiple times across
    # successive reruns. Keep the LAST occurrence — that reflects the most
    # recent preprocessing verdict, i.e. the one matching the data currently
    # on disk under data/features/.
    qa_keep = qa[["subject", "session", "task", "_rejected"]].drop_duplicates(
        subset=["subject", "session", "task"], keep="last"
    )

    df = df.copy()
    df["_subject_int"] = df["subject"].astype(int)
    df["_session_lc"] = df["session"].astype(str).str.lower()
    qa_keep = qa_keep.rename(
        columns={"subject": "_subject_int", "session": "_session_lc"}
    )
    merged = df.merge(qa_keep, on=["_subject_int", "_session_lc", "task"], how="left")

    has_qa = merged["_rejected"].notna()
    rejected = has_qa & merged["_rejected"].astype("boolean").fillna(False)

    if on_missing == "exclude":
        keep_mask = has_qa & ~rejected
    else:  # "include"
        keep_mask = ~rejected  # drop only explicit rejections, keep the rest

    n_in = len(merged)
    n_kept = int(keep_mask.sum())
    n_rejected = int(rejected.sum())
    n_no_qa = int((~has_qa).sum())

    crit_str = "any-fail" if mode == "any" else f"reasons={reason_tokens}"
    print(
        f"  [qa_filter] epoch_type={epoch_type}: kept {n_kept}/{n_in} probes "
        f"(rejected={n_rejected}, no_qa_record={n_no_qa}, "
        f"on_missing={on_missing}, {crit_str})."
    )

    out = merged[keep_mask].drop(columns=["_subject_int", "_session_lc", "_rejected"])
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Marker extraction
# ---------------------------------------------------------------------------

def _extract_ratio_marker(
    df: pd.DataFrame,
    marker_name: str,
    marker_cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Compute a per-probe ratio marker from two ROI-averaged frequency bands.

    For each probe, averages the numerator ROI columns, averages the denominator
    ROI columns, and divides. Column pattern: ``{prefix}_{roi}_trimmean``.

    Parameters
    ----------
    df:
        Aggregated EEG dataframe.
    marker_name:
        Name for the new column (e.g., ``"frontal_theta_beta_ratio"``).
    marker_cfg:
        Marker config dict with keys ``numerator_prefix``, ``denominator_prefix``,
        and ``rois``.

    Returns
    -------
    pd.DataFrame
        Input df with an added column ``marker_name``.
    """
    num_prefix = marker_cfg["numerator_prefix"]
    den_prefix = marker_cfg["denominator_prefix"]
    rois = marker_cfg["rois"]

    num_cols = [f"{num_prefix}_{roi}_trimmean" for roi in rois]
    den_cols = [f"{den_prefix}_{roi}_trimmean" for roi in rois]

    missing = [c for c in num_cols + den_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"Ratio marker '{marker_name}': expected ROI columns not found in data: {missing}. "
            "Check numerator_prefix, denominator_prefix, and rois in config.yaml."
        )

    df = df.copy()
    num_mean = df[num_cols].mean(axis=1)
    den_mean = df[den_cols].mean(axis=1)
    df[marker_name] = num_mean / den_mean
    return df


def extract_marker(
    df: pd.DataFrame,
    marker_name: str,
    marker_cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Average specified ROI columns into a single scalar per row.

    Column pattern: ``{column_prefix}_{roi}_trimmean``

    For ``marker_type: ratio`` entries, computes
    ``mean(numerator_ROIs) / mean(denominator_ROIs)`` per probe instead.

    Parameters
    ----------
    df:
        Aggregated EEG dataframe.
    marker_name:
        Name for the new column (e.g., ``"frontal_theta"``).
    marker_cfg:
        Marker config dict.  Standard markers require ``column_prefix`` and
        ``rois``; ratio markers require ``numerator_prefix``,
        ``denominator_prefix``, and ``rois``.

    Returns
    -------
    pd.DataFrame
        Input df with an added column ``marker_name`` containing the
        row-wise scalar value.
    """
    if marker_cfg.get("marker_type") == "ratio":
        return _extract_ratio_marker(df, marker_name, marker_cfg)

    prefix = marker_cfg["column_prefix"]
    rois = marker_cfg["rois"]

    roi_cols = [f"{prefix}_{roi}_trimmean" for roi in rois]
    missing = [c for c in roi_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"Marker '{marker_name}': expected ROI columns not found in data: {missing}. "
            "Check column_prefix and rois in config.yaml."
        )

    df = df.copy()
    df[marker_name] = df[roi_cols].mean(axis=1)
    return df


# ---------------------------------------------------------------------------
# Outlier detection
# ---------------------------------------------------------------------------

def detect_outliers(
    series: pd.Series,
    method: str,
    threshold: float,
) -> pd.Series:
    """Return a boolean mask (True = outlier) for a numeric Series.

    Parameters
    ----------
    series:
        1-D numeric series to inspect.
    method:
        One of ``"iqr"``, ``"zscore"``, ``"modified_zscore"``.
    threshold:
        IQR multiplier (for ``"iqr"``) or SD / MAD units (for z-score methods).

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

    raise ValueError(f"Unknown outlier method: {method!r}. Use iqr, zscore, or modified_zscore.")


def remove_probe_outliers(
    df: pd.DataFrame,
    marker_name: str,
    method: str,
    threshold: float,
    scope: str = "within_subject",
) -> Tuple[pd.DataFrame, int]:
    """Remove probe-level marker outliers using the specified scope.

    Parameters
    ----------
    df:
        Analysis dataframe.
    marker_name:
        Column name of the EEG marker.
    method:
        Outlier detection method (``"iqr"``, ``"zscore"``, ``"modified_zscore"``).
    threshold:
        Outlier threshold (IQR multiplier if method=iqr, SD/MAD units otherwise).
    scope:
        ``"global"`` — statistics computed over the full sample (all subjects).
        ``"within_subject"`` — statistics computed per subject independently.

    Returns
    -------
    (filtered_df, n_removed) — dataframe without outlier rows, count of removed rows.
    """
    if method == "none":
        return df, 0

    if scope == "global":
        is_outlier = detect_outliers(df[marker_name], method, threshold)
    elif scope == "within_subject":
        is_outlier = df.groupby("subject")[marker_name].transform(
            lambda s: detect_outliers(s, method, threshold)
        )
    else:
        raise ValueError(f"Unknown outlier scope: {scope!r}. Use 'global' or 'within_subject'.")

    n_removed = int(is_outlier.sum())
    return df[~is_outlier].copy(), n_removed


def remove_participant_outliers(
    df: pd.DataFrame,
    marker_name: str,
    exclusion_sd: float,
    min_probes: int,
) -> Tuple[pd.DataFrame, List[str]]:
    """Exclude participants with extreme mean marker values or too few probes.

    Parameters
    ----------
    df:
        Analysis dataframe (after probe-level outlier removal).
    marker_name:
        Column name of the EEG marker.
    exclusion_sd:
        Exclude participants whose subject-mean deviates more than this many
        SDs from the grand mean.
    min_probes:
        Minimum number of probes required to keep a participant.

    Returns
    -------
    (filtered_df, excluded_subjects)
    """
    subj_stats = df.groupby("subject")[marker_name].agg(["mean", "count"]).reset_index()
    subj_stats.columns = ["subject", "subj_mean", "probe_count"]

    excluded: List[str] = []

    # Exclude on probe count
    low_count = subj_stats[subj_stats["probe_count"] < min_probes]["subject"].tolist()
    excluded.extend(low_count)

    # Exclude on grand-mean deviation (only from subjects not already excluded)
    remaining = subj_stats[~subj_stats["subject"].isin(excluded)]
    if len(remaining) > 1:
        grand_mean = remaining["subj_mean"].mean()
        grand_sd   = remaining["subj_mean"].std(ddof=1)
        if grand_sd > 0:
            extremes = remaining[
                (remaining["subj_mean"] - grand_mean).abs() > exclusion_sd * grand_sd
            ]["subject"].tolist()
            excluded.extend(extremes)

    df_filtered = df[~df["subject"].isin(excluded)].copy()
    return df_filtered, excluded


# ---------------------------------------------------------------------------
# Build per-marker analysis dataframe
# ---------------------------------------------------------------------------

def build_analysis_df(
    features_dir: Path,
    marker_name: str,
    marker_cfg: Dict[str, Any],
    mental_state_mapping: Dict[str, str],
    key_mental_states: List[str],
    reference_mental_state: str,
    reference_treatment: str = "Placebo",
    subjects: Optional[List[str]] = None,
    sessions: Optional[List[str]] = None,
    tasks: Optional[List[str]] = None,
    _cache: Optional[Dict[str, pd.DataFrame]] = None,
    filter_to_key_states: bool = True,
) -> pd.DataFrame:
    """Load, join treatment, and extract a single marker into an analysis-ready df.

    Parameters
    ----------
    features_dir:
        Root data/features directory.
    marker_name:
        Name of the marker (key in config.yaml ``markers``).
    marker_cfg:
        Marker configuration dict.
    mental_state_mapping:
        Maps content-column values to canonical mental state labels.
    key_mental_states:
        Ordered list of mental state labels to keep.
    reference_mental_state:
        Reference level for the mental_state Categorical.
    subjects:
        Optional subject filter.
    sessions:
        Optional session filter.
    tasks:
        Optional task filter.
    _cache:
        Optional dict for caching raw per-epoch-type dataframes to avoid
        re-reading the same files for multiple markers.
    filter_to_key_states:
        If True (default), filter rows to ``key_mental_states`` and create an
        ordered Categorical for ``mental_state``.  Set to False when the caller
        needs the full probe distribution (e.g. to compute within-subject
        z-score normalisation across all mental states before filtering).

    Returns
    -------
    pd.DataFrame
        Columns: subject, session, task, probe_number, mental_state,
        treatment, {marker_name}.
        When ``filter_to_key_states=False``, ``mental_state`` is a plain string
        column containing all observed states.
    """
    epoch_type = marker_cfg["epoch_type"]

    # Load raw data (use cache if available)
    if _cache is not None and epoch_type in _cache:
        raw = _cache[epoch_type]
    else:
        raw = load_eeg_aggregated_data(
            features_dir=features_dir,
            epoch_type=epoch_type,
            subjects=subjects,
            sessions=sessions,
            tasks=tasks,
        )
        raw = join_treatment(raw, treatment_file=None)  # reads from config

        # Apply preprocessing QA filter (drops failed subject/session/task runs)
        from .config import QA_SUMMARY_FILE, QA_EXCLUDE_ON, QA_ON_MISSING
        if QA_SUMMARY_FILE is not None:
            raw = apply_qa_filter(
                df=raw,
                epoch_type=epoch_type,
                qa_summary_file=QA_SUMMARY_FILE,
                exclude_on=QA_EXCLUDE_ON,
                on_missing=QA_ON_MISSING,
            )

        if _cache is not None:
            _cache[epoch_type] = raw

    # Extract marker value
    df = extract_marker(raw, marker_name, marker_cfg)

    # Map content → mental_state
    if "content" in df.columns:
        df["mental_state"] = df["content"].map(mental_state_mapping)
    else:
        # Fall back to file_label (onTask/offTask binary)
        label_map = {"onTask": "on-task", "offTask": "off-task"}
        df["mental_state"] = df["file_label"].map(label_map)

    # Always drop rows where marker / treatment / task are missing
    df = df.dropna(subset=[marker_name, "treatment", "task"]).copy()

    # Optionally filter to key mental states and create ordered Categoricals.
    # When filter_to_key_states=False the caller keeps all probes so that
    # within-subject z-score normalisation is computed on the full distribution
    # before the key-state filter is applied downstream.
    if filter_to_key_states:
        df = df[df["mental_state"].isin(key_mental_states)].copy()

        other_states = [s for s in key_mental_states if s != reference_mental_state]
        df["mental_state"] = pd.Categorical(
            df["mental_state"],
            categories=[reference_mental_state] + other_states,
            ordered=False,
        )

    # Treatment Categorical (reference level always required for model contrasts)
    other_treatments = [t for t in df["treatment"].unique() if t != reference_treatment]
    df["treatment"] = pd.Categorical(
        df["treatment"],
        categories=[reference_treatment] + other_treatments,
        ordered=False,
    )

    keep_cols = ["subject", "session", "task", "probe_number", "mental_state",
                 "treatment", "n_epochs", marker_name]
    keep_cols = [c for c in keep_cols if c in df.columns]
    return df[keep_cols].reset_index(drop=True)
