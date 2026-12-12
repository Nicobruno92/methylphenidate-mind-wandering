"""Helper functions for the Wandering Mind ERP pipeline.

Handles BIDS-compliant path building, event parsing from harmonized
annotations, probe labeling with categorical responses, outlier detection,
and evoked file I/O.

Annotation format (from data_harmonization):
  Trial: go/correct/probe-N/trial-M/distance-D/ONTASK/content/confidence/depth/confidenceX/depthY
  Probe: THOUGHT_PROBE/probe-N/ONTASK/content/confidence/depth/confidenceX/depthY
"""

import os
import re
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import mne


# =============================================================================
# CONFIGURATION LOADING
# =============================================================================

def load_yaml_config(path: str) -> Dict:
    """Load YAML configuration file using PyYAML-safe loader."""
    import yaml

    with open(path, "r") as f:
        return yaml.safe_load(f)


# =============================================================================
# TREATMENT (BLINDING) MAP
# =============================================================================

def load_treatment_map(treatment_path: str) -> Dict[str, Dict[str, str]]:
    """
    Load the crossover drug assignment (actual treatment) per subject-session.

    Replicates ``load_treatment_data`` from ``Analysis/05_behavioral/utils/data_loading.py``
    so that ERP treatment analyses compare Methylphenidate vs Placebo using the
    same ground truth as the behavioral pipeline.

    Expected CSV schema (``data/data_collection/blinding.csv``):

    ======  =======  =======
    Sujeto  Sobre A  Sobre B
    ======  =======  =======
    S1      Control  Dosis
    S2      Dosis    Control
    ...     ...      ...
    ======  =======  =======

    Values ``Dosis`` are mapped to ``Methylphenidate`` and ``Control`` to
    ``Placebo``.  Subject identifiers are normalized to zero-padded two-digit
    strings (``"S3"`` → ``"03"``) to match the rest of the ERP pipeline.

    Parameters
    ----------
    treatment_path : str
        Absolute or project-relative path to ``blinding.csv``.

    Returns
    -------
    dict
        Nested mapping ``{subject: {session_letter: drug_name}}``, e.g.
        ``{"03": {"a": "Methylphenidate", "b": "Placebo"}}``.
    """
    if not os.path.exists(treatment_path):
        raise FileNotFoundError(
            f"Treatment (blinding) file not found: {treatment_path}"
        )

    df = pd.read_csv(treatment_path)
    required = {"Sujeto", "Sobre A", "Sobre B"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns in treatment file "
            f"{treatment_path}: {sorted(missing)}"
        )

    drug_rename = {"Dosis": "Methylphenidate", "Control": "Placebo"}
    result: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        sujeto = str(row["Sujeto"]).strip()
        m = re.match(r"^S0*(\d+)$", sujeto, flags=re.IGNORECASE)
        if not m:
            continue
        subj_str = f"{int(m.group(1)):02d}"
        session_map: Dict[str, str] = {}
        for ses_letter, col in [("a", "Sobre A"), ("b", "Sobre B")]:
            raw_val = row.get(col)
            if pd.isna(raw_val):
                continue
            drug = drug_rename.get(str(raw_val).strip())
            if drug is not None:
                session_map[ses_letter] = drug
        if session_map:
            result[subj_str] = session_map
    return result


# =============================================================================
# BIDS PATH BUILDING (with session support)
# =============================================================================

def build_derivative_dir(
    derivatives_root: str,
    subject: str,
    session: Optional[str] = None,
    datatype: str = "eeg",
) -> str:
    """
    Build derivatives directory for a subject (and optional session).

    Parameters
    ----------
    derivatives_root : str
        Root of the derivatives tree.
    subject : str
        Subject identifier (e.g. "03").
    session : str, optional
        Session identifier (e.g. "a"). If provided, adds ses-X level.
    datatype : str
        Data type subdirectory (default "eeg").

    Returns
    -------
    str
        Absolute path to the derivatives directory (created if needed).
    """
    parts = [os.path.abspath(derivatives_root), f"sub-{subject}"]
    if session:
        parts.append(f"ses-{session}")
    parts.append(datatype)
    out_dir = os.path.join(*parts)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def build_evoked_dir(
    features_root: str,
    subject: str,
    session: Optional[str] = None,
) -> str:
    """
    Build mne-evokeds directory for a subject (and optional session).

    Structure: features/sub-XX/[ses-Y/]eeg/mne-evokeds/
    """
    parts = [os.path.abspath(features_root), f"sub-{subject}"]
    if session:
        parts.append(f"ses-{session}")
    parts.extend(["eeg", "mne-evokeds"])
    out_dir = os.path.join(*parts)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def make_derivative_fname(
    subject: str,
    task: str,
    suffix: str,
    desc: Optional[str],
    extension: str,
    session: Optional[str] = None,
) -> str:
    """
    Build derivative filename following BIDS naming with optional session.

    Example: sub-03_ses-a_task-sartvisual_desc-probe-001_spontaneous_ave.fif
    """
    parts = [f"sub-{subject}"]
    if session:
        parts.append(f"ses-{session}")
    parts.append(f"task-{task}")
    if desc:
        parts.append(f"desc-{desc}")
    parts.append(f"{suffix}{extension}")
    return "_".join(parts)


# =============================================================================
# EPOCH READING (with session support)
# =============================================================================

def derivative_epochs_path(
    derivatives_root: str,
    subject: str,
    task: str,
    session: Optional[str] = None,
    desc: Optional[str] = None,
) -> Optional[str]:
    """
    Return the absolute path to a derivative epoch FIF, or None if missing.

    Use this before :func:`read_derivative_epochs` to detect missing inputs
    without relying on exception flow control.
    """
    out_dir = build_derivative_dir(
        derivatives_root, subject, session=session, datatype="eeg"
    )
    fname = make_derivative_fname(
        subject, task, suffix="epo", desc=desc, extension=".fif", session=session
    )
    path = os.path.join(out_dir, fname)
    return path if os.path.exists(path) else None


def read_derivative_epochs(
    derivatives_root: str,
    subject: str,
    task: str,
    session: Optional[str] = None,
    desc: Optional[str] = None,
    preload: bool = False,
    proj: bool | str = True,
    bids_root: Optional[str] = None,
) -> Tuple[mne.Epochs, str, str]:
    """
    Read derivative epochs saved by the preprocessing pipeline.

    Parameters
    ----------
    derivatives_root : str
        Root of the derivatives directory.
    subject : str
        Subject identifier.
    task : str
        Task name (e.g. "sartvisual").
    session : str, optional
        Session identifier (e.g. "a").
    desc : str, optional
        Description tag in the filename.
    preload : bool
        Whether to preload data.
    proj : bool or str
        Projection handling.
    bids_root : str, optional
        BIDS root (used by some helpers).

    Returns
    -------
    epochs : mne.Epochs
        Loaded epochs object.
    events_tsv : str
        Path to events.tsv sidecar.
    events_json : str
        Path to events.json sidecar.
    """
    out_dir = build_derivative_dir(
        derivatives_root, subject, session=session, datatype="eeg"
    )
    fname = make_derivative_fname(
        subject, task, suffix="epo", desc=desc, extension=".fif", session=session
    )
    path = os.path.join(out_dir, fname)

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    try:
        epochs = mne.read_epochs(path, proj=proj, preload=preload, verbose=False)
    except TypeError:
        epochs = mne.read_epochs(path, preload=preload, verbose=False)

    events_tsv = path.replace(".fif", "_events.tsv")
    events_json = path.replace(".fif", "_events.json")
    return epochs, events_tsv, events_json


# =============================================================================
# EVENT PARSING (harmonized annotation format)
# =============================================================================

def parse_events_tsv(events_tsv_path: str) -> pd.DataFrame:
    """
    Read events.tsv into a DataFrame.

    Expected columns: onset, duration, description, event_id
    """
    if not os.path.exists(events_tsv_path):
        raise FileNotFoundError(events_tsv_path)
    df = pd.read_csv(events_tsv_path, sep="\t")
    required = {"onset", "duration", "description", "event_id"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in events.tsv: {sorted(missing)}")
    # Preserve row order to map directly to epochs order
    df = df.reset_index().rename(columns={"index": "row_index"})
    return df


def enrich_events_with_parsed_fields(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse harmonized event descriptions to extract structured fields.

    Harmonized trial format:
        go/correct/probe-N/trial-M/distance-D/ONTASK/content/confidence/depth/confidenceX/depthY

    Extracted fields:
        trial_type, correctness, probe_number, trial_in_segment,
        distance_to_probe, task_status, content, confidence_text,
        depth_text, confidence_num, depth_num

    Parameters
    ----------
    df : pd.DataFrame
        Events dataframe with 'description' column.

    Returns
    -------
    pd.DataFrame
        Enriched dataframe with parsed fields.
    """
    if df is None or df.empty:
        return df

    result_df = df.copy()
    desc = result_df["description"].fillna("").astype(str)

    # -- Trial type --
    result_df["trial_type"] = "unknown"
    result_df.loc[desc.str.startswith("go/"), "trial_type"] = "go"
    result_df.loc[desc.str.startswith("nogo/"), "trial_type"] = "nogo"

    # -- Correctness --
    result_df["correctness"] = "unknown"
    result_df.loc[desc.str.contains("/correct/"), "correctness"] = "correct"
    result_df.loc[desc.str.contains("/incorrect/"), "correctness"] = "incorrect"

    # -- Probe number: probe-N --
    m_probe = desc.str.extract(r"/probe-(\d+)/", expand=False)
    result_df["probe_number"] = pd.to_numeric(m_probe, errors="coerce").astype("Int64")

    # -- Trial number in segment: trial-M --
    m_trial = desc.str.extract(r"/trial-(\d+)/", expand=False)
    result_df["trial_in_segment"] = pd.to_numeric(m_trial, errors="coerce").astype("Int64")

    # -- Distance to probe: distance-D (0-based, 0 = last trial before probe) --
    m_dist = desc.str.extract(r"/distance-(\d+)/", expand=False)
    result_df["distance_to_probe"] = pd.to_numeric(m_dist, errors="coerce").astype("Int64")

    # -- Task status: ONTASK / OFFTASK --
    result_df["task_status"] = "unknown"
    result_df.loc[desc.str.contains("/ONTASK/"), "task_status"] = "ONTASK"
    result_df.loc[desc.str.contains("/OFFTASK/"), "task_status"] = "OFFTASK"

    # -- Content category (thought probe response) --
    # Content is the field after ONTASK/OFFTASK in the harmonized format
    _content_pattern = r"/(?:ONTASK|OFFTASK)/([^/]+)/"
    m_content = desc.str.extract(_content_pattern, expand=False)
    result_df["content"] = m_content.fillna("unknown")

    # -- Confidence text --
    # Position: after content, before depth
    # Pattern: .../content/confidence_text/depth_text/confidenceN/depthM
    _parts_pattern = r"/(?:ONTASK|OFFTASK)/([^/]+)/([^/]+)/([^/]+)/confidence(\w+)/depth(\w+)"
    parts_match = desc.str.extract(_parts_pattern, expand=True)
    if parts_match.shape[1] >= 5:
        result_df["confidence_text"] = parts_match[1].fillna("unknown")
        result_df["depth_text"] = parts_match[2].fillna("unknown")
        result_df["confidence_num"] = pd.to_numeric(parts_match[3], errors="coerce")
        result_df["depth_num"] = pd.to_numeric(parts_match[4], errors="coerce")
    else:
        result_df["confidence_text"] = "unknown"
        result_df["depth_text"] = "unknown"
        result_df["confidence_num"] = np.nan
        result_df["depth_num"] = np.nan

    return result_df


# =============================================================================
# PROBE LABELING (categorical)
# =============================================================================

def label_probe_category(
    events_df: pd.DataFrame,
    ontask_labels: Optional[List[str]] = None,
) -> pd.Series:
    """
    Determine the content category label per probe.

    Instead of thresholding a continuous on/off rating, this extracts the
    categorical content response from the harmonized annotations.

    Parameters
    ----------
    events_df : pd.DataFrame
        Events dataframe with 'probe_number' and 'content' columns
        (output of enrich_events_with_parsed_fields).
    ontask_labels : list of str, optional
        Content labels classified as on-task. Default: ["on-task"].

    Returns
    -------
    pd.Series
        Series indexed by probe_number with the content category as value.
        Values like: "on-task", "spontaneous", "deliberate", etc.
    """
    if ontask_labels is None:
        ontask_labels = ["on-task"]

    df = events_df.copy()
    # Get the most frequent content label per probe (mode)
    probe_content = df.groupby("probe_number")["content"].agg(
        lambda x: x.mode().iloc[0] if not x.mode().empty else "unknown"
    )
    return probe_content


# =============================================================================
# TRIAL SELECTION
# =============================================================================

def select_trials_for_probes(
    events_df: pd.DataFrame,
    distance_min: int,
    distance_max: int,
    min_required_distances: int,
    filter_go: bool = True,
    filter_correct: bool = False,
) -> pd.DataFrame:
    """
    Filter events to keep only the desired trials per probe.

    Aligned with markers_analysis trial selection:
    filter_go=True, filter_correct=False keeps all go trials regardless of
    correctness (omissions are excluded as non-go, but commission errors are kept).

    Parameters
    ----------
    events_df : pd.DataFrame
        Enriched events dataframe.
    distance_min : int
        Minimum distance to probe (inclusive). In harmonized format, 0 = closest.
    distance_max : int
        Maximum distance to probe (inclusive).
    min_required_distances : int
        Minimum distinct distance values required per probe.
    filter_go : bool
        If True, keep only go trials. Default True.
    filter_correct : bool
        If True, additionally keep only correct trials. Default False.

    Returns
    -------
    pd.DataFrame
        Filtered events dataframe.
    """
    df = events_df.copy()

    if filter_go:
        df = df[df["trial_type"] == "go"]
    if filter_correct:
        df = df[df["correctness"] == "correct"]

    # Keep distance in [distance_min, distance_max]
    df = df[df["distance_to_probe"].notna()]
    df = df[
        (df["distance_to_probe"] >= distance_min)
        & (df["distance_to_probe"] <= distance_max)
    ]

    # Only rows with a valid probe_number
    df = df[df["probe_number"].notna()]

    # Require at least N distinct distances present
    if isinstance(min_required_distances, (int, np.integer)) and min_required_distances > 0:
        keep_idx: List[int] = []
        for _probe, g in df.groupby("probe_number", sort=False):
            distances = sorted(set(int(x) for x in g["distance_to_probe"].values.tolist()))
            if len(distances) >= int(min_required_distances):
                keep_idx.extend(g.index.tolist())
        df = df.loc[sorted(keep_idx)]

    return df


# =============================================================================
# OUTLIER DETECTION
# =============================================================================

def detect_outlier_epochs(
    epochs: mne.Epochs,
    events_df: pd.DataFrame,
    probe_number: int,
    baseline_distance_min: int,
    baseline_distance_max: int,
    min_baseline_epochs: int,
    z_threshold: float,
) -> Tuple[List[int], Dict[str, float]]:
    """
    Detect outlier epochs for a specific probe using z-score thresholding.

    Uses a broader range of epochs to compute baseline statistics for more
    reliable outlier detection.

    Parameters
    ----------
    epochs : mne.Epochs
        All epochs for this subject-session-task.
    events_df : pd.DataFrame
        Events dataframe with distance_to_probe, probe_number, epoch_index.
    probe_number : int
        Probe number to process.
    baseline_distance_min : int
        Minimum distance for baseline statistics (e.g. 0).
    baseline_distance_max : int
        Maximum distance for baseline statistics (e.g. 9).
    min_baseline_epochs : int
        Minimum number of epochs for reliable statistics.
    z_threshold : float
        Z-score threshold for outlier detection.

    Returns
    -------
    valid_indices : list of int
        Epoch indices that are not outliers.
    stats : dict
        Outlier detection statistics.
    """
    baseline_mask = (
        (events_df["probe_number"] == probe_number)
        & (events_df["distance_to_probe"] >= baseline_distance_min)
        & (events_df["distance_to_probe"] <= baseline_distance_max)
        & (events_df["distance_to_probe"].notna())
    )

    baseline_indices = events_df.loc[baseline_mask, "epoch_index"].astype(int).tolist()

    if len(baseline_indices) < min_baseline_epochs:
        return [], {
            "n_total": 0,
            "n_baseline_epochs": len(baseline_indices),
            "n_outliers": 0,
            "n_valid": 0,
            "mean": np.nan,
            "std": np.nan,
            "z_threshold": z_threshold,
        }

    # Get baseline epochs for computing statistics
    baseline_epochs = epochs.copy()[baseline_indices]

    # Compute RMS across channels and time for each epoch
    baseline_data = baseline_epochs.get_data()
    baseline_rms = np.sqrt(np.mean(baseline_data ** 2, axis=(1, 2)))

    baseline_mean = np.mean(baseline_rms)
    baseline_std = np.std(baseline_rms, ddof=1)

    if baseline_std == 0:
        return baseline_indices, {
            "n_total": len(baseline_indices),
            "n_baseline_epochs": len(baseline_indices),
            "n_outliers": 0,
            "n_valid": len(baseline_indices),
            "mean": float(baseline_mean),
            "std": float(baseline_std),
            "z_threshold": z_threshold,
        }

    # Compute z-scores and identify valid epochs
    z_scores = np.abs((baseline_rms - baseline_mean) / baseline_std)
    valid_mask = z_scores <= z_threshold
    valid_indices = [baseline_indices[i] for i in range(len(baseline_indices)) if valid_mask[i]]

    stats = {
        "n_total": len(baseline_indices),
        "n_baseline_epochs": len(baseline_indices),
        "n_outliers": len(baseline_indices) - len(valid_indices),
        "n_valid": len(valid_indices),
        "mean": float(baseline_mean),
        "std": float(baseline_std),
        "z_threshold": z_threshold,
    }

    return valid_indices, stats


# =============================================================================
# EVOKED I/O
# =============================================================================

def save_evoked(
    evoked: mne.Evoked,
    features_root: str,
    subject: str,
    task: str,
    desc: Optional[str],
    session: Optional[str] = None,
    overwrite: bool = True,
    extra_meta: Optional[Dict] = None,
) -> str:
    """
    Save an MNE Evoked as a feature file in BIDS structure.

    Parameters
    ----------
    evoked : mne.Evoked
        Evoked object to save.
    features_root : str
        Root directory for features.
    subject : str
        Subject identifier.
    task : str
        Task name.
    desc : str, optional
        Description tag for the filename.
    session : str, optional
        Session identifier.
    overwrite : bool
        Whether to overwrite existing files.
    extra_meta : dict, optional
        Additional metadata for the JSON sidecar.

    Returns
    -------
    str
        Path to the saved evoked file.
    """
    out_dir = build_evoked_dir(features_root, subject, session=session)
    fname = make_derivative_fname(
        subject, task, suffix="ave", desc=desc, extension=".fif", session=session
    )
    out_path = os.path.join(out_dir, fname)
    evoked.save(out_path, overwrite=overwrite)

    # Minimal sidecar metadata
    sidecar = {
        "TaskName": task,
        "Session": session,
        "RecordingType": "evoked",
        "SamplingFrequency": float(evoked.info.get("sfreq", np.nan)),
        "Nave": int(getattr(evoked, "nave", 0)),
        "Tmin": float(evoked.times[0]) if evoked.times.size else None,
        "Tmax": float(evoked.times[-1]) if evoked.times.size else None,
        "Comment": evoked.comment or "",
    }
    if extra_meta and isinstance(extra_meta, dict):
        for k, v in extra_meta.items():
            if isinstance(v, (np.integer, np.floating)):
                v = v.item()
            if isinstance(v, np.ndarray):
                v = v.tolist()
            sidecar[k] = v
    with open(out_path.replace(".fif", ".json"), "w") as f:
        json.dump(sidecar, f, indent=2)

    return out_path


# =============================================================================
# QA FILTERING
# =============================================================================

def load_qa_summary(qa_summary_path: str, verbose: bool = True) -> pd.DataFrame:
    """
    Load QA summary file from preprocessing pipeline.

    Parameters
    ----------
    qa_summary_path : str
        Path to qa_summary.csv.
    verbose : bool
        Print loading information.

    Returns
    -------
    pd.DataFrame
        QA summary with subject, task, epoch_type, passed columns.
    """
    if not os.path.exists(qa_summary_path):
        raise FileNotFoundError(f"QA summary file not found: {qa_summary_path}")

    if verbose:
        print(f"Loading QA summary from: {qa_summary_path}")

    qa_df = pd.read_csv(qa_summary_path)

    required_cols = ["subject", "task", "epoch_type", "passed"]
    missing_cols = [col for col in required_cols if col not in qa_df.columns]
    if missing_cols:
        raise ValueError(
            f"QA summary missing columns: {missing_cols}\n"
            f"Available: {list(qa_df.columns)}"
        )

    qa_df["subject"] = qa_df["subject"].astype(str)
    qa_df["passed"] = qa_df["passed"].astype(bool)

    if verbose:
        n_total = len(qa_df)
        n_passed = qa_df["passed"].sum()
        print(f"  Loaded: {n_total} entries, {n_passed} passed ({100 * n_passed / n_total:.1f}%)")

    return qa_df


def get_qa_exclusions(qa_df: pd.DataFrame, epoch_type: str = "evoked") -> set:
    """
    Get set of (subject, task) tuples to exclude based on QA results.

    Parameters
    ----------
    qa_df : pd.DataFrame
        QA summary from load_qa_summary().
    epoch_type : str
        Epoch type to filter by.

    Returns
    -------
    set
        Set of (subject, session, task) or (subject, task) tuples that failed QA.
    """
    type_df = qa_df[qa_df["epoch_type"] == epoch_type].copy()
    failed_df = type_df[~type_df["passed"]].copy()

    exclusion_set = set()
    for _, row in failed_df.iterrows():
        if "session" in row.index and pd.notna(row.get("session")):
            exclusion_set.add((str(row["subject"]), str(row["session"]), str(row["task"])))
        else:
            exclusion_set.add((str(row["subject"]), str(row["task"])))

    return exclusion_set


def should_process_subject_task(
    subject: str,
    task: str,
    qa_exclusions: set,
    session: Optional[str] = None,
) -> bool:
    """
    Check if a subject-session-task combination should be processed.

    Parameters
    ----------
    subject : str
        Subject identifier.
    task : str
        Task identifier.
    qa_exclusions : set
        Exclusion set from get_qa_exclusions().
    session : str, optional
        Session identifier.

    Returns
    -------
    bool
        True if should process, False if should skip.
    """
    if qa_exclusions is None:
        return True
    # Check both with and without session
    if session:
        if (str(subject), str(session), str(task)) in qa_exclusions:
            return False
    if (str(subject), str(task)) in qa_exclusions:
        return False
    return True


# =============================================================================
# REPORT GENERATION
# =============================================================================

def write_probe_report_html(
    selected_events: pd.DataFrame,
    probe_labels: pd.Series,
    subject: str,
    task: str,
    features_root: str,
    session: Optional[str] = None,
) -> str:
    """
    Write an HTML report with full annotation details for selected trials.

    Parameters
    ----------
    selected_events : pd.DataFrame
        Selected events dataframe.
    probe_labels : pd.Series
        Probe category labels indexed by probe_number.
    subject : str
        Subject identifier.
    task : str
        Task name.
    features_root : str
        Features root directory.
    session : str, optional
        Session identifier.

    Returns
    -------
    str
        Path to the HTML report file.
    """
    out_dir = build_evoked_dir(features_root, subject, session=session)
    ses_tag = f"_ses-{session}" if session else ""
    html_path = os.path.join(
        out_dir, f"sub-{subject}{ses_tag}_task-{task}_probe_trials.html"
    )

    # Columns to display
    cols = [
        "probe_number",
        "distance_to_probe",
        "onset",
        "trial_type",
        "correctness",
        "task_status",
        "content",
        "confidence_text",
        "depth_text",
        "event_id",
        "description",
    ]
    df = selected_events.copy()
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    df = df[cols].sort_values(["probe_number", "distance_to_probe"]).reset_index(drop=True)

    # Map probe labels
    label_map = {}
    if isinstance(probe_labels, pd.Series):
        for k, v in probe_labels.items():
            label_map[int(k)] = str(v)

    # Build HTML
    parts: List[str] = []
    ses_str = f" ses-{session}" if session else ""
    parts.append(f"<h1>Probe trials summary - sub-{subject}{ses_str} task-{task}</h1>")
    for probe_num, g in df.groupby("probe_number", sort=False):
        if pd.isna(probe_num):
            continue
        label = label_map.get(int(probe_num), "unknown")
        parts.append(
            f'<h2 id="probe-{int(probe_num)}">Probe {int(probe_num)} — '
            f"category: {label}</h2>"
        )
        parts.append(g.to_html(index=False, escape=False))

    html = "\n".join(parts)
    with open(html_path, "w") as f:
        f.write(html)
    return html_path


def find_sig_clusters(
    time_points: np.ndarray,
    gap_threshold: float,
) -> List[Tuple[float, float]]:
    """Convert sorted array of significant time points into (t_start, t_end) cluster tuples.

    Parameters
    ----------
    time_points : array-like
        Sorted array of significant time point values.
    gap_threshold : float
        Maximum gap between consecutive time points to be considered the same cluster.

    Returns
    -------
    list of (float, float)
        List of (t_start, t_end) tuples for each contiguous cluster.
    """
    if len(time_points) == 0:
        return []
    clusters = []
    start = float(time_points[0])
    prev = float(time_points[0])
    for t in time_points[1:]:
        t = float(t)
        if t - prev > gap_threshold:
            clusters.append((start, prev))
            start = t
        prev = t
    clusters.append((start, prev))
    return clusters
