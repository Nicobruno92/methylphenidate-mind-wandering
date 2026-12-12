#!/usr/bin/env python3
"""
00 — Prepare Pupil Dataset
==========================

Stage 3 setup script for the pupillometry pipeline.

Loads pupillometry feature TSVs from Stage 2 (data/features/), aggregates
trial-level evoked features to probe-level, merges treatment assignment,
and exports a unified probe-level dataset for LMM analysis.

Pre-registration alignment
--------------------------
Evoked features (EPD) are averaged over the N correct Go trials immediately
preceding each thought probe, corresponding to ~12 s of pre-probe activity.
This mirrors the EEG aggregation framework (5 epochs × 2.4 s/epoch).

Tonic features (BPD, blink metrics) are taken directly from the probe-level
TSVs, which already capture the 12 s pre-probe window in Stage 2.

Outputs
-------
data/processed/pupil/unified_probe_data.csv
    One row per thought probe per subject/session/task.
    Columns: ID, session, task, probe_index, probe_response, treatment,
             bpd_baseline_px, blink_rate, blink_rate_per_min,
             blink_duration_ms, epd_mean, epd_std, epd_trial_count.

data/processed/pupil/filtering_report.json
    Summary of subjects included/excluded and missing EPD counts.

Usage
-----
    conda activate eyetracking
    python Analysis/06_eyetracking/pupil/stats/00_prepare_pupil_dataset.py
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

# === PROJECT ROOT ============================================================
# Navigate 4 levels up: stats/ → pupil/ → eyetracking/ → Analysis/ → root

_STATS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT: str = str(_STATS_DIR.parents[3])

# === CONFIGURATION ===========================================================

_CFG_PATH = _STATS_DIR / "config.yaml"
with open(_CFG_PATH) as _f:
    _CFG = yaml.safe_load(_f)

FEATURES_ROOT: str = os.path.join(
    PROJECT_ROOT, _CFG["project"]["features_root"]
)
OUTPUT_DIR: str = os.path.join(
    PROJECT_ROOT, _CFG["project"]["processed_dir"]
)
TREATMENT_FILE: str = os.path.join(
    PROJECT_ROOT, _CFG["project"]["treatment_file"]
)

SUBJECTS: List[str] = [f"{i:02d}" for i in range(*_CFG["subjects_range"])]
SESSIONS: List[str] = _CFG["sessions"]
TASKS: List[str] = _CFG["tasks"]
KEY_MENTAL_STATES: List[str] = _CFG["key_mental_states"]

TRIALS_BEFORE_PROBE: int = _CFG["aggregation"]["trials_before_probe"]
FILTER_CORRECT_ONLY: bool = _CFG["aggregation"].get("filter_correct_only", False)
MIN_TRIALS_PER_PROBE: int = _CFG["aggregation"]["min_trials_per_probe"]
MIN_PROBES_PER_SESSION: int = _CFG["min_probes_per_session"]

# QA filter configuration
_QA_CFG: Dict = _CFG.get("qa_filter", {})
QA_SUMMARY_FILE: Optional[str] = (
    os.path.join(PROJECT_ROOT, _QA_CFG["qa_summary_file"])
    if _QA_CFG.get("qa_summary_file")
    else None
)
QA_EXCLUDE_ON = _QA_CFG.get("exclude_on", "none")
QA_ON_MISSING: str = _QA_CFG.get("on_missing_qa", "include")


# === HELPER FUNCTIONS — PARSING ==============================================

def parse_probe_mental_state(trial_type: str) -> str:
    """
    Extract the mental state label from a probe event trial_type string.

    Parameters
    ----------
    trial_type : str
        Full BIDS-style trial_type from the probe features TSV.
        Format: ``THOUGHT_PROBE/probe-N/ONTASK_OR_OFFTASK/mental-state/...``

    Returns
    -------
    str
        Mental state string (e.g., ``"on-task"``, ``"distracted"``).
    """
    parts = trial_type.split("/")
    assert len(parts) >= 4, f"Unexpected probe trial_type format: {trial_type!r}"
    return parts[3]


def parse_probe_index_from_type(trial_type: str) -> Optional[int]:
    """
    Extract the zero-based probe index from any trial_type string.

    Works for both probe events (``THOUGHT_PROBE/probe-N/...``) and
    trial events (``go/correct/probe-N/...``).  Returns ``None`` for
    non-numeric probe identifiers (e.g. ``probe-practice``).

    Parameters
    ----------
    trial_type : str
        Full BIDS-style trial_type string.

    Returns
    -------
    Optional[int]
        Zero-based probe index, or ``None`` for practice / non-numeric probes.
    """
    for part in trial_type.split("/"):
        if part.startswith("probe-"):
            suffix = part.split("-", 1)[1]
            if suffix.isdigit():
                return int(suffix)
            return None  # e.g. probe-practice — skip in downstream filtering
    raise ValueError(f"No probe-N token found in trial_type: {trial_type!r}")


def parse_trial_distance(trial_type: str) -> int:
    """
    Extract the distance-to-probe value from an evoked trial_type string.

    The distance field encodes how many trials remain until the associated
    thought probe (e.g., distance-1 = immediately before the probe).

    Parameters
    ----------
    trial_type : str
        Full BIDS-style trial_type for a trial event.
        Format: ``go/correct/probe-N/trial-M/distance-D/ONTASK/...``

    Returns
    -------
    int
        Number of correct Go trials remaining until the probe.
    """
    for part in trial_type.split("/"):
        if part.startswith("distance-"):
            return int(part.split("-")[1])
    raise ValueError(f"No distance-D token found in trial_type: {trial_type!r}")


def parse_bids_filename(filename: str) -> Tuple[str, str, str]:
    """
    Parse subject, session, and task from a BIDS-style feature filename.

    Parameters
    ----------
    filename : str
        Filename, e.g.
        ``sub-03_ses-b_task-sartvisual_desc-probe_features.tsv``.

    Returns
    -------
    Tuple[str, str, str]
        ``(subject_id, session, task)`` where ``subject_id`` is a two-digit
        zero-padded string (e.g., ``"03"``).
    """
    parts = filename.split("_")
    sub = parts[0].replace("sub-", "")
    ses = parts[1].replace("ses-", "")
    task = parts[2].replace("task-", "")
    return sub, ses, task


# === DATA LOADING ============================================================

def discover_feature_files(feature_type: str, variant: str | None = None) -> List[Path]:
    """
    Discover all feature TSV files of a given type under features_root.

    Parameters
    ----------
    feature_type : str
        Either ``"probe"`` or ``"evoked"``.
    variant : str or None
        Variant name (e.g. ``"preregistered"``, ``"cleaned"``).  When given,
        the glob pattern requires ``-{variant}`` after the feature type so
        that legacy files written before variants were introduced are not
        matched.  When ``None``, the legacy pattern ``_desc-{type}_*`` is
        used (back-compat).

    Returns
    -------
    List[Path]
        Sorted list of matching TSV file paths.
    """
    if variant:
        pattern = f"**/*_desc-{feature_type}-{variant}_features.tsv"
    else:
        pattern = f"**/*_desc-{feature_type}_features.tsv"
    return sorted(Path(FEATURES_ROOT).glob(pattern))


def load_probe_features(files: List[Path]) -> pd.DataFrame:
    """
    Load and concatenate probe-level feature TSVs.

    Parses subject, session, task, probe_index, and probe_response from each
    file's trial_type strings and the BIDS filename.

    Parameters
    ----------
    files : List[Path]
        List of probe feature TSV paths.

    Returns
    -------
    pd.DataFrame
        Concatenated probe-level data with columns:
        ID, session, task, probe_index, probe_response,
        bpd_baseline_px, blink_rate, blink_rate_per_min, blink_duration_ms.
    """
    rows = []
    for fpath in files:
        sub, ses, task = parse_bids_filename(fpath.name)

        if sub not in SUBJECTS or ses not in SESSIONS or task not in TASKS:
            continue

        df = pd.read_csv(fpath, sep="\t")
        df["ID"] = int(sub)
        df["session"] = ses
        df["task"] = task
        df["probe_index"] = df["trial_type"].apply(parse_probe_index_from_type)
        df["probe_response"] = df["trial_type"].apply(parse_probe_mental_state)

        # Drop practice probes (probe-practice → probe_index is None)
        df = df[df["probe_index"].notna()].copy()
        df["probe_index"] = df["probe_index"].astype(int)
        rows.append(df)

    assert rows, (
        f"No probe feature files found under {FEATURES_ROOT}. "
        "Run Stage 2 (pupil_markers.py) first."
    )

    combined = pd.concat(rows, ignore_index=True)
    return combined[[
        "ID", "session", "task", "probe_index", "probe_response",
        "bpd_baseline_px", "blink_rate", "blink_rate_per_min", "blink_duration_ms",
    ]]


def load_evoked_features(files: List[Path]) -> pd.DataFrame:
    """
    Load and concatenate trial-level evoked feature TSVs.

    Parses subject, session, task, probe_index, and distance from each
    file's trial_type strings and the BIDS filename.

    Parameters
    ----------
    files : List[Path]
        List of evoked feature TSV paths.

    Returns
    -------
    pd.DataFrame
        Concatenated trial-level data with columns:
        ID, session, task, probe_index, distance, trial_type, epd_glm_coef.
    """
    rows = []
    for fpath in files:
        sub, ses, task = parse_bids_filename(fpath.name)

        if sub not in SUBJECTS or ses not in SESSIONS or task not in TASKS:
            continue

        df = pd.read_csv(fpath, sep="\t")
        df["ID"] = int(sub)
        df["session"] = ses
        df["task"] = task
        df["probe_index"] = df["trial_type"].apply(parse_probe_index_from_type)
        df["distance"] = df["trial_type"].apply(parse_trial_distance)
        rows.append(df)

    if not rows:
        # Evoked files are optional — probe features exist even without evoked
        return pd.DataFrame(
            columns=["ID", "session", "task", "probe_index",
                     "distance", "trial_type", "epd_glm_coef"]
        )

    combined = pd.concat(rows, ignore_index=True)

    # Stage 2 now also exports per-trial tonic baseline + blink stats so we
    # can aggregate them across the 5 pre-probe trials here. Older TSVs may
    # lack the columns; fill with NaN rather than failing.
    for col in ("bpd_baseline_px", "blink_rate_per_min", "blink_duration_ms"):
        if col not in combined.columns:
            combined[col] = np.nan

    return combined[[
        "ID", "session", "task", "probe_index", "distance", "trial_type",
        "epd_glm_coef", "bpd_baseline_px", "blink_rate_per_min", "blink_duration_ms",
    ]]


# === AGGREGATION =============================================================

def aggregate_trial_features_to_probe(evoked_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate trial-level features to probe-level across the N correct-Go
    trial-locked epochs immediately preceding each thought probe.

    Pre-registration (H3): the pupillometry hypothesis calls for mean AND std
    of pre-probe trial-locked epochs for every measure (EPD, BPD, blink rate,
    blink duration). Aggregation is over the N=TRIALS_BEFORE_PROBE correct-Go
    trials within the pre-probe window (distance ∈ [1, N]); distance=0 is the
    probe boundary and excluded.

    Probe-window (12 s, single-window) BPD / blink_rate / blink_duration
    remain in the probe TSV and are merged separately. The two schemes
    coexist — the analysis compares them explicitly.

    Parameters
    ----------
    evoked_df : pd.DataFrame
        Trial-level features with columns:
        ID, session, task, probe_index, distance, trial_type, epd_glm_coef,
        bpd_baseline_px, blink_rate_per_min, blink_duration_ms.

    Returns
    -------
    pd.DataFrame
        Probe-level aggregated features with columns:
        ID, session, task, probe_index,
        epd_mean, epd_std, epd_trial_count,
        bpd_trial_mean, bpd_trial_std,
        blink_rate_trial_mean, blink_rate_trial_std,
        blink_duration_trial_mean, blink_duration_trial_std.
        Probes with fewer than MIN_TRIALS_PER_PROBE valid EPD trials are excluded.
    """
    agg_cols = [
        "ID", "session", "task", "probe_index",
        "epd_mean", "epd_std", "epd_trial_count",
        "bpd_trial_mean", "bpd_trial_std",
        "blink_rate_trial_mean", "blink_rate_trial_std",
        "blink_duration_trial_mean", "blink_duration_trial_std",
    ]
    if evoked_df.empty:
        return pd.DataFrame(columns=agg_cols)

    # Select Go trials in the pre-probe window.
    # distance=1 is the trial immediately before the probe; distance=0 is the
    # probe boundary itself (excluded to match the "N preceding trials" language).
    # FILTER_CORRECT_ONLY controls whether only correct Go trials are used
    # (mirrors the filter_correct_only parameter in all other modalities).
    if FILTER_CORRECT_ONLY:
        is_go = evoked_df["trial_type"].str.startswith("go/correct/")
    else:
        is_go = evoked_df["trial_type"].str.startswith("go/")
    is_in_window = (evoked_df["distance"] >= 1) & (evoked_df["distance"] <= TRIALS_BEFORE_PROBE)
    valid = evoked_df[is_go & is_in_window].copy()

    group_cols = ["ID", "session", "task", "probe_index"]
    agg = (
        valid.groupby(group_cols)
        .agg(
            epd_mean=("epd_glm_coef", "mean"),
            epd_std=("epd_glm_coef", "std"),
            epd_trial_count=("epd_glm_coef", "count"),
            bpd_trial_mean=("bpd_baseline_px", "mean"),
            bpd_trial_std=("bpd_baseline_px", "std"),
            blink_rate_trial_mean=("blink_rate_per_min", "mean"),
            blink_rate_trial_std=("blink_rate_per_min", "std"),
            blink_duration_trial_mean=("blink_duration_ms", "mean"),
            blink_duration_trial_std=("blink_duration_ms", "std"),
        )
        .reset_index()
    )

    # Exclude probes below the minimum trial threshold — unreliable estimates.
    # Log the exclusion count so dropped probes are visible (CLAUDE.md §7).
    n_before = len(agg)
    agg = agg[agg["epd_trial_count"] >= MIN_TRIALS_PER_PROBE].copy()
    n_dropped = n_before - len(agg)
    if n_dropped > 0:
        print(
            f"   Trial-locked aggregation: dropped {n_dropped}/{n_before} probes with "
            f"<{MIN_TRIALS_PER_PROBE} valid trials "
            f"({100 * n_dropped / n_before:.1f}%)"
        )
    return agg


# === TREATMENT LOADING =======================================================

def load_treatment_data() -> pd.DataFrame:
    """
    Load and reshape treatment assignment from blinding.csv to long format.

    The blinding file records the envelope assignment per session:
    - ``"Dosis"`` → Methylphenidate
    - ``"Control"`` → Placebo

    Returns
    -------
    pd.DataFrame
        Long-format treatment assignment with columns:
        ``['ID', 'session', 'treatment']``.
    """
    df = pd.read_csv(TREATMENT_FILE)
    df["ID"] = df["Sujeto"].str.extract(r"(\d+)").astype(int)
    df = df[["ID", "Sobre A", "Sobre B"]].rename(columns={"Sobre A": "a", "Sobre B": "b"})

    # Enforce the expected raw vocabulary before relabelling. If blinding.csv
    # ever ships additional codes ("Placebo", "NA", typos…) silent mapping
    # would coerce them to the last-matched category and bias the analysis.
    expected_raw = {"Dosis", "Control"}
    raw_values = set(df[["a", "b"]].stack().dropna().unique())
    unexpected = raw_values - expected_raw
    assert not unexpected, (
        f"Unexpected treatment codes in {TREATMENT_FILE}: {sorted(unexpected)}. "
        f"Only {sorted(expected_raw)} are supported."
    )

    df = df.replace("Dosis", "Methylphenidate").replace("Control", "Placebo")
    df_long = df.melt(id_vars=["ID"], var_name="session", value_name="treatment")
    df_long["session"] = df_long["session"].str.lower()
    return df_long


# === QA FILTER ===============================================================

def apply_qa_filter(
    df: pd.DataFrame,
    variant_name: Optional[str],
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Drop probes from recordings that failed signal-quality QA.

    Reads ``data/derivatives/qa_summary_pupil.csv`` (produced by
    ``pupil_qa_audit.py``) and removes rows whose (subject, session, task)
    recording is marked as failed, according to the ``qa_filter`` config.

    Parameters
    ----------
    df : pd.DataFrame
        Unified probe-level data with columns ID (int), session, task.
    variant_name : str or None
        Current preprocessing variant (``"preregistered"``, ``"cleaned"``,
        etc.) used to select the matching rows from the QA summary.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, str]]
        ``(filtered_df, removal_report)`` where removal_report maps
        ``"sub-XX ses-Y task-Z"`` → exclusion reason string.
    """
    if QA_EXCLUDE_ON == "none" or QA_SUMMARY_FILE is None:
        return df, {}

    # Load QA summary; filter to current variant
    assert os.path.exists(QA_SUMMARY_FILE), (
        f"QA summary file not found: {QA_SUMMARY_FILE}. "
        "Run pupil_qa_audit.py first (or set qa_filter.exclude_on: none)."
    )
    qa = pd.read_csv(QA_SUMMARY_FILE)

    if variant_name:
        qa_variant = qa[qa["variant"] == variant_name].copy()
    else:
        # Legacy: use whatever variant is present (should be only one)
        qa_variant = qa.copy()

    # Build set of failed (subject, session, task) keys
    def _is_excluded(row: pd.Series) -> bool:
        if row["passed"]:
            return False
        if QA_EXCLUDE_ON == "any":
            return True
        # QA_EXCLUDE_ON is a list of specific fail tokens
        assert isinstance(QA_EXCLUDE_ON, list), (
            "qa_filter.exclude_on must be 'none', 'any', or a list of tokens. "
            f"Got: {QA_EXCLUDE_ON!r}"
        )
        recorded_reasons = {r.strip() for r in str(row["fail_reasons"]).split(",") if r.strip()}
        return bool(recorded_reasons & set(QA_EXCLUDE_ON))

    qa_variant = qa_variant.copy()
    # Normalise subject to zero-padded string to match _row_key format ("02", "17", …)
    qa_variant["subject"] = qa_variant["subject"].apply(lambda s: f"{int(s):02d}")
    qa_variant["excluded"] = qa_variant.apply(_is_excluded, axis=1)
    failed_keys = set(
        zip(
            qa_variant.loc[qa_variant["excluded"], "subject"],
            qa_variant.loc[qa_variant["excluded"], "session"],
            qa_variant.loc[qa_variant["excluded"], "task"],
        )
    )

    # Determine which rows in df have no QA record at all
    qa_keys = set(
        zip(qa_variant["subject"], qa_variant["session"], qa_variant["task"])
    )

    def _row_key(row: pd.Series) -> Tuple[str, str, str]:
        return f"{int(row['ID']):02d}", row["session"], row["task"]

    removal_report: Dict[str, str] = {}

    def _keep(row: pd.Series) -> bool:
        sub, ses, task = _row_key(row)
        label = f"sub-{sub} ses-{ses} {task}"
        if (sub, ses, task) in failed_keys:
            # Find the fail reasons for this recording
            match = qa_variant[
                (qa_variant["subject"] == sub)
                & (qa_variant["session"] == ses)
                & (qa_variant["task"] == task)
            ]
            reasons = match["fail_reasons"].iloc[0] if not match.empty else "unknown"
            removal_report[label] = f"QA failed: {reasons}"
            return False
        if (sub, ses, task) not in qa_keys:
            if QA_ON_MISSING == "exclude":
                removal_report[label] = "No QA record (on_missing_qa=exclude)"
                return False
        return True

    mask = df.apply(_keep, axis=1)
    filtered = df[mask].copy()
    return filtered, removal_report


# === FILTERING ===============================================================

def filter_subjects_by_probe_count(
    df: pd.DataFrame,
    min_probes: int,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Remove subjects who have fewer than ``min_probes`` valid probes in any
    of their participating sessions.

    Parameters
    ----------
    df : pd.DataFrame
        Unified probe-level data with ID, session columns.
    min_probes : int
        Minimum number of valid probes required per session.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, str]]
        ``(filtered_df, removal_report)`` where removal_report maps subject
        IDs (as strings) to the exclusion reason.
    """
    probe_counts = df.groupby(["ID", "session"]).size().reset_index(name="n_probes")
    insufficient = probe_counts[probe_counts["n_probes"] < min_probes]
    removed_ids = set(insufficient["ID"].tolist())

    removal_report = {
        str(int(row["ID"])): (
            f"< {min_probes} probes in session {row['session']} "
            f"(n={row['n_probes']})"
        )
        for _, row in insufficient.iterrows()
    }

    filtered = df[~df["ID"].isin(removed_ids)].copy()
    return filtered, removal_report


# === REPORTING ===============================================================

def generate_report(
    probe_files: List[Path],
    probe_df_raw: pd.DataFrame,
    evoked_files: List[Path],
    evoked_df: pd.DataFrame,
    trial_agg: pd.DataFrame,
    dropped_probes: pd.DataFrame,
    qa_removal_report: Dict[str, str],
    removal_report: Dict[str, str],
    unified: pd.DataFrame,
    n_subjects_before_filter: int,
    timestamp: str,
) -> str:
    """
    Build a Markdown report summarising all filtering steps of the preparation
    pipeline.

    Parameters
    ----------
    probe_files : List[Path]
        Probe feature files discovered.
    probe_df_raw : pd.DataFrame
        Probe data before any filtering.
    evoked_files : List[Path]
        Evoked feature files discovered.
    evoked_df : pd.DataFrame
        Raw trial-level evoked data.
    trial_agg : pd.DataFrame
        Probe-level aggregation of trial-locked features (EPD, BPD, blink rate,
        blink duration) after applying the minimum-trials-per-probe threshold.
    dropped_probes : pd.DataFrame
        Probes excluded due to non-standard mental state.
    qa_removal_report : Dict[str, str]
        Recording labels (``"sub-XX ses-Y task-Z"``) → QA fail reason.
    removal_report : Dict[str, str]
        Subject IDs → exclusion reason from probe-count filter.
    unified : pd.DataFrame
        Final unified dataset after all filters.
    n_subjects_before_filter : int
        Number of subjects present before the probe-count filter.
    timestamp : str
        ISO-format timestamp string.

    Returns
    -------
    str
        Full Markdown text of the report.
    """
    lines: List[str] = []

    lines += [
        "# Pupil Dataset Preparation Report",
        "",
        f"**Generated:** {timestamp}  ",
        "**Pipeline:** Wandering Mind — Pupillometry — Stage 3 Preparation",
        "",
        "---",
        "",
    ]

    # --- Data Loading --------------------------------------------------------
    lines += [
        "## Data Loading",
        "",
        "| Source | Files | Rows | Subjects |",
        "|--------|-------|------|----------|",
        (
            f"| Probe features (BPD, blinks) | {len(probe_files)} | "
            f"{len(probe_df_raw)} | {probe_df_raw['ID'].nunique()} |"
        ),
        (
            f"| Evoked features (trial-level) | {len(evoked_files)} | "
            f"{len(evoked_df)} | "
            f"{evoked_df['ID'].nunique() if not evoked_df.empty else 0} |"
        ),
        (
            f"| EPD aggregated (≥ {MIN_TRIALS_PER_PROBE} trials/probe, "
            f"distance ≤ {TRIALS_BEFORE_PROBE}) | — | "
            f"{len(trial_agg)} | "
            f"{trial_agg['ID'].nunique() if not trial_agg.empty else 0} |"
        ),
        "",
    ]

    # --- Probe Filtering — non-standard states --------------------------------
    lines += [
        "## Probe Filtering",
        "",
        "### Non-standard mental states",
        "",
        f"States kept: {', '.join(f'`{s}`' for s in KEY_MENTAL_STATES)}",
        "",
    ]

    if dropped_probes.empty:
        lines.append("No probes were dropped for non-standard mental states.")
    else:
        state_counts = (
            dropped_probes.groupby("probe_response").size()
            .reset_index(name="n_probes")
            .sort_values("n_probes", ascending=False)
        )
        lines += [
            f"**Total dropped:** {len(dropped_probes)} probes",
            "",
            "| State | N probes |",
            "|-------|----------|",
        ]
        for _, row in state_counts.iterrows():
            lines.append(f"| {row['probe_response']} | {int(row['n_probes'])} |")
        lines.append("")

        # Detail table: one row per dropped probe
        lines += [
            "**Dropped probe detail:**",
            "",
            "| Subject | Session | Task | Probe index | State |",
            "|---------|---------|------|-------------|-------|",
        ]
        for _, row in dropped_probes.sort_values(
            ["ID", "session", "task", "probe_index"]
        ).iterrows():
            lines.append(
                f"| sub-{int(row['ID']):02d} | {row['session']} | {row['task']} "
                f"| {int(row['probe_index'])} | {row['probe_response']} |"
            )
        lines.append("")

    # --- QA Signal Filter ----------------------------------------------------
    lines += [
        "## QA Signal Filter",
        "",
        f"Source: `{QA_SUMMARY_FILE}`  ",
        f"Strategy: `exclude_on={QA_EXCLUDE_ON!r}` / "
        f"`on_missing_qa={QA_ON_MISSING!r}`",
        "",
    ]
    if QA_EXCLUDE_ON == "none":
        lines.append("QA filtering disabled (`exclude_on: none`).")
    elif not qa_removal_report:
        lines.append("No recordings dropped by QA filter.")
    else:
        lines += [
            f"**Dropped recordings:** {len(qa_removal_report)}",
            "",
            "| Recording | Reason |",
            "|-----------|--------|",
        ]
        for label, reason in sorted(qa_removal_report.items()):
            lines.append(f"| {label} | {reason} |")
    lines.append("")

    # --- Participant Filtering ------------------------------------------------
    lines += [
        "## Participant Filtering",
        "",
        f"Criterion: minimum **{MIN_PROBES_PER_SESSION}** valid probes per session.",
        "",
        "| Criterion | N |",
        "|-----------|---|",
        f"| Loaded from files | {probe_df_raw['ID'].nunique()} |",
        f"| After QA signal filter | — (recording-level; see above) |",
        f"| After state filtering | {n_subjects_before_filter} |",
        f"| Removed (insufficient probes) | {len(removal_report)} |",
        f"| **Final** | **{unified['ID'].nunique()}** |",
        "",
    ]

    if removal_report:
        lines += [
            "**Removed subjects:**",
            "",
            "| Subject | Reason |",
            "|---------|--------|",
        ]
        for sub_id, reason in sorted(removal_report.items(), key=lambda x: int(x[0])):
            lines.append(f"| sub-{int(sub_id):02d} | {reason} |")
        lines.append("")
    else:
        lines += ["No subjects were removed by the probe-count filter.", ""]

    included_ids = ", ".join(
        f"`sub-{int(i):02d}`" for i in sorted(unified["ID"].unique())
    )
    lines += [
        f"**Included subjects ({unified['ID'].nunique()}):** {included_ids}",
        "",
    ]

    # --- Final Dataset Summary -----------------------------------------------
    n_missing_epd = int(unified["epd_mean"].isna().sum())
    probes_per_sub = unified.groupby("ID").size()

    lines += [
        "## Final Dataset",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Subjects | {unified['ID'].nunique()} |",
        f"| Total probes | {len(unified)} |",
        f"| Probes with missing EPD | {n_missing_epd} |",
        f"| Mean probes/subject | {probes_per_sub.mean():.1f} |",
        f"| Min probes/subject | {probes_per_sub.min()} |",
        f"| Max probes/subject | {probes_per_sub.max()} |",
        "",
        "### Probe count by subject",
        "",
        "| Subject | N probes |",
        "|---------|----------|",
    ]
    for sub_id, n in sorted(probes_per_sub.items()):
        lines.append(f"| sub-{int(sub_id):02d} | {n} |")
    lines.append("")

    # --- Configuration -------------------------------------------------------
    lines += [
        "## Configuration",
        "",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| trials_before_probe | {TRIALS_BEFORE_PROBE} |",
        f"| min_trials_per_probe | {MIN_TRIALS_PER_PROBE} |",
        f"| min_probes_per_session | {MIN_PROBES_PER_SESSION} |",
        f"| qa_filter.exclude_on | {QA_EXCLUDE_ON!r} |",
        f"| qa_filter.on_missing_qa | {QA_ON_MISSING!r} |",
        "",
        "---",
        "*Generated automatically by the Wandering Mind pupillometry pipeline*",
    ]

    return "\n".join(lines)


# === MAIN ====================================================================

def _run_variant(variant_name: str | None, timestamp: str) -> None:
    """
    Run the dataset preparation pipeline for a single preprocessing variant.

    Parameters
    ----------
    variant_name : str or None
        Variant tag to filter Stage 2 feature files and to suffix output
        filenames.  If ``None``, falls back to legacy non-variant filenames
        (``unified_probe_data.csv``).
    timestamp : str
        Timestamp string for the report.
    """
    suffix = f"_{variant_name}" if variant_name else ""
    print("\n" + "=" * 80)
    print(f"  VARIANT: {variant_name or '(legacy / no variant)'}")
    print("=" * 80)

    # 1. Load probe-level features (tonic: BPD + blink metrics)
    print("\n1. Loading probe features (BPD, blink metrics)...")
    probe_files = discover_feature_files("probe", variant=variant_name)
    probe_df = load_probe_features(probe_files)
    probe_df_raw = probe_df.copy()
    print(
        f"   {len(probe_df)} probes from {len(probe_files)} files "
        f"({probe_df['ID'].nunique()} subjects)"
    )

    # 1b. Apply QA signal filter (drop recordings that failed pupil_qa_audit.py)
    print(f"\n1b. Applying QA signal filter (exclude_on={QA_EXCLUDE_ON!r})...")
    probe_df, qa_removal_report = apply_qa_filter(probe_df, variant_name)
    n_qa_dropped = len(qa_removal_report)
    print(
        f"    Dropped {n_qa_dropped} recording(s) due to QA failures; "
        f"{probe_df['ID'].nunique()} subjects remaining"
    )
    for label, reason in sorted(qa_removal_report.items()):
        print(f"    {label}: {reason}")

    # 2. Load trial-level evoked features and aggregate to probe-level (EPD)
    print("\n2. Loading and aggregating trial-locked features (EPD + BPD + blinks)...")
    evoked_files = discover_feature_files("evoked", variant=variant_name)
    evoked_df = load_evoked_features(evoked_files)
    print(f"   {len(evoked_df)} trial-level rows from {len(evoked_files)} files")

    trial_agg = aggregate_trial_features_to_probe(evoked_df)
    print(
        f"   Aggregated to {len(trial_agg)} probe-level rows "
        f"(>= {MIN_TRIALS_PER_PROBE} correct Go trials, "
        f"distance <= {TRIALS_BEFORE_PROBE}). Columns include EPD, "
        f"trial-locked BPD, blink rate, blink duration (mean + std)."
    )

    # 3. Merge probe-window (12 s) features with trial-locked (5-epoch) aggregates
    print("\n3. Merging probe and trial-locked features...")
    merge_keys = ["ID", "session", "task", "probe_index"]
    unified = probe_df.merge(trial_agg, on=merge_keys, how="left")
    n_missing_epd = unified["epd_mean"].isna().sum()
    print(
        f"   {len(unified)} probes total; {n_missing_epd} with missing EPD "
        f"(below trial threshold or no evoked data yet)"
    )

    # 4. Merge treatment assignment (Placebo as baseline per analysis convention)
    print("\n4. Merging treatment assignment...")
    treatment_df = load_treatment_data()
    unified = unified.merge(treatment_df, on=["ID", "session"], how="left")
    n_missing_treatment = unified["treatment"].isna().sum()
    assert n_missing_treatment == 0, (
        f"{n_missing_treatment} probes have no treatment assignment. "
        f"Check blinding.csv for missing subject entries."
    )
    print(f"   Treatment merged for {unified['ID'].nunique()} subjects")

    # 5. Filter to valid mental states (exclude "asleep", NaN, etc.)
    #
    # Ordering note (CLAUDE.md §7 — transparent exclusions):
    # Step 5 (state filter) runs BEFORE step 6 (min-probes-per-session).
    # This means the probe counts used to exclude subjects in step 6 are
    # counts of *valid-state* probes only — subjects whose probes are mostly
    # "asleep"/"blank" can therefore be excluded at step 6 for low counts
    # even if their total probe count would exceed the threshold. This is
    # intentional: subjects need enough analysable probes, not raw probes.
    print("\n5. Filtering to valid mental states...")
    is_valid_state = unified["probe_response"].isin(KEY_MENTAL_STATES)
    dropped_probes = unified[~is_valid_state].copy()
    unified = unified[is_valid_state].copy()

    n_dropped = len(dropped_probes)
    print(f"   Dropped {n_dropped} probes with non-standard states")
    if n_dropped > 0:
        state_breakdown = dropped_probes["probe_response"].value_counts()
        for state, count in state_breakdown.items():
            print(f"     {state}: {count}")
        print("   Affected subjects:")
        affected = (
            dropped_probes.groupby("ID")["probe_response"]
            .apply(lambda s: ", ".join(f"{v}" for v in s.values))
        )
        for sub_id, states in affected.items():
            print(f"     sub-{int(sub_id):02d}: {states}")

    # 6. Filter subjects by minimum probe count
    print(f"\n6. Filtering subjects (min {MIN_PROBES_PER_SESSION} probes/session)...")
    n_subs_before = unified["ID"].nunique()
    unified, removal_report = filter_subjects_by_probe_count(
        unified, MIN_PROBES_PER_SESSION
    )
    n_removed = n_subs_before - unified["ID"].nunique()
    print(f"   Removed {n_removed} subjects; {unified['ID'].nunique()} remain")
    for sub_id, reason in sorted(removal_report.items(), key=lambda x: int(x[0])):
        print(f"     sub-{int(sub_id):02d}: {reason}")

    # 7. Save unified dataset and auxiliary outputs
    output_path = os.path.join(OUTPUT_DIR, f"unified_probe_data{suffix}.csv")
    unified.to_csv(output_path, index=False)
    print(
        f"\n   Saved {len(unified)} probes, {unified['ID'].nunique()} subjects"
        f" → {output_path}"
    )

    # Save dropped probes for traceability
    dropped_path = os.path.join(OUTPUT_DIR, f"dropped_probes{suffix}.csv")
    dropped_probes.to_csv(dropped_path, index=False)
    print(f"   Saved dropped probes → {dropped_path}")

    # Save filtering report (JSON — machine-readable)
    report_json = {
        "n_subjects": int(unified["ID"].nunique()),
        "n_probes": len(unified),
        "n_probes_missing_epd": int(unified["epd_mean"].isna().sum()),
        "subjects": sorted(unified["ID"].unique().tolist()),
        "removed_subjects": removal_report,
        "dropped_probes_n": n_dropped,
        "dropped_probes_by_state": (
            dropped_probes["probe_response"].value_counts().to_dict()
            if not dropped_probes.empty else {}
        ),
        "config": {
            "trials_before_probe": TRIALS_BEFORE_PROBE,
            "min_trials_per_probe": MIN_TRIALS_PER_PROBE,
            "min_probes_per_session": MIN_PROBES_PER_SESSION,
        },
    }
    report_json_path = os.path.join(OUTPUT_DIR, f"filtering_report{suffix}.json")
    with open(report_json_path, "w") as f:
        json.dump(report_json, f, indent=2)
    print(f"   Saved filtering report (JSON) → {report_json_path}")

    # Save human-readable Markdown report
    md_text = generate_report(
        probe_files=probe_files,
        probe_df_raw=probe_df_raw,
        evoked_files=evoked_files,
        evoked_df=evoked_df,
        trial_agg=trial_agg,
        dropped_probes=dropped_probes,
        qa_removal_report=qa_removal_report,
        removal_report=removal_report,
        unified=unified,
        n_subjects_before_filter=n_subs_before,
        timestamp=timestamp,
    )
    report_md_path = os.path.join(OUTPUT_DIR, f"REPORT{suffix}.md")
    with open(report_md_path, "w") as f:
        f.write(md_text)
    print(f"   Saved REPORT.md → {report_md_path}")


def main() -> None:
    """Run pupil dataset preparation pipeline for every configured variant."""
    print("=" * 80)
    print("00 — PREPARE PUPIL DATASET")
    print("=" * 80)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    variants = _CFG.get("variants") or [{"name": None}]
    for variant in variants:
        _run_variant(variant.get("name"), timestamp=timestamp)

    print("\n" + "=" * 80)
    print("✓ PUPIL DATASET PREPARATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
