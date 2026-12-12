#!/usr/bin/env python3
"""
00 - Prepare Gaze Dataset
=========================

Stage 3 setup script for the gaze pipeline.

Loads probe-level gaze feature TSVs from Stage 2 and produces two unified
datasets for LMM analysis:

  unified_probe_data.csv  (evoked + aggregation)
      Source: ``data/features/.../gaze/*_desc-probes_features.tsv``
      One row per probe, features are trimmean-20 aggregates of the last
      5 go trials (~12 s).  Pre-registered approach.

  unified_state_probe_data.csv  (pre-probe state window)
      Source: ``data/features/.../gaze/*_desc-state_features.tsv``
      One row per probe, features computed directly over the combined
      pre-probe window without per-trial aggregation.  A sustained 10 s
      fixation contributes fixation_n=1 and fixation_duration_total=10000 ms,
      faithfully representing sustained gaze state.

Pre-registration deviations (documented in REPORT.md)
------------------------------------------------------
  1. The pre-registration specified per-probe mean AND std across trials.
     The Stage 2 pipeline produces a single trimmean aggregate per probe.
  2. Stage 2 uses filter_correct_only=False; all go trials pre-probe enter
     the aggregate, not only correct go trials.
  3. Blink metrics (blink_n, blink_rate, blink_duration_mean) are analysed
     in the pupillometry pipeline and intentionally dropped from the gaze
     dataset to avoid double-testing.

Outputs
-------
data/processed/gaze/unified_probe_data.csv
    Evoked+aggregation probe-level dataset.

data/processed/gaze/unified_state_probe_data.csv
    Pre-probe state-window probe-level dataset.

data/processed/gaze/dropped_probes.csv
    Probes excluded due to non-standard mental state (evoked source).

data/processed/gaze/filtering_report.json
    Machine-readable summary of included/excluded subjects and probes.

data/processed/gaze/REPORT.md
    Human-readable filtering report.

Usage
-----
    conda activate eyetracking
    python Analysis/06_eyetracking/gaze/stats/00_prepare_gaze_dataset.py
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import yaml

# === PROJECT ROOT ============================================================
# Navigate 4 levels up: stats/ -> gaze/ -> eyetracking/ -> Analysis/ -> root

_STATS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT: str = str(_STATS_DIR.parents[3])

# === CONFIGURATION ===========================================================

_CFG_PATH = _STATS_DIR / "config.yaml"
with open(_CFG_PATH) as _f:
    _CFG = yaml.safe_load(_f)

FEATURES_ROOT: str = os.path.join(PROJECT_ROOT, _CFG["project"]["features_root"])
OUTPUT_DIR: str = os.path.join(PROJECT_ROOT, _CFG["project"]["processed_dir"])
TREATMENT_FILE: str = os.path.join(PROJECT_ROOT, _CFG["project"]["treatment_file"])

SUBJECTS: List[str] = [f"{i:02d}" for i in range(*_CFG["subjects_range"])]
SESSIONS: List[str] = _CFG["sessions"]
TASKS: List[str] = _CFG["tasks"]
KEY_MENTAL_STATES: List[str] = _CFG["key_mental_states"]

TRIALS_BEFORE_PROBE: int = _CFG["aggregation"]["trials_before_probe"]
MIN_TRIALS_PER_PROBE: int = _CFG["aggregation"]["min_trials_per_probe"]
MIN_PROBES_PER_SESSION: int = _CFG["min_probes_per_session"]

_QA_CFG: dict = _CFG.get("qa_filter", {})
QA_SUMMARY_FILE: str = os.path.join(PROJECT_ROOT, _QA_CFG.get("qa_summary_file", ""))
QA_EXCLUDE_ON: str = _QA_CFG.get("exclude_on", "any")
QA_ON_MISSING: str = _QA_CFG.get("on_missing_qa", "exclude")

# Columns that carry the gaze features we keep in the unified dataset.
# Blink columns are intentionally dropped (analysed in pupil pipeline).
GAZE_FEATURE_COLUMNS: List[str] = [
    # Confirmatory
    "fixation_n",
    "fixation_duration_mean",
    "fixation_location_rate",
    # Fixation — on-screen / AOI (exploratory)
    "fixation_duration_std",
    "fixation_duration_total",
    "fixation_aoi_n",
    "fixation_outside_aoi_n",       # on-screen but outside Kanizsa AOI
    # Fixation — off-screen group (exploratory)
    # fixation_off_screen_n/pct: fixations excluded by the blink-edge spatial
    # filter (yAvg_norm > fixation_y_max_norm or centroid outside [0,1]).
    # Computed BEFORE the y_max_norm filter; independent of fixation_n.
    # off_screen_sample_pct: sample-level complement.
    "fixation_off_screen_n",
    "fixation_off_screen_pct",
    "off_screen_sample_pct",
    # Saccades (exploratory)
    "saccade_n",
    "saccade_amplitude_mean",
    "saccade_amplitude_std",
    "saccade_velocity_mean",
    "saccade_angle_mean",
    "saccade_angle_std",
    # Gaze position / path (exploratory)
    "gaze_x_mean",
    "gaze_y_mean",
    "gaze_x_std",
    "gaze_y_std",
    "gaze_distance_to_center",   # hypotenuse of x/y deviations from (0.5,0.5)
    "gaze_path_length_px",
]

META_COLUMNS: List[str] = [
    "probe_id",
    "n_trials_aggregated",      # evoked source
    "n_trials_window",           # state source
    "window_duration_ms",        # state source
    "ontask",
    "content",                   # legacy alias kept for older evoked TSVs
    "probe_response",            # primary 7-level mental-state label
                                  # (state TSVs and refreshed evoked TSVs emit
                                  # this name; the rename in _prepare_one_source
                                  # collapses content → probe_response)
    "confidence",
    "depth",
    "blink_sample_pct",
    "bad_sample_pct",
    "bad_fixation_n",
    # tracking_loss is kept as QC metadata (not an LMM predictor)
    "tracking_loss_sample_pct",
    # NOTE: off_screen_sample_pct is intentionally NOT listed here — it is a
    # predictor (lives in GAZE_FEATURE_COLUMNS).  Listing it in both places
    # makes load_feature_files / preferred-ordering request the same column
    # twice and pandas auto-suffixes the duplicates (off_screen_sample_pct.1,
    # .2, .3 in the unified CSVs).
    # Per-session GP3 calibration error (px).  Carried as a session-level
    # covariate / sensitivity dimension consumed by
    # 03_gaze_calibration_sensitivity.py (exploratory only — not part of the
    # main confirmatory or exploratory marker analyses).
    "calib_ave_error_px",
]


# === HELPERS =================================================================

def parse_bids_filename(filename: str) -> Tuple[str, str, str]:
    """
    Parse subject, session, and task from a BIDS-style feature filename.

    Parameters
    ----------
    filename : str
        Filename, e.g. ``sub-05_ses-a_task-sartauditiva_desc-probes_features.tsv``.

    Returns
    -------
    Tuple[str, str, str]
        ``(subject_id, session, task)`` — zero-padded subject id string.
    """
    parts = filename.split("_")
    sub = parts[0].replace("sub-", "")
    ses = parts[1].replace("ses-", "")
    task = parts[2].replace("task-", "")
    return sub, ses, task


def parse_probe_index(probe_id: str) -> int:
    """
    Convert a ``probe-N`` identifier to an integer probe index.

    Parameters
    ----------
    probe_id : str
        Probe identifier from the gaze feature TSV (e.g., ``"probe-0"``).

    Returns
    -------
    int
        Zero-based probe index.
    """
    assert probe_id.startswith("probe-"), (
        f"Unexpected probe_id format: {probe_id!r} (expected 'probe-N')"
    )
    return int(probe_id.split("-", 1)[1])


# === DATA LOADING ============================================================

def discover_feature_files(desc: str) -> List[Path]:
    """
    Find all gaze feature TSV files with the given ``desc`` label.

    Parameters
    ----------
    desc : str
        BIDS ``desc`` label, e.g. ``"probes"`` or ``"state"``.

    Returns
    -------
    List[Path]
        Sorted list of matching paths under ``FEATURES_ROOT``.
    """
    pattern = f"sub-*/ses-*/gaze/*_desc-{desc}_features.tsv"
    return sorted(Path(FEATURES_ROOT).glob(pattern))


def load_feature_files(files: List[Path], source_label: str) -> pd.DataFrame:
    """
    Load and concatenate gaze feature TSVs (probes or state epoch).

    Filters to the configured subject/session/task lists.

    Parameters
    ----------
    files : List[Path]
        Feature TSV paths (output of ``discover_feature_files``).
    source_label : str
        Human-readable label used in assertion messages (e.g. ``"probes"``).

    Returns
    -------
    pd.DataFrame
        Concatenated data with ID, session, task, probe_index prepended.
    """
    rows: List[pd.DataFrame] = []
    for fpath in files:
        sub, ses, task = parse_bids_filename(fpath.name)
        if sub not in SUBJECTS or ses not in SESSIONS or task not in TASKS:
            continue
        df = pd.read_csv(fpath, sep="\t")
        df["ID"] = int(sub)
        df["session"] = ses
        df["task"] = task
        # Drop rows whose probe_id is non-numeric (e.g. "probe-practice" emitted
        # by the state-window extractor for practice-block probes — these are
        # not part of the SART trial structure and never enter LMM analysis).
        is_real_probe = df["probe_id"].astype(str).str.match(r"^probe-\d+$")
        df = df.loc[is_real_probe].copy()
        df["probe_index"] = df["probe_id"].apply(parse_probe_index)
        rows.append(df)

    assert rows, (
        f"No {source_label} feature TSVs found under {FEATURES_ROOT}. "
        "Run Stage 2 (gaze_markers.py) first."
    )

    combined = pd.concat(rows, ignore_index=True)
    keep_cols = (
        ["ID", "session", "task", "probe_index"]
        + [c for c in META_COLUMNS if c in combined.columns]
        + [c for c in GAZE_FEATURE_COLUMNS if c in combined.columns]
    )
    return combined[keep_cols]


# === TREATMENT LOADING =======================================================

def load_treatment_data() -> pd.DataFrame:
    """
    Load and reshape treatment assignment from ``blinding.csv``.

    The blinding file records envelope assignment per session
    (``"Dosis"`` -> Methylphenidate, ``"Control"`` -> Placebo).

    Returns
    -------
    pd.DataFrame
        Long-format assignment with columns ``['ID', 'session', 'treatment']``.
    """
    df = pd.read_csv(TREATMENT_FILE)
    df["ID"] = df["Sujeto"].str.extract(r"(\d+)").astype(int)
    df = df[["ID", "Sobre A", "Sobre B"]].rename(
        columns={"Sobre A": "a", "Sobre B": "b"}
    )
    df = df.replace("Dosis", "Methylphenidate").replace("Control", "Placebo")
    df_long = df.melt(id_vars=["ID"], var_name="session", value_name="treatment")
    df_long["session"] = df_long["session"].str.lower()
    return df_long


# === QA SIGNAL FILTER ========================================================

def apply_qa_filter(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Drop probes from recordings flagged as failed in ``qa_summary_gaze.csv``.

    Reads the QA summary produced by ``gaze_preprocessing.py`` or
    ``gaze_qa_audit.py`` and removes all probes belonging to recordings
    whose ``passed`` column is ``False``.

    Behaviour when QA rows are missing is controlled by ``on_missing_qa``
    in ``config.yaml``:

    * ``"exclude"`` — treat recordings with no QA row as failed and drop them.
    * ``"include"`` — keep recordings with no QA row (permissive).
    * ``"warn"``    — keep recordings with no QA row and print a warning.

    Parameters
    ----------
    df : pd.DataFrame
        Probe-level data with ``ID`` (int), ``session``, and ``task`` columns.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, str]]
        Filtered DataFrame and a mapping of
        ``"sub-XX_ses-Y_task-Z"`` → removal reason for the report.
    """
    if not _QA_CFG:
        return df, {}

    if not os.path.isfile(QA_SUMMARY_FILE):
        msg = f"QA summary not found: {QA_SUMMARY_FILE}"
        if QA_ON_MISSING == "exclude":
            raise FileNotFoundError(
                f"{msg}. Run gaze_preprocessing.py or gaze_qa_audit.py first, "
                "or set on_missing_qa: include in stats/config.yaml."
            )
        print(f"   [QA] WARNING: {msg} — all recordings kept (on_missing_qa={QA_ON_MISSING!r})")
        return df, {}

    qa = pd.read_csv(QA_SUMMARY_FILE)
    # Normalise subject to integer for matching against ID column.
    qa["subject_int"] = qa["subject"].astype(str).str.lstrip("0").apply(
        lambda s: int(s) if s else 0
    )
    # Build a set of (subject_int, session, task) that failed.
    failed_set: set = set()
    for _, row in qa.iterrows():
        if not row.get("passed", True):
            failed_set.add((int(row["subject_int"]), str(row["session"]), str(row["task"])))

    # Find recordings present in df but absent from QA file.
    qa_key_set = set(
        zip(qa["subject_int"].astype(int), qa["session"].astype(str), qa["task"].astype(str))
    )
    removal: Dict[str, str] = {}

    def _key(r: pd.Series) -> Tuple:
        return (int(r["ID"]), str(r["session"]), str(r["task"]))

    unique_recordings = df[["ID", "session", "task"]].drop_duplicates()
    missing_qa_keys: set = set()
    for _, rec in unique_recordings.iterrows():
        k = _key(rec)
        if k not in qa_key_set:
            missing_qa_keys.add(k)

    if missing_qa_keys:
        label = f"sub-{k[0]:02d}_ses-{k[1]}_task-{k[2]}"
        if QA_ON_MISSING == "exclude":
            for k in missing_qa_keys:
                label = f"sub-{k[0]:02d}_ses-{k[1]}_task-{k[2]}"
                failed_set.add(k)
                removal[label] = "no QA record (on_missing_qa=exclude)"
        elif QA_ON_MISSING == "warn":
            for k in missing_qa_keys:
                label = f"sub-{k[0]:02d}_ses-{k[1]}_task-{k[2]}"
                print(f"   [QA] WARNING: no QA record for {label} — kept (on_missing_qa=warn)")

    # Add failed recordings to removal report.
    for _, row in qa.iterrows():
        k = (int(row["subject_int"]), str(row["session"]), str(row["task"]))
        if k in failed_set:
            label = f"sub-{k[0]:02d}_ses-{k[1]}_task-{k[2]}"
            if label not in removal:
                removal[label] = str(row.get("fail_reasons", "QA failed"))

    keep_mask = df.apply(lambda r: _key(r) not in failed_set, axis=1)
    n_dropped_probes = int((~keep_mask).sum())
    filtered = df[keep_mask].copy()

    if removal:
        print(
            f"   [QA] Removed {n_dropped_probes} probes from "
            f"{len(removal)} failed recordings:"
        )
        for label, reason in sorted(removal.items()):
            print(f"     {label}: {reason}")

    return filtered, removal


# === FILTERING ===============================================================

def filter_by_trial_count(
    df: pd.DataFrame, min_trials: int
) -> Tuple[pd.DataFrame, int]:
    """
    Drop probes computed from fewer than ``min_trials`` valid go trials.

    Works for both evoked (``n_trials_aggregated``) and state
    (``n_trials_window``) sources — uses whichever column is present.

    Parameters
    ----------
    df : pd.DataFrame
        Probe-level data with either ``n_trials_aggregated`` or
        ``n_trials_window`` column.
    min_trials : int
        Minimum number of valid trials required per probe.

    Returns
    -------
    Tuple[pd.DataFrame, int]
        Filtered DataFrame and the number of probes dropped.
    """
    trials_col = (
        "n_trials_aggregated" if "n_trials_aggregated" in df.columns
        else "n_trials_window"
    )
    n_before = len(df)
    kept = df[df[trials_col] >= min_trials].copy()
    return kept, n_before - len(kept)


def filter_subjects_by_probe_count(
    df: pd.DataFrame, min_probes: int
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Remove subjects with fewer than ``min_probes`` valid probes in any of
    their participating sessions.

    Parameters
    ----------
    df : pd.DataFrame
        Unified probe-level data.
    min_probes : int
        Minimum number of valid probes required per session.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, str]]
        Filtered DataFrame and a mapping of removed subject id -> reason.
    """
    probe_counts = df.groupby(["ID", "session"]).size().reset_index(name="n_probes")
    insufficient = probe_counts[probe_counts["n_probes"] < min_probes]
    removed_ids = set(insufficient["ID"].tolist())

    removal_report = {
        str(int(row["ID"])): (
            f"< {min_probes} probes in session {row['session']} "
            f"(n={int(row['n_probes'])})"
        )
        for _, row in insufficient.iterrows()
    }

    filtered = df[~df["ID"].isin(removed_ids)].copy()
    return filtered, removal_report


# === REPORTING ===============================================================

def generate_report(
    probe_files: List[Path],
    probe_df_raw: pd.DataFrame,
    n_dropped_trial_count: int,
    dropped_probes: pd.DataFrame,
    removal_report: Dict[str, str],
    unified: pd.DataFrame,
    n_subjects_before_filter: int,
    timestamp: str,
    qa_removal_report: Dict[str, str] | None = None,
) -> str:
    """
    Build a Markdown summary of the gaze preparation pipeline.

    Parameters
    ----------
    probe_files : List[Path]
        Probe feature files discovered.
    probe_df_raw : pd.DataFrame
        Probe data as loaded (before any filtering).
    n_dropped_trial_count : int
        Number of probes dropped by the n_trials_aggregated filter.
    dropped_probes : pd.DataFrame
        Probes excluded for non-standard mental state.
    removal_report : Dict[str, str]
        Subject id -> exclusion reason from the probe-count filter.
    unified : pd.DataFrame
        Final unified dataset.
    n_subjects_before_filter : int
        Subjects present before the probe-count filter.
    timestamp : str
        ISO-format timestamp.
    qa_removal_report : Dict[str, str] or None
        Recording key -> reason for recordings dropped by the QA signal filter.

    Returns
    -------
    str
        Markdown text of the report.
    """
    lines: List[str] = []

    lines += [
        "# Gaze Dataset Preparation Report",
        "",
        f"**Generated:** {timestamp}  ",
        "**Pipeline:** Wandering Mind - Gaze - Stage 3 Preparation",
        "",
        "---",
        "",
        "## Pre-registration deviations",
        "",
        "1. Probe-level evoked features are trimmean-20 aggregates over up to 5 go "
        "trials, not separate mean + std as specified in the pre-registration.",
        "2. Stage 2 uses filter_correct_only=False; all go trials pre-probe enter "
        "the aggregate, not only correct go trials.",
        "3. Blink metrics are handled in the pupillometry pipeline, not here.",
        "4. A state-epoch dataset (unified_state_probe_data.csv) is also produced: "
        "features are computed directly over the pre-probe window without per-trial "
        "aggregation. Not in the pre-registration.",
        "",
        "---",
        "",
    ]

    lines += [
        "## Data Loading",
        "",
        "| Source | Files | Rows | Subjects |",
        "|--------|-------|------|----------|",
        (
            f"| Probe features (gaze) | {len(probe_files)} | "
            f"{len(probe_df_raw)} | {probe_df_raw['ID'].nunique()} |"
        ),
        "",
    ]

    qa_removal_report = qa_removal_report or {}
    lines += [
        "## QA Signal Filter",
        "",
        f"Source: `{QA_SUMMARY_FILE}`  ",
        f"exclude_on: `{QA_EXCLUDE_ON}`  on_missing_qa: `{QA_ON_MISSING}`",
        "",
    ]
    if qa_removal_report:
        lines += [
            f"**{len(qa_removal_report)} recordings removed by QA filter.**",
            "",
            "| Recording | Reason |",
            "|-----------|--------|",
        ]
        for rec_key, reason in sorted(qa_removal_report.items()):
            lines.append(f"| {rec_key} | {reason} |")
        lines.append("")
    else:
        lines += ["No recordings removed by QA filter.", ""]

    lines += [
        "## Probe Filtering",
        "",
        f"### Minimum trials per probe (n >= {MIN_TRIALS_PER_PROBE})",
        "",
        f"Probes dropped: **{n_dropped_trial_count}**",
        "",
        "### Non-standard mental states",
        "",
        f"States kept: {', '.join(f'`{s}`' for s in KEY_MENTAL_STATES)}",
        "",
    ]

    if dropped_probes.empty:
        lines += ["No probes were dropped for non-standard mental states.", ""]
    else:
        state_counts = (
            dropped_probes.groupby("probe_response")
            .size()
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

    lines += [
        "## Participant Filtering",
        "",
        f"Criterion: minimum **{MIN_PROBES_PER_SESSION}** valid probes per session.",
        "",
        "| Criterion | N |",
        "|-----------|---|",
        f"| Loaded from files | {probe_df_raw['ID'].nunique()} |",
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

    probes_per_sub = unified.groupby("ID").size()
    lines += [
        "## Final Dataset",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Subjects | {unified['ID'].nunique()} |",
        f"| Total probes | {len(unified)} |",
        f"| Mean probes/subject | {probes_per_sub.mean():.1f} |",
        f"| Min probes/subject | {int(probes_per_sub.min())} |",
        f"| Max probes/subject | {int(probes_per_sub.max())} |",
        "",
    ]

    # Probe distribution by treatment x mental_state
    pivot = (
        unified.pivot_table(
            index="treatment",
            columns="probe_response",
            values="probe_index",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(columns=KEY_MENTAL_STATES, fill_value=0)
    )
    lines += [
        "### Probes by treatment x mental_state",
        "",
        "| Treatment | " + " | ".join(KEY_MENTAL_STATES) + " |",
        "|-----------|" + "|".join(["---"] * len(KEY_MENTAL_STATES)) + "|",
    ]
    for treatment in pivot.index:
        row_vals = [str(int(pivot.loc[treatment, s])) for s in KEY_MENTAL_STATES]
        lines.append(f"| {treatment} | " + " | ".join(row_vals) + " |")
    lines.append("")

    lines += [
        "## Configuration",
        "",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| trials_before_probe | {TRIALS_BEFORE_PROBE} |",
        f"| min_trials_per_probe | {MIN_TRIALS_PER_PROBE} |",
        f"| min_probes_per_session | {MIN_PROBES_PER_SESSION} |",
        "",
        "---",
        "*Generated automatically by the Wandering Mind gaze pipeline*",
    ]

    return "\n".join(lines)


# === MAIN ====================================================================

def _prepare_one_source(
    desc: str,
    output_filename: str,
    output_dir: str,
    treatment_df: pd.DataFrame,
    label: str,
) -> Tuple[pd.DataFrame, List[Path], Dict[str, str]]:
    """
    Shared preparation logic for one feature source (probes or state).

    Discovers TSV files, loads, filters, merges treatment, applies mental-state
    and subject-level filters, and saves the unified CSV.

    Returns
    -------
    Tuple[pd.DataFrame, List[Path], Dict[str, str]]
        ``(unified_df, raw_files, qa_removal)`` — unified dataset after all
        filters, list of raw TSV files discovered, and mapping of recording
        key -> QA fail reason (empty dict if no QA filter applied).
    """
    files = discover_feature_files(desc)
    if not files:
        print(f"   [SKIP] No {label} TSV files found.")
        return pd.DataFrame(), [], {}

    print(f"\n   Loading {label} features ({len(files)} files)...")
    df = load_feature_files(files, label)
    print(f"   {len(df)} probes, {df['ID'].nunique()} subjects")

    # Drop duplicate probe_response / content aliases: keep probe_response only.
    if "content" in df.columns and "probe_response" in df.columns:
        df = df.drop(columns=["content"])
    elif "content" in df.columns:
        df = df.rename(columns={"content": "probe_response"})

    # Step 1b: Apply QA signal filter (drop probes from failed recordings).
    df, _qa_removal = apply_qa_filter(df)

    # Filter by minimum trial count.
    df, n_dropped_trials = filter_by_trial_count(df, MIN_TRIALS_PER_PROBE)
    if n_dropped_trials:
        print(f"   Dropped {n_dropped_trials} probes (< {MIN_TRIALS_PER_PROBE} trials)")

    # Merge treatment.
    df = df.merge(treatment_df, on=["ID", "session"], how="left")
    n_missing = int(df["treatment"].isna().sum())
    assert n_missing == 0, (
        f"{n_missing} probes in {label} have no treatment assignment. "
        "Check blinding.csv for missing subject entries."
    )

    # Filter to valid mental states.
    is_valid = df["probe_response"].isin(KEY_MENTAL_STATES)
    n_dropped_state = int((~is_valid).sum())
    if n_dropped_state:
        print(f"   Dropped {n_dropped_state} probes with non-standard states")
    df = df[is_valid].copy()

    # Filter subjects by minimum probe count.
    n_subs_before = df["ID"].nunique()
    df, removal = filter_subjects_by_probe_count(df, MIN_PROBES_PER_SESSION)
    n_removed = n_subs_before - df["ID"].nunique()
    if n_removed:
        print(f"   Removed {n_removed} subjects (< {MIN_PROBES_PER_SESSION} probes/session)")
        for sub_id, reason in sorted(removal.items(), key=lambda x: int(x[0])):
            print(f"     sub-{int(sub_id):02d}: {reason}")

    # Derived feature: Euclidean distance from screen centre (0.5, 0.5).
    # Computed here from gaze_x_mean / gaze_y_mean because the Stage-2 TSV
    # files predating the feature addition don't contain it; this guarantees
    # the column is always present whenever both position features exist.
    # Once Stage 2 is re-run for all subjects the TSVs will carry it directly
    # and this block becomes a no-op (existing value is not overwritten).
    if ("gaze_x_mean" in df.columns and "gaze_y_mean" in df.columns
            and "gaze_distance_to_center" not in df.columns):
        import numpy as np
        df["gaze_distance_to_center"] = np.sqrt(
            (df["gaze_x_mean"] - 0.5) ** 2 + (df["gaze_y_mean"] - 0.5) ** 2
        )

    # Reorder columns.  ``preferred`` lists metadata / QC fields only —
    # never repeat names that live in GAZE_FEATURE_COLUMNS, otherwise
    # ``df[ordered + feat]`` selects the same column twice and pandas
    # auto-suffixes the duplicate (.1, .2, …) in the saved CSV.
    preferred = [
        "ID", "session", "task", "probe_index", "probe_id",
        "n_trials_aggregated", "n_trials_window", "window_duration_ms",
        "probe_response", "ontask", "confidence", "depth",
        "treatment",
        "blink_sample_pct", "bad_sample_pct", "bad_fixation_n",
        "tracking_loss_sample_pct",
        # Per-session GP3 calibration error (px).  Carried forward as the
        # session-level covariate consumed by 03_gaze_calibration_sensitivity.py
        # (exploratory only — not part of the main marker family).
        "calib_ave_error_px",
    ]
    ordered = [c for c in preferred if c in df.columns]
    feat = [c for c in GAZE_FEATURE_COLUMNS if c in df.columns]
    # Defensive dedupe: any future addition that lists a column in two of
    # {preferred, GAZE_FEATURE_COLUMNS, META_COLUMNS} would otherwise create
    # silent .1/.2 suffixes downstream.  Remove duplicates while preserving
    # the leftmost occurrence (metadata first, then features).
    seen = set()
    final_cols = []
    for c in ordered + feat:
        if c not in seen:
            final_cols.append(c)
            seen.add(c)
    df = df[final_cols]

    # Save.
    out_path = os.path.join(output_dir, output_filename)
    df.to_csv(out_path, index=False)
    print(f"   Saved {len(df)} probes, {df['ID'].nunique()} subjects -> {out_path}")

    # Feature sanity checks.
    print("   Feature sanity checks:")
    for col in ["fixation_n", "fixation_duration_mean", "fixation_location_rate",
                "saccade_n", "saccade_amplitude_mean"]:
        if col in df.columns and df[col].notna().any():
            q = df[col].describe(percentiles=[0.01, 0.5, 0.99])
            print(
                f"     {col:28s} min={q['min']:.3f}  p50={q['50%']:.3f}  "
                f"p99={q['99%']:.3f}  max={q['max']:.3f}"
            )

    return df, files, _qa_removal


def main() -> None:
    """Run the gaze dataset preparation pipeline (evoked + state sources)."""
    print("=" * 80)
    print("00 - PREPARE GAZE DATASET")
    print("=" * 80)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    treatment_df = load_treatment_data()

    # ------------------------------------------------------------------ evoked
    print("\n=== SOURCE: evoked aggregation (desc-probes) ===")
    unified, probe_files, qa_removal = _prepare_one_source(
        desc            = "probes",
        output_filename = "unified_probe_data.csv",
        output_dir      = OUTPUT_DIR,
        treatment_df    = treatment_df,
        label           = "evoked-probes",
    )

    # ------------------------------------------------------------------ state
    print("\n=== SOURCE: pre-probe state window (desc-state) ===")
    unified_state, state_files, _ = _prepare_one_source(
        desc            = "state",
        output_filename = "unified_state_probe_data.csv",
        output_dir      = OUTPUT_DIR,
        treatment_df    = treatment_df,
        label           = "state-epoch",
    )

    # ------------------------------------------------------------------ report
    # Use the evoked source for the main filtering report (pre-registered).
    if not unified.empty:
        # Reconstruct args expected by generate_report from the already-filtered df.
        probe_df_raw = load_feature_files(probe_files, "evoked-probes") if probe_files else pd.DataFrame()
        if "content" in probe_df_raw.columns and "probe_response" not in probe_df_raw.columns:
            probe_df_raw = probe_df_raw.rename(columns={"content": "probe_response"})
        elif "content" in probe_df_raw.columns:
            probe_df_raw = probe_df_raw.drop(columns=["content"])

        # Dropped probes = rows in raw that were removed by state filter.
        valid_ids = set(zip(probe_df_raw["ID"], probe_df_raw["session"],
                            probe_df_raw["probe_index"]))
        unified_ids = set(zip(unified["ID"], unified["session"], unified["probe_index"]))
        dropped_probes_df = probe_df_raw[
            ~probe_df_raw.apply(
                lambda r: (r["ID"], r["session"], r["probe_index"]) in unified_ids,
                axis=1,
            )
        ].copy()

        _, n_dropped_tc = filter_by_trial_count(probe_df_raw, MIN_TRIALS_PER_PROBE)
        n_subs_before = probe_df_raw[
            probe_df_raw["probe_response"].isin(KEY_MENTAL_STATES)
        ]["ID"].nunique()
        _, removal_report = filter_subjects_by_probe_count(
            probe_df_raw[probe_df_raw["probe_response"].isin(KEY_MENTAL_STATES)],
            MIN_PROBES_PER_SESSION,
        )

        md_text = generate_report(
            probe_files             = probe_files,
            probe_df_raw            = probe_df_raw,
            n_dropped_trial_count   = n_dropped_tc,
            dropped_probes          = dropped_probes_df,
            removal_report          = removal_report,
            unified                 = unified,
            n_subjects_before_filter = n_subs_before,
            timestamp               = timestamp,
            qa_removal_report       = qa_removal,
        )
        report_md_path = os.path.join(OUTPUT_DIR, "REPORT.md")
        with open(report_md_path, "w") as f:
            f.write(md_text)
        print(f"\n   Saved REPORT.md -> {report_md_path}")

        report_json = {
            "n_subjects":                     int(unified["ID"].nunique()),
            "n_probes":                       len(unified),
            "n_subjects_state":               int(unified_state["ID"].nunique()) if not unified_state.empty else 0,
            "n_probes_state":                 len(unified_state) if not unified_state.empty else 0,
            "subjects":                       sorted(int(x) for x in unified["ID"].unique().tolist()),
            "removed_subjects":               removal_report,
            "dropped_probes_trial_count_n":   int(n_dropped_tc),
            "config": {
                "trials_before_probe":     TRIALS_BEFORE_PROBE,
                "min_trials_per_probe":    MIN_TRIALS_PER_PROBE,
                "min_probes_per_session":  MIN_PROBES_PER_SESSION,
            },
        }
        report_json_path = os.path.join(OUTPUT_DIR, "filtering_report.json")
        with open(report_json_path, "w") as f:
            json.dump(report_json, f, indent=2)
        print(f"   Saved filtering_report.json -> {report_json_path}")

    print("\n" + "=" * 80)
    print("v GAZE DATASET PREPARATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
