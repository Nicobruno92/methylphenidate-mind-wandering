#!/usr/bin/env python3
"""
pupil_qa_audit.py — Pupillometry Signal QA Audit
=================================================

Reads the per-recording preprocessing QA JSON reports (Stage 1 outputs) and
the preprocessed PupilData pickles, applies configurable signal-quality
thresholds, and produces a consolidated ``qa_summary_pupil.csv`` used by
Stage 3 (``00_prepare_pupil_dataset.py``) to drop bad sessions.

Checks performed (fail → excluded from Stage 3)
------------------------------------------------
high_missing   : % missing samples in selected eye > ``max_pct_missing_selected``
high_blinks    : % of recording in merged blink windows > ``max_pct_blink_samples``
low_events     : BIDS events in recording < ``min_n_events``
flat_signal    : std of non-blink signal < ``flat_signal_min_valid_std_px``
                 (requires pkl file; skipped when pkl absent or when
                  < ``flat_signal_min_valid_pct`` % of samples are valid)

Warn-only checks (do not fail the recording)
--------------------------------------------
moderate_blinks : % blink samples in [``warn_pct_blink_samples``, ``max_pct_blink_samples``]

Outputs
-------
data/derivatives/qa_summary_pupil.csv
    One row per sub/ses/task/variant.  Columns:
    subject, session, task, variant, passed, fail_reasons, warn_reasons,
    pct_missing_selected, pct_blink_samples, n_events,
    valid_signal_std_px, n_blinks_after_merge, selected_eye.

data/derivatives/qa_summary_pupil.html
    Human-readable colour-coded dashboard.

Usage
-----
    conda activate eyetracking
    python Analysis/06_eyetracking/pupil/preprocessing/pupil_qa_audit.py
"""

import json
import os
import pickle
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

# =============================================================================
# PROJECT ROOT
# =============================================================================

_SCRIPT_DIR = Path(__file__).resolve().parent
# Navigate 4 levels up: preprocessing/ → pupil/ → eyetracking/ → Analysis/ → root
PROJECT_ROOT: str = str(_SCRIPT_DIR.parents[3])

# =============================================================================
# CONFIGURATION
# =============================================================================

_CFG_PATH = _SCRIPT_DIR / "config.yaml"
with open(_CFG_PATH) as _f:
    _CFG = yaml.safe_load(_f)

DERIVATIVES_ROOT: str = str(
    (_CFG_PATH.parent / _CFG["project"]["derivatives_root"]).resolve()
)

_QA = _CFG["qa_audit"]
MAX_PCT_MISSING: float = _QA["max_pct_missing_selected"]
MAX_PCT_BLINK: float = _QA["max_pct_blink_samples"]
WARN_PCT_BLINK: float = _QA["warn_pct_blink_samples"]
MIN_N_EVENTS: int = _QA["min_n_events"]
FLAT_MIN_STD: float = _QA["flat_signal_min_valid_std_px"]
FLAT_MIN_VALID_PCT: float = _QA["flat_signal_min_valid_pct"]

OUTPUT_CSV: str = os.path.join(DERIVATIVES_ROOT, "qa_summary_pupil.csv")
OUTPUT_HTML: str = os.path.join(DERIVATIVES_ROOT, "qa_summary_pupil.html")

# Regex to extract variant and BIDS components from per-subject QA JSON filenames.
# Matches: sub-XX_ses-Y_task-Z_desc-{variant}_preprocessing_qa.json
_PER_SUBJECT_RE = re.compile(
    r"^sub-(?P<sub>\w+)_ses-(?P<ses>\w+)_task-(?P<task>\w+)"
    r"_desc-(?P<variant>.+?)_preprocessing_qa\.json$"
)

# Regex to extract variant name from aggregated QA JSON filenames (legacy).
# Matches: pupil_preprocessing_{variant}_qa_report.json
_VARIANT_RE = re.compile(r"^pupil_preprocessing_(.+?)_qa_report\.json$")


# =============================================================================
# SIGNAL QUALITY — FLAT SIGNAL CHECK
# =============================================================================

def compute_valid_signal_std(
    pkl_path: Path,
    selected_eye: str,
) -> Optional[float]:
    """
    Load a PupilData pickle and compute the std of non-blink signal samples.

    Uses the pypillometry v2 public API:
    - ``pd_obj.data[eye, "pupil"]``  for the signal array
    - ``pd_obj.get_blinks(eye, "pupil")`` for blink intervals (sample indices)

    Parameters
    ----------
    pkl_path : Path
        Path to the ``*_pupil.pkl`` file produced by Stage 1.
    selected_eye : str
        ``"left"`` or ``"right"``.

    Returns
    -------
    float or None
        Std of non-blink pupil signal in the tracker's native units (pixels).
        Returns ``None`` if the pkl is absent or if fewer than
        ``flat_signal_min_valid_pct`` % of samples are non-blink (too little
        valid data to produce a meaningful estimate).
    """
    if not pkl_path.exists():
        return None

    with open(pkl_path, "rb") as f:
        pd_obj = pickle.load(f)

    signal = np.asarray(pd_obj.data[selected_eye, "pupil"], dtype=np.float64)
    n = len(signal)

    # Build boolean blink mask from sample-index intervals (pypillometry v2)
    mask = np.zeros(n, dtype=bool)
    blink_intervals = pd_obj.get_blinks(selected_eye, "pupil")
    if blink_intervals is not None and len(blink_intervals) > 0:
        for row in np.atleast_2d(blink_intervals):
            idx_start = max(0, int(row[0]))
            idx_end = min(n, int(row[1]))
            mask[idx_start:idx_end] = True

    valid_signal = signal[~mask]
    pct_valid = 100.0 * len(valid_signal) / n if n > 0 else 0.0

    if pct_valid < FLAT_MIN_VALID_PCT or len(valid_signal) < 10:
        # Not enough valid samples to compute a meaningful std
        return None

    return float(np.std(valid_signal))


# =============================================================================
# THRESHOLD APPLICATION
# =============================================================================

def apply_thresholds(
    metrics: Dict[str, Any],
    valid_std: Optional[float],
) -> Tuple[bool, List[str], List[str]]:
    """
    Apply QA thresholds to a single recording's metrics.

    Parameters
    ----------
    metrics : dict
        Metrics dict from the preprocessing QA JSON record.
    valid_std : float or None
        Std of non-blink signal from ``compute_valid_signal_std``; ``None``
        means the pkl was absent or had insufficient valid samples — the
        flat-signal check is skipped in that case.

    Returns
    -------
    passed : bool
        True if no threshold was exceeded.
    fail_reasons : List[str]
        Tokens for failed checks (empty when passed).
    warn_reasons : List[str]
        Tokens for warn-only checks (not counted as failures).
    """
    fail_reasons: List[str] = []
    warn_reasons: List[str] = []

    # --- Missing samples in the selected eye ---
    eye = metrics.get("selected_eye", "left")
    pct_missing = (
        metrics.get("left_pct_missing", 0.0)
        if eye == "left"
        else metrics.get("right_pct_missing", 0.0)
    )
    if pct_missing > MAX_PCT_MISSING:
        fail_reasons.append("high_missing")

    # --- Blink-window coverage ---
    pct_blink = float(metrics.get("pct_blink_samples", 0.0))
    if pct_blink > MAX_PCT_BLINK:
        fail_reasons.append("high_blinks")
    elif pct_blink > WARN_PCT_BLINK:
        warn_reasons.append("moderate_blinks")

    # --- Event count (truncated / failed session) ---
    n_events = int(metrics.get("n_events", 0))
    if n_events < MIN_N_EVENTS:
        fail_reasons.append("low_events")

    # --- Flat signal (hippus / physiological variability absent) ---
    if valid_std is not None and valid_std < FLAT_MIN_STD:
        fail_reasons.append("flat_signal")

    return len(fail_reasons) == 0, fail_reasons, warn_reasons


# =============================================================================
# DISCOVERY HELPERS
# =============================================================================

def discover_per_subject_qa_jsons() -> List[Path]:
    """
    Return sorted paths for all per-subject preprocessing QA JSON files.

    These files are named ``sub-XX_ses-Y_task-Z_desc-{variant}_preprocessing_qa.json``
    and are written by ``pupil_preprocessing.py`` to
    ``data/derivatives/sub-XX/ses-Y/pupil/``.
    """
    deriv = Path(DERIVATIVES_ROOT)
    return sorted(deriv.glob("sub-*/ses-*/pupil/*_preprocessing_qa.json"))


def pkl_path(subject: str, session: str, task: str, variant: str) -> Path:
    """
    Construct the path to a preprocessed PupilData pickle.

    Parameters
    ----------
    subject, session, task : str
        BIDS identifiers (e.g. ``"03"``, ``"a"``, ``"sartvisual"``).
    variant : str
        Preprocessing variant tag (e.g. ``"cleaned"``, ``"preprocessed"``).
    """
    return (
        Path(DERIVATIVES_ROOT)
        / f"sub-{subject}"
        / f"ses-{session}"
        / "pupil"
        / f"sub-{subject}_ses-{session}_task-{task}_desc-{variant}_pupil.pkl"
    )


# =============================================================================
# AUDIT RUNNER
# =============================================================================

def run_qa_audit() -> pd.DataFrame:
    """
    Run the full QA audit across all processed recordings.

    Discovers per-subject preprocessing QA JSONs written by
    ``pupil_preprocessing.py`` to ``data/derivatives/sub-*/ses-*/pupil/``,
    applies thresholds, and returns a consolidated summary DataFrame.

    Each per-subject JSON file contains the metrics for one recording (one
    subject / session / task / variant combination) and persists across
    preprocessing runs, so re-running preprocessing for a single subject
    does not erase the records for all others.

    Returns
    -------
    pd.DataFrame
        One row per sub/ses/task/variant with QA outcomes and raw metrics.
    """
    qa_files = discover_per_subject_qa_jsons()
    assert qa_files, (
        f"No per-subject preprocessing QA JSON files found under {DERIVATIVES_ROOT}. "
        "Run Stage 1 (pupil_preprocessing.py) to generate them."
    )

    rows: List[Dict[str, Any]] = []
    last_variant: str = ""

    for json_path in qa_files:
        m = _PER_SUBJECT_RE.match(json_path.name)
        if not m:
            continue

        with open(json_path) as f:
            record = json.load(f)

        subject: str = record.get("subject", m.group("sub"))
        session: str = record.get("session", m.group("ses"))
        task:    str = record.get("task",    m.group("task"))
        variant: str = record.get("variant", m.group("variant"))
        status:  str = record.get("status",  "")

        if variant != last_variant:
            print(f"\n  Variant: {variant}")
            last_variant = variant

        if status != "success":
            print(
                f"    sub-{subject} ses-{session} {task}: "
                f"skipped (status={status})"
            )
            continue

        metrics = record.get("metrics", {})
        eye: str = metrics.get("selected_eye", "left")
        pct_missing_sel = (
            float(metrics.get("left_pct_missing", 0.0))
            if eye == "left"
            else float(metrics.get("right_pct_missing", 0.0))
        )

        # Flat-signal std: always present in per-subject JSONs written by the
        # current preprocessing.  Fall back to loading the pkl for legacy
        # pickles pre-dating this feature.
        json_std = metrics.get("valid_signal_std_px")
        if json_std is not None:
            valid_std: Optional[float] = float(json_std)
        else:
            p = pkl_path(subject, session, task, variant)
            valid_std = compute_valid_signal_std(p, eye)
            if valid_std is None and not p.exists():
                print(
                    f"    sub-{subject} ses-{session} {task}: "
                    "pkl not found — flat_signal check skipped"
                )

        passed, fail_reasons, warn_reasons = apply_thresholds(metrics, valid_std)
        status_label = "PASS" if passed else f"FAIL ({', '.join(fail_reasons)})"
        if warn_reasons:
            status_label += f" [WARN: {', '.join(warn_reasons)}]"
        print(f"    sub-{subject} ses-{session} {task}: {status_label}")

        rows.append({
            "subject":              subject,
            "session":              session,
            "task":                 task,
            "variant":              variant,
            "passed":               passed,
            "fail_reasons":         ", ".join(fail_reasons),
            "warn_reasons":         ", ".join(warn_reasons),
            "pct_missing_selected": pct_missing_sel,
            "pct_blink_samples":    float(metrics.get("pct_blink_samples", np.nan)),
            "n_events":             int(metrics.get("n_events", 0)),
            "valid_signal_std_px":  valid_std if valid_std is not None else np.nan,
            "n_blinks_after_merge": int(metrics.get("n_blinks_after_merge", 0)),
            "selected_eye":         eye,
        })

    return pd.DataFrame(rows)


# =============================================================================
# HTML REPORT
# =============================================================================

def render_html(summary: pd.DataFrame, timestamp: str) -> str:
    """
    Render the QA summary as a self-contained HTML dashboard.

    Parameters
    ----------
    summary : pd.DataFrame
        Output of ``run_qa_audit``.
    timestamp : str
        ISO-format timestamp string.

    Returns
    -------
    str
        Full HTML document.
    """
    n_total = len(summary)
    n_pass = int(summary["passed"].sum())
    n_fail = n_total - n_pass

    thresholds = _CFG["qa_audit"]

    def _style_row(row: pd.Series) -> List[str]:
        if not row["passed"]:
            return ["background-color: #fdd"] * len(row)
        if row["warn_reasons"]:
            return ["background-color: #ffe"] * len(row)
        return ["background-color: #dfd"] * len(row)

    display_cols = [
        "subject", "session", "task", "variant",
        "passed", "fail_reasons", "warn_reasons",
        "pct_missing_selected", "pct_blink_samples",
        "valid_signal_std_px", "n_events", "n_blinks_after_merge",
    ]
    table_html = (
        summary[display_cols]
        .style
        .apply(_style_row, axis=1)
        .format(
            {
                "pct_missing_selected": "{:.1f}%",
                "pct_blink_samples": "{:.1f}%",
                "valid_signal_std_px": lambda v: f"{v:.2f}" if not np.isnan(v) else "—",
                "passed": lambda x: "✓" if x else "✗",
            }
        )
        .to_html()
    )

    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Pupil QA Audit — Wandering Mind</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 20px; color: #222; }}
    h1   {{ color: #333; margin-bottom: 4px; }}
    .meta       {{ color: #666; font-size: 13px; margin-bottom: 16px; }}
    .summary    {{ background: #f5f5f5; padding: 10px 14px; margin-bottom: 14px;
                  border-radius: 4px; border-left: 4px solid #999; }}
    .thresholds {{ background: #eef; padding: 10px 14px; margin-bottom: 18px;
                  border-radius: 4px; border-left: 4px solid #6688cc;
                  font-size: 13px; }}
    table {{ border-collapse: collapse; font-size: 12px; }}
    th, td {{ border: 1px solid #ccc; padding: 4px 9px; text-align: left; }}
    th {{ background: #ddd; font-weight: bold; }}
  </style>
</head>
<body>
  <h1>Pupil QA Audit Report</h1>
  <p class="meta">Generated: {timestamp} &nbsp;|&nbsp;
     Pipeline: Wandering Mind — Pupillometry QA</p>

  <div class="summary">
    <strong>Summary:</strong> {n_pass}/{n_total} recordings passed QA
    ({n_fail} failed).
  </div>

  <div class="thresholds">
    <strong>Thresholds applied:</strong><br>
    max_pct_missing_selected = {thresholds['max_pct_missing_selected']}%
    &nbsp;|&nbsp;
    max_pct_blink_samples = {thresholds['max_pct_blink_samples']}%
    &nbsp;|&nbsp;
    warn_pct_blink_samples = {thresholds['warn_pct_blink_samples']}%
    &nbsp;|&nbsp;
    min_n_events = {thresholds['min_n_events']}
    &nbsp;|&nbsp;
    flat_signal_min_valid_std_px = {thresholds['flat_signal_min_valid_std_px']}
    &nbsp;|&nbsp;
    flat_signal_min_valid_pct = {thresholds['flat_signal_min_valid_pct']}%
    <br><br>
    <em>Row colours: green = pass, yellow = pass with warnings,
    red = fail.</em>
  </div>

  {table_html}
</body>
</html>"""


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    """Run QA audit and save CSV + HTML outputs."""
    print("=" * 70)
    print("PUPIL QA AUDIT — Wandering Mind")
    print("=" * 70)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    summary = run_qa_audit()

    assert not summary.empty, (
        "QA audit produced an empty summary — "
        "check that preprocessing QA JSONs contain 'success' records."
    )

    summary.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(summary)} records → {OUTPUT_CSV}")

    html = render_html(summary, timestamp)
    with open(OUTPUT_HTML, "w") as f:
        f.write(html)
    print(f"Saved HTML dashboard → {OUTPUT_HTML}")

    n_fail = int((~summary["passed"]).sum())
    print(
        f"\n{summary['passed'].sum()}/{len(summary)} recordings passed QA "
        f"({n_fail} failed)."
    )

    if n_fail > 0:
        print("\nFailed recordings:")
        failed = summary.loc[
            ~summary["passed"],
            ["subject", "session", "task", "variant", "fail_reasons"],
        ]
        print(failed.to_string(index=False))

    warns = summary[summary["warn_reasons"] != ""]
    if not warns.empty:
        print(f"\nWarnings ({len(warns)} recordings):")
        print(
            warns[["subject", "session", "task", "variant", "warn_reasons"]]
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
