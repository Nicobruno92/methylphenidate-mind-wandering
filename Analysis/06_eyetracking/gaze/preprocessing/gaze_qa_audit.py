#!/usr/bin/env python3
"""
gaze_qa_audit.py — Gaze Signal QA Audit
========================================

Reads per-recording gaze QA JSON reports (Stage 1 output) and the
preprocessed samples.feather files, applies configurable signal-quality
thresholds, and produces a consolidated ``qa_summary_gaze.csv`` used by
Stage 3 (``00_prepare_gaze_dataset.py``) to drop bad sessions.

Checks performed (fail → excluded from Stage 3)
------------------------------------------------
high_bad_samples  : bad_samples_pct > ``max_bad_samples_pct``
                    (out-of-screen + tracking-loss samples combined)
poor_calibration  : calib_ave_error_px > ``max_calib_error_px``
low_events        : BIDS events < ``min_n_events`` (truncated session)
flat_gaze         : std of valid gaze X < ``flat_gaze_min_x_std`` OR
                    std of valid gaze Y < ``flat_gaze_min_y_std``
                    (tracker frozen / participant never moved eyes)

Warn-only checks (do not fail the recording)
--------------------------------------------
moderate_bad_samples  : bad_samples_pct in [warn_bad_samples_pct, max]
moderate_calibration  : calib_ave_error_px in [warn_calib_error_px, max]

Threshold calibration (N=138 sessions)
---------------------------------------
bad_samples_pct : p50=14%, p75=25%, p90=50%, p95=70%, max=100%
calib_error_px  : p50=22px, p75=36px, p90=116px, p95=244px, max=905px
gaze_x_std      : normal range 0.010–0.025; min observed 0.007
gaze_y_std      : normal range 0.018–0.040; min observed 0.018

Outputs
-------
data/derivatives/qa_summary_gaze.csv
    One row per sub/ses/task.
    Columns: subject, session, task, passed, fail_reasons, warn_reasons,
             bad_samples_pct, calib_ave_error_px, n_events,
             gaze_valid_x_std, gaze_valid_y_std.

data/derivatives/qa_summary_gaze.html
    Colour-coded dashboard (green=pass, yellow=warn, red=fail).

Usage
-----
    conda activate eyetracking
    python Analysis/06_eyetracking/gaze/preprocessing/gaze_qa_audit.py
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

# =============================================================================
# PROJECT ROOT & CONFIGURATION
# =============================================================================

_SCRIPT_DIR = Path(__file__).resolve().parent
# Navigate 4 levels up: preprocessing/ → gaze/ → eyetracking/ → Analysis/ → root
PROJECT_ROOT: str = str(_SCRIPT_DIR.parents[3])

_CFG_PATH = _SCRIPT_DIR / "config.yaml"
with open(_CFG_PATH) as _f:
    _CFG = yaml.safe_load(_f)

DERIVATIVES_ROOT: str = str(
    (_CFG_PATH.parent / _CFG["project"]["derivatives_root"]).resolve()
)

_QA = _CFG["qa_audit"]
MAX_BAD_PCT: float   = _QA["max_bad_samples_pct"]
WARN_BAD_PCT: float  = _QA["warn_bad_samples_pct"]
MAX_CALIB: float     = _QA["max_calib_error_px"]
WARN_CALIB: float    = _QA["warn_calib_error_px"]
MIN_N_EVENTS: int    = _QA["min_n_events"]
FLAT_X_STD: float    = _QA["flat_gaze_min_x_std"]
FLAT_Y_STD: float    = _QA["flat_gaze_min_y_std"]
FLAT_MIN_VALID: float = _QA["flat_gaze_min_valid_pct"]

OUTPUT_CSV: str  = os.path.join(DERIVATIVES_ROOT, "qa_summary_gaze.csv")
OUTPUT_HTML: str = os.path.join(DERIVATIVES_ROOT, "qa_summary_gaze.html")

QA_JSON: Path = Path(DERIVATIVES_ROOT) / "qa_report.json"


# =============================================================================
# FLAT GAZE — load from samples.feather when not in JSON
# =============================================================================

def compute_gaze_stds(
    samples_path: Path,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Load a samples.feather file and compute std of valid gaze X and Y.

    Parameters
    ----------
    samples_path : Path
        Path to ``*_samples.feather``.

    Returns
    -------
    (x_std, y_std) : (float or None, float or None)
        Std of non-bad gaze coordinates (normalized 0–1).
        Returns ``(None, None)`` if the file is absent or has insufficient
        valid samples.
    """
    if not samples_path.exists():
        return None, None

    df = pd.read_feather(samples_path)

    if "bad" not in df.columns or "X" not in df.columns or "Y" not in df.columns:
        return None, None

    valid = df[~df["bad"].astype(bool)]
    pct_valid = 100.0 * len(valid) / max(len(df), 1)

    if pct_valid < FLAT_MIN_VALID or len(valid) < 10:
        return None, None

    return float(valid["X"].std()), float(valid["Y"].std())


def samples_path(subject: str, session: str, task: str) -> Path:
    """Construct path to a preprocessed samples.feather file."""
    return (
        Path(DERIVATIVES_ROOT)
        / f"sub-{subject}"
        / f"ses-{session}"
        / "gaze"
        / f"sub-{subject}_ses-{session}_task-{task}_samples.feather"
    )


def calib_json_path(subject: str, session: str, task: str) -> Path:
    """Construct path to a calibration JSON summary file."""
    return (
        Path(DERIVATIVES_ROOT)
        / f"sub-{subject}"
        / f"ses-{session}"
        / "gaze"
        / f"sub-{subject}_ses-{session}_task-{task}_calib.json"
    )


# =============================================================================
# THRESHOLD APPLICATION
# =============================================================================

def apply_thresholds(
    bad_pct: float,
    calib_err: Optional[float],
    n_events: int,
    x_std: Optional[float],
    y_std: Optional[float],
) -> Tuple[bool, List[str], List[str]]:
    """
    Apply QA thresholds; return ``(passed, fail_reasons, warn_reasons)``.

    Parameters
    ----------
    bad_pct : float
        bad_samples_pct from the QA JSON.
    calib_err : float or None
        calib_ave_error_px; ``None`` when calibration file is missing.
    n_events : int
        Number of BIDS events.
    x_std, y_std : float or None
        Std of valid gaze X / Y (normalized 0–1).

    Returns
    -------
    passed : bool
    fail_reasons : List[str]
    warn_reasons : List[str]
    """
    fail_reasons: List[str] = []
    warn_reasons: List[str] = []

    if bad_pct > MAX_BAD_PCT:
        fail_reasons.append("high_bad_samples")
    elif bad_pct > WARN_BAD_PCT:
        warn_reasons.append("moderate_bad_samples")

    if calib_err is not None:
        if calib_err > MAX_CALIB:
            fail_reasons.append("poor_calibration")
        elif calib_err > WARN_CALIB:
            warn_reasons.append("moderate_calibration")

    if n_events < MIN_N_EVENTS:
        fail_reasons.append("low_events")

    if (x_std is not None and x_std < FLAT_X_STD) or \
       (y_std is not None and y_std < FLAT_Y_STD):
        fail_reasons.append("flat_gaze")

    return len(fail_reasons) == 0, fail_reasons, warn_reasons


# =============================================================================
# DISCOVERY — build record list from all available data sources
# =============================================================================

def discover_records() -> List[Dict[str, Any]]:
    """
    Build a list of raw metric dicts for every subject/session/task found.

    Priority order for each metric:
    1. Per-subject ``*_preprocessing_qa.json`` files (written by preprocessing
       into each subject's gaze directory; persist across batch runs).
    2. Aggregated ``qa_report.json`` (legacy; overwritten on each run, so may
       only cover the most recent batch).
    3. ``*_calib.json`` (always present; provides calib_ave_error_px).
    4. ``*_samples.feather`` (fallback for flat-gaze and bad_samples_pct when
       the JSON metrics are absent).

    Returns
    -------
    List[Dict]
        One dict per recording with keys: subject, session, task,
        bad_samples_pct, calib_ave_error_px, n_events,
        gaze_valid_x_std, gaze_valid_y_std.
    """
    # --- 1. Per-subject QA JSONs (highest priority) --------------------------
    json_index: Dict[Tuple[str, str, str], Dict] = {}
    for qa_path in sorted(
        Path(DERIVATIVES_ROOT).glob("sub-*/ses-*/gaze/*_preprocessing_qa.json")
    ):
        try:
            rec = json.load(open(qa_path))
            if rec.get("status") != "success":
                continue
            key = (rec["subject"], rec["session"], rec["task"])
            json_index[key] = rec.get("metrics", {})
        except Exception:
            pass

    # --- 2. Aggregated QA JSON (legacy fallback) -----------------------------
    if QA_JSON.exists():
        report = json.load(open(QA_JSON))
        for rec in report.get("records", []):
            if rec.get("status") != "success":
                continue
            key = (rec["subject"], rec["session"], rec["task"])
            if key not in json_index:   # don't overwrite per-subject entries
                json_index[key] = rec.get("metrics", {})

    # --- Discover all samples.feather files ---------------------------------
    feather_paths = sorted(
        Path(DERIVATIVES_ROOT).glob("sub-*/ses-*/gaze/*_samples.feather")
    )

    records = []
    seen: set = set()

    for fp in feather_paths:
        name_parts = fp.stem.split("_")
        sub  = name_parts[0].replace("sub-", "")
        ses  = name_parts[1].replace("ses-", "")
        task = name_parts[2].replace("task-", "")
        key  = (sub, ses, task)

        if key in seen:
            continue
        seen.add(key)

        m = json_index.get(key, {})

        bad_pct   = float(m.get("bad_samples_pct", np.nan))
        n_events  = int(m.get("n_events", 0))
        calib_err = m.get("calib_ave_error_px")

        # Calibration from JSON if available; else read *_calib.json
        if calib_err is None:
            cj = calib_json_path(sub, ses, task)
            if cj.exists():
                calib_data = json.load(open(cj))
                calib_err = calib_data.get("ave_error_px")

        # Flat-gaze: prefer metric stored during preprocessing; else load feather
        x_std = m.get("gaze_valid_x_std")
        y_std = m.get("gaze_valid_y_std")
        if x_std is None or y_std is None:
            x_std, y_std = compute_gaze_stds(fp)

        # bad_samples_pct: if not in JSON, compute from feather directly
        if np.isnan(bad_pct):
            df = pd.read_feather(fp)
            if "bad" in df.columns:
                bad_pct = round(100.0 * df["bad"].astype(bool).sum() / max(len(df), 1), 2)
            else:
                bad_pct = np.nan

        records.append({
            "subject":           sub,
            "session":           ses,
            "task":              task,
            "bad_samples_pct":   bad_pct,
            "calib_ave_error_px": calib_err,
            "n_events":          n_events,
            "gaze_valid_x_std":  x_std,
            "gaze_valid_y_std":  y_std,
        })

    return records


# =============================================================================
# AUDIT RUNNER
# =============================================================================

def run_qa_audit() -> pd.DataFrame:
    """
    Run the full QA audit across all discovered recordings.

    Returns
    -------
    pd.DataFrame
        One row per sub/ses/task with QA outcomes and raw metrics.
    """
    records = discover_records()
    assert records, (
        f"No gaze samples.feather files found under {DERIVATIVES_ROOT}. "
        "Run Stage 1 (gaze_preprocessing.py) first."
    )

    rows = []
    for rec in records:
        sub, ses, task = rec["subject"], rec["session"], rec["task"]

        bad_pct   = rec["bad_samples_pct"]
        calib_err = rec["calib_ave_error_px"]
        n_events  = rec["n_events"]
        x_std     = rec["gaze_valid_x_std"]
        y_std     = rec["gaze_valid_y_std"]

        if x_std is None and y_std is None:
            print(
                f"  sub-{sub} ses-{ses} {task}: "
                "samples.feather insufficient valid samples — flat_gaze skipped"
            )

        passed, fail_reasons, warn_reasons = apply_thresholds(
            bad_pct, calib_err, n_events, x_std, y_std
        )
        status_label = "PASS" if passed else f"FAIL ({', '.join(fail_reasons)})"
        if warn_reasons:
            status_label += f" [WARN: {', '.join(warn_reasons)}]"
        print(f"  sub-{sub} ses-{ses} {task}: {status_label}")

        rows.append({
            "subject":           sub,
            "session":           ses,
            "task":              task,
            "passed":            passed,
            "fail_reasons":      ", ".join(fail_reasons),
            "warn_reasons":      ", ".join(warn_reasons),
            "bad_samples_pct":   round(float(bad_pct), 2) if not np.isnan(bad_pct) else np.nan,
            "calib_ave_error_px": round(float(calib_err), 1) if calib_err is not None else np.nan,
            "n_events":          n_events,
            "gaze_valid_x_std":  round(float(x_std), 5) if x_std is not None else np.nan,
            "gaze_valid_y_std":  round(float(y_std), 5) if y_std is not None else np.nan,
        })

    return pd.DataFrame(rows)


# =============================================================================
# HTML REPORT
# =============================================================================

def render_html(summary: pd.DataFrame, timestamp: str) -> str:
    """Render the QA summary as a self-contained HTML dashboard."""
    n_total = len(summary)
    n_pass  = int(summary["passed"].sum())
    n_fail  = n_total - n_pass

    def _style_row(row: pd.Series) -> List[str]:
        if not row["passed"]:
            return ["background-color: #fdd"] * len(row)
        if row["warn_reasons"]:
            return ["background-color: #ffe"] * len(row)
        return ["background-color: #dfd"] * len(row)

    display_cols = [
        "subject", "session", "task", "passed",
        "fail_reasons", "warn_reasons",
        "bad_samples_pct", "calib_ave_error_px",
        "gaze_valid_x_std", "gaze_valid_y_std", "n_events",
    ]
    table_html = (
        summary[display_cols]
        .style
        .apply(_style_row, axis=1)
        .format(
            {
                "bad_samples_pct":    "{:.1f}%",
                "calib_ave_error_px": lambda v: f"{v:.1f}" if not np.isnan(v) else "—",
                "gaze_valid_x_std":   lambda v: f"{v:.4f}" if not np.isnan(v) else "—",
                "gaze_valid_y_std":   lambda v: f"{v:.4f}" if not np.isnan(v) else "—",
                "passed":             lambda x: "✓" if x else "✗",
            }
        )
        .to_html()
    )

    thr = _QA
    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset='utf-8'>
  <title>Gaze QA Audit — Wandering Mind</title>
  <style>
    body  {{ font-family: Arial, sans-serif; margin: 20px; color: #222; }}
    h1    {{ color: #333; margin-bottom: 4px; }}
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
  <h1>Gaze QA Audit Report</h1>
  <p class='meta'>Generated: {timestamp} &nbsp;|&nbsp;
     Pipeline: Wandering Mind — Gaze</p>
  <div class='summary'>
    <strong>Summary:</strong> {n_pass}/{n_total} recordings passed QA
    ({n_fail} failed). &nbsp; Row colours:
    <span style='background:#dfd;padding:1px 6px'>pass</span>
    <span style='background:#ffe;padding:1px 6px'>warn</span>
    <span style='background:#fdd;padding:1px 6px'>fail</span>
  </div>
  <div class='thresholds'>
    <strong>Thresholds (calibrated on N=138 sessions):</strong><br>
    max_bad_samples_pct={thr['max_bad_samples_pct']}%
    (warn={thr['warn_bad_samples_pct']}%) &nbsp;|&nbsp;
    max_calib_error_px={thr['max_calib_error_px']}px
    (warn={thr['warn_calib_error_px']}px) &nbsp;|&nbsp;
    min_n_events={thr['min_n_events']} &nbsp;|&nbsp;
    flat_gaze x&lt;{thr['flat_gaze_min_x_std']} / y&lt;{thr['flat_gaze_min_y_std']}
    <br><em>bad_samples dataset: p50=14%, p75=25%, p90=50%, p95=70% &nbsp;|&nbsp;
    calib_error dataset: p50=22px, p75=36px, p90=116px, p95=244px</em>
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
    print("GAZE QA AUDIT — Wandering Mind")
    print("=" * 70)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    summary = run_qa_audit()

    assert not summary.empty, (
        "QA audit produced an empty summary — "
        "check that samples.feather files exist under data/derivatives/."
    )

    summary.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(summary)} records → {OUTPUT_CSV}")

    html = render_html(summary, timestamp)
    with open(OUTPUT_HTML, "w") as f:
        f.write(html)
    print(f"Saved HTML dashboard → {OUTPUT_HTML}")

    n_fail = int((~summary["passed"]).sum())
    print(f"\n{summary['passed'].sum()}/{len(summary)} recordings passed QA ({n_fail} failed).")

    if n_fail > 0:
        print("\nFailed recordings:")
        failed = summary.loc[~summary["passed"],
                             ["subject", "session", "task", "fail_reasons"]]
        print(failed.to_string(index=False))

    warns = summary[summary["warn_reasons"] != ""]
    if not warns.empty:
        print(f"\nWarnings ({len(warns)} recordings):")
        print(warns[["subject", "session", "task", "warn_reasons"]].to_string(index=False))


if __name__ == "__main__":
    main()
