"""
Gaze Feature Extraction (Markers) Pipeline — Wandering Mind Study
==================================================================

Stage 2 of the gaze analysis pipeline.  Reads pyxations-native Feather files
+ companion TSVs produced by Stage 1 (gaze_preprocessing.py) and writes
per-trial / per-probe feature tables under data/features/.

Dual marker pipeline
--------------------
Two epoch types run side-by-side, each emitting its own output table:

    EVOKED  (digit-locked, ~2 s windows)
        Per-trial features computed over each go/nogo digit window,
        optionally aggregated to one row per probe via mean / trimmean
        across the last N trials.  Captures trial-by-trial dynamics.
        Writes: *_desc-trials_features.tsv  (per-trial)
                *_desc-probes_features.tsv  (per-probe aggregate)

    STATE   (THOUGHT_PROBE-locked, continuous ~12 s pre-probe window)
        One feature row per probe, computed in a SINGLE pass over the
        continuous pre-probe sample stream — inter-trial intervals are
        included.  This is the canonical preregistered window and the
        correct source for proportion-style features such as
        ``fixation_location_rate = N_inside / N_total``.
        Writes: *_desc-state_features.tsv

Both tables coexist on disk; downstream code chooses which to use based on
the scientific question (dynamics vs sustained-state).

Output structure (BIDS-compatible)
-----------------------------------
data/features/
├── sub-XX/
│   └── ses-Y/
│       └── gaze/
│           ├── sub-XX_ses-Y_task-Z_desc-trials_features.tsv
│           ├── sub-XX_ses-Y_task-Z_desc-probes_features.tsv
│           ├── sub-XX_ses-Y_task-Z_desc-state_features.tsv
│           └── matching *.json sidecars

Features (per-window)
---------------------
  Fixation  : n, duration (mean/std/total), location_rate, AOI in/out counts
  Saccade   : n, amplitude (mean/std), peak_velocity, angle (mean/std)
  Blink     : n, duration_mean, rate (blinks/min)
  Gaze      : x/y mean+std (normalized), path_length_px, distance_to_centre
  Quality   : off_screen_sample_n/pct, tracking_loss_sample_n/pct, bad_sample_n/pct

Usage
-----
  python gaze_markers.py --subject 06 --session a --task sartvisual
  python gaze_markers.py                   # all subjects
  python gaze_markers.py --config config.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import pandas as pd  # noqa: E402
import yaml          # noqa: E402

from utils.io_helpers import GazeDerivativesFinder, load_session              # noqa: E402
from utils.feature_extraction import extract_all_features, extract_all_state_features  # noqa: E402
from utils.aggregation import aggregate_by_probe                               # noqa: E402
from utils.qa_plots import run_markers_qa                                      # noqa: E402
from utils.idt_detection import detect_fixations_idt                           # noqa: E402

warnings.filterwarnings("ignore", message=".*does not conform to MNE naming.*")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str | Path | None = None) -> dict:
    if path is None:
        path = _SCRIPT_DIR / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)

    def _abs(p: str) -> Path:
        return (_SCRIPT_DIR / p).resolve()

    cfg["project"]["derivatives_root"] = _abs(cfg["project"]["derivatives_root"])
    cfg["project"]["features_root"]    = _abs(cfg["project"]["features_root"])
    return cfg


# ---------------------------------------------------------------------------
# Output path helpers
# ---------------------------------------------------------------------------

def _out_dir(cfg: dict, subject: str, session: str) -> Path:
    base = Path(cfg["project"]["features_root"])
    return base / f"sub-{subject}" / f"ses-{session}" / "gaze"


def _fname(subject: str, session: str, task: str, desc: str,
           detector: str = "idt") -> str:
    """
    Build a BIDS-like basename.  The primary (preregistered) detector is
    I-DT and writes to the canonical name without a ``det-`` entity, so
    Stage 3 stats consume it via the existing ``*_desc-..._features.tsv``
    glob.  Sensitivity-analysis runs (REMoDNaV) get a ``_det-remodnav``
    entity so they do not overwrite the primary outputs.
    """
    det = "" if detector == "idt" else f"_det-{detector}"
    return f"sub-{subject}_ses-{session}_task-{task}{det}_desc-{desc}"


# ---------------------------------------------------------------------------
# BIDS companion sidecar
# ---------------------------------------------------------------------------

_FEATURE_DESCRIPTIONS = {
    # Data quality — three mutually-interpretable sample categories
    # ---------------------------------------------------------------
    # tracking_loss : tracker dropout (NaN coords, hardware artefact)
    # off_screen    : gaze outside screen bounds (X/Y ∉ [0,1]; behavioural)
    # bad           : union of both (use for global QC thresholding)
    # blink         : samples inside a Stage-1 LPV/RPV blink window (separate from bad)
    "blink_sample_n":         "Number of samples inside a Stage-1 hardware-blink window (LPV/RPV interpolated)",
    "blink_sample_pct":       "Percentage of trial samples inside a hardware-blink window",
    "bad_sample_n":             "Number of samples flagged bad: union of off-screen AND tracking-loss",
    "bad_sample_pct":           "Percentage of trial samples flagged bad (off-screen OR tracking-loss); primary data-quality exclusion criterion",
    "bad_fixation_n":           "Number of fixations (active detector) overlapping at least one bad-marked sample within the trial window",
    "off_screen_sample_n":      "Number of samples with normalised X/Y outside [0,1] — gaze off screen (behavioural signal, not hardware artefact)",
    "off_screen_sample_pct":    "Percentage of trial samples with off-screen gaze; a potential mind-wandering or disengagement proxy",
    "tracking_loss_sample_n":   "Number of samples lost to tracker dropout (long NaN runs masked in Stage 1; hardware artefact only)",
    "tracking_loss_sample_pct": "Percentage of samples lost to tracker dropout",
    # Fixation — off-screen group
    "fixation_off_screen_n":    "Number of fixations (active detector) whose centroid falls outside the usable screen area (yAvg_norm > fixation_y_max_norm or xAvg/yAvg outside [0,1]); computed before any spatial filter",
    "fixation_off_screen_pct":  "Percentage of all fixations in the window that are off-screen (fixation_off_screen_n / total_fixations_before_filter × 100)",
    # Trial metadata
    "trial_number":           "Sequential trial index in the session",
    "condition":              "Trial type: 'go' or 'nogo'",
    "accuracy":               "Response accuracy: 'correct' or 'incorrect'",
    "probe_id":               "Identifier of the nearest subsequent thought probe",
    "probe_index":            "0-based sequential index of the probe in the session",
    "trial_num":              "Trial index within the probe block",
    "distance":               "Trials before the next probe (0 = immediately before)",
    "ontask":                 "Self-reported mindstate: 'ONTASK' or 'OFFTASK'",
    "content":                "Thought content category reported at probe",
    "probe_response":         "Mental-state report at probe (7-level: on-task, about-task, distracted, deliberate, spontaneous, blank, asleep)",
    "confidence":             "Confidence rating at probe (integer)",
    "depth":                  "Depth-of-processing rating at probe (integer)",
    # State-epoch metadata (only present in *_desc-state_features.tsv)
    "onset_ms":               "Absolute samples-clock timestamp (ms) of the THOUGHT_PROBE marker that anchors this state epoch",
    "state_tmin_ms":          "Lower bound of the state-epoch window (ms, samples clock) — equals onset_ms − probes.state_window_s · 1000",
    "state_tmax_ms":          "Upper bound of the state-epoch window (ms, samples clock) — equals onset_ms",
    "n_trials_window":        "Number of go-trials whose samples fall inside the state window (informational); the operative quality criterion is tracking_ratio",
    "n_trials_aggregated":    "Number of go-trials aggregated into the per-probe row (evoked path only); written by aggregate_by_probe in *_desc-probes_features.tsv",
    "window_duration_ms":     "Span of the per-probe analysis window (state_tmax_ms − state_tmin_ms)",
    "recording_fs_hz":        "Per-recording sample rate (Hz) read from the .fif metadata; preserved because the GP3 effective rate (~61 Hz) varies between subjects",
    # Fixation (active detector — primary: I-DT; sensitivity: REMoDNaV)
    "fixation_n":             "Number of fixations in trial (active detector)",
    "fixation_duration_mean": "Mean fixation duration (ms)",
    "fixation_duration_std":  "Std of fixation duration (ms)",
    "fixation_duration_total": "Total fixation time in trial (ms)",
    "fixation_location_rate": "Proportion of fixations inside central ROI (Kanizsa AOI)",
    "fixation_aoi_n":         "Number of fixations inside the Kanizsa AOI",
    "fixation_outside_aoi_n": "Number of fixations outside the Kanizsa AOI",
    # Saccade (active detector — primary: I-DT inter-fixation gaps; sensitivity: REMoDNaV velocity-based)
    "saccade_n":              "Number of saccades in trial (active detector)",
    "saccade_amplitude_mean": "Mean saccade amplitude (visual degrees)",
    "saccade_amplitude_std":  "Std of saccade amplitude (visual degrees)",
    "saccade_velocity_mean":  "Mean saccade peak velocity (deg/s)",
    "saccade_angle_mean":     "Mean saccade direction (degrees, 0=right, CCW+)",
    "saccade_angle_std":      "Std of saccade direction (degrees)",
    # Blink
    "blink_n":                "Number of blinks detected by Stage 1 preprocessing (LPV/RPV) in trial",
    "blink_duration_mean":    "Mean blink duration (ms, from Stage 1 LPV/RPV detection)",
    "blink_rate":             "Blink rate (blinks per minute)",
    # Raw gaze
    "gaze_x_mean":              "Mean gaze X position (normalized 0–1)",
    "gaze_y_mean":              "Mean gaze Y position (normalized 0–1)",
    "gaze_x_std":               "Std of gaze X position (normalized)",
    "gaze_y_std":               "Std of gaze Y position (normalized)",
    "gaze_distance_to_center":  "Euclidean distance of mean gaze from screen centre (0.5,0.5) in normalized units; hypotenuse of (gaze_x_mean−0.5) and (gaze_y_mean−0.5). Captures how far gaze drifted from the central stimulus area regardless of direction.",
    "gaze_path_length_px":      "Total scanpath length in pixels",
}


def _write_sidecar(columns: list[str], path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    sidecar = {col: {"Description": _FEATURE_DESCRIPTIONS.get(col, col)}
               for col in columns}
    with open(path, "w") as f:
        json.dump(sidecar, f, indent=2)


def _write_labeled_fixations(
    session_data,
    trial_features: pd.DataFrame,
    out_dir: Path,
    stem: str,
    overwrite: bool,
    fixation_y_max_norm: float = 1.0,
) -> None:
    """
    Save all fixations with their trial-level metadata labels as a TSV.

    Output: {stem}_desc-fixations_labeled.tsv

    This file is consumed by the stats pipeline to generate group-level
    fixation density heatmaps stratified by condition, mindstate, session,
    task, or treatment group.

    Columns
    -------
    xAvg_norm, yAvg_norm  : fixation centroid in normalized [0,1] coordinates
    duration              : fixation duration (ms)
    trial_number, probe_id, ontask, condition, distance : from trial_features
    """
    path = out_dir / f"{stem}_desc-fixations_labeled.tsv"
    if path.exists() and not overwrite:
        return

    fix = session_data.fixations
    if fix.empty or "xAvg" not in fix.columns:
        return

    sw = session_data.screen_width
    sh = session_data.screen_height

    # Remove blink-edge artefact fixations before writing (same filter as
    # feature_extraction.py — keeps labeled TSV consistent with features).
    if fixation_y_max_norm < 1.0 and "yAvg" in fix.columns:
        fix = fix[fix["yAvg"] / sh <= fixation_y_max_norm].copy()

    out_df = fix[["trial_number", "xAvg", "yAvg"]].copy()
    out_df["xAvg_norm"] = out_df["xAvg"] / sw
    out_df["yAvg_norm"] = out_df["yAvg"] / sh
    if "duration" in fix.columns:
        out_df["duration"] = fix["duration"].values

    # Join trial metadata
    meta_cols = [c for c in ("trial_number", "ontask", "condition",
                              "probe_id", "distance", "accuracy")
                 if c in trial_features.columns]
    if meta_cols:
        meta = trial_features[meta_cols].drop_duplicates("trial_number")
        out_df = out_df.merge(meta, on="trial_number", how="left")

    out_df = out_df.drop(columns=["xAvg", "yAvg"], errors="ignore")
    out_df.to_csv(path, sep="\t", index=False)


def _write_features(
    df: pd.DataFrame,
    out_dir: Path,
    base_name: str,
    overwrite: bool,
) -> None:
    tsv_path  = out_dir / f"{base_name}_features.tsv"
    json_path = out_dir / f"{base_name}_features.json"
    if tsv_path.exists() and not overwrite:
        return
    df.to_csv(tsv_path, sep="\t", index=False)
    _write_sidecar(list(df.columns), json_path, overwrite)


# ---------------------------------------------------------------------------
# Core: process one subject / session / task
# ---------------------------------------------------------------------------

def process_subject_session_task(
    subject: str,
    session: str,
    task: str,
    cfg: dict,
) -> dict:
    """
    Extract per-trial and per-probe gaze features from Feather derivatives.

    Returns a status dict for the QA summary.
    """
    verbose   = cfg.get("verbose", True)
    overwrite = cfg["project"].get("overwrite", True)
    t0 = time.time()

    status = {
        "subject": subject, "session": session, "task": task,
        "status": "error", "messages": [], "metrics": {},
    }

    if verbose:
        print(f"\n{'='*60}")
        print(f"  sub-{subject}  ses-{session}  task-{task}")
        print(f"{'='*60}")

    out = _out_dir(cfg, subject, session)
    out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load session Feather files
    # ------------------------------------------------------------------
    finder = GazeDerivativesFinder(cfg["project"]["derivatives_root"])
    gaze_dir    = finder._gaze_dir(subject, session)
    stem_bids   = f"sub-{subject}_ses-{session}_task-{task}"
    samples_path = gaze_dir / f"{stem_bids}_samples.feather"
    if not samples_path.exists():
        msg = f"samples.feather not found: {samples_path}"
        status["messages"].append(f"Derivatives missing: {msg}")
        if verbose:
            print(f"  [SKIP] {msg}")
        return status
    session_data = load_session(finder, subject, session, task)

    n_trials = len(session_data.trial_numbers())
    status["metrics"]["n_trials"] = n_trials
    if verbose:
        print(f"  Trials found        : {n_trials}")

    if n_trials == 0:
        status["messages"].append("No trials found in derivatives")
        status["status"] = "success"
        return status

    # ------------------------------------------------------------------
    # Fixation detector selection.  Per preregistration the primary detector
    # is I-DT (Salvucci & Goldberg dispersion-threshold); REMoDNaV (Stage 1)
    # is the sensitivity analysis.  Controlled by features.detector ∈
    # {"idt", "remodnav"}.  When detector="idt", BOTH Stage-1 fixations and
    # saccades are replaced: fixations come from I-DT, saccades are derived
    # from inter-fixation gaps within the same contiguous valid segment
    # (see idt_detection._saccades_from_ranges).  This keeps fixation /
    # saccade segmentation internally consistent (single source of truth).
    # ------------------------------------------------------------------
    feat_cfg = cfg["features"]    # required block; raise if absent
    detector = str(feat_cfg["detector"]).lower()
    if detector == "idt":
        idt_fix, idt_sacc = detect_fixations_idt(
            samples=session_data.samples,
            screen_width_px=int(session_data.screen_width),
            sfreq_hz=float(session_data.sfreq),
            screen_width_cm=float(feat_cfg["screen_width_cm"]),
            viewing_distance_cm=float(feat_cfg["viewing_distance_cm"]),
            dispersion_threshold_deg=float(feat_cfg["idt_dispersion_threshold_deg"]),
            duration_threshold_ms=float(feat_cfg["idt_duration_threshold_ms"]),
            saccade_min_amplitude_deg=float(feat_cfg["idt_saccade_min_amplitude_deg"]),
            saccade_min_duration_ms=float(feat_cfg["idt_saccade_min_duration_ms"]),
            exclude_blink_samples=bool(feat_cfg["idt_exclude_blink_samples"]),
        )
        session_data.fixations = idt_fix
        session_data.saccades  = idt_sacc
        status["messages"].append(
            f"Detector: I-DT (fix n={len(idt_fix)}, sacc n={len(idt_sacc)})"
        )
        if verbose:
            print(f"  Detector            : I-DT  "
                  f"(n_fix={len(idt_fix)}, n_sacc={len(idt_sacc)})")

    # ------------------------------------------------------------------
    # Per-trial feature extraction
    # ------------------------------------------------------------------
    trial_features = extract_all_features(session_data, cfg)
    base = _fname(subject, session, task, "trials", detector=detector)
    _write_features(trial_features, out, base, overwrite)
    n = len(trial_features)
    status["metrics"]["n_trial_rows"] = n
    status["messages"].append(f"Trials: {n} rows × {len(trial_features.columns)} cols")
    if verbose:
        print(f"  Trial features      : {n} trials × {len(trial_features.columns)} cols")

    # ------------------------------------------------------------------
    # Probe-level aggregation  (evoked → one row per probe via mean/trimmean)
    # ------------------------------------------------------------------
    probe_features = pd.DataFrame()
    if "distance" in trial_features.columns and "probe_id" in trial_features.columns:
        probe_features = aggregate_by_probe(trial_features, cfg)
        if not probe_features.empty:
            base = _fname(subject, session, task, "probes", detector=detector)
            _write_features(probe_features, out, base, overwrite)
            n = len(probe_features)
            status["metrics"]["n_probe_rows"] = n
            status["messages"].append(f"Probes (evoked agg): {n} rows")
            if verbose:
                print(f"  Probe features      : {n} probes  [evoked aggregation]")
        else:
            status["messages"].append("Aggregation produced empty result")

    # ------------------------------------------------------------------
    # State-epoch features  (one row per probe over the pre-probe window)
    #
    # Computed in a SINGLE pass over the continuous pre-probe sample stream,
    # locked to the THOUGHT_PROBE marker on the raw timeline (not stitched
    # together from per-trial slices).  Window boundaries come directly from
    # session_data.probes, which Stage 1 wrote to *_desc-state_probes.tsv
    # using the preregistered ``probes.state_window_s`` (default 12 s).
    #
    # This path is INDEPENDENT of the evoked path: it does not depend on
    # trial_number, and the inter-trial intervals between SART digits are
    # included in the window — matching the preregistered definition of the
    # state epoch and giving the correct ``fixation_location_rate``
    # (= N_inside / N_total over the full window).
    # ------------------------------------------------------------------
    epochs_cfg = cfg.get("epochs", {})
    state_enabled = epochs_cfg.get("state", {}).get("enabled", False)
    state_features = pd.DataFrame()
    if state_enabled:
        if session_data.probes.empty:
            status["messages"].append(
                "State epoch skipped: *_desc-state_probes.tsv not available "
                "(re-run Stage 1 to generate it)"
            )
            if verbose:
                print("  State features      : skipped (no probes table)")
        else:
            state_features = extract_all_state_features(session_data, cfg)
            if not state_features.empty:
                base = _fname(subject, session, task, "state", detector=detector)
                _write_features(state_features, out, base, overwrite)
                n = len(state_features)
                status["metrics"]["n_state_rows"] = n
                status["messages"].append(f"Probes (state epoch): {n} rows")
                if verbose:
                    print(f"  State features      : {n} probes  [12s pre-probe window]")
            else:
                status["messages"].append("State epoch produced empty result")

    # ------------------------------------------------------------------
    # Labeled fixations export (for group-level heatmaps in stats pipeline)
    # ------------------------------------------------------------------
    _write_labeled_fixations(
        session_data        = session_data,
        trial_features      = trial_features,
        out_dir             = out,
        stem                = f"sub-{subject}_ses-{session}_task-{task}",
        overwrite           = overwrite,
        fixation_y_max_norm = float(
            cfg.get("features", {}).get("fixation_y_max_norm", 1.0)
        ),
    )
    if verbose:
        print(f"  Labeled fixations   : {out}")

    # ------------------------------------------------------------------
    # QA visualizations
    # ------------------------------------------------------------------
    qa_dir = out / "qa"
    stem   = f"sub-{subject}_ses-{session}_task-{task}"
    run_markers_qa(
        session_data=session_data,
        trial_features=trial_features,
        probe_features=probe_features,
        cfg=cfg,
        qa_dir=qa_dir,
        stem=stem,
        display=False,
    )
    if verbose:
        print(f"  QA plots saved      : {qa_dir}")

    elapsed = round(time.time() - t0, 1)
    status["metrics"]["elapsed_s"] = elapsed
    status["status"] = "success"
    if verbose:
        print(f"  Done in {elapsed:.1f} s  →  {out}")

    return status


# ---------------------------------------------------------------------------
# Batch + QA summary
# ---------------------------------------------------------------------------

def process_all(cfg: dict) -> list[dict]:
    finder        = GazeDerivativesFinder(cfg["project"]["derivatives_root"])
    tasks_include = set(cfg.get("tasks", []))
    tasks_skip    = set(cfg.get("skip_tasks", []))

    subjects          = cfg.get("subjects") or finder.list_subjects()
    sessions_override = cfg.get("sessions")

    results = []
    for subject in subjects:
        sessions = sessions_override or finder.list_sessions(subject)
        for session in sessions:
            tasks = finder.list_tasks(subject, session)
            for task in tasks:
                if tasks_include and task not in tasks_include:
                    continue
                if task in tasks_skip:
                    continue
                r = process_subject_session_task(subject, session, task, cfg)
                results.append(r)
    return results


def _print_summary(results: list[dict]) -> None:
    ok  = sum(1 for r in results if r["status"] == "success")
    err = sum(1 for r in results if r["status"] == "error")
    print(f"\n{'='*60}")
    print("GAZE MARKERS — SUMMARY")
    print(f"{'='*60}")
    print(f"  Processed: {len(results)}  OK: {ok}  Error: {err}")
    if err:
        for r in results:
            if r["status"] == "error":
                print(f"  ERROR sub-{r['subject']} ses-{r['session']} {r['task']}:")
                for msg in r["messages"]:
                    print(f"    {msg[:200]}")
    print(f"{'='*60}")


def _save_qa(results: list[dict], cfg: dict) -> None:
    qa_dir = Path(cfg["project"]["features_root"])
    qa_dir.mkdir(parents=True, exist_ok=True)
    with open(qa_dir / "qa_markers.json", "w") as f:
        json.dump(results, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gaze Feature Extraction — Wandering Mind Study"
    )
    p.add_argument("--config", "-c", default=None)
    p.add_argument("--subject", "-s", default=None)
    p.add_argument("--session", "-e", default=None)
    p.add_argument("--task",    "-t", default=None)
    return p


def main() -> None:
    args = _build_parser().parse_args()
    cfg  = load_config(args.config)

    if args.subject and args.session and args.task:
        r = process_subject_session_task(
            args.subject, args.session, args.task, cfg
        )
        _print_summary([r])
        _save_qa([r], cfg)
    else:
        if args.subject:
            cfg["subjects"] = [args.subject]
        if args.session:
            cfg["sessions"] = [args.session]
        results = process_all(cfg)
        _print_summary(results)
        _save_qa(results, cfg)


if __name__ == "__main__":
    main()
