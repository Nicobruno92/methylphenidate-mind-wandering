"""
Gaze Preprocessing Pipeline — Wandering Mind Study
====================================================

Stage 1 of the gaze analysis pipeline.  Takes harmonized gaze .fif files
from data_harmonization and produces pyxations-native derivative files
(Apache Arrow Feather) in data/derivatives/.

What this pipeline does
-----------------------
1.  Load harmonized gaze .fif + events TSV.
2.  Convert to pyxations samples DataFrame (pixel coordinates).
3.  Detect blinks from LPV/RPV validity flags + coordinate dropout (BKID/BKDUR are corrupted).
4.  Parse calibration .txt → calib DataFrame + summary JSON.
5.  Run REMoDNaV eye-movement detection (fixations + saccades).
6.  Instantiate pyxations.PreProcessing with samples, fixations, saccades,
    blinks and user_messages.
7.  Segment the session into per-trial windows using
    split_all_into_trials() with boundaries derived from the events TSV.
    Each window corresponds to one SART digit presentation (go or nogo).
8.  Mark out-of-bounds samples with bad_samples().
9.  Compute saccade directions.
10. Save all tables as Feather files + JSON companions.
11. Write a QA report.

Output structure
----------------
data/derivatives/
  dataset_description.json
  qa_report.json / qa_report.html
  sub-XX/ses-Y/gaze/
    sub-XX_ses-Y_task-Z_samples.feather       ← per-sample data (phase, trial_number, bad)
    sub-XX_ses-Y_task-Z_calib.feather         ← calibration accuracy per point
    sub-XX_ses-Y_task-Z_calib.json            ← calibration summary (ave_error etc.)
    sub-XX_ses-Y_task-Z_metadata.json         ← session metadata (screen dims, sfreq …)
    remodnav_events/
      sub-XX_ses-Y_task-Z_fix.feather         ← fixations (phase, trial_number, bad)
      sub-XX_ses-Y_task-Z_sacc.feather        ← saccades  (phase, trial_number, deg, dir)
      sub-XX_ses-Y_task-Z_blink.feather       ← blinks    (phase, trial_number)
    preprocessing_recipe.json
    preprocessing_provenance.json

Usage
-----
  python gaze_preprocessing.py --subject 06 --session a --task sartvisual
  python gaze_preprocessing.py                        # all subjects
  python gaze_preprocessing.py --config config.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402
import yaml          # noqa: E402

# I-DT primary path is pyxations-free.  RemodnavDetection (the only thing
# in pyxations the I-DT path would use) is imported lazily inside
# _run_remodnav_segmented so it is loaded ONLY when the sensitivity-analysis
# path runs (remodnav.run=true in config).  Saves ~15 s import time and
# removes the transitive remodnav dependency from default runs.
from utils.segmentation import (                                         # noqa: E402
    GazeSession,
    split_samples_into_trials,
    split_events_into_trials,
    flag_bad_samples,
    saccades_direction,
    save_metadata_json,
)

from utils.io_helpers import GazeDataFinder, load_gaze_raw, load_events_tsv  # noqa: E402
from utils.mne_to_pyxations import (                                         # noqa: E402
    build_pyxations_inputs,
    detect_gaze_blinks_from_validity,
    flag_velocity_outliers,
    compute_trial_boundaries,
    compute_probe_state_windows,
    tag_events_with_probe_state,
    select_gaze_eye,
)
from utils.calibration import find_calibration_txt, parse_calibration_txt   # noqa: E402
from utils.qa_report import (                                                # noqa: E402
    GazeQAReporter, STATUS_SUCCESS, STATUS_ERROR, STATUS_SKIPPED,
)
from utils.qa_plots import run_preprocessing_qa                              # noqa: E402

import contextlib
import io
import logging

warnings.filterwarnings("ignore", message=".*does not conform to MNE naming.*")
warnings.filterwarnings("ignore", message=".*Dropping fixations.*")
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*Mean of empty slice.*")
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*invalid value encountered.*")

# Silence remodnav logger (emits "Computed velocity exceeds threshold" for every
# saccade whose peak velocity exceeds sac_max_vel — normal behavior, not an error)
logging.getLogger("remodnav.clf").setLevel(logging.ERROR)
logging.getLogger("remodnav").setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# Fixation trial-number repair
# ---------------------------------------------------------------------------

def _fix_event_timestamps(
    events_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    int_sfreq: int,
    starting_time_ms: float,
) -> pd.DataFrame:
    """
    Correct fixation/saccade timestamps from integer-sfreq-assumed ms to actual
    tSample-based ms, and recompute xAvg/yAvg from the corrected windows.

    pyxations / REMoDNaV convert event times as:
        tStart_ms = sample_idx / int_sfreq * 1000 + starting_time_ms

    When the actual recording rate differs from int_sfreq (e.g. 60.65 Hz vs 60 Hz),
    this accumulated error reaches ~19 s over an 1800 s session — mislabelling
    fixations by ~15–20 SART trials.  This function:

    1. Recovers the original sample indices from the wrong timestamps.
    2. Replaces tStart/tEnd with the actual tSample values at those positions.
    3. Recomputes xAvg/yAvg from the actual gaze signal in the corrected window.

    Parameters
    ----------
    events_df : pd.DataFrame
        fix_df or sacc_df returned by pyxations (tStart/tEnd in wrong-clock ms).
    samples_df : pd.DataFrame
        Blink+velocity-interpolated samples (columns: tSample, X, Y).
    int_sfreq : int
        Integer sample rate used by REMoDNaV (= int(actual_sfreq)).
    starting_time_ms : float
        Session start time in ms (= samples_df['tSample'].min()).

    Returns
    -------
    pd.DataFrame with corrected tStart, tEnd, duration, xAvg, yAvg.
    """
    if events_df.empty or "tStart" not in events_df.columns:
        return events_df

    df = events_df.copy()
    t_samp = samples_df["tSample"].values
    x_vals = samples_df["X"].values
    y_vals = samples_df["Y"].values
    n = len(t_samp)

    # Recover sample positions from wrong-clock timestamps
    idx_start = np.clip(
        np.round((df["tStart"].values - starting_time_ms) * int_sfreq / 1000).astype(int),
        0, n - 1,
    )
    idx_end = np.clip(
        np.round((df["tEnd"].values - starting_time_ms) * int_sfreq / 1000).astype(int),
        0, n - 1,
    )

    df["tStart"]   = t_samp[idx_start]
    df["tEnd"]     = t_samp[idx_end]
    df["duration"] = df["tEnd"] - df["tStart"]

    # Recompute spatial averages from actual gaze in the corrected windows
    if "xAvg" in df.columns:
        new_x: list[float] = []
        new_y: list[float] = []
        for ts, te in zip(df["tStart"].values, df["tEnd"].values):
            mask = (t_samp >= ts) & (t_samp <= te)
            new_x.append(float(np.nanmean(x_vals[mask])) if mask.any() else float("nan"))
            new_y.append(float(np.nanmean(y_vals[mask])) if mask.any() else float("nan"))
        df["xAvg"] = new_x
        df["yAvg"] = new_y

    return df


def _bad_sample_windows(samples_df: pd.DataFrame) -> pd.DataFrame:
    """
    Return contiguous time windows (tStart, tEnd ms) where bad=True.

    Used to drop fixations / saccades that overlap with bad-sample regions
    from the final output, so downstream markers receive clean events only.
    """
    if "bad" not in samples_df.columns or not samples_df["bad"].any():
        return pd.DataFrame(columns=["tStart", "tEnd"])

    t_ms = samples_df["tSample"].values
    bad  = samples_df["bad"].values.astype(bool)

    padded  = np.concatenate(([False], bad, [False]))
    changes = np.diff(padded.astype(np.int8))
    onsets  = np.where(changes ==  1)[0]
    offsets = np.where(changes == -1)[0]

    return pd.DataFrame({
        "tStart": t_ms[onsets],
        "tEnd":   t_ms[np.minimum(offsets - 1, len(t_ms) - 1)],
    })


def _ensure_odd_savgol_length(savgol_length: float, sample_rate: int) -> float:
    """
    Return a savgol_length (fraction of 1 s) that yields an odd window size.

    REMoDNaV computes the Savitzky-Golay window as int(savgol_length * sample_rate)
    and requires it to be an odd integer > 2.  When the recording sample rate
    deviates slightly from the nominal rate (e.g. 57 Hz vs 60 Hz), the window
    can land on an even integer and crash.  This function bumps the length up by
    one sample when needed so the pipeline is robust to off-nominal rates.

    Parameters
    ----------
    savgol_length : float
        Savitzky-Golay smoother length as a fraction of 1 second (from config).
    sample_rate : int
        Actual recording sample rate in Hz.

    Returns
    -------
    float
        Adjusted savgol_length that produces an odd window > 2.
    """
    window = int(savgol_length * sample_rate)
    if window % 2 == 0:
        window += 1
    assert window > 2, (
        f"savgol_length={savgol_length} at {sample_rate} Hz produces window={window} ≤ 2. "
        "Increase savgol_length in config.yaml."
    )
    adjusted = window / sample_rate
    if adjusted != savgol_length:
        print(
            f"  [savgol] Adjusted savgol_length {savgol_length:.4f} → {adjusted:.4f} "
            f"(window {int(savgol_length * sample_rate)} → {window}) "
            f"to satisfy REMoDNaV odd-integer requirement at {sample_rate} Hz."
        )
    return adjusted


def _resolve_remodnav_profile(remodnav_cfg: dict) -> dict:
    """
    Merge a named profile onto the base REMoDNaV parameters.

    ``remodnav_cfg`` is the full ``remodnav:`` block from config.yaml; it may
    contain an ``active_profile`` string and a ``profiles`` sub-dict.  The
    returned dict contains the base keys with any profile-specific overrides
    applied, and the ``profiles`` / ``active_profile`` keys stripped so the
    result can be passed directly to the detector.

    Purpose (audit P2.13): lets reviewers re-run the entire pipeline under
    an alternative detector profile (e.g. "strict" closer to EyeLink-tuned
    REMoDNaV defaults) without editing multiple individual keys.
    """
    base = {k: v for k, v in remodnav_cfg.items()
            if k not in ("profiles", "active_profile")}
    profiles = remodnav_cfg.get("profiles", {}) or {}
    active   = remodnav_cfg.get("active_profile")
    if active and active in profiles:
        override = profiles[active] or {}
        base.update(override)
    elif active and profiles:
        raise ValueError(
            f"remodnav.active_profile={active!r} not found in "
            f"remodnav.profiles ({list(profiles.keys())})."
        )
    return base


@contextlib.contextmanager
def _suppress_remodnav_prints():
    """
    Silence the print() statements inside remodnav / pyxations during
    eye-movement detection.  These include benign informational lines such as:
      'Running eye movements detection for Best eye...'
      'Kept N fixations with previous saccade'
    """
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _run_remodnav_segmented(
    samples_df: pd.DataFrame,
    sfreq: float,
    out_dir: Path,
    screen_w: int,
    screen_h: int,
    screen_cm: float,
    dist_cm: float,
    remodnav_cfg: dict,
    min_segment_duration_s: float = 5.0,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run REMoDNaV per contiguous valid (non-NaN) segment of the gaze signal.

    Tracking-loss windows (>max_blink_ms) are masked to NaN by
    detect_gaze_blinks_from_validity.  Running REMoDNaV on the full session
    would inject artificial velocity discontinuities at every NaN/valid
    boundary and corrupt the velocity-based detector across the whole
    session.  Running REMoDNaV separately on each contiguous valid segment
    keeps its input continuous and physiologically plausible.

    Per-segment timestamp correction is applied before concatenation:
    REMoDNaV returns event times computed as ``idx / int_sfreq * 1000 +
    samples['tSample'].min()``.  When the actual recording rate drifts
    from the integer rate (e.g. 60.65 vs 60 Hz), the accumulated error
    is non-trivial.  ``_fix_event_timestamps`` recovers the true tSample
    values per segment and recomputes xAvg / yAvg from the actual signal.

    Parameters
    ----------
    samples_df : pd.DataFrame
        Output of detect_gaze_blinks_from_validity — X / Y are NaN inside
        tracking-loss windows; finite everywhere else.
    sfreq : float
        Recording sample rate (Hz).
    out_dir : Path
        Folder forwarded to RemodnavDetection (used by its internal logs).
    screen_w, screen_h : int
        Screen pixel dimensions.
    screen_cm, dist_cm : float
        Physical screen width and viewing distance for px → deg conversion.
    remodnav_cfg : dict
        Detector keyword arguments (min_fix_dur, sac_max_vel, fix_max_amp,
        max_pso_dur, savgol_length, drop_fix_from_blink, …).  savgol_length
        is auto-adjusted via _ensure_odd_savgol_length to satisfy REMoDNaV's
        odd-window requirement at the actual sample rate.
    min_segment_duration_s : float
        Minimum segment duration (s) to attempt detection on.  Shorter
        segments are skipped — REMoDNaV's Savitzky-Golay smoother cannot
        initialise on too few samples.
    verbose : bool
        Print a one-line per-session summary of segments run/skipped.

    Returns
    -------
    fix_df : pd.DataFrame
    sacc_df : pd.DataFrame
        Concatenated detections from all run segments, with timestamps and
        spatial averages already corrected.
    """
    valid = samples_df["X"].notna().values
    if not valid.any():
        return pd.DataFrame(), pd.DataFrame()

    padded     = np.concatenate(([False], valid, [False]))
    changes    = np.diff(padded.astype(np.int8))
    seg_starts = np.where(changes ==  1)[0]
    seg_ends   = np.where(changes == -1)[0]   # exclusive (first invalid sample)

    int_sfreq   = int(sfreq)
    min_samples = int(min_segment_duration_s * sfreq)

    # Adjust savgol_length once — same sample rate across all segments
    rcfg = dict(remodnav_cfg)
    if "savgol_length" in rcfg:
        rcfg["savgol_length"] = _ensure_odd_savgol_length(
            rcfg["savgol_length"], int_sfreq
        )
    detector_kwargs = {
        k: v for k, v in rcfg.items()
        if k in ("min_fix_dur", "sac_max_vel", "fix_max_amp",
                 "min_pursuit_dur", "max_pso_dur", "savgol_length",
                 "drop_fix_from_blink")
    }

    fix_parts:  list[pd.DataFrame] = []
    sacc_parts: list[pd.DataFrame] = []
    n_skipped     = 0
    total_dur_ms  = 0.0

    for s_idx, e_idx in zip(seg_starts, seg_ends):
        if (e_idx - s_idx) < min_samples:
            n_skipped += 1
            continue

        seg = samples_df.iloc[s_idx:e_idx].copy().reset_index(drop=True)
        # REMoDNaV / pyxations index by line_number internally — make it
        # contiguous within the segment so per-segment slicing is correct.
        seg["line_number"] = np.arange(len(seg))

        seg_config = {"pupil_data": pd.Series([0] * len(seg))}
        # Lazy import: only pulls in the heavy remodnav package when this
        # path actually runs.  Skipped entirely when remodnav.run=false.
        from pyxations.methods.eyemovement.REMoDNaV import RemodnavDetection
        detector   = RemodnavDetection(session_folder_path=out_dir, samples=seg)

        with _suppress_remodnav_prints():
            seg_fix, seg_sacc = detector.run_eye_movement_from_samples(
                sample_rate     = int_sfreq,
                screen_size     = screen_cm,
                screen_width    = screen_w,
                screen_distance = dist_cm,
                eye             = "Best",
                config          = seg_config,
                **detector_kwargs,
            )

        seg_fix  = seg_fix.reset_index(drop=True)
        seg_sacc = seg_sacc.reset_index(drop=True)

        # Per-segment timestamp correction (segment-local starting_time)
        seg_start_ms = float(seg["tSample"].min())
        seg_fix  = _fix_event_timestamps(seg_fix,  seg, int_sfreq, seg_start_ms)
        seg_sacc = _fix_event_timestamps(seg_sacc, seg, int_sfreq, seg_start_ms)

        fix_parts.append(seg_fix)
        sacc_parts.append(seg_sacc)
        total_dur_ms += float(seg["tSample"].iloc[-1] - seg["tSample"].iloc[0])

    if verbose:
        n_segs = len(seg_starts)
        n_run  = n_segs - n_skipped
        print(
            f"  [segmented REMoDNaV] segments={n_segs}  run={n_run}  "
            f"skipped(<{min_segment_duration_s:.0f}s)={n_skipped}  "
            f"total valid duration={total_dur_ms / 1000.0:.1f}s"
        )

    fix_df  = (pd.concat(fix_parts,  ignore_index=True)
               if fix_parts  else pd.DataFrame())
    sacc_df = (pd.concat(sacc_parts, ignore_index=True)
               if sacc_parts else pd.DataFrame())
    return fix_df, sacc_df


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str | Path | None = None) -> dict:
    """Load YAML config, defaulting to config.yaml next to this script."""
    if path is None:
        path = _SCRIPT_DIR / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)

    def _abs(p: str) -> Path:
        return (_SCRIPT_DIR / p).resolve()

    cfg["project"]["data_root"]        = _abs(cfg["project"]["data_root"])
    cfg["project"]["derivatives_root"] = _abs(cfg["project"]["derivatives_root"])
    cfg["project"]["results_root"]     = _abs(cfg["project"]["results_root"])
    return cfg


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _out_dir(cfg: dict, subject: str, session: str) -> Path:
    """BIDS-style derivatives directory: data/derivatives/sub-XX/ses-Y/gaze/"""
    base = Path(cfg["project"]["derivatives_root"])
    return base / f"sub-{subject}" / f"ses-{session}" / "gaze"


def _remodnav_dir(out: Path) -> Path:
    d = out / "remodnav_events"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _stem(subject: str, session: str, task: str) -> str:
    return f"sub-{subject}_ses-{session}_task-{task}"


def _write_events_tsv(
    start_times_ms: list[int],
    end_times_ms:   list[int],
    labels:         list[str],
    out_dir:        Path,
    stem:           str,
    session_start_ms: float,
    overwrite: bool = True,
) -> None:
    """
    Write BIDS-style *_events.tsv companion for the gaze derivatives.

    Columns
    -------
    onset       : float — trial onset relative to session start (seconds)
    duration    : float — trial duration (seconds)
    trial_type  : str   — full SART label
                          e.g. "go/correct/probe-2/trial-5/distance-3/OFFTASK/…"
    trial_number: int   — 0-based sequential index
    """
    path = out_dir / f"{stem}_events.tsv"
    if path.exists() and not overwrite:
        return

    rows = []
    for i, (t0, t1, label) in enumerate(
        zip(start_times_ms, end_times_ms, labels)
    ):
        rows.append({
            "onset":        round((t0 - session_start_ms) / 1000.0, 4),
            "duration":     round((t1 - t0) / 1000.0, 4),
            "trial_type":   label,
            "trial_number": i,
        })

    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def _write_probes_tsv(
    probes_df: pd.DataFrame,
    out_dir: Path,
    stem: str,
    overwrite: bool = True,
) -> None:
    """
    Write the BIDS-style ``*_desc-state_probes.tsv`` companion table.

    One row per THOUGHT_PROBE, defining the canonical state-epoch window
    used by the markers pipeline (``[onset_s − state_window_s, onset_s]``).

    Columns
    -------
    probe_id, probe_index,
    onset_s, state_tmin_s, state_tmax_s   (session-relative seconds)
    onset_ms, state_tmin_ms, state_tmax_ms (absolute samples-clock ms)
    ontask, probe_response, confidence, depth, trial_type
    """
    if probes_df.empty:
        return
    path = out_dir / f"{stem}_desc-state_probes.tsv"
    if path.exists() and not overwrite:
        return
    cols = [
        "probe_id", "probe_index",
        "onset_s", "state_tmin_s", "state_tmax_s",
        "onset_ms", "state_tmin_ms", "state_tmax_ms",
        "ontask", "probe_response", "confidence", "depth", "trial_type",
    ]
    cols = [c for c in cols if c in probes_df.columns]
    probes_df[cols].to_csv(path, sep="\t", index=False)


def _write_dataset_description(derivatives_root: Path) -> None:
    p = derivatives_root / "dataset_description.json"
    if p.exists():
        return
    derivatives_root.mkdir(parents=True, exist_ok=True)
    desc = {
        "Name": "Wandering Mind — Gaze Derivatives",
        "BIDSVersion": "1.9.0",
        "DatasetType": "derivative",
        "GeneratedBy": [{
            "Name": "gaze_preprocessing",
            "CodeURL": "Analysis/06_eyetracking/gaze/preprocessing/gaze_preprocessing.py",
        }],
        "SourceDatasets": [{"URL": "../../results"}],
    }
    with open(p, "w") as f:
        json.dump(desc, f, indent=2)


# ---------------------------------------------------------------------------
# Core pipeline for one subject / session / task
# ---------------------------------------------------------------------------

def process_subject_session_task(
    subject: str,
    session: str,
    task: str,
    cfg: dict,
    reporter: GazeQAReporter,
) -> None:
    """
    Full preprocessing pipeline for one recording.

    Steps
    -----
    1.   Load .fif + events TSV.
    2.   Build samples / blinks / user_messages DataFrames.
    3.   Parse calibration .txt (if available).
    1.5  Detect velocity outliers; interpolate over them.
    4.   Run REMoDNaV eye-movement detection.
    5.   Segment into SART trials.
    6.   Quality-flag out-of-bounds samples.
    7.   Compute saccade directions.
    8.   Save Feather + JSON companions.
    """
    reporter.start_subject(subject, session, task)
    t0 = time.time()
    verbose  = cfg.get("verbose", True)
    overwrite = cfg["project"].get("overwrite", True)

    screen_w  = cfg["project"]["screen_width"]
    screen_h  = cfg["project"]["screen_height"]
    screen_cm = cfg["project"]["screen_width_cm"]
    dist_cm   = cfg["project"]["screen_distance_cm"]

    out = _out_dir(cfg, subject, session)
    out.mkdir(parents=True, exist_ok=True)
    ev_dir = _remodnav_dir(out)

    stem = _stem(subject, session, task)

    def _feather(df: pd.DataFrame, folder: Path, name: str) -> None:
        p = folder / f"{name}.feather"
        if p.exists() and not overwrite:
            return
        df.reset_index(drop=True).to_feather(str(p))

    # ------------------------------------------------------------------
    # 1. Load input data
    # ------------------------------------------------------------------
    try:
        finder   = GazeDataFinder(cfg["project"]["data_root"])
        fif_path = finder.find_gaze_fif(subject, session, task)
        tsv_path = finder.find_events_tsv(subject, session, task)
    except FileNotFoundError as e:
        reporter.log_message(str(e))
        reporter.finish_subject(STATUS_SKIPPED, f"Input missing: {e}")
        return

    if verbose:
        print(f"\n{'='*60}")
        print(f"  sub-{subject}  ses-{session}  task-{task}")
        print(f"{'='*60}")
        print(f"  Loading: {fif_path.name}")

    raw       = load_gaze_raw(fif_path, preload=True)
    events_df = load_events_tsv(tsv_path)
    sfreq     = raw.info["sfreq"]
    n_samples = raw.n_times

    reporter.record_metric("sfreq_hz",   sfreq)
    reporter.record_metric("n_samples",  n_samples)
    reporter.record_metric("duration_s", round(float(raw.times[-1]), 1))
    reporter.record_metric("n_events",   len(events_df))

    if verbose:
        print(f"  Loaded: {n_samples} samples @ {sfreq:.0f} Hz "
              f"({raw.times[-1]:.1f} s)")

    # ------------------------------------------------------------------
    # 1b. Eye selection
    #
    # Resolve which gaze coordinates to feed downstream (binocular BPOG vs
    # one of the per-eye LPOG / RPOG channels).  In ``min_missing`` mode
    # the eye with the fewer missing samples wins, mirroring the pupil
    # pipeline's eye-selection rule so gaze and pupil markers can be
    # derived from the same eye when a monocular signal is preferred.
    # ------------------------------------------------------------------
    eye_sel_cfg = cfg["eye_selection"]
    selected_eye, gaze_x_ch, gaze_y_ch, validity_channels, eye_stats = (
        select_gaze_eye(raw, eye_sel_cfg)
    )
    reporter.record_metric("eye_selection_mode", eye_stats["mode"])
    reporter.record_metric("selected_eye",       selected_eye)
    reporter.record_metric("gaze_x_channel",     gaze_x_ch)
    reporter.record_metric("gaze_y_channel",     gaze_y_ch)
    reporter.record_metric("left_pct_missing",   eye_stats["left_pct_missing"])
    reporter.record_metric("right_pct_missing",  eye_stats["right_pct_missing"])
    if verbose:
        l_pct = eye_stats["left_pct_missing"]
        r_pct = eye_stats["right_pct_missing"]
        l_str = f"{l_pct:.1f}%" if l_pct is not None else "n/a"
        r_str = f"{r_pct:.1f}%" if r_pct is not None else "n/a"
        print(f"  Eye selection       : mode={eye_stats['mode']} → {selected_eye} "
              f"(L missing {l_str} / R missing {r_str})")
        print(f"  Gaze channels used  : {gaze_x_ch} / {gaze_y_ch}  "
              f"validity={validity_channels or 'none'}")

    # ------------------------------------------------------------------
    # 2. Build raw samples / blinks / user_messages DataFrames
    # ------------------------------------------------------------------
    blink_cfg = cfg.get("blink", {})
    inputs    = build_pyxations_inputs(
        raw,
        events_df,
        screen_width=screen_w,
        screen_height=screen_h,
        gaze_x_ch=gaze_x_ch,
        gaze_y_ch=gaze_y_ch,
    )
    samples_df   = inputs["samples"]
    user_msgs_df = inputs["user_messages"]

    # ------------------------------------------------------------------
    # STEP 1 — Blink detection + interpolation (LPV/RPV + np.interp)
    #
    # Uses Gazepoint LPV/RPV validity flags + coordinate-dropout to detect
    # invalid runs, then partitions them by duration:
    #   * blinks (≤ max_blink_ms)        → linear interpolation in X / Y
    #   * tracking loss (> max_blink_ms) → X / Y set to NaN, handled by
    #                                      segmented REMoDNaV downstream
    # The split prevents long tracking-loss runs from corrupting either the
    # interpolation (anchors near garbage values) or REMoDNaV's velocity-based
    # detector (artificial spikes at NaN/valid boundaries).
    # ------------------------------------------------------------------
    blinks_df, tracking_loss_df, samples_df = detect_gaze_blinks_from_validity(
        raw,
        samples_df,
        gaze_x_ch=gaze_x_ch,
        gaze_y_ch=gaze_y_ch,
        screen_width=screen_w,
        screen_height=screen_h,
        min_duration_ms=float(blink_cfg.get("min_duration_ms", 33.0)),
        merge_gap_ms=float(blink_cfg.get("merge_distance_ms", 75.0)),
        max_blink_ms=float(blink_cfg.get("max_blink_ms", 800.0)),
        pad_ms=float(blink_cfg.get("pad_ms", 0.0)),
        max_anchor_distance_ms=float(blink_cfg.get("max_anchor_distance_ms", 300.0)),
        validity_channels=validity_channels,
    )

    n_blink_samps = int(samples_df["blink"].sum()) if "blink" in samples_df.columns else 0
    n_loss_samps  = int(samples_df["tracking_loss"].sum()) if "tracking_loss" in samples_df.columns else 0
    reporter.record_metric("n_hardware_blinks",       len(blinks_df))
    reporter.record_metric("n_blink_samples",         n_blink_samps)
    reporter.record_metric("n_tracking_loss_events",  len(tracking_loss_df))
    reporter.record_metric("n_tracking_loss_samples", n_loss_samps)
    if verbose:
        pct_blink = 100 * n_blink_samps / max(len(samples_df), 1)
        pct_loss  = 100 * n_loss_samps  / max(len(samples_df), 1)
        print(f"  Blinks detected     : {len(blinks_df)} (LPV/RPV + coord dropout)")
        print(f"  Blinks interpolated : {n_blink_samps} samples ({pct_blink:.1f}%)")
        print(f"  Tracking-loss masked: {len(tracking_loss_df)} events, "
              f"{n_loss_samps} samples ({pct_loss:.1f}%)")

    # ------------------------------------------------------------------
    # STEP 1.5 — Velocity-based outlier detection + interpolation
    #
    # After blink interpolation the signal may still contain within-bounds
    # samples with implausible instantaneous velocity.  The GP3 can produce
    # coordinate jitter / freeze artefacts that stay inside [0,1] normalized
    # and therefore pass coordinate-dropout detection.  We detect them here
    # from single-frame Euclidean velocity and interpolate over them before
    # REMoDNaV runs — identical treatment to blink windows.
    # ------------------------------------------------------------------
    vel_cfg = cfg.get("velocity_filter", {})
    velocity_outliers_df = pd.DataFrame(columns=["tStart", "tEnd", "duration"])

    if vel_cfg.get("max_velocity_deg_s") is not None:
        velocity_outliers_df, samples_df = flag_velocity_outliers(
            samples_df,
            sfreq              = sfreq,
            screen_width       = screen_w,
            screen_height      = screen_h,
            screen_width_cm    = screen_cm,
            screen_distance_cm = dist_cm,
            max_velocity_deg_s = float(vel_cfg["max_velocity_deg_s"]),
            min_duration_ms    = float(vel_cfg.get("min_duration_ms", 0.0)),
            merge_gap_ms       = float(vel_cfg.get("merge_gap_ms", 25.0)),
            pad_ms             = float(vel_cfg.get("pad_ms", 8.0)),
            median_window      = int(vel_cfg.get("median_window", 1)),
            min_run_length     = int(vel_cfg.get("min_run_length", 1)),
        )
        n_vel_samps = int(samples_df["velocity_outlier"].sum())
        pct_vel     = round(100 * n_vel_samps / max(len(samples_df), 1), 2)
        reporter.record_metric("n_velocity_outlier_events",  len(velocity_outliers_df))
        reporter.record_metric("n_velocity_outlier_samples", n_vel_samps)
        reporter.record_metric("pct_velocity_outlier",       pct_vel)
        if verbose:
            print(f"  Velocity outliers   : {len(velocity_outliers_df)} events, "
                  f"{n_vel_samps} samples ({pct_vel:.1f}%)")

    # ------------------------------------------------------------------
    # 3. Calibration
    # ------------------------------------------------------------------
    calib_df  = pd.DataFrame()
    calib_sum = {}

    calib_ave_error_px: Optional[float] = None   # set below if calibration parsed
    calib_path = find_calibration_txt(
        cfg["project"]["results_root"], subject, session, task
    )
    if calib_path is not None:
        try:
            calib_df, calib_sum = parse_calibration_txt(
                calib_path, screen_width=screen_w, screen_height=screen_h
            )
            ave_err = calib_sum.get("ave_error_px", "n/a")
            if isinstance(ave_err, (int, float)):
                calib_ave_error_px = float(ave_err)
            reporter.record_metric("calib_ave_error_px", ave_err)
            if verbose:
                print(f"  Calibration error   : {ave_err} px avg")

            # Save calibration DataFrame + JSON summary
            _feather(calib_df, out, f"{stem}_calib")
            with open(out / f"{stem}_calib.json", "w") as f:
                json.dump(calib_sum, f, indent=2, default=str)
        except Exception as e:
            reporter.log_message(f"Calibration parse error: {e}")
    else:
        reporter.log_message("No calibration file found — skipping")
        if verbose:
            print("  Calibration         : not found")

    # ------------------------------------------------------------------
    # STEP 2 — Eye-movement detection (REMoDNaV, optional)
    #
    # REMoDNaV is the velocity-based detector kept for the preregistered
    # sensitivity analysis (Stage 2 with detector="remodnav").  In the
    # primary I-DT path Stage 2 replaces fixations + saccades with I-DT
    # output (idt_detection.detect_fixations_idt) at feature time, so the
    # REMoDNaV results from this step are unused — they get read from
    # disk and discarded.  To avoid that wasted compute (~30 s / session)
    # in I-DT-only runs, REMoDNaV is gated behind ``remodnav.run`` and
    # defaults to OFF.  Set it to true when refreshing the sensitivity-
    # analysis Feather files.
    #
    # Implementation note: when disabled, we emit empty fix / sacc
    # DataFrames with a REMoDNaV-compatible schema so downstream code
    # (PreProcessing, split_all_into_trials, exclusion filters, Feather
    # write) operates uniformly.  Stage 2 with detector="idt" never reads
    # these — it computes fix / sacc from the samples.
    # ------------------------------------------------------------------
    remodnav_cfg  = _resolve_remodnav_profile(cfg.get("remodnav", {}))
    remodnav_run  = bool(cfg.get("remodnav", {}).get("run", False))
    samples_df    = samples_df.reset_index(drop=True)

    _empty_fix_cols  = ["tStart", "tEnd", "duration", "xAvg", "yAvg",
                        "ampDeg", "vPeak", "eye"]
    _empty_sacc_cols = ["tStart", "tEnd", "duration", "xStart", "yStart",
                        "xEnd", "yEnd", "ampDeg", "vPeak", "eye"]

    if remodnav_run:
        if verbose:
            active_profile = cfg.get("remodnav", {}).get("active_profile", "default")
            print(f"  Running segmented REMoDNaV (sfreq={sfreq:.3f} → int={int(sfreq)} Hz, "
                  f"profile={active_profile})…")
        fix_df, sacc_df = _run_remodnav_segmented(
            samples_df              = samples_df,
            sfreq                   = sfreq,
            out_dir                 = out,
            screen_w                = screen_w,
            screen_h                = screen_h,
            screen_cm               = screen_cm,
            dist_cm                 = dist_cm,
            remodnav_cfg            = remodnav_cfg,
            min_segment_duration_s  = float(remodnav_cfg.get("min_segment_duration_s", 5.0)),
            verbose                 = verbose,
        )
    else:
        if verbose:
            print("  REMoDNaV            : skipped (remodnav.run=false; "
                  "Stage 2 I-DT will detect fix/sacc on-the-fly)")
        fix_df  = pd.DataFrame(columns=_empty_fix_cols)
        sacc_df = pd.DataFrame(columns=_empty_sacc_cols)

    # Reset to RangeIndex so pyxations split_all_into_trials does not fail with
    # KeyError when it uses .loc[] on these DataFrames during segmentation.
    fix_df  = fix_df.reset_index(drop=True)
    sacc_df = sacc_df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Synthetic-/missing-signal exclusion filter
    #
    # Drop any fixation/saccade whose [tStart, tEnd] overlaps a window where
    # the signal is either absent (tracking loss → NaN) or a sharp tracker
    # spike that was linearly patched (velocity outliers).  Both produce
    # spurious events.
    #
    # Blinks are intentionally NOT excluded here.  detect_gaze_blinks_from_validity interpolates
    # short blink windows (<max_blink_ms) and the eye does not move during
    # an eyelid closure: the fixation that begins before the blink continues
    # after it.  Discarding fixations that overlap a blink would fragment
    # genuine sustained fixations into many short pieces and drop the longest
    # ones entirely (empirically: 35–40% of fixations on this dataset, all
    # the multi-trial sustained-gaze episodes that matter for mind-wandering
    # markers).  Long tracking-loss windows are masked to NaN and split the
    # session into segments before REMoDNaV runs (see _run_remodnav_segmented),
    # so REMoDNaV cannot fabricate fixations across them either way.
    # ------------------------------------------------------------------
    exclusion_windows = pd.concat(
        [velocity_outliers_df[["tStart", "tEnd"]],
         tracking_loss_df[["tStart", "tEnd"]]],
        ignore_index=True,
    ).dropna()

    if not exclusion_windows.empty:
        exc_starts = exclusion_windows["tStart"].values
        exc_ends   = exclusion_windows["tEnd"].values

        def _overlaps_any_exclusion(df: pd.DataFrame) -> pd.Series:
            """True for rows where [tStart, tEnd] overlaps any excluded window."""
            if df.empty or "tStart" not in df.columns:
                return pd.Series([], dtype=bool)
            ts = df["tStart"].values[:, None]  # (N, 1)
            te = df["tEnd"].values[:, None]     # (N, 1)
            overlaps = (ts < exc_ends) & (te > exc_starts)  # (N, M)
            return pd.Series(overlaps.any(axis=1), index=df.index)

        n_fix_before  = len(fix_df)
        n_sacc_before = len(sacc_df)
        fix_df  = fix_df[~_overlaps_any_exclusion(fix_df)].reset_index(drop=True)
        sacc_df = sacc_df[~_overlaps_any_exclusion(sacc_df)].reset_index(drop=True)
        n_fix_dropped  = n_fix_before  - len(fix_df)
        n_sacc_dropped = n_sacc_before - len(sacc_df)
        reporter.record_metric("n_fixations_excl_window_dropped",  n_fix_dropped)
        reporter.record_metric("n_saccades_excl_window_dropped",   n_sacc_dropped)
        if verbose and (n_fix_dropped or n_sacc_dropped):
            print(f"  Excl-window drop    : {n_fix_dropped} fix, "
                  f"{n_sacc_dropped} sacc removed")

    reporter.record_metric("n_fixations_detected",  len(fix_df))
    reporter.record_metric("n_saccades_detected",   len(sacc_df))
    if verbose:
        print(f"  Fixations detected  : {len(fix_df)}")
        print(f"  Saccades detected   : {len(sacc_df)}")

    # ------------------------------------------------------------------
    # 5. Session container (replaces pyxations.PreProcessing)
    # ------------------------------------------------------------------
    pp = GazeSession(
        samples       = samples_df.copy(),
        fixations     = fix_df.copy(),
        saccades      = sacc_df.copy(),
        blinks        = blinks_df.copy(),
        user_messages = user_msgs_df.copy(),
        session_path  = out,
    )
    pp.update_metadata(
        coords_unit        = "px",
        time_unit          = "ms",
        screen_width       = screen_w,
        screen_height      = screen_h,
        screen_width_cm    = screen_cm,
        screen_distance_cm = dist_cm,
        sfreq_hz           = sfreq,
        task               = task,
        subject            = subject,
        session            = session,
    )

    # ------------------------------------------------------------------
    # 6. Trial segmentation (midpoint convention for events; in-bounds for samples)
    # ------------------------------------------------------------------
    trial_cfg     = cfg.get("trials", {})
    trial_prefixes = tuple(trial_cfg.get("prefixes",   ["go/", "nogo/"]))
    max_dur_ms     = trial_cfg.get("max_duration_ms", 3000)

    start_times_ms, end_times_ms, labels = compute_trial_boundaries(
        events_df,
        trial_prefixes    = trial_prefixes,
        max_trial_duration_ms = max_dur_ms,
    )

    if start_times_ms:
        # Drop start times after the last end (partial last-trial artefact)
        # to mirror pyxations' allow_open_last=True behaviour.
        if end_times_ms:
            last_end = end_times_ms[-1]
            keep = [i for i, st in enumerate(start_times_ms) if st < last_end]
            start_times_ms = [start_times_ms[i] for i in keep]
            end_times_ms   = [end_times_ms[i]   for i in keep[:len(end_times_ms)]] \
                             if len(end_times_ms) >= len(keep) else end_times_ms
            labels         = [labels[i]         for i in keep]

        pp.samples   = split_samples_into_trials(
            pp.samples, start_times_ms, end_times_ms, labels,
        )
        pp.fixations = split_events_into_trials(
            pp.fixations, start_times_ms, end_times_ms, labels,
        )
        pp.saccades  = split_events_into_trials(
            pp.saccades,  start_times_ms, end_times_ms, labels,
        )
        pp.blinks    = split_events_into_trials(
            pp.blinks,    start_times_ms, end_times_ms, labels,
        )
        reporter.record_metric("n_trials_segmented", len(start_times_ms))
        if verbose:
            print(f"  Trials segmented    : {len(start_times_ms)}")

        # Write BIDS companion events.tsv (onset/duration/trial_type per trial)
        session_start_ms = float(inputs["samples"]["tSample"].min())
        _write_events_tsv(
            start_times_ms, end_times_ms, labels,
            out_dir       = out,
            stem          = stem,
            session_start_ms = session_start_ms,
            overwrite     = overwrite,
        )
        if verbose:
            print(f"  Events TSV written  : {stem}_events.tsv")
    else:
        reporter.log_message("No SART trial events found — skipping segmentation")
        if verbose:
            print("  Trials segmented    : 0 (no go/nogo events found)")

    # ------------------------------------------------------------------
    # 6b. State-epoch (THOUGHT_PROBE-locked) windows
    #
    # This is the second epoch type of the dual marker pipeline.  Each
    # THOUGHT_PROBE event defines a single continuous window
    #   [onset_ms − state_window_s · 1000, onset_ms]
    # locked directly to the probe on the raw timeline — independent of
    # go/nogo trial segmentation, and crucially including the inter-trial
    # intervals that the evoked path discards.  Markers Stage 2 reads the
    # window boundaries from the *_desc-state_probes.tsv companion file
    # written here, slices samples / fixations / saccades / blinks straight
    # from the raw streams, and computes one feature row per probe over
    # that continuous window.
    # ------------------------------------------------------------------
    probes_cfg     = cfg.get("probes", {})
    probe_prefix   = probes_cfg.get("label_prefix",   "THOUGHT_PROBE")
    state_window_s = float(probes_cfg.get("state_window_s", 12.0))
    session_start_ms = float(inputs["samples"]["tSample"].min())

    probes_df = compute_probe_state_windows(
        events_df,
        label_prefix     = probe_prefix,
        state_window_s   = state_window_s,
        session_start_ms = session_start_ms,
    )

    if not probes_df.empty:
        # Tag samples and event tables with probe_state_id so downstream code
        # can slice "all rows in probe-N's pre-window" with a single boolean
        # mask, no temporal join required.  Tagging is by overlap with the
        # state window — for events ([tStart, tEnd]) and for individual
        # samples (tSample inside the window).
        pp.samples["probe_state_id"]   = tag_events_with_probe_state(
            pp.samples,   probes_df, time_col="tSample",
        )
        if not pp.fixations.empty:
            pp.fixations["probe_state_id"] = tag_events_with_probe_state(
                pp.fixations, probes_df, time_col=("tStart", "tEnd"),
            )
        if not pp.saccades.empty:
            pp.saccades["probe_state_id"]  = tag_events_with_probe_state(
                pp.saccades,  probes_df, time_col=("tStart", "tEnd"),
            )
        if not pp.blinks.empty:
            pp.blinks["probe_state_id"]    = tag_events_with_probe_state(
                pp.blinks,    probes_df, time_col=("tStart", "tEnd"),
            )

        _write_probes_tsv(probes_df, out_dir=out, stem=stem, overwrite=overwrite)
        reporter.record_metric("n_probes",         len(probes_df))
        reporter.record_metric("state_window_s",   state_window_s)
        if verbose:
            print(f"  Probes (state TSV)  : {len(probes_df)}  "
                  f"(window {state_window_s:.1f}s pre-onset)")
    else:
        reporter.log_message("No THOUGHT_PROBE events found — skipping probes TSV")
        if verbose:
            print("  Probes (state TSV)  : 0 (no THOUGHT_PROBE events)")

    # ------------------------------------------------------------------
    # 7. QC: bad samples
    #
    # flag_bad_samples() flags out-of-bounds samples (X/Y outside the screen
    # or NaN).  Tracking-loss samples have X/Y = NaN and are picked up via
    # the NaN check; we ALSO OR in the explicit tracking_loss column for
    # belt-and-braces consistency with the previous pyxations behaviour.
    # ------------------------------------------------------------------
    pp.samples   = flag_bad_samples(pp.samples,
                                    screen_width=screen_w, screen_height=screen_h)
    pp.fixations = flag_bad_samples(pp.fixations,
                                    screen_width=screen_w, screen_height=screen_h)
    pp.saccades  = flag_bad_samples(pp.saccades,
                                    screen_width=screen_w, screen_height=screen_h)

    if "tracking_loss" in pp.samples.columns:
        pp.samples["bad"] = (
            pp.samples["bad"].astype(bool) | pp.samples["tracking_loss"].astype(bool)
        )
    n_bad = int(pp.samples["bad"].sum())
    bad_pct = round(n_bad / len(pp.samples) * 100, 2) if len(pp.samples) else 0
    reporter.record_metric("bad_samples_n",   n_bad)
    reporter.record_metric("bad_samples_pct", bad_pct)

    # ------------------------------------------------------------------
    # 7b. Valid-gaze std — flat-gaze QA metric
    # Computed on valid (non-bad) samples while the DataFrame is in memory,
    # so the downstream QA audit can read this from the JSON without
    # reloading the samples.feather.  X and Y are Gazepoint BPOGX/BPOGY
    # (normalized 0–1); std < ~0.003 / 0.008 indicates a frozen tracker.
    # ------------------------------------------------------------------
    _qa_cfg = cfg.get("qa_audit", {})
    _flat_min_valid_pct = _qa_cfg.get("flat_gaze_min_valid_pct", 20.0)
    _valid_mask = ~pp.samples["bad"].astype(bool)
    _pct_valid_gaze = 100.0 * _valid_mask.sum() / max(len(pp.samples), 1)
    if _pct_valid_gaze >= _flat_min_valid_pct and _valid_mask.sum() >= 10:
        _valid_gaze = pp.samples.loc[_valid_mask, ["X", "Y"]]
        _gaze_x_std: Optional[float] = round(float(_valid_gaze["X"].std()), 5)
        _gaze_y_std: Optional[float] = round(float(_valid_gaze["Y"].std()), 5)
    else:
        _gaze_x_std = None
        _gaze_y_std = None
    reporter.record_metric("gaze_valid_x_std", _gaze_x_std)
    reporter.record_metric("gaze_valid_y_std", _gaze_y_std)

    if verbose:
        print(f"  Bad samples         : {n_bad} ({bad_pct:.1f}%)")

    # ------------------------------------------------------------------
    # 7b. Drop events overlapping bad-sample windows
    #
    # bad_samples() flagged out-of-bounds samples AFTER REMoDNaV already ran
    # on them.  The resulting fixations / saccades from those periods carry
    # garbage coordinates and must not reach the markers pipeline.
    # This pass is identical in structure to the blink-overlap filter above.
    # ------------------------------------------------------------------
    bad_wins = _bad_sample_windows(pp.samples)
    if not bad_wins.empty:
        bw_starts = bad_wins["tStart"].values
        bw_ends   = bad_wins["tEnd"].values

        def _overlaps_bad(df: pd.DataFrame) -> pd.Series:
            if df.empty or "tStart" not in df.columns:
                return pd.Series([], dtype=bool)
            ts = df["tStart"].values[:, None]
            te = df["tEnd"].values[:, None]
            return pd.Series(
                ((ts < bw_ends) & (te > bw_starts)).any(axis=1),
                index=df.index,
            )

        n_fix_before  = len(pp.fixations)
        n_sacc_before = len(pp.saccades)
        pp.fixations = pp.fixations[~_overlaps_bad(pp.fixations)].reset_index(drop=True)
        pp.saccades  = pp.saccades[~_overlaps_bad(pp.saccades)].reset_index(drop=True)
        n_fix_dropped  = n_fix_before  - len(pp.fixations)
        n_sacc_dropped = n_sacc_before - len(pp.saccades)
        reporter.record_metric("n_fixations_bad_dropped",  n_fix_dropped)
        reporter.record_metric("n_saccades_bad_dropped",   n_sacc_dropped)
        if verbose and (n_fix_dropped or n_sacc_dropped):
            print(f"  Bad-overlap drop    : {n_fix_dropped} fix, "
                  f"{n_sacc_dropped} sacc removed")

    # ------------------------------------------------------------------
    # 8. Saccade directions  (only when REMoDNaV ran — I-DT already populates `deg`)
    # ------------------------------------------------------------------
    if not pp.saccades.empty and "deg" not in pp.saccades.columns:
        pp.saccades = saccades_direction(pp.saccades)

    # ------------------------------------------------------------------
    # 9. Save Feather + companions
    # ------------------------------------------------------------------
    # Samples, fixations, saccades, blinks (all with phase/trial_number)
    _feather(pp.samples,   out,    f"{stem}_samples")
    _feather(pp.fixations, ev_dir, f"{stem}_fix")
    _feather(pp.saccades,  ev_dir, f"{stem}_sacc")
    _feather(pp.blinks,    ev_dir, f"{stem}_blink")

    # Metadata + recipe JSON
    save_metadata_json(pp.metadata, out_dir=out, filename=f"{stem}_metadata.json")

    # ------------------------------------------------------------------
    # 10. QA visualizations (pyxations Visualization + custom plots)
    # ------------------------------------------------------------------
    try:
        qa_dir = out / "qa"
        run_preprocessing_qa(
            pp                  = pp,
            calib_df            = calib_df,
            calib_summary       = calib_sum,
            gaze_dir            = out,
            qa_dir              = qa_dir,
            screen_width        = screen_w,
            screen_height       = screen_h,
            stem                = stem,
            events_df           = events_df,
            display             = False,
            pypillo_blinks      = blinks_df,
            velocity_outliers   = velocity_outliers_df,
            tracking_loss       = tracking_loss_df,
        )
        reporter.record_metric("qa_dir", str(qa_dir))
        if verbose:
            print(f"  QA plots saved      : {qa_dir}")
    except Exception as exc:
        reporter.log_message(f"QA plots failed: {exc}")
        if verbose:
            print(f"  [WARN] QA plots: {exc}")

    elapsed = round(time.time() - t0, 1)
    reporter.record_metric("elapsed_s", elapsed)

    # ------------------------------------------------------------------
    # Per-subject QA metrics JSON
    # Written to the BIDS subject directory so that gaze_qa_audit.py can
    # discover all processed recordings across runs without relying on the
    # aggregated top-level QA JSON (which is overwritten on each run).
    # ------------------------------------------------------------------
    _qa_json_path = out / f"{stem}_preprocessing_qa.json"
    _qa_record = {
        "subject":  subject,
        "session":  session,
        "task":     task,
        "status":   "success",
        "metrics": {
            "n_events":            len(events_df),
            "bad_samples_pct":     bad_pct,
            "calib_ave_error_px":  calib_ave_error_px,
            "gaze_valid_x_std":    _gaze_x_std,
            "gaze_valid_y_std":    _gaze_y_std,
        },
    }
    with open(_qa_json_path, "w") as _f:
        json.dump(_qa_record, _f, indent=2)

    reporter.finish_subject(STATUS_SUCCESS)

    if verbose:
        print(f"  Done in {elapsed:.1f} s  →  {out}")


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def process_all(cfg: dict, reporter: GazeQAReporter) -> None:
    """Auto-discover and process all subject / session / task combinations."""
    finder        = GazeDataFinder(cfg["project"]["data_root"])
    tasks_include = set(cfg.get("tasks", []))
    tasks_skip    = set(cfg.get("skip_tasks", []))
    subjects      = cfg.get("subjects") or finder.list_subjects()
    ses_override  = cfg.get("sessions")

    for subject in subjects:
        sessions = ses_override or finder.list_sessions(subject)
        for session in sessions:
            for task in finder.list_tasks(subject, session):
                if tasks_include and task not in tasks_include:
                    continue
                if task in tasks_skip:
                    continue
                try:
                    process_subject_session_task(
                        subject, session, task, cfg, reporter
                    )
                except Exception:
                    reporter.log_message(traceback.format_exc())
                    reporter.finish_subject(STATUS_ERROR, "Unhandled exception")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gaze Preprocessing Pipeline — Wandering Mind Study"
    )
    p.add_argument("--config", "-c", default=None)
    p.add_argument("--subject", "-s", default=None)
    p.add_argument("--session", "-e", default=None)
    p.add_argument("--task",    "-t", default=None)
    return p


def main() -> None:
    args = _build_parser().parse_args()
    cfg  = load_config(args.config)

    _write_dataset_description(Path(cfg["project"]["derivatives_root"]))

    reporter = GazeQAReporter()

    if args.subject and args.session and args.task:
        try:
            process_subject_session_task(
                args.subject, args.session, args.task, cfg, reporter
            )
        except Exception:
            reporter.log_message(traceback.format_exc())
            reporter.finish_subject(STATUS_ERROR)
    else:
        if args.subject:
            cfg["subjects"] = [args.subject]
        if args.session:
            cfg["sessions"] = [args.session]
        process_all(cfg, reporter)

    reporter.print_summary()
    reporter.save(Path(cfg["project"]["derivatives_root"]))

    qa_thresholds = cfg.get("qa_audit", {})
    if qa_thresholds:
        reporter.save_qa_summary_csv(
            qa_thresholds,
            Path(cfg["project"]["derivatives_root"]),
        )


if __name__ == "__main__":
    main()
