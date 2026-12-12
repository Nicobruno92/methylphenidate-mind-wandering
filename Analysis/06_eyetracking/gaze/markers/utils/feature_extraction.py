"""
Feature extraction for the Gaze Markers Pipeline.

Computes per-trial gaze features directly from pyxations-native DataFrames
(REMoDNaV fixations, saccades, and hardware blinks).  No custom eye-movement
detection is performed here — all events are pre-computed by Stage 1.

Feature groups
--------------
fixation  : fixation count, duration (mean/std/total), location rate, AOI in/out counts
saccade   : saccade count, amplitude (mean/std), peak velocity, angle (mean/std)
blink     : blink count, mean duration, blink rate
gaze      : raw gaze position mean/std and scanpath length

Each feature is computed for one TrialData object (see io_helpers.py).
The batch function extract_all_features() iterates a SessionData and returns
a per-trial DataFrame with trial metadata prepended.

Public API
----------
extract_trial_features   – compute 18 features for one TrialData
extract_all_features     – batch over all trials in a SessionData
parse_trial_label        – decode the trial_type string into a metadata dict
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from utils.io_helpers import SessionData, TrialData, _overlap_and_clip


# ---------------------------------------------------------------------------
# Trial-label parser
# ---------------------------------------------------------------------------

def parse_trial_label(label: str) -> dict:
    """
    Parse a SART trial_type string into a structured metadata dict.

    Example input:
        "go/correct/probe-2/trial-5/distance-3/OFFTASK/about-task/…"

    Returns
    -------
    dict with keys (None when absent):
        condition      : "go" or "nogo"
        accuracy       : "correct" or "incorrect"
        probe_id       : "probe-2"
        trial_num      : 5
        distance       : 3  (0 = immediately before probe)
        ontask         : "ONTASK" or "OFFTASK"  (derived binary collapse)
        content        : back-compat alias for probe_response
        probe_response : 7-level mental state ("on-task", "about-task",
                         "distracted", "deliberate", "spontaneous", "blank",
                         "asleep") — primary categorical variable
                         (see CLAUDE.md §3).
        confidence     : int (from "confidence4" token)
        depth          : int (from "depth3" token)
    """
    parts = label.split("/")
    rec: dict = {
        "condition": None, "accuracy": None,
        "probe_id": None,  "trial_num": None,
        "distance": None,  "ontask": None,
        "content": None,   "probe_response": None,
        "confidence": None, "depth": None,
    }
    if len(parts) > 0:
        rec["condition"] = parts[0]
    if len(parts) > 1:
        rec["accuracy"] = parts[1]
    if len(parts) > 2:
        rec["probe_id"] = parts[2]
    if len(parts) > 3:
        m = re.match(r"trial-(\d+)", parts[3])
        if m:
            rec["trial_num"] = int(m.group(1))
    if len(parts) > 4:
        m = re.match(r"distance-(\d+)", parts[4])
        if m:
            rec["distance"] = int(m.group(1))
    if len(parts) > 5:
        rec["ontask"] = parts[5]
    if len(parts) > 6:
        rec["content"] = parts[6]
        rec["probe_response"] = parts[6]   # primary 7-level label alias
    for part in parts:
        if (m := re.match(r"confidence(\d+)", part)):
            rec["confidence"] = int(m.group(1))
        if (m := re.match(r"depth(\d+)", part)):
            rec["depth"] = int(m.group(1))
    return rec


# ---------------------------------------------------------------------------
# Single-trial feature extraction
# ---------------------------------------------------------------------------

def extract_trial_features(
    trial: TrialData,
    central_roi: tuple[float, float, float, float] = (0.3, 0.25, 0.7, 0.75),
    min_fix_n_for_stats: int = 1,
    min_sacc_n_for_stats: int = 1,
    fixation_y_max_norm: float = 1.0,
    hardware_blink_pad_ms: float = 0.0,
) -> dict:
    """
    Compute all gaze features for one SART trial.

    Uses only pyxations-native DataFrames — no custom detection.

    Parameters
    ----------
    trial : TrialData
        Sliced tables for one trial (from SessionData.get_trial()).
    central_roi : tuple (x_min, y_min, x_max, y_max)
        Normalized screen coordinates [0,1] defining the central region of
        interest for fixation_location_rate.
    min_fix_n_for_stats, min_sacc_n_for_stats : int
        Minimum event counts required to compute mean/std (otherwise NaN).
    fixation_y_max_norm : float
        Drop REMoDNaV fixations whose centroid y-normalised position exceeds
        this threshold (Gazepoint blink-edge artefact; see config.yaml).
    hardware_blink_pad_ms : float
        Pad each blink window by ±this amount (ms) before checking whether
        a fixation overlaps a blink.  Fixations overlapping a padded blink
        are dropped from fixation-based features (proposal §1.9 / I8).  Set
        to 0 to disable.

    Returns
    -------
    dict of 25 feature values.
    """
    fix  = trial.fixations
    sacc = trial.saccades
    blnk = trial.blinks
    sw   = trial.screen_width
    sh   = trial.screen_height
    dur_ms = trial.duration_ms

    # --- Off-screen fixation count (before any spatial filter) ---
    # Count fixations whose centroid falls outside the usable screen area.
    # Two criteria are combined:
    #   1. yAvg_norm > fixation_y_max_norm: blink-edge artefact zone (Gazepoint
    #      reports valid-range but bottom-biased coordinates during eyelid
    #      occlusion; these are excluded from all other fixation metrics).
    #   2. xAvg_norm or yAvg_norm strictly outside [0,1]: gaze off the physical
    #      screen (rare — Stage 1 masks most of these to NaN/tracking_loss, but
    #      partial-closure events can still produce out-of-bounds centroids).
    fixation_off_screen_n   = 0
    fixation_off_screen_pct = float("nan")
    n_fix_raw = len(fix)    # total before any filter, used for pct denominator
    if n_fix_raw > 0 and all(c in fix.columns for c in ("xAvg", "yAvg")):
        x_n_raw = fix["xAvg"] / sw
        y_n_raw = fix["yAvg"] / sh
        off_screen_mask = (x_n_raw < 0) | (x_n_raw > 1) | (y_n_raw < 0) | (y_n_raw > 1)
        if fixation_y_max_norm < 1.0:
            off_screen_mask = off_screen_mask | (y_n_raw > fixation_y_max_norm)
        fixation_off_screen_n   = int(off_screen_mask.sum())
        fixation_off_screen_pct = 100.0 * fixation_off_screen_n / n_fix_raw

    # Filter out blink-edge artefact fixations (partial eyelid occlusion causes
    # the Gazepoint to report valid but bottom-biased coordinates just before/
    # after a blink).  Only applied when fixation_y_max_norm < 1.0.
    if fixation_y_max_norm < 1.0 and not fix.empty and "yAvg" in fix.columns:
        fix = fix[fix["yAvg"] / sh <= fixation_y_max_norm].copy()

    # Drop fixations overlapping a (padded) blink window.  This catches
    # REMoDNaV events that coincide with partial eyelid occlusions slipping
    # past the y-threshold filter, and matches the preregistered intent that
    # fixation-based features exclude blink periods entirely.
    if (hardware_blink_pad_ms > 0 and not fix.empty and not blnk.empty
            and all(c in fix.columns  for c in ("tStart", "tEnd"))
            and all(c in blnk.columns for c in ("tStart", "tEnd"))):
        pad = float(hardware_blink_pad_ms)
        bk_s = blnk["tStart"].values.astype(float) - pad
        bk_e = blnk["tEnd"].values.astype(float)   + pad
        fix_s = fix["tStart"].values.astype(float)
        fix_e = fix["tEnd"].values.astype(float)
        overlaps_blink = np.zeros(len(fix_s), dtype=bool)
        for bs, be in zip(bk_s, bk_e):
            overlaps_blink |= (fix_e >= bs) & (fix_s <= be)
        fix = fix.loc[~overlaps_blink].copy()

    # -------------------------------------------------------------------------
    # Fixation features  (from REMoDNaV fix.feather)
    # -------------------------------------------------------------------------
    n_fix = len(fix)
    if n_fix >= min_fix_n_for_stats and "duration" in fix.columns:
        fix_dur_mean  = float(fix["duration"].mean())
        fix_dur_std   = float(fix["duration"].std(ddof=1)) if n_fix > 1 else float("nan")
        fix_dur_total = float(fix["duration"].sum())
    else:
        fix_dur_mean = fix_dur_std = fix_dur_total = float("nan")

    # Location rate + AOI counts: fixations inside / outside the central ROI
    fix_loc_rate     = float("nan")
    fix_aoi_n        = 0
    fix_outside_aoi_n = 0
    fix_dispersion   = float("nan")
    if n_fix > 0 and all(c in fix.columns for c in ("xAvg", "yAvg")):
        x_norm = fix["xAvg"] / sw
        y_norm = fix["yAvg"] / sh
        in_roi = (
            (x_norm >= central_roi[0]) & (x_norm <= central_roi[2]) &
            (y_norm >= central_roi[1]) & (y_norm <= central_roi[3])
        )
        fix_loc_rate      = float(in_roi.mean())
        fix_aoi_n         = int(in_roi.sum())
        fix_outside_aoi_n = int((~in_roi).sum())

        # Exploratory: fixation dispersion (audit P2.15).  Spatial spread of
        # fixation centroids expressed as the Euclidean norm of per-axis std
        # in normalised screen units.  Low values = concentrated scanpath
        # (sustained gaze); high values = distributed exploration.  Not in
        # the preregistered feature list — reported as a secondary / backup.
        if n_fix > 1:
            fix_dispersion = float(
                np.sqrt(x_norm.std(ddof=1) ** 2 + y_norm.std(ddof=1) ** 2)
            )

    # -------------------------------------------------------------------------
    # Saccade features  (from REMoDNaV sacc.feather)
    # ampDeg  : saccade amplitude in visual degrees
    # vPeak   : peak velocity in deg/s
    # deg     : saccade direction in degrees (added by saccades_direction())
    # -------------------------------------------------------------------------
    n_sacc = len(sacc)
    if n_sacc >= min_sacc_n_for_stats and "ampDeg" in sacc.columns:
        sacc_amp_mean = float(sacc["ampDeg"].mean())
        sacc_amp_std  = float(sacc["ampDeg"].std(ddof=1)) if n_sacc > 1 else float("nan")
    else:
        sacc_amp_mean = sacc_amp_std = float("nan")

    sacc_vel_mean = float("nan")
    if n_sacc >= min_sacc_n_for_stats and "vPeak" in sacc.columns:
        sacc_vel_mean = float(sacc["vPeak"].mean())

    sacc_ang_mean = sacc_ang_std = float("nan")
    if n_sacc >= min_sacc_n_for_stats and "deg" in sacc.columns:
        sacc_ang_mean = float(sacc["deg"].mean())
        sacc_ang_std  = float(sacc["deg"].std(ddof=1)) if n_sacc > 1 else float("nan")

    # -------------------------------------------------------------------------
    # Blink features  (from Gazepoint hardware blink.feather)
    # -------------------------------------------------------------------------
    n_blink = len(blnk)
    blink_dur_mean = float("nan")
    if n_blink > 0 and "duration" in blnk.columns:
        blink_dur_mean = float(blnk["duration"].mean())

    blink_rate = float("nan")
    if not np.isnan(dur_ms) and dur_ms > 0:
        blink_rate = n_blink / (dur_ms / 60_000.0)  # blinks per minute

    # -------------------------------------------------------------------------
    # Data-quality / behavioural sample counts.
    #
    # ``bad`` is the union of two very different events that the preprocessing
    # pipeline OR-ed together (gaze_preprocessing.py, step 7):
    #
    #   off_screen     : pp.bad_samples() flagged X/Y outside the screen — the
    #                    participant looked off-screen.  Behavioural signal
    #                    (potential mind-wandering / disengagement).
    #   tracking_loss  : long invalid runs (>max_blink_ms) where the tracker
    #                    lost the eye, masked to NaN.  Hardware artefact.
    #
    # We emit them as separate features so downstream analyses can treat them
    # differently, and keep ``bad_*`` as the union for global data-quality
    # filtering.
    # -------------------------------------------------------------------------
    samps = trial.samples
    n_samps = len(samps)
    blink_sample_n   = int(samps["blink"].sum()) if "blink" in samps.columns else 0
    blink_sample_pct = (100.0 * blink_sample_n / n_samps
                        if n_samps > 0 else float("nan"))

    bad_mask  = samps["bad"].values.astype(bool)           if "bad"           in samps.columns else np.zeros(n_samps, dtype=bool)
    tloss_mask = samps["tracking_loss"].values.astype(bool) if "tracking_loss" in samps.columns else np.zeros(n_samps, dtype=bool)
    off_mask  = bad_mask & ~tloss_mask

    bad_sample_n     = int(bad_mask.sum())
    bad_sample_pct   = (100.0 * bad_sample_n / n_samps
                        if n_samps > 0 else float("nan"))
    off_screen_sample_n   = int(off_mask.sum())
    off_screen_sample_pct = (100.0 * off_screen_sample_n / n_samps
                             if n_samps > 0 else float("nan"))
    tracking_loss_sample_n   = int(tloss_mask.sum())
    tracking_loss_sample_pct = (100.0 * tracking_loss_sample_n / n_samps
                                if n_samps > 0 else float("nan"))

    # tracking_ratio: fraction of samples that are neither tracking_loss nor
    # inside a blink window.  Used by the aggregation step to drop individual
    # epochs with < min_tracking_ratio before probe-level summary (METHODS
    # §2.0 deviation 4 — per-trial quality rejection before aggregation).
    blink_mask = samps["blink"].values.astype(bool) if "blink" in samps.columns else np.zeros(n_samps, dtype=bool)
    valid_sample_mask = ~(tloss_mask | blink_mask)
    tracking_ratio = (float(valid_sample_mask.sum()) / n_samps
                      if n_samps > 0 else float("nan"))

    # Count fixations that overlap at least one bad-marked sample.
    # Uses the unfiltered fixation set (before fixation_y_max_norm) so this
    # reflects tracker dropout regardless of the spatial filter.  A fixation is
    # flagged if ANY sample within its [tStart, tEnd] window is bad.
    bad_fix_n = 0
    orig_fix = trial.fixations
    has_fix_times  = (not orig_fix.empty
                      and "tStart" in orig_fix.columns
                      and "tEnd"   in orig_fix.columns)
    has_bad_samps  = (not samps.empty
                      and "tSample" in samps.columns
                      and "bad"     in samps.columns)
    if has_fix_times and has_bad_samps:
        t_samp = samps["tSample"].values
        is_bad = samps["bad"].values
        for ts, te in zip(orig_fix["tStart"].values, orig_fix["tEnd"].values):
            if is_bad[(t_samp >= ts) & (t_samp <= te)].any():
                bad_fix_n += 1

    # -------------------------------------------------------------------------
    # Raw gaze features  (from valid samples — normalized to [0,1])
    # -------------------------------------------------------------------------
    valid = trial.valid_samples()
    gaze_x_mean = gaze_y_mean = float("nan")
    gaze_x_std  = gaze_y_std  = float("nan")
    gaze_path_px = float("nan")

    if len(valid) > 0 and all(c in valid.columns for c in ("X", "Y")):
        x_n = valid["X"] / sw
        y_n = valid["Y"] / sh
        gaze_x_mean = float(x_n.mean())
        gaze_y_mean = float(y_n.mean())
        gaze_x_std  = float(x_n.std(ddof=1)) if len(valid) > 1 else float("nan")
        gaze_y_std  = float(y_n.std(ddof=1)) if len(valid) > 1 else float("nan")

        # Scanpath length: cumulative Euclidean distance between consecutive
        # samples, splitting at time discontinuities (B6 / D19).  A bad-sample
        # run between two valid samples would otherwise contribute a single
        # large jump that inflates path length artificially.  We ignore diffs
        # whose time gap exceeds 2× the nominal sample period.
        x_px = valid["X"].to_numpy().astype(float)
        y_px = valid["Y"].to_numpy().astype(float)
        if len(x_px) > 1:
            dx = np.diff(x_px)
            dy = np.diff(y_px)
            if "tSample" in valid.columns:
                t_ms = valid["tSample"].to_numpy().astype(float)
                dt   = np.diff(t_ms)
                # Expected inter-sample gap from session sfreq (fall back to
                # the median observed gap when sfreq is NaN).
                session_fs = float(trial.sfreq)
                if np.isfinite(session_fs) and session_fs > 0:
                    sample_period_ms = 1000.0 / session_fs
                else:
                    sample_period_ms = float(np.median(dt)) if len(dt) else float("nan")
                contiguous = (dt <= 2.0 * sample_period_ms) if np.isfinite(sample_period_ms) else np.ones_like(dt, dtype=bool)
                dx = np.where(contiguous, dx, 0.0)
                dy = np.where(contiguous, dy, 0.0)
            gaze_path_px = float(np.sqrt(dx**2 + dy**2).sum())
        else:
            gaze_path_px = 0.0

    # Euclidean distance from screen centre (0.5, 0.5) in normalised coords.
    # This is the hypotenuse of (gaze_x_mean − 0.5) and (gaze_y_mean − 0.5),
    # collapsing horizontal and vertical deviations into a single scalar that
    # measures how far the mean gaze position was from the stimulus centre.
    gaze_distance_to_center = float("nan")
    if not (np.isnan(gaze_x_mean) or np.isnan(gaze_y_mean)):
        gaze_distance_to_center = float(
            np.sqrt((gaze_x_mean - 0.5) ** 2 + (gaze_y_mean - 0.5) ** 2)
        )

    return {
        # Data quality (blink-flagged and bad samples per trial)
        "blink_sample_n":         blink_sample_n,
        "blink_sample_pct":       blink_sample_pct,
        "bad_sample_n":               bad_sample_n,
        "bad_sample_pct":             bad_sample_pct,
        "bad_fixation_n":             bad_fix_n,
        "off_screen_sample_n":        off_screen_sample_n,
        "off_screen_sample_pct":      off_screen_sample_pct,
        "tracking_loss_sample_n":     tracking_loss_sample_n,
        "tracking_loss_sample_pct":   tracking_loss_sample_pct,
        "tracking_ratio":             tracking_ratio,
        # Fixation — off-screen group (centroid outside usable screen area)
        # Computed before the y_max_norm spatial filter so it captures all
        # fixations that were rejected from the on-screen analysis.
        "fixation_off_screen_n":   fixation_off_screen_n,
        "fixation_off_screen_pct": fixation_off_screen_pct,
        # Fixation — on-screen
        "fixation_n":             n_fix,
        "fixation_duration_mean": fix_dur_mean,
        "fixation_duration_std":  fix_dur_std,
        "fixation_duration_total": fix_dur_total,
        "fixation_location_rate": fix_loc_rate,
        "fixation_aoi_n":         fix_aoi_n,
        "fixation_outside_aoi_n": fix_outside_aoi_n,
        "fixation_dispersion":    fix_dispersion,
        # Saccade
        "saccade_n":              n_sacc,
        "saccade_amplitude_mean": sacc_amp_mean,
        "saccade_amplitude_std":  sacc_amp_std,
        "saccade_velocity_mean":  sacc_vel_mean,
        "saccade_angle_mean":     sacc_ang_mean,
        "saccade_angle_std":      sacc_ang_std,
        # Blink
        "blink_n":                n_blink,
        "blink_duration_mean":    blink_dur_mean,
        "blink_rate":             blink_rate,
        # Raw gaze
        "gaze_x_mean":              gaze_x_mean,
        "gaze_y_mean":              gaze_y_mean,
        "gaze_x_std":               gaze_x_std,
        "gaze_y_std":               gaze_y_std,
        "gaze_distance_to_center":  gaze_distance_to_center,
        "gaze_path_length_px":      gaze_path_px,
    }


# ---------------------------------------------------------------------------
# Batch extraction over a full session
# ---------------------------------------------------------------------------

def extract_all_features(
    session: SessionData,
    cfg: dict,
) -> pd.DataFrame:
    """
    Compute per-trial features for every SART trial in a SessionData.

    Parses the trial_label string to prepend trial metadata (condition,
    accuracy, probe_id, trial_num, distance, ontask, …) as the first
    columns.

    Parameters
    ----------
    session : SessionData
    cfg : dict
        Full markers config dict.  Uses:
            features.central_roi  (normalized ROI [x0,y0,x1,y1])

    Returns
    -------
    pd.DataFrame, one row per trial.  Columns:
        trial_number, condition, accuracy, probe_id, trial_num,
        distance, ontask, content, confidence, depth,
        fixation_n, …, fixation_aoi_n, fixation_outside_aoi_n, …, gaze_path_length_px
    """
    feat_cfg = cfg.get("features", {})
    central_roi = tuple(feat_cfg.get("central_roi", [0.3, 0.25, 0.7, 0.75]))
    fixation_y_max_norm = float(feat_cfg.get("fixation_y_max_norm", 1.0))
    hardware_blink_pad_ms = float(feat_cfg.get("hardware_blink_pad_ms", 0.0))

    session_fs = float(session.sfreq)
    # Per-session GP3 calibration error (px).  Higher values reflect worse
    # calibration → known GP3 center-bias compression of spatial features.
    # Carried forward as a session-level covariate / sensitivity dimension
    # in stats/03_gaze_calibration_sensitivity.py (exploratory only).
    calib_err = float(session.calib_summary.get("ave_error_px", float("nan")))

    rows = []
    for tn in session.trial_numbers():
        trial = session.get_trial(tn)
        label_meta = parse_trial_label(trial.label)

        features = extract_trial_features(
            trial,
            central_roi=central_roi,
            fixation_y_max_norm=fixation_y_max_norm,
            hardware_blink_pad_ms=hardware_blink_pad_ms,
        )

        row = {
            "trial_number": tn,
            "recording_fs_hz": session_fs,   # METHODS §2.0 deviation (GP3 ~61 Hz)
            "calib_ave_error_px": calib_err,
            **label_meta,
            **features,
        }
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# State-epoch extraction — one feature row per probe over a pre-probe window
# ---------------------------------------------------------------------------

def extract_all_state_features(
    session: SessionData,
    cfg: dict,
) -> pd.DataFrame:
    """
    Compute gaze features over each THOUGHT_PROBE-locked state-epoch window.

    This is the *state* half of the dual marker pipeline.  Unlike the evoked
    path (per-trial features then averaged across the last N go-trials), the
    state path computes one feature row per probe by slicing the **raw,
    continuous** streams directly:

        window = [probe.state_tmin_ms, probe.state_tmax_ms]
        samples_window   = session.samples[tSample ∈ window]
        fixations_window = overlap_and_clip(session.fixations, window)
        saccades_window  = overlap_and_clip(session.saccades,  window)
        blinks_window    = overlap_and_clip(session.blinks,    window)
        features = extract_trial_features(window_as_TrialData)

    The window boundaries come from ``session.probes`` (loaded from
    ``*_desc-state_probes.tsv`` written by Stage 1) — they were locked to the
    THOUGHT_PROBE marker on the raw timeline at preprocessing time.  No
    per-trial concatenation, no dependency on ``trial_number``: the
    inter-trial intervals between SART digits are INCLUDED in the window,
    which is the preregistered definition of the state epoch.

    Why this matters for proportion-style features
    -----------------------------------------------
    ``fixation_location_rate`` is by definition
    ``N_inside / (N_inside + N_outside)`` over the full epoch.  Computing it
    here once over the continuous 12 s window gives the preregistered
    quantity directly.  The evoked path's per-probe aggregation (``mean`` of
    per-trial rates) is a different statistic and is preserved separately in
    ``*_desc-probes_features.tsv``.

    Parameters
    ----------
    session : SessionData
        Must have a non-empty ``probes`` table with columns ``probe_id``,
        ``state_tmin_ms``, ``state_tmax_ms`` and the probe-level metadata
        (``ontask``, ``probe_response``, ``confidence``, ``depth``).  When
        ``session.probes`` is empty (e.g. resting / narrative) this function
        returns an empty DataFrame.
    cfg : dict
        Markers config.  Uses ``features.central_roi``,
        ``features.fixation_y_max_norm``, ``features.hardware_blink_pad_ms``.

    Returns
    -------
    pd.DataFrame — one row per probe.  Columns:
        probe_id, probe_index, onset_ms,
        state_tmin_ms, state_tmax_ms,
        n_trials_window, window_duration_ms,
        ontask, probe_response, confidence, depth, recording_fs_hz,
        <all gaze feature columns from extract_trial_features>

    The ``n_trials_window`` column is informational — the count of go-trials
    whose samples fall inside the state window.  The state-epoch quality
    criterion is ``tracking_ratio`` (also emitted), but downstream Stage 3
    keeps a ``n_trials_window`` floor for reporting continuity with the
    evoked source.
    """
    probes = session.probes
    if probes.empty:
        return pd.DataFrame()

    required_cols = {"probe_id", "state_tmin_ms", "state_tmax_ms"}
    missing = required_cols - set(probes.columns)
    if missing:
        raise ValueError(
            f"session.probes is missing required columns: {missing}. "
            "Re-run Stage 1 (gaze_preprocessing) to regenerate "
            "*_desc-state_probes.tsv."
        )

    feat_cfg              = cfg.get("features", {})
    central_roi           = tuple(feat_cfg.get("central_roi", [0.3, 0.25, 0.7, 0.75]))
    fixation_y_max_norm   = float(feat_cfg.get("fixation_y_max_norm", 1.0))
    hardware_blink_pad_ms = float(feat_cfg.get("hardware_blink_pad_ms", 0.0))
    session_fs            = float(session.sfreq)
    calib_err             = float(
        session.calib_summary.get("ave_error_px", float("nan"))
    )

    samples_all = session.samples
    fix_all     = session.fixations
    sacc_all    = session.saccades
    blnk_all    = session.blinks

    rows: list[dict] = []
    for _, probe in probes.iterrows():
        # Skip non-experimental probes (e.g. ``probe-practice``).  The
        # preprocessing companion *_desc-state_probes.tsv intentionally keeps
        # them for QA/completeness, but the analysis state-features table
        # mirrors the evoked aggregation convention of analysing only numeric
        # probe-N entries (those carry distance/trial structure).  This also
        # keeps Stage-3 ``parse_probe_index`` from failing on non-int suffixes.
        probe_id = str(probe["probe_id"])
        suffix = probe_id.split("-", 1)[1] if "-" in probe_id else probe_id
        if not suffix.isdigit():
            continue

        t_lo = float(probe["state_tmin_ms"])
        t_hi = float(probe["state_tmax_ms"])

        # Direct slicing of the raw continuous streams — no dependency on
        # trial_number, no per-trial concatenation.  Inter-trial intervals
        # between SART digits are included by construction.
        if "tSample" in samples_all.columns:
            samp_mask = (samples_all["tSample"] >= t_lo) & (samples_all["tSample"] <= t_hi)
            samples_window = samples_all.loc[samp_mask].reset_index(drop=True)
        else:
            samples_window = pd.DataFrame()

        fixations_window = _overlap_and_clip(fix_all,  t_lo, t_hi)
        saccades_window  = _overlap_and_clip(sacc_all, t_lo, t_hi)
        blinks_window    = _overlap_and_clip(blnk_all, t_lo, t_hi)

        if samples_window.empty:
            # No raw samples covering the probe window (recording started
            # mid-experiment or ended early) — skip the probe rather than
            # emit a row of NaNs that would propagate downstream.
            continue

        # Informational metadata: number of go-trials whose samples touch the
        # state window.  The state-epoch quality criterion is ``tracking_ratio``
        # over the continuous window (computed by extract_trial_features), but
        # downstream stats (Stage 3) still applies a ``n_trials_window`` floor
        # for backward-compat reporting — counting overlapping go-trials keeps
        # that filter meaningful without re-introducing per-trial stitching.
        n_trials_window = 0
        if all(c in samples_window.columns for c in ("trial_number", "trial_label")):
            in_window = samples_window[samples_window["trial_number"] >= 0]
            if not in_window.empty:
                first_label = in_window.groupby("trial_number")["trial_label"].first()
                n_trials_window = int(
                    first_label.astype(str).str.startswith("go/").sum()
                )

        window_trial = TrialData(
            trial_number  = -1,
            samples       = samples_window,
            fixations     = fixations_window,
            saccades      = saccades_window,
            blinks        = blinks_window,
            sfreq         = session.sfreq,
            screen_width  = session.screen_width,
            screen_height = session.screen_height,
        )

        features = extract_trial_features(
            window_trial,
            central_roi           = central_roi,
            fixation_y_max_norm   = fixation_y_max_norm,
            hardware_blink_pad_ms = hardware_blink_pad_ms,
        )

        probe_meta = {
            col: probe[col]
            for col in (
                "probe_id", "probe_index", "onset_ms",
                "state_tmin_ms", "state_tmax_ms",
                "ontask", "probe_response", "confidence", "depth",
            )
            if col in probe.index
        }

        rows.append({
            **probe_meta,
            "n_trials_window":    n_trials_window,
            "window_duration_ms": t_hi - t_lo,
            "recording_fs_hz":    session_fs,
            "calib_ave_error_px": calib_err,
            **features,
        })

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    front = [c for c in (
        "probe_id", "probe_index", "onset_ms",
        "state_tmin_ms", "state_tmax_ms",
        "n_trials_window", "window_duration_ms",
        "ontask", "probe_response", "confidence", "depth",
        "recording_fs_hz", "calib_ave_error_px",
    ) if c in result.columns]
    other = [c for c in result.columns if c not in front]
    return result[front + other].reset_index(drop=True)
