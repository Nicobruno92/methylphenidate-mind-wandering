"""
MNE → pyxations conversion helpers.

Extracts the DataFrames that pyxations.PreProcessing expects from a loaded
MNE Raw gaze object plus the companion events TSV.

Fixation and saccade detection is intentionally NOT performed here.  Detection
is delegated to pyxations' native algorithms (REMoDNaV) inside the preprocessing
pipeline, which operate on the samples DataFrame produced by this module.

Coordinate convention
---------------------
pyxations / REMoDNaV expect gaze coordinates in PIXELS.
The harmonized .fif stores *POG channels (BPOGX/Y, LPOGX/Y, RPOGX/Y) as
normalized fractions [0, 1].  build_samples_df() scales to pixels and adds the
bookkeeping columns (Rate_recorded, Calib_index, Eyes_recorded) required by
REMoDNaV's detect_on_chunk() and run_eye_movement() methods.

Public API
----------
select_gaze_eye               – resolve which eye / channels to use (binocular
                                | min_missing | left | right) — mirrors the
                                pupil pipeline's eye-selection rule
build_samples_df              – tSample (ms), X (px), Y (px), Rate_recorded, …
build_user_messages_df        – from events TSV
build_pyxations_inputs        – convenience wrapper
compute_trial_boundaries      – compute SART trial start / end times from events TSV
compute_probe_state_windows   – derive THOUGHT_PROBE-locked state-epoch windows
tag_events_with_probe_state   – tag samples / fixations / saccades / blinks with
                                the probe whose pre-probe state window they fall in
detect_gaze_blinks_from_validity – validity + coord-dropout blink detection + np.interp
flag_velocity_outliers        – post-blink velocity spike detection + interpolation
"""

from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
import mne


# ---------------------------------------------------------------------------
# Eye selection
# ---------------------------------------------------------------------------

def _count_gaze_missing(
    raw: mne.io.BaseRaw,
    x_ch: str,
    y_ch: str,
    validity_ch: str | None,
) -> tuple[int, int]:
    """
    Count missing samples for one eye.

    A sample is missing if (a) the per-eye validity flag (when present) is
    < 0.5, or (b) either coordinate is outside the normalized screen range
    [0, 1].  Returns (n_missing, n_total).  If either coordinate channel is
    absent from ``raw``, returns (n_total, n_total) so that eye is treated as
    fully missing and never selected over an available eye.
    """
    n_total = raw.n_times
    if x_ch not in raw.ch_names or y_ch not in raw.ch_names:
        return n_total, n_total

    x = raw[x_ch][0][0].astype(float)
    y = raw[y_ch][0][0].astype(float)
    invalid_coord = (x < 0) | (x > 1) | (y < 0) | (y > 1)

    if validity_ch is not None and validity_ch in raw.ch_names:
        v = raw[validity_ch][0][0].astype(float)
        invalid = (v < 0.5) | invalid_coord
    else:
        invalid = invalid_coord

    return int(invalid.sum()), n_total


def select_gaze_eye(
    raw: mne.io.BaseRaw,
    eye_selection_cfg: dict,
) -> tuple[str, str, str, list[str], dict]:
    """
    Resolve which gaze coordinates to feed into the rest of the pipeline.

    The mode is read from ``eye_selection_cfg["mode"]``:

    * ``"binocular"``   — return the GP3 firmware-combined channels (legacy
      default).  Validity downstream uses both LPV and RPV (OR'd).
    * ``"min_missing"`` — count missing samples per eye (validity flag == 0
      OR coordinates outside [0, 1]) and pick the eye with fewer.  Mirrors
      the pupil pipeline's eye-selection rule (Aygun 2024 / project
      preregistration).
    * ``"left"``        — force ``LPOGX/LPOGY`` (validity = LPV).
    * ``"right"``       — force ``RPOGX/RPOGY`` (validity = RPV).

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Preloaded harmonized gaze recording.
    eye_selection_cfg : dict
        ``eye_selection`` block from config.yaml.  Must define ``mode`` and
        per-eye channel sub-blocks.

    Returns
    -------
    selected_eye : str
        ``"binocular"`` / ``"left"`` / ``"right"``.
    x_ch, y_ch : str
        Gaze coordinate channel names to use downstream.
    validity_channels : list[str]
        Per-eye validity channels to OR into the invalid mask used by
        ``detect_gaze_blinks_from_validity``.  Empty list when no validity
        channel is configured for the selected eye.
    stats : dict
        Mirrors the pupil pipeline: ``mode``, ``selected_eye``,
        ``left_n_missing``, ``left_pct_missing``, ``right_n_missing``,
        ``right_pct_missing``, ``total_samples``.  Per-eye fields are
        ``None`` when the corresponding channel is absent.
    """
    mode = eye_selection_cfg["mode"]

    left_cfg     = eye_selection_cfg["left"]
    right_cfg    = eye_selection_cfg["right"]
    binoc_cfg    = eye_selection_cfg["binocular"]

    left_x, left_y = left_cfg["x"], left_cfg["y"]
    right_x, right_y = right_cfg["x"], right_cfg["y"]
    left_validity  = left_cfg.get("validity")
    right_validity = right_cfg.get("validity")

    n_total = raw.n_times
    has_left  = left_x  in raw.ch_names and left_y  in raw.ch_names
    has_right = right_x in raw.ch_names and right_y in raw.ch_names

    # Per-eye missing stats are computed unconditionally so they appear in QA
    # regardless of mode (lets reviewers compare what would have been chosen).
    left_n_missing, _  = _count_gaze_missing(raw, left_x,  left_y,  left_validity)  if has_left  else (None, n_total)
    right_n_missing, _ = _count_gaze_missing(raw, right_x, right_y, right_validity) if has_right else (None, n_total)

    def _pct(n: int | None) -> float | None:
        return None if n is None else round(n / n_total * 100, 2)

    stats = {
        "mode":              mode,
        "total_samples":     n_total,
        "left_n_missing":    left_n_missing,
        "left_pct_missing":  _pct(left_n_missing),
        "right_n_missing":   right_n_missing,
        "right_pct_missing": _pct(right_n_missing),
        "selected_eye":      None,
    }

    if mode == "binocular":
        x_ch, y_ch = binoc_cfg["x"], binoc_cfg["y"]
        if x_ch not in raw.ch_names or y_ch not in raw.ch_names:
            raise ValueError(
                f"eye_selection.mode='binocular' but channels {x_ch}/{y_ch} "
                f"are not present in the recording."
            )
        # Preserve legacy behaviour: OR LPV+RPV when both exist.
        validity_channels = [
            v for v in (left_validity, right_validity)
            if v is not None and v in raw.ch_names
        ]
        stats["selected_eye"] = "binocular"
        return "binocular", x_ch, y_ch, validity_channels, stats

    if mode == "left":
        if not has_left:
            raise ValueError(
                f"eye_selection.mode='left' but channels {left_x}/{left_y} "
                f"are not present in the recording."
            )
        stats["selected_eye"] = "left"
        v = [left_validity] if left_validity in raw.ch_names else []
        return "left", left_x, left_y, v, stats

    if mode == "right":
        if not has_right:
            raise ValueError(
                f"eye_selection.mode='right' but channels {right_x}/{right_y} "
                f"are not present in the recording."
            )
        stats["selected_eye"] = "right"
        v = [right_validity] if right_validity in raw.ch_names else []
        return "right", right_x, right_y, v, stats

    if mode == "min_missing":
        if not has_left and not has_right:
            raise ValueError(
                "eye_selection.mode='min_missing' but neither left nor right "
                "gaze channels are present in the recording."
            )
        if not has_left:
            selected = "right"
        elif not has_right:
            selected = "left"
        else:
            # Tie-break favours left (matches pupil pipeline _select_eye).
            selected = "left" if left_n_missing <= right_n_missing else "right"

        stats["selected_eye"] = selected
        if selected == "left":
            v = [left_validity] if left_validity in raw.ch_names else []
            return "left", left_x, left_y, v, stats
        v = [right_validity] if right_validity in raw.ch_names else []
        return "right", right_x, right_y, v, stats

    raise ValueError(
        f"Unknown eye_selection.mode={mode!r}; expected one of "
        "'binocular', 'min_missing', 'left', 'right'."
    )


# ---------------------------------------------------------------------------
# Samples
# ---------------------------------------------------------------------------

def build_samples_df(
    raw: mne.io.BaseRaw,
    gaze_x_ch: str = "BPOGX",
    gaze_y_ch: str = "BPOGY",
    screen_width: int = 1920,
    screen_height: int = 1080,
    calib_index: int = 0,
) -> pd.DataFrame:
    """
    Build the pyxations *samples* DataFrame from MNE Raw gaze data.

    The Gazepoint stores BPOGX / BPOGY as normalized [0, 1] fractions.
    This function scales them to pixel coordinates as required by REMoDNaV.

    Samples where either coordinate is <= 0 (tracking lost / blink) or
    outside [0, 1] before pixel scaling are kept in the DataFrame as-is —
    pyxations' bad_samples() will flag them after detection.

    The returned DataFrame includes the bookkeeping columns that REMoDNaV's
    internal methods (detect_on_chunk) expect:
        Rate_recorded, Calib_index, Eyes_recorded, line_number

    Parameters
    ----------
    raw : mne.io.BaseRaw (preloaded)
    gaze_x_ch, gaze_y_ch : str
        Channel names for binocular gaze X and Y (normalized 0–1).
    screen_width, screen_height : int
        Pixel dimensions of the stimulus display.
    calib_index : int
        Index of the calibration used for this session (default 0).

    Returns
    -------
    pd.DataFrame with columns:
        tSample (ms), X (px), Y (px),
        Rate_recorded (Hz), Calib_index, Eyes_recorded, line_number
    """
    sfreq = raw.info["sfreq"]
    times_ms = raw.times * 1000.0  # seconds → milliseconds

    x_norm = raw[gaze_x_ch][0][0].copy()
    y_norm = raw[gaze_y_ch][0][0].copy()

    # Scale to pixels — invalid samples remain as extreme values;
    # bad_samples() in pyxations will mark them after detection.
    x_px = x_norm * screen_width
    y_px = y_norm * screen_height

    df = pd.DataFrame({
        "tSample":       times_ms,
        "X":             x_px,
        "Y":             y_px,
        "Rate_recorded": sfreq,
        "Calib_index":   calib_index,
        "Eyes_recorded": "Best",     # Gazepoint outputs binocular best-eye estimate
        "line_number":   np.arange(len(times_ms)),
    })
    return df


# ---------------------------------------------------------------------------
# User messages  (events TSV → pyxations format)
# ---------------------------------------------------------------------------

def build_user_messages_df(events_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert a BIDS events TSV DataFrame to the pyxations user_messages format.

    pyxations.PreProcessing expects: columns 'timestamp' (ms) and 'message' (str).

    Parameters
    ----------
    events_df : pd.DataFrame — output of io_helpers.load_events_tsv()

    Returns
    -------
    pd.DataFrame with columns: timestamp (ms), message (str)
    """
    return pd.DataFrame({
        "timestamp": (events_df["onset"] * 1000.0).astype(int),
        "message":   events_df["trial_type"].astype(str),
    }).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Trial boundary computation
# ---------------------------------------------------------------------------

def compute_trial_boundaries(
    events_df: pd.DataFrame,
    trial_prefixes: tuple[str, ...] = ("go/", "nogo/"),
    end_event_patterns: tuple[str, ...] = ("^go/", "^nogo/", "^THOUGHT_PROBE"),
    max_trial_duration_ms: float = 3000.0,
) -> tuple[list[int], list[int], list[str]]:
    """
    Compute SART trial start / end timestamps and labels from the events TSV.

    Each SART trial starts at a go/nogo digit onset and ends at the onset of
    the next event (next digit or thought probe), minus 1 ms.  If no next event
    exists within max_trial_duration_ms the trial ends at onset + max_duration.

    This produces non-overlapping, contiguous trial windows suitable for
    pyxations' split_all_into_trials().

    Parameters
    ----------
    events_df : pd.DataFrame
        Output of io_helpers.load_events_tsv().
    trial_prefixes : tuple[str]
        Substrings identifying trial-onset events.
    end_event_patterns : tuple[str]
        Regex patterns identifying valid trial-end boundaries.
    max_trial_duration_ms : float
        Maximum trial duration used when no subsequent event is found.

    Returns
    -------
    start_times_ms : list[int]
    end_times_ms   : list[int]
    labels         : list[str]  (full trial_type string per trial)
    """
    trial_pat = "|".join(f"^{p}" for p in trial_prefixes)
    end_pat   = "|".join(end_event_patterns)

    trial_mask = events_df["trial_type"].str.contains(trial_pat, regex=True, na=False)
    trials = events_df[trial_mask].sort_values("onset").reset_index(drop=True)

    end_mask = events_df["trial_type"].str.contains(end_pat, regex=True, na=False)
    end_events = (events_df[end_mask]["onset"] * 1000.0).sort_values().values  # ms

    start_times_ms: list[int] = []
    end_times_ms:   list[int] = []
    labels:         list[str] = []

    for _, row in trials.iterrows():
        t_start_ms = int(row["onset"] * 1000.0)

        # Find first end-event strictly after this trial's onset
        later = end_events[end_events > t_start_ms + 1]
        if len(later) > 0 and (later[0] - t_start_ms) <= max_trial_duration_ms:
            t_end_ms = int(later[0]) - 1   # 1 ms before next event
        else:
            t_end_ms = t_start_ms + int(max_trial_duration_ms)

        start_times_ms.append(t_start_ms)
        end_times_ms.append(t_end_ms)
        labels.append(str(row["trial_type"]))

    return start_times_ms, end_times_ms, labels


# ---------------------------------------------------------------------------
# State-epoch (THOUGHT_PROBE-locked) window computation
# ---------------------------------------------------------------------------

def _parse_thought_probe_label(label: str) -> dict:
    """
    Parse a THOUGHT_PROBE event label into structured probe metadata.

    Example input::

        "THOUGHT_PROBE/probe-0/ONTASK/on-task/completely confident/"
        "completely immersed/confidence5/depth5"

    Returns
    -------
    dict with keys (None when absent):
        probe_id        : "probe-N"
        ontask          : "ONTASK" or "OFFTASK"
        probe_response  : 7-level mental state (e.g. "on-task", "about-task",
                          "distracted", "deliberate", "spontaneous", "blank",
                          "asleep") — primary categorical variable per CLAUDE.md §3
        confidence      : int (from "confidence4" token)
        depth           : int (from "depth3" token)
    """
    parts = label.split("/")
    rec: dict = {
        "probe_id":       None,
        "ontask":         None,
        "probe_response": None,
        "confidence":     None,
        "depth":          None,
    }
    if len(parts) > 1 and parts[1].startswith("probe-"):
        rec["probe_id"] = parts[1]
    if len(parts) > 2:
        rec["ontask"] = parts[2]
    if len(parts) > 3:
        rec["probe_response"] = parts[3]
    for part in parts:
        if (m := re.match(r"confidence(\d+)", part)):
            rec["confidence"] = int(m.group(1))
        if (m := re.match(r"depth(\d+)", part)):
            rec["depth"] = int(m.group(1))
    return rec


def compute_probe_state_windows(
    events_df: pd.DataFrame,
    label_prefix: str = "THOUGHT_PROBE",
    state_window_s: float = 12.0,
    session_start_ms: float = 0.0,
) -> pd.DataFrame:
    """
    Build the state-epoch table — one row per THOUGHT_PROBE.

    Each row defines a continuous pre-probe analysis window
    ``[onset_ms − state_window_s · 1000, onset_ms]`` that is locked to the
    THOUGHT_PROBE marker on the *raw* timeline.  This is the canonical state
    epoch used by the markers pipeline; it is independent of go/nogo trial
    segmentation and includes inter-trial intervals and any pre-trial gaze
    that fall inside the window.

    Parameters
    ----------
    events_df : pd.DataFrame
        BIDS events table from io_helpers.load_events_tsv (columns ``onset``
        in seconds, ``duration``, ``trial_type``).
    label_prefix : str
        Substring at the start of trial_type that marks a probe onset.
    state_window_s : float
        State-epoch duration in seconds (preregistered: 12.0 s).
    session_start_ms : float
        Session t0 in ms — used to derive seconds-relative timing columns
        suitable for a BIDS events.tsv (``onset_s``, ``state_tmin_s``,
        ``state_tmax_s``).  Pass ``samples_df['tSample'].min()``.

    Returns
    -------
    pd.DataFrame with columns:
        probe_id, probe_index,
        onset_ms, state_tmin_ms, state_tmax_ms,
        onset_s, state_tmin_s, state_tmax_s,
        ontask, probe_response, confidence, depth, trial_type

    Notes
    -----
    The ``_ms`` columns are absolute session timestamps (compatible with
    ``samples_df['tSample']``).  The ``_s`` columns are session-relative
    seconds (``BIDS-onset = (t_ms − session_start_ms) / 1000``).
    """
    mask = events_df["trial_type"].str.startswith(label_prefix, na=False)
    probes = events_df[mask].sort_values("onset").reset_index(drop=True)

    rows: list[dict] = []
    for i, row in probes.iterrows():
        onset_ms      = int(row["onset"] * 1000.0)
        state_tmin_ms = onset_ms - int(state_window_s * 1000.0)
        state_tmax_ms = onset_ms

        meta  = _parse_thought_probe_label(str(row["trial_type"]))
        probe_id = meta["probe_id"] or f"probe-{i}"

        rows.append({
            "probe_id":       probe_id,
            "probe_index":    int(i),
            "onset_ms":       onset_ms,
            "state_tmin_ms":  state_tmin_ms,
            "state_tmax_ms":  state_tmax_ms,
            "onset_s":        round((onset_ms      - session_start_ms) / 1000.0, 4),
            "state_tmin_s":   round((state_tmin_ms - session_start_ms) / 1000.0, 4),
            "state_tmax_s":   round((state_tmax_ms - session_start_ms) / 1000.0, 4),
            "ontask":         meta["ontask"],
            "probe_response": meta["probe_response"],
            "confidence":     meta["confidence"],
            "depth":          meta["depth"],
            "trial_type":     str(row["trial_type"]),
        })

    return pd.DataFrame(rows)


def tag_events_with_probe_state(
    df: pd.DataFrame,
    probes_df: pd.DataFrame,
    time_col: str | tuple[str, str] = "tSample",
) -> pd.Series:
    """
    Return a ``probe_state_id`` Series tagging rows that fall inside any
    pre-probe state window.

    Parameters
    ----------
    df : pd.DataFrame
        Either a samples table (one timestamp per row, time_col is a single
        column name like ``"tSample"``) or an events table with a
        ``[tStart, tEnd]`` interval (``time_col=("tStart", "tEnd")``).  In the
        interval case, a row is tagged when the interval *overlaps* a state
        window.
    probes_df : pd.DataFrame
        Output of ``compute_probe_state_windows``; must have columns
        ``probe_id``, ``state_tmin_ms``, ``state_tmax_ms``.
    time_col : str | (str, str)
        See above.

    Returns
    -------
    pd.Series of object dtype, same index as ``df``.  Values are the matching
    ``probe_id`` string or ``None`` when the row is outside every window.

    Notes
    -----
    State windows are non-overlapping in practice (probes are >12 s apart in
    the SART), but if a row matched multiple windows the *latest* probe wins
    — the conventional "next probe" assignment used by the evoked path's
    ``distance`` field.  Rows with NaN timestamps stay ``None``.
    """
    out = pd.Series([None] * len(df), index=df.index, dtype=object)
    if probes_df.empty or df.empty:
        return out

    if isinstance(time_col, tuple):
        if not all(c in df.columns for c in time_col):
            return out
        ts = df[time_col[0]].values.astype(float)
        te = df[time_col[1]].values.astype(float)
        for _, p in probes_df.iterrows():
            overlap = (te >= float(p["state_tmin_ms"])) & (ts <= float(p["state_tmax_ms"]))
            out.loc[df.index[overlap]] = p["probe_id"]
    else:
        if time_col not in df.columns:
            return out
        t = df[time_col].values.astype(float)
        for _, p in probes_df.iterrows():
            inside = (t >= float(p["state_tmin_ms"])) & (t <= float(p["state_tmax_ms"]))
            out.loc[df.index[inside]] = p["probe_id"]

    return out


# ---------------------------------------------------------------------------
# Step 1: Blink detection (LPV/RPV + coord dropout) + linear interpolation
# ---------------------------------------------------------------------------

def detect_gaze_blinks_from_validity(
    raw: mne.io.BaseRaw,
    samples_df: pd.DataFrame,
    gaze_x_ch: str = "BPOGX",
    gaze_y_ch: str = "BPOGY",
    screen_width: int = 1920,
    screen_height: int = 1080,
    min_duration_ms: float = 33.0,
    merge_gap_ms: float = 75.0,
    max_blink_ms: float = 800.0,
    pad_ms: float = 0.0,
    max_anchor_distance_ms: float = 300.0,
    x_col: str = "X",
    y_col: str = "Y",
    validity_channels: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Detect blinks and tracking-loss windows from validity flags + coord dropout.

    Invalid runs are split by duration into two distinct phenomena:
      * Blinks (min_duration_ms ≤ duration ≤ max_blink_ms) — interpolated
        linearly so REMoDNaV sees continuous signal.
      * Tracking loss (duration > max_blink_ms) — X/Y are set to NaN so the
        downstream segmented REMoDNaV call skips those windows entirely
        (rather than seeing garbage out-of-screen coordinates).

    This split is what lets the segmented REMoDNaV pass produce realistic
    fixation/saccade counts: previously, long tracking-loss runs were silently
    dropped from the blink table while their original out-of-bounds coordinates
    (e.g. Y = −56 000 px) leaked into the samples DataFrame and corrupted
    REMoDNaV's velocity-based detection across the whole session.

    Primary detection: per-eye Gazepoint validity channels passed via
    ``validity_channels`` (e.g. ["LPV"], ["RPV"], or ["LPV", "RPV"] for
    binocular).  Channels are OR'd together: the sample is invalid if ANY
    of them is < 0.5.
    Secondary detection: coordinate dropout (gaze X/Y outside [0,1]).
    Both masks are ORed — the GP3 can report validity=1 while outputting
    out-of-range coordinates, leaving those samples un-interpolated
    without the secondary check.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Preloaded harmonized gaze recording.
    samples_df : pd.DataFrame
        Output of build_pyxations_inputs()["samples"]; has X, Y in pixels.
    gaze_x_ch, gaze_y_ch : str
        Normalized gaze coordinate channels (expected range [0, 1]).
    screen_width, screen_height : int
        Screen pixel dimensions used for coordinate scaling.
    min_duration_ms : float
        Discard invalid runs shorter than this (ms) — pure noise.
    merge_gap_ms : float
        Merge invalid runs separated by less than this gap (ms).
    max_blink_ms : float
        Boundary between "blink" (interpolated) and "tracking loss" (NaN).
    pad_ms : float
        Extend each detected blink window on both sides by this amount (ms)
        to capture partial-eyelid-occlusion samples (Gazepoint GP3 outputs
        valid-range but bottom-biased gaze coordinates at blink onset/offset).
        Set to 0 to disable.  Passed from config blink.pad_ms.
    max_anchor_distance_ms : float
        Maximum allowed distance (ms) between the bracketing valid anchors of
        a blink window.  Blinks whose left/right anchors are farther apart
        than this value (typically because the blink touches tracking loss)
        are promoted to tracking loss — X / Y are set to NaN rather than
        filled with an unreliable linear interpolation.
    validity_channels : list[str] or None
        Per-eye Gazepoint validity channels OR'd into the invalid mask.
        ``["LPV", "RPV"]`` reproduces the legacy binocular behaviour;
        ``["LPV"]`` or ``["RPV"]`` is the per-eye mode used when
        ``eye_selection.mode != "binocular"``.  ``None`` is treated as
        ``["LPV", "RPV"]`` for backward compatibility with callers that
        haven't been updated.

    Returns
    -------
    blinks_df : pd.DataFrame
        Detected blink events with columns tStart, tEnd, duration (ms).
        Windows are padded by pad_ms on both sides when pad_ms > 0.
    tracking_loss_df : pd.DataFrame
        Long invalid windows with columns tStart, tEnd, duration (ms).
        Same units / convention as blinks_df.  Samples falling inside these
        windows have X / Y set to NaN in the returned samples_df, and the
        downstream pipeline marks them with bad=True after pp.bad_samples().
    samples_df : pd.DataFrame
        Updated copy with blink flag, X_raw / Y_raw backups, and
        linearly interpolated X / Y columns over blink windows.
        X / Y are NaN inside tracking_loss_df windows.
    """
    _EMPTY = pd.DataFrame(columns=["tStart", "tEnd", "duration"])
    sfreq    = raw.info["sfreq"]
    times_ms = raw.times * 1000.0
    n_raw    = len(times_ms)
    dt_ms    = 1000.0 / sfreq          # one sample in ms

    def _empty_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        out = samples_df.copy()
        out["X_raw"] = out[x_col].values.astype(float)
        out["Y_raw"] = out[y_col].values.astype(float)
        out["blink"] = False
        return _EMPTY, _EMPTY.copy(), out

    # ------------------------------------------------------------------
    # Step 1 — Build binary invalid mask (validity flags + coord dropout).
    #
    # Primary: per-eye Gazepoint validity channels (1 = tracked, 0 = lost),
    # provided via ``validity_channels`` and OR'd together.
    # Secondary: coordinate dropout — gaze X/Y outside [0, 1].
    #
    # Both sources are ORed because the GP3 exhibits a hardware
    # inconsistency: it can output validity=1 while gaze coordinates are
    # wildly out of range (e.g. −156 normalised units).  Using validity
    # alone leaves those samples undetected and un-interpolated, appearing
    # as orange dots and flat bars in the QA plots.
    # ------------------------------------------------------------------
    if gaze_x_ch not in raw.ch_names or gaze_y_ch not in raw.ch_names:
        return _empty_outputs()

    # Backward-compat default: when callers don't specify validity_channels,
    # reproduce the legacy LPV+RPV binocular behaviour.
    if validity_channels is None:
        validity_channels = ["LPV", "RPV"]

    x_n = raw[gaze_x_ch][0][0].astype(float)
    y_n = raw[gaze_y_ch][0][0].astype(float)
    # Out-of-bounds coords are obviously invalid.
    # The (X == 0 AND Y == 0) pattern is a Gazepoint GP3 firmware placeholder
    # the device emits when it has no usable gaze estimate even though every
    # validity flag (BPOGV / LPOGV / RPOGV / LPV / RPV) reads 1.  Without
    # this guard, ~5–16% of samples in 10 of the 73 sartvisual sessions
    # bleed into REMoDNaV as spurious fixations at the screen origin and
    # bias gaze_x_mean / gaze_y_mean / scan_path_length downward.  Real
    # gaze never lands exactly on (0.0, 0.0) in floating-point precision,
    # so the AND condition is safe (a real saccade to the left edge keeps
    # Y far from zero, and vice versa).
    invalid_coord = (
        (x_n < 0) | (x_n > 1) | (y_n < 0) | (y_n > 1)
        | ((x_n == 0.0) & (y_n == 0.0))
    )

    present_validity = [v for v in validity_channels if v in raw.ch_names]
    if present_validity:
        invalid = invalid_coord.copy()
        for v_ch in present_validity:
            invalid |= raw[v_ch][0][0].astype(float) < 0.5
    else:
        invalid = invalid_coord

    # ------------------------------------------------------------------
    # Step 2 — Find contiguous invalid runs, then merge and filter.
    #
    # Using np.diff on the boolean array to locate transition edges gives
    # exact onset/offset sample indices using only numpy primitives
    # internals.  This guarantees that every run of consecutive invalid
    # samples is captured regardless of duration.
    # ------------------------------------------------------------------
    # Pad with False so that runs touching the recording edges are handled
    padded  = np.concatenate(([False], invalid, [False]))
    changes = np.diff(padded.astype(np.int8))
    onsets  = np.where(changes ==  1)[0]   # first invalid sample of each run
    offsets = np.where(changes == -1)[0]   # first valid sample after each run

    t_start_raw = times_ms[onsets]
    t_end_raw   = times_ms[np.minimum(offsets - 1, n_raw - 1)]  # last invalid sample

    if len(t_start_raw) == 0:
        return _empty_outputs()

    # --- merge runs closer than merge_gap_ms ---
    m_starts = [t_start_raw[0]]
    m_ends   = [t_end_raw[0]]
    for s, e in zip(t_start_raw[1:], t_end_raw[1:]):
        if s - m_ends[-1] <= merge_gap_ms:
            m_ends[-1] = e            # extend the current interval
        else:
            m_starts.append(s)
            m_ends.append(e)
    m_starts = np.array(m_starts)
    m_ends   = np.array(m_ends)
    durations = m_ends - m_starts

    # --- partition by duration ---
    #   noise        : duration < min_duration_ms   → discarded entirely
    #   blink        : min_duration_ms ≤ d ≤ max    → interpolated below
    #   tracking loss: duration > max_blink_ms      → X/Y → NaN (handled
    #                                                  by segmented REMoDNaV)
    is_noise = durations < min_duration_ms
    is_blink = (durations >= min_duration_ms) & (durations <= max_blink_ms)
    is_loss  = durations > max_blink_ms

    blink_starts, blink_ends, blink_durs = (
        m_starts[is_blink], m_ends[is_blink], durations[is_blink]
    )
    loss_starts,  loss_ends,  loss_durs  = (
        m_starts[is_loss],  m_ends[is_loss],  durations[is_loss]
    )

    print(
        f"  [blink] raw runs={len(t_start_raw)}  merged={len(durations)}  "
        f"noise(<{min_duration_ms:.0f}ms)={int(is_noise.sum())}  "
        f"blinks={len(blink_starts)}  "
        f"tracking_loss(>{max_blink_ms:.0f}ms)={len(loss_starts)}"
    )

    bdf = pd.DataFrame({
        "tStart":   blink_starts,
        "tEnd":     blink_ends,
        "duration": blink_durs,
    })
    loss_df = pd.DataFrame({
        "tStart":   loss_starts,
        "tEnd":     loss_ends,
        "duration": loss_durs,
    })

    # ------------------------------------------------------------------
    # Step 3 — Extend blink windows by pad_ms on both sides.
    #
    # The Gazepoint GP3 outputs valid-range but bottom-biased coordinates
    # at blink onset/offset (partial eyelid occlusion).  Padding captures
    # these artefactual samples before they can act as np.interp anchors.
    # Tracking-loss windows are NOT padded — they are masked out entirely
    # rather than interpolated, so boundary samples don't bias anything.
    # ------------------------------------------------------------------
    if pad_ms > 0.0 and not bdf.empty:
        bdf = bdf.copy()
        bdf["tStart"] = (bdf["tStart"] - pad_ms).clip(
            lower=float(times_ms[0])
        )
        bdf["tEnd"] = (bdf["tEnd"] + pad_ms).clip(
            upper=float(times_ms[-1])
        )
        bdf["duration"] = bdf["tEnd"] - bdf["tStart"]

    # ------------------------------------------------------------------
    # Step 4 — Linear interpolation of gaze X / Y over blink windows.
    #
    # Anchor mask: samples where the eye is reliably tracked (validity = 1
    # AND coordinates in [0,1]).  Using ~invalid (not ~seg) is critical:
    # ~seg would include OTHER blink and tracking-loss windows whose raw
    # coordinates are garbage, and np.interp would then draw lines toward
    # those garbage values.
    #
    # Anchor-distance guard (max_anchor_distance_ms): when the bracketing
    # valid anchors around a blink window are farther apart than this
    # threshold, the linear fill is unreliable (typically because the blink
    # is adjacent to tracking loss or to a much larger invalid run that
    # was merged in).  Those blinks are promoted to tracking loss — X / Y
    # are set to NaN for their window and the event is moved from bdf to
    # loss_df.  This preserves feature cleanliness in line with the
    # project's "mark and leave it" rule for unreliable windows.
    # ------------------------------------------------------------------
    x_norm  = raw[gaze_x_ch][0][0].astype(float)
    y_norm  = raw[gaze_y_ch][0][0].astype(float)
    x_interp = x_norm.copy()
    y_interp = y_norm.copy()
    valid_global = ~invalid   # validity=1 (per selected eye) AND coord in [0,1]×[0,1]
    valid_idx = np.where(valid_global)[0]

    keep_blink: list[bool] = []
    promoted_count = 0
    for _, bk in bdf.iterrows():
        seg = (times_ms >= bk["tStart"]) & (times_ms <= bk["tEnd"])
        if not seg.any():
            keep_blink.append(False)
            continue
        seg_idx = np.where(seg)[0]
        # Nearest valid anchor strictly before / after the blink window.
        left_anchors  = valid_idx[valid_idx <  seg_idx[0]]
        right_anchors = valid_idx[valid_idx >  seg_idx[-1]]
        if len(left_anchors) == 0 or len(right_anchors) == 0:
            # No valid anchor on one side — cannot interpolate reliably.
            keep_blink.append(False)
            promoted_count += 1
            continue
        gap_ms = times_ms[right_anchors[0]] - times_ms[left_anchors[-1]]
        if gap_ms > max_anchor_distance_ms:
            keep_blink.append(False)
            promoted_count += 1
            continue
        anchor = valid_global & ~seg
        if anchor.sum() < 2:
            keep_blink.append(False)
            promoted_count += 1
            continue
        x_interp[seg] = np.interp(times_ms[seg], times_ms[anchor], x_norm[anchor])
        y_interp[seg] = np.interp(times_ms[seg], times_ms[anchor], y_norm[anchor])
        keep_blink.append(True)

    # Move rejected blinks into loss_df (treated as tracking loss going forward).
    if promoted_count > 0:
        keep_arr = np.asarray(keep_blink, dtype=bool)
        rejected = bdf.loc[~keep_arr, ["tStart", "tEnd", "duration"]].copy()
        loss_df = pd.concat([loss_df, rejected], ignore_index=True)
        bdf = bdf.loc[keep_arr].reset_index(drop=True)
        print(
            f"  [blink] promoted {promoted_count} blink(s) to tracking_loss "
            f"(anchor gap > {max_anchor_distance_ms:.0f} ms)"
        )

    # ------------------------------------------------------------------
    # Step 5 — Build blink + tracking-loss masks aligned to samples_df.
    #
    # blink_mask : per-sample boolean for the (interpolated) blink windows.
    # loss_mask  : per-sample boolean for the (NOT interpolated) tracking-
    #              loss windows.  Coordinates inside loss_mask are forced
    #              to NaN below so REMoDNaV's segmented runner skips them.
    # ------------------------------------------------------------------
    t_ms_df    = samples_df["tSample"].values
    blink_mask = np.zeros(len(t_ms_df), dtype=bool)
    for _, bk in bdf.iterrows():
        blink_mask |= (t_ms_df >= bk["tStart"]) & (t_ms_df <= bk["tEnd"])
    loss_mask = np.zeros(len(t_ms_df), dtype=bool)
    for _, lk in loss_df.iterrows():
        loss_mask |= (t_ms_df >= lk["tStart"]) & (t_ms_df <= lk["tEnd"])

    out = samples_df.copy()
    out["X_raw"] = out[x_col].values.astype(float)
    out["Y_raw"] = out[y_col].values.astype(float)
    x_px = x_interp * screen_width
    y_px = y_interp * screen_height
    if loss_mask.any():
        x_px[loss_mask] = np.nan
        y_px[loss_mask] = np.nan
    out[x_col] = x_px
    out[y_col] = y_px
    out["blink"]         = blink_mask
    out["tracking_loss"] = loss_mask

    return bdf, loss_df, out


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def build_pyxations_inputs(
    raw: mne.io.BaseRaw,
    events_df: pd.DataFrame,
    screen_width: int = 1920,
    screen_height: int = 1080,
    gaze_x_ch: str = "BPOGX",
    gaze_y_ch: str = "BPOGY",
    calib_index: int = 0,
) -> dict[str, Any]:
    """
    Build the DataFrames needed to instantiate pyxations.PreProcessing.

    Blink detection and interpolation are NOT performed here — they are
    handled by detect_gaze_blinks_from_validity() downstream, which uses
    the per-eye Gazepoint validity flags (LPV / RPV) plus coordinate
    dropout.  This is independent of the pupil pipeline (which detects
    blinks via pupil-derivative thresholds in pupil/preprocessing/).

    Returns
    -------
    dict with keys: samples (raw, uninterpolated), user_messages
    """
    return {
        "samples": build_samples_df(
            raw,
            gaze_x_ch=gaze_x_ch,
            gaze_y_ch=gaze_y_ch,
            screen_width=screen_width,
            screen_height=screen_height,
            calib_index=calib_index,
        ),
        "user_messages": build_user_messages_df(events_df),
    }


# ---------------------------------------------------------------------------
# Velocity-based outlier detection
# ---------------------------------------------------------------------------

def flag_velocity_outliers(
    samples_df: pd.DataFrame,
    sfreq: float,
    screen_width: int,
    screen_height: int,
    screen_width_cm: float,
    screen_distance_cm: float,
    max_velocity_deg_s: float = 1000.0,
    min_duration_ms: float = 0.0,
    merge_gap_ms: float = 25.0,
    pad_ms: float = 8.0,
    median_window: int = 1,
    min_run_length: int = 1,
    x_col: str = "X",
    y_col: str = "Y",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Detect and interpolate over samples whose instantaneous gaze velocity
    exceeds a physiological threshold.

    Called after blink interpolation (Step 1) and before REMoDNaV (Step 2).
    The GP3 can produce within-bounds but erratic coordinates during tracking
    instability that coordinate-dropout detection misses.  These samples are
    indistinguishable from real saccades by bounds checking, but their
    instantaneous velocity is physically impossible (> max_velocity_deg_s).

    The flagged windows are:
      - Recorded in ``samples_df["velocity_outlier"]`` (bool column).
      - Interpolated over in X/Y so REMoDNaV receives a clean signal.
      - Returned as a DataFrame analogous to blinks_df for downstream
        blink-overlap filtering.

    Parameters
    ----------
    samples_df : pd.DataFrame
        Blink-interpolated samples (output of detect_gaze_blinks_from_validity).
        Must have columns: tSample, X (or x_col), Y (or y_col), blink.
    sfreq : float
        Recording sample rate in Hz.
    screen_width : int
        Screen width in pixels.
    screen_height : int
        Screen height in pixels (unused in velocity calc, kept for symmetry).
    screen_width_cm : float
        Physical screen width in centimetres (used to convert px → deg).
    screen_distance_cm : float
        Participant-to-screen distance in centimetres.
    max_velocity_deg_s : float
        Euclidean gaze velocity threshold in deg/s.  Samples whose single-frame
        velocity exceeds this value are flagged.  Default 1000 deg/s is above
        the fastest realistic human saccade (~700 deg/s) but well below typical
        tracker-noise spikes.
    min_duration_ms : float
        Minimum contiguous flagged cluster to retain (ms).  0 = keep all,
        including single-sample spikes.
    merge_gap_ms : float
        Merge neighbouring clusters separated by less than this gap (ms).
    pad_ms : float
        Extend each cluster on both sides (ms) to capture boundary samples.
    median_window : int
        Window (odd, in samples) for a running median applied to the velocity
        trace before thresholding (audit B3).  ``1`` disables smoothing; ``3``
        smooths isolated single-sample spikes produced by tracker noise so
        they do not trigger spurious outlier events.  Blink samples are
        zeroed out before and after the median, so the smoother never pulls
        signal across blink boundaries.
    min_run_length : int
        Minimum number of consecutive flagged samples required to register an
        outlier event.  ``1`` keeps isolated spikes; ``2`` drops single-
        sample flags after smoothing (audit B3).
    x_col, y_col : str
        Column names for the gaze X and Y coordinates in samples_df.

    Returns
    -------
    velocity_outliers_df : pd.DataFrame
        Table of detected windows with columns tStart, tEnd, duration (ms).
        Empty DataFrame if no outliers found.
    updated_samples_df : pd.DataFrame
        Copy of samples_df with X/Y interpolated over outlier windows and a
        new boolean column ``velocity_outlier``.
    """
    _EMPTY = pd.DataFrame(columns=["tStart", "tEnd", "duration"])

    # Pixel-per-degree from screen geometry (horizontal axis used for scaling)
    px_per_deg = screen_width / (
        2.0 * np.degrees(np.arctan(screen_width_cm / (2.0 * screen_distance_cm)))
    )

    t_ms      = samples_df["tSample"].values
    x_px      = samples_df[x_col].values.astype(float)
    y_px      = samples_df[y_col].values.astype(float)
    blink_mask = (
        samples_df["blink"].values.astype(bool)
        if "blink" in samples_df.columns
        else np.zeros(len(t_ms), dtype=bool)
    )

    # Instantaneous Euclidean velocity per sample (deg/s).
    # dx[i] = x[i] - x[i-1]; first sample gets dx=0 (undefined, never flagged).
    dx_px = np.diff(x_px, prepend=x_px[0])
    dy_px = np.diff(y_px, prepend=y_px[0])
    vel_deg_s = np.sqrt(dx_px ** 2 + dy_px ** 2) * sfreq / px_per_deg

    # Blink-window velocities are meaningless (signal was interpolated there);
    # zero them out so they never trigger a false positive.
    vel_deg_s[blink_mask] = 0.0

    # Optional running-median smoother on the velocity trace (audit B3).
    # Suppresses isolated single-sample tracker-noise spikes that inflate the
    # outlier count without affecting sustained high-velocity periods.  Blink
    # samples are set back to 0 after smoothing so the median does not leak
    # real high velocities from the neighbourhood into a blink window.
    if median_window and median_window > 1:
        if median_window % 2 == 0:
            raise ValueError(
                f"median_window must be odd (got {median_window})."
            )
        from scipy.ndimage import median_filter
        vel_deg_s = median_filter(vel_deg_s, size=int(median_window),
                                   mode="nearest")
        vel_deg_s[blink_mask] = 0.0

    flagged = vel_deg_s > max_velocity_deg_s

    # Drop runs shorter than min_run_length (audit B3: default 2 after
    # smoothing so isolated spikes don't register as events).
    if min_run_length and min_run_length > 1 and flagged.any():
        run_pad  = np.concatenate(([False], flagged, [False]))
        run_diff = np.diff(run_pad.astype(np.int8))
        run_on   = np.where(run_diff ==  1)[0]
        run_off  = np.where(run_diff == -1)[0]
        for s, e in zip(run_on, run_off):
            if (e - s) < min_run_length:
                flagged[s:e] = False

    if not flagged.any():
        out = samples_df.copy()
        out["velocity_outlier"] = False
        return _EMPTY, out

    # --- Group consecutive flagged samples into contiguous events ---
    padded  = np.concatenate(([False], flagged, [False]))
    changes = np.diff(padded.astype(np.int8))
    onsets  = np.where(changes ==  1)[0]   # first flagged sample
    offsets = np.where(changes == -1)[0]   # first clean sample after cluster

    t_start_raw = t_ms[onsets]
    t_end_raw   = t_ms[np.minimum(offsets - 1, len(t_ms) - 1)]

    raw_events = pd.DataFrame({
        "tStart":   t_start_raw,
        "tEnd":     t_end_raw,
        "duration": t_end_raw - t_start_raw,
    })

    if min_duration_ms > 0:
        raw_events = raw_events[
            raw_events["duration"] >= min_duration_ms
        ].reset_index(drop=True)

    if raw_events.empty:
        out = samples_df.copy()
        out["velocity_outlier"] = False
        return _EMPTY, out

    # --- Merge neighbouring events within merge_gap_ms ---
    if merge_gap_ms > 0 and len(raw_events) > 1:
        merged_starts = [float(raw_events["tStart"].iloc[0])]
        merged_ends   = [float(raw_events["tEnd"].iloc[0])]
        for i in range(1, len(raw_events)):
            gap = raw_events["tStart"].iloc[i] - merged_ends[-1]
            if gap <= merge_gap_ms:
                merged_ends[-1] = float(raw_events["tEnd"].iloc[i])
            else:
                merged_starts.append(float(raw_events["tStart"].iloc[i]))
                merged_ends.append(float(raw_events["tEnd"].iloc[i]))
        vdf = pd.DataFrame({
            "tStart":   merged_starts,
            "tEnd":     merged_ends,
            "duration": [e - s for s, e in zip(merged_starts, merged_ends)],
        })
    else:
        vdf = raw_events.copy()

    # --- Pad each event window ---
    if pad_ms > 0:
        vdf = vdf.copy()
        vdf["tStart"]   = (vdf["tStart"] - pad_ms).clip(lower=float(t_ms[0]))
        vdf["tEnd"]     = (vdf["tEnd"]   + pad_ms).clip(upper=float(t_ms[-1]))
        vdf["duration"] = vdf["tEnd"] - vdf["tStart"]

    # --- Build per-sample mask aligned to samples_df ---
    vel_mask = np.zeros(len(t_ms), dtype=bool)
    for _, ev in vdf.iterrows():
        vel_mask |= (t_ms >= ev["tStart"]) & (t_ms <= ev["tEnd"])

    # --- Interpolate X/Y over velocity-outlier windows ---
    # Anchor: samples that are reliably clean — not in a blink window, not a
    # velocity outlier, and with coordinates within screen bounds.
    # The third condition is necessary because brief out-of-bounds spikes below
    # min_duration_ms are not merged into the blink mask but still carry garbage
    # coordinate values; if used as anchors they would pull np.interp toward
    # those values.
    in_bounds = (
        (x_px >= 0) & (x_px <= screen_width) &
        (y_px >= 0) & (y_px <= screen_height)
    )
    valid_anchor = ~blink_mask & ~vel_mask & in_bounds
    x_interp = x_px.copy()
    y_interp = y_px.copy()

    for _, ev in vdf.iterrows():
        seg    = (t_ms >= ev["tStart"]) & (t_ms <= ev["tEnd"])
        anchor = valid_anchor & ~seg
        if seg.any() and anchor.sum() >= 2:
            x_interp[seg] = np.interp(t_ms[seg], t_ms[anchor], x_px[anchor])
            y_interp[seg] = np.interp(t_ms[seg], t_ms[anchor], y_px[anchor])

    out = samples_df.copy()
    out[x_col]             = x_interp
    out[y_col]             = y_interp
    out["velocity_outlier"] = vel_mask

    return vdf, out
