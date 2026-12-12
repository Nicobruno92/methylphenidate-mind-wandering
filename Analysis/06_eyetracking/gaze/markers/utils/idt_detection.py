"""
I-DT (Dispersion-Threshold) fixation + saccade detection for the Gaze Markers
pipeline.

PRIMARY fixation detector per preregistration: "We will cluster the raw gaze
points into fixations using the Dispersion-Threshold Identification algorithm."
REMoDNaV (Stage 1, velocity-based) is retained as a sensitivity analysis to
test whether preregistered effects survive the choice of detector.

Fixation algorithm (Salvucci & Goldberg 2000)
---------------------------------------------
1.  Start a window with enough samples to span ``duration_threshold_ms``.
2.  Compute dispersion = (max X − min X) + (max Y − min Y) over the window
    (in *degrees of visual angle*, using the recording's pixel→degree factor).
3.  If dispersion ≤ ``dispersion_threshold_deg``:
        extend the window by one sample and repeat step 2.
    Else:
        the window minus its last sample is a fixation (append to output);
        start a new window at the next sample.
4.  If the window reaches the end of the trace while still under threshold,
    its full span counts as a final fixation.

Saccade derivation (post-hoc, NOT in S&G 2000)
----------------------------------------------
Salvucci & Goldberg explicitly note that I-DT does not characterise saccades
("their characterisation is left to other algorithms").  To keep fixation /
saccade segmentation internally consistent (single source of truth) rather
than introducing a second velocity-based detector, we define a saccade as
the inter-fixation window between two consecutive I-DT fixations within the
same contiguous valid segment, subject to:

  - amplitude ≥ ``saccade_min_amplitude_deg`` (Euclidean displacement, deg,
    between the bracketing fixation samples)
  - duration  ≥ ``saccade_min_duration_ms``

Below those thresholds the inter-fixation gap is tracker noise / micro-drift
and is discarded.  This is a post-hoc characterisation, not a velocity-based
detection — the saccade window is defined by I-DT, not by a velocity profile.
Saccades never span a tracking-loss boundary because the trace is split into
contiguous segments before fixation detection runs.

Output
------
Tuple ``(fixations_df, saccades_df)`` mirroring the pyxations / REMoDNaV
schemas so the rest of the pipeline consumes them unchanged.

  fixations_df:
    tStart, tEnd, duration, xAvg, yAvg, ampDeg, vPeak,
    eye, phase, trial_number, trial_label, bad
    (ampDeg/vPeak populated with NaN — these are saccade-only quantities.)

  saccades_df:
    tStart, tEnd, duration, ampDeg, vPeak, deg,
    eye, phase, trial_number, trial_label, bad
    (vPeak is the max instantaneous sample velocity within the window;
    deg is the displacement direction in pixel space, +x = right.)

``trial_number`` / ``trial_label`` / ``phase`` are carried over from the
sample at each event's midpoint.

Public API
----------
detect_fixations_idt  – run I-DT over one samples DataFrame and return a
                        ``(fixations, saccades)`` tuple.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Pixel → degree conversion
# ---------------------------------------------------------------------------

def _px_per_deg(screen_width_px: int, screen_width_cm: float,
                viewing_distance_cm: float) -> float:
    """
    Pixels per degree of visual angle at the screen centre.

    Standard small-angle approximation: px_per_cm * cm_per_deg, where
    cm_per_deg = viewing_distance * tan(1°).
    """
    px_per_cm  = float(screen_width_px) / float(screen_width_cm)
    cm_per_deg = float(viewing_distance_cm) * np.tan(np.deg2rad(1.0))
    return px_per_cm * cm_per_deg


# ---------------------------------------------------------------------------
# Core I-DT sweep
# ---------------------------------------------------------------------------

def _idt_on_trace(
    t_ms: np.ndarray,
    x_px: np.ndarray,
    y_px: np.ndarray,
    dispersion_threshold_px: float,
    duration_threshold_ms: float,
) -> list[tuple[int, int]]:
    """
    Run I-DT over a single contiguous trace.  Returns fixation index ranges
    as ``(start_idx, end_idx_exclusive)`` tuples into the input arrays.
    """
    n = len(t_ms)
    ranges: list[tuple[int, int]] = []
    if n < 2:
        return ranges

    i = 0
    while i < n:
        # Expand j until duration_threshold_ms is met.
        j = i + 1
        while j < n and (t_ms[j] - t_ms[i]) < duration_threshold_ms:
            j += 1
        if j >= n:
            break

        # Dispersion over [i, j].
        xmin, xmax = x_px[i:j+1].min(), x_px[i:j+1].max()
        ymin, ymax = y_px[i:j+1].min(), y_px[i:j+1].max()
        disp = (xmax - xmin) + (ymax - ymin)
        if disp > dispersion_threshold_px:
            # Window too dispersed even at minimum duration → not a fixation,
            # advance start by one sample.
            i += 1
            continue

        # Expand while dispersion stays under threshold.
        while j + 1 < n:
            xmin = min(xmin, x_px[j+1])
            xmax = max(xmax, x_px[j+1])
            ymin = min(ymin, y_px[j+1])
            ymax = max(ymax, y_px[j+1])
            if (xmax - xmin) + (ymax - ymin) > dispersion_threshold_px:
                break
            j += 1

        # Register fixation [i, j] (inclusive → end exclusive = j+1).
        ranges.append((i, j + 1))
        i = j + 1

    return ranges


def _split_contiguous(t_ms: np.ndarray, sample_period_ms: float,
                      max_gap_factor: float = 2.0) -> list[tuple[int, int]]:
    """
    Split sample indices into contiguous runs.  A gap > ``max_gap_factor`` ×
    nominal sample period terminates the current run (e.g. blink or dropout).
    Returns [(start, end_exclusive), ...].
    """
    n = len(t_ms)
    if n == 0:
        return []
    if not np.isfinite(sample_period_ms) or sample_period_ms <= 0:
        return [(0, n)]

    dt = np.diff(t_ms)
    break_mask = dt > max_gap_factor * sample_period_ms
    break_idx = np.where(break_mask)[0]  # gap between i and i+1
    runs: list[tuple[int, int]] = []
    start = 0
    for bi in break_idx:
        runs.append((start, bi + 1))
        start = bi + 1
    runs.append((start, n))
    return runs


# ---------------------------------------------------------------------------
# Inter-fixation saccade derivation
# ---------------------------------------------------------------------------

_FIX_COLS = [
    "tStart", "tEnd", "duration", "xAvg", "yAvg",
    "ampDeg", "vPeak", "eye", "phase",
    "trial_number", "trial_label", "bad",
]
_SACC_COLS = [
    "tStart", "tEnd", "duration", "ampDeg", "vPeak", "deg",
    "eye", "phase", "trial_number", "trial_label", "bad",
]


def _saccades_from_ranges(
    t_ms: np.ndarray,
    x_px: np.ndarray,
    y_px: np.ndarray,
    ranges: list[tuple[int, int]],
    *,
    pxpd: float,
    sfreq_hz: float,
    min_amplitude_deg: float,
    min_duration_ms: float,
) -> list[dict]:
    """
    Derive saccades from inter-fixation gaps within a single contiguous trace.

    For each consecutive fixation pair (fix[k], fix[k+1]), define the saccade
    as the samples between fix[k]'s last sample and fix[k+1]'s first sample.
    Endpoints are the bracketing fixation samples (last-of-prev to first-of-
    next), so amplitude / direction reflect the gaze displacement during the
    saccade itself, not centroid-to-centroid (which would absorb intra-fixation
    drift).

    Saccade properties:
      - ampDeg : Euclidean displacement (deg) between bracketing fix samples.
      - vPeak  : peak instantaneous velocity (deg/s) over the bracketed window.
      - deg    : direction in degrees (atan2 in pixel space; +x = right).

    Filters:
      - skip if duration < min_duration_ms
      - skip if amplitude < min_amplitude_deg

    Returns a list of dicts with the local sample indices (i0, i1) attached
    so the caller can carry trial_number / phase from the midpoint sample.
    """
    out: list[dict] = []
    for k in range(len(ranges) - 1):
        i0_local = ranges[k][1] - 1        # last sample of fix[k]
        i1_local = ranges[k + 1][0]        # first sample of fix[k+1]
        if i1_local <= i0_local + 1:
            continue                       # no inter-fixation samples

        t0 = float(t_ms[i0_local])
        t1 = float(t_ms[i1_local])
        duration = t1 - t0
        if duration < min_duration_ms:
            continue

        dx_px = float(x_px[i1_local] - x_px[i0_local])
        dy_px = float(y_px[i1_local] - y_px[i0_local])
        amp_deg = float(np.sqrt(dx_px ** 2 + dy_px ** 2) / pxpd)
        if amp_deg < min_amplitude_deg:
            continue

        # Peak velocity over the bracketed window (i0..i1 inclusive).  Computed
        # from sample-to-sample displacement / dt; degenerate dt's (duplicate
        # timestamps) fall back to the nominal sample period.
        win_x = x_px[i0_local : i1_local + 1]
        win_y = y_px[i0_local : i1_local + 1]
        win_t = t_ms[i0_local : i1_local + 1]
        v_peak = float("nan")
        if len(win_t) >= 2:
            dx = np.diff(win_x)
            dy = np.diff(win_y)
            dt_s = np.diff(win_t) / 1000.0
            nominal_dt = (1.0 / sfreq_hz) if sfreq_hz > 0 else 1.0
            dt_s = np.where(dt_s > 0, dt_s, nominal_dt)
            vel_deg_s = np.sqrt(dx ** 2 + dy ** 2) / pxpd / dt_s
            v_peak = float(np.nanmax(vel_deg_s))

        out.append({
            "tStart":   t0,
            "tEnd":     t1,
            "duration": duration,
            "ampDeg":   amp_deg,
            "vPeak":    v_peak,
            "deg":      float(np.degrees(np.arctan2(dy_px, dx_px))),
            "eye":      "both",
            "bad":      False,
            "_i0":      i0_local,
            "_i1":      i1_local,
        })
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_fixations_idt(
    samples: pd.DataFrame,
    *,
    screen_width_px: int,
    sfreq_hz: float,
    screen_width_cm: float,
    viewing_distance_cm: float,
    dispersion_threshold_deg: float = 1.0,
    duration_threshold_ms: float = 100.0,
    saccade_min_amplitude_deg: float = 1.0,
    saccade_min_duration_ms: float = 20.0,
    exclude_blink_samples: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Detect fixations + derive inter-fixation saccades with I-DT.

    Parameters
    ----------
    samples : DataFrame
        Must contain ``tSample``, ``X``, ``Y``.  Optional columns
        ``bad``, ``trial_number``, ``trial_label``, ``phase`` are carried
        through where available.
    screen_width_px, sfreq_hz : int, float
        Recording geometry and sampling rate.  Used to convert the
        dispersion threshold from degrees to pixels and to split the trace
        at time discontinuities.
    screen_width_cm, viewing_distance_cm : float
        Physical geometry required to translate degrees to pixels.  REQUIRED:
        wrong values silently bias the dispersion threshold by the ratio of
        actual-to-passed screen_width_cm (no sensible default exists across
        recording setups, so the caller must pass them explicitly).
    dispersion_threshold_deg : float
        Dispersion ceiling in visual degrees (Salvucci & Goldberg default 1°).
    duration_threshold_ms : float
        Minimum fixation duration in ms (default 100).
    saccade_min_amplitude_deg : float
        Inter-fixation displacement threshold (deg).  Gaps below this are
        not classified as saccades — they are tracker noise / micro-drift
        between two close fixations on the same target.  Default 1° matches
        the dispersion threshold to keep a coherent angular floor.
    saccade_min_duration_ms : float
        Minimum saccade duration (ms).  Default 20 ms ≈ 1.2 samples at 60 Hz;
        suppresses single-sample tracker spikes.
    exclude_blink_samples : bool
        When True (default), samples flagged ``blink`` are dropped before I-DT
        in addition to ``bad`` ones.  Blink windows are linearly INTERPOLATED
        by Stage 1 (gaze_preprocessing), so their X/Y are synthetic straight-
        line positions, not measured gaze.  Feeding them to a dispersion-based
        detector lets a fabricated ramp either fragment a real fixation or
        seed a spurious one.  Dropping them makes I-DT see only measured gaze;
        the resulting time gap is handled exactly like tracking-loss — the
        trace simply splits at the blink (a blink legitimately interrupts a
        fixation).  Set False to reproduce the legacy behaviour (blink-
        interpolated samples included).

    Returns
    -------
    (fixations_df, saccades_df) : tuple of DataFrames.  Schemas mirror the
    pyxations / REMoDNaV fixation and saccade tables so the rest of the
    pipeline consumes them unchanged.  Saccades are derived from gaps
    between consecutive I-DT fixations within the same contiguous valid
    segment — they never span a tracking-loss boundary.
    """
    needed = {"tSample", "X", "Y"}
    missing = needed - set(samples.columns)
    if missing:
        raise ValueError(f"samples missing columns: {missing}")

    if samples.empty:
        return (pd.DataFrame(columns=_FIX_COLS),
                pd.DataFrame(columns=_SACC_COLS))

    # Keep only measured-gaze samples.  CRIT-2: exclude both ``bad`` (off-screen
    # / tracking-loss → NaN) AND ``blink`` samples.  Blink windows are linearly
    # interpolated by Stage 1, so their coordinates are synthetic; passing those
    # straight-line ramps to the dispersion detector would fragment real
    # fixations or seed spurious ones.  Dropping them splits the trace at the
    # blink (handled by _split_contiguous), which is the correct behaviour.
    exclude_mask = np.zeros(len(samples), dtype=bool)
    if "bad" in samples.columns:
        exclude_mask |= samples["bad"].to_numpy(dtype=bool)
    if exclude_blink_samples and "blink" in samples.columns:
        exclude_mask |= samples["blink"].to_numpy(dtype=bool)
    valid = samples[~exclude_mask].reset_index(drop=True)

    if len(valid) < 2:
        return (pd.DataFrame(columns=_FIX_COLS),
                pd.DataFrame(columns=_SACC_COLS))

    t_ms = valid["tSample"].to_numpy().astype(float)
    x_px = valid["X"].to_numpy().astype(float)
    y_px = valid["Y"].to_numpy().astype(float)

    pxpd = _px_per_deg(screen_width_px, screen_width_cm, viewing_distance_cm)
    disp_threshold_px = dispersion_threshold_deg * pxpd

    sample_period_ms = 1000.0 / sfreq_hz if sfreq_hz > 0 else float("nan")

    fix_rows: list[dict] = []
    sacc_rows: list[dict] = []
    for run_start, run_end in _split_contiguous(t_ms, sample_period_ms):
        seg_t = t_ms[run_start:run_end]
        seg_x = x_px[run_start:run_end]
        seg_y = y_px[run_start:run_end]

        ranges = _idt_on_trace(
            seg_t, seg_x, seg_y,
            dispersion_threshold_px=disp_threshold_px,
            duration_threshold_ms=duration_threshold_ms,
        )

        # Fixation rows.
        for rs, re in ranges:
            i0 = run_start + rs
            i1 = run_start + re - 1
            t0 = float(t_ms[i0]); t1 = float(t_ms[i1])
            mid = (i0 + i1) // 2
            row = {
                "tStart":   t0,
                "tEnd":     t1,
                "duration": t1 - t0,
                "xAvg":     float(x_px[i0:i1 + 1].mean()),
                "yAvg":     float(y_px[i0:i1 + 1].mean()),
                "ampDeg":   float("nan"),
                "vPeak":    float("nan"),
                "eye":      "both",
                "bad":      False,
            }
            for col in ("phase", "trial_number", "trial_label"):
                if col in valid.columns:
                    row[col] = valid[col].iloc[mid]
            fix_rows.append(row)

        # Saccade rows — derived from inter-fixation gaps within this segment.
        seg_saccs = _saccades_from_ranges(
            seg_t, seg_x, seg_y, ranges,
            pxpd=pxpd,
            sfreq_hz=sfreq_hz,
            min_amplitude_deg=saccade_min_amplitude_deg,
            min_duration_ms=saccade_min_duration_ms,
        )
        for s in seg_saccs:
            i0 = run_start + s.pop("_i0")
            i1 = run_start + s.pop("_i1")
            mid = (i0 + i1) // 2
            for col in ("phase", "trial_number", "trial_label"):
                if col in valid.columns:
                    s[col] = valid[col].iloc[mid]
            sacc_rows.append(s)

    fix_df  = pd.DataFrame(fix_rows)  if fix_rows  else pd.DataFrame(columns=_FIX_COLS)
    sacc_df = pd.DataFrame(sacc_rows) if sacc_rows else pd.DataFrame(columns=_SACC_COLS)
    return fix_df, sacc_df
