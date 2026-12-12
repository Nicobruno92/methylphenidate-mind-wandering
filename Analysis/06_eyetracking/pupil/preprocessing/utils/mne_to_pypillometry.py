"""
MNE Raw → pypillometry PupilData conversion.

Handles:
- Extraction of LPD / RPD channel data from a harmonized gaze .fif
- Eye selection based on the fraction of missing (zero) samples
- Building a pypillometry PupilData with both eyes (time in ms)
"""

from __future__ import annotations

import numpy as np
import mne
import pypillometry as pp


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_pupildata_from_raw(
    raw: mne.io.BaseRaw,
    missing_threshold: float,
    left_ch: str = "LPD",
    right_ch: str = "RPD",
    name: str | None = None,
) -> tuple[pp.PupilData, str, dict]:
    """
    Extract pupil channels from an MNE Raw and create a pypillometry PupilData.

    Both eyes are included in the object so that blink detection runs on both.
    The ``selected_eye`` is determined by whichever eye has fewer missing
    (zero-valued) samples — this is the eye used for epoch extraction.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Preloaded harmonized gaze recording.
    left_ch : str
        Channel name for Left Pupil Diameter (default: ``LPD``).
    right_ch : str
        Channel name for Right Pupil Diameter (default: ``RPD``).
    missing_threshold : float
        Values strictly below this threshold are considered missing/smeared zeroes
        and forced to exactly 0.0 before creating the object. Must come from
        the preprocessing config (no default — forces the caller to set it
        explicitly so the pipeline can't silently drift from config).
    name : str or None
        Label stored inside the PupilData object.

    Returns
    -------
    pupil_data : pp.PupilData
        pypillometry object with both channels (time in ms).
    selected_eye : str
        ``"left"`` or ``"right"`` — the eye with fewer missing samples.
    missing_stats : dict
        Keys: left_n_missing, left_pct_missing, right_n_missing,
              right_pct_missing, total_samples, selected_eye.
    """
    sfreq = raw.info["sfreq"]
    times_ms = raw.times * 1000.0  # pypillometry works in milliseconds

    left_data = _get_channel(raw, left_ch)
    right_data = _get_channel(raw, right_ch)

    # Restore missing values smeared by MNE resampling
    if left_data is not None:
        left_data[left_data < missing_threshold] = 0.0
    if right_data is not None:
        right_data[right_data < missing_threshold] = 0.0

    n_samples = len(times_ms)
    left_missing = _count_missing(left_data, n_samples)
    right_missing = _count_missing(right_data, n_samples)

    selected_eye = _select_eye(left_data, right_data, left_missing, right_missing)

    missing_stats = {
        "left_n_missing": left_missing,
        "left_pct_missing": round(left_missing / n_samples * 100, 2),
        "right_n_missing": right_missing,
        "right_pct_missing": round(right_missing / n_samples * 100, 2),
        "total_samples": n_samples,
        "selected_eye": selected_eye,
    }

    pupil_data = pp.PupilData(
        time=times_ms,
        left_pupil=left_data,
        right_pupil=right_data,
        sampling_rate=sfreq,
        name=name or f"pupil_{int(sfreq)}Hz",
        fill_time_discontinuities=False,  # MNE gives a continuous time vector
    )

    return pupil_data, selected_eye, missing_stats


def extract_preprocessed_signal(
    pd_obj: pp.PupilData,
    selected_eye: str,
    times_ms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract the preprocessed pupil signal and its blink mask from a PupilData.

    Uses pypillometry v2 public APIs:
    - ``pd_obj.data[eye, variable]`` for the signal array
    - ``pd_obj.tx`` for the time vector in ms
    - ``pd_obj.get_blinks(eye, variable)`` for detected blink intervals

    Parameters
    ----------
    pd_obj : pp.PupilData
        Preprocessed PupilData (after blink detection, interpolation, filtering).
    selected_eye : str
        ``"left"`` or ``"right"``.
    times_ms : np.ndarray
        Original time vector in ms (from ``raw.times * 1000``), used as
        reference for segment indexing downstream.

    Returns
    -------
    signal : np.ndarray, shape (n_samples,)
        Preprocessed (interpolated + filtered) pupil diameter.
    blink_mask : np.ndarray of bool, shape (n_samples,)
        True where the original data was zero / missing before interpolation.
    times_ms : np.ndarray, shape (n_samples,)
        Time vector in ms (taken from pd_obj.tx, aligned with signal).
    """
    signal = np.asarray(pd_obj.data[selected_eye, "pupil"], dtype=np.float64)
    # Use the authoritative time vector from the PupilData object
    times_ms = pd_obj.tx.astype(np.float64)
    blink_mask = _build_blink_mask(pd_obj, selected_eye, times_ms)
    return signal, blink_mask, times_ms


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_channel(raw: mne.io.BaseRaw, ch_name: str) -> np.ndarray | None:
    """Return 1-D channel data or None if the channel does not exist."""
    if ch_name not in raw.ch_names:
        return None
    return raw.get_data(picks=[ch_name])[0].astype(np.float64)


def _count_missing(
    data: np.ndarray | None,
    n_samples: int,
) -> int:
    """Return count of samples equal to 0.0 (or all samples if data is None)."""
    if data is None:
        return n_samples
    return int(np.sum(data == 0.0))


def _select_eye(
    left_data: np.ndarray | None,
    right_data: np.ndarray | None,
    left_missing: int,
    right_missing: int,
) -> str:
    """Return 'left' or 'right' — the eye with fewer missing samples."""
    if left_data is None:
        return "right"
    if right_data is None:
        return "left"
    return "left" if left_missing <= right_missing else "right"


def _build_blink_mask(
    pd_obj: pp.PupilData,
    selected_eye: str,
    times_ms: np.ndarray,
) -> np.ndarray:
    """
    Build a boolean blink mask from the blink intervals stored in the PupilData.

    Uses pypillometry v2 API: ``pd_obj.get_blinks(eye, variable)``
    which returns an (n_blinks, 2) array of **sample indices** — the same
    representation used by ``set_blinks()``.  These are NOT millisecond values.

    Returns True for samples inside a detected (and merged) blink window.
    """
    n = len(times_ms)
    mask = np.zeros(n, dtype=bool)

    blink_intervals = pd_obj.get_blinks(selected_eye, "pupil")

    if blink_intervals is None or len(blink_intervals) == 0:
        return mask

    # blink_intervals: (n_blinks, 2) with [start_sample, end_sample] indices
    for row in np.atleast_2d(blink_intervals):
        idx_start = max(0, int(row[0]))
        idx_end = min(n, int(row[1]))
        mask[idx_start:idx_end] = True

    return mask


# ---------------------------------------------------------------------------
# Per-window eye selection (used by Stage 2 markers)
# ---------------------------------------------------------------------------

def eye_blink_fraction_in_window(
    pd_obj: pp.PupilData,
    eye: str,
    times_ms: np.ndarray,
    window_start_ms: float,
    window_end_ms: float,
) -> float:
    """
    Fraction of samples inside ``[window_start_ms, window_end_ms]`` flagged as
    blink for ``eye``.

    Blink intervals come from ``pd_obj.get_blinks(eye, "pupil")`` and are
    sample-indexed (not ms).  The returned ratio is in [0, 1]; 0.0 means the
    window is entirely valid for ``eye``.

    Parameters
    ----------
    pd_obj : pp.PupilData
        Preprocessed PupilData after blink detection (intervals stored).
    eye : str
        ``"left"`` or ``"right"``.
    times_ms : np.ndarray
        Authoritative time vector in ms (length == pd_obj.tx).
    window_start_ms, window_end_ms : float
        Absolute millisecond window to score.

    Returns
    -------
    fraction : float
        Blink-sample fraction in the window; 1.0 if window is empty or eye
        is entirely invalid.
    """
    mask = _build_blink_mask(pd_obj, eye, times_ms)
    in_win = (times_ms >= window_start_ms) & (times_ms <= window_end_ms)
    n = int(in_win.sum())
    if n == 0:
        return 1.0
    return float(mask[in_win].sum()) / float(n)


def select_eye_for_window(
    pd_obj: pp.PupilData,
    times_ms: np.ndarray,
    window_start_ms: float,
    window_end_ms: float,
    fallback_eye: str,
) -> tuple[str, dict]:
    """
    Select the eye with the lowest blink-sample fraction inside the window.

    If both eyes are present in ``pd_obj.data.eyes``, the eye with the fewest
    blink-flagged samples inside ``[window_start_ms, window_end_ms]`` wins; on
    ties the ``fallback_eye`` (the globally selected eye from Stage 1) breaks
    the tie so the selection is deterministic.  If only one eye is available,
    that eye is returned.

    Parameters
    ----------
    pd_obj : pp.PupilData
        Preprocessed PupilData with both eyes present.
    times_ms : np.ndarray
        Time vector in ms aligned with the signals.
    window_start_ms, window_end_ms : float
        Absolute ms window.
    fallback_eye : str
        Eye to prefer on ties (typically the global Stage-1 selection).

    Returns
    -------
    eye : str
    info : dict
        Keys: ``left_blink_frac``, ``right_blink_frac``, ``selected_eye``,
        ``window_start_ms``, ``window_end_ms``.  Missing eyes report NaN.
    """
    eyes = set(pd_obj.data.eyes) if hasattr(pd_obj, "data") else set()
    left_frac = (
        eye_blink_fraction_in_window(pd_obj, "left", times_ms,
                                     window_start_ms, window_end_ms)
        if "left" in eyes else float("nan")
    )
    right_frac = (
        eye_blink_fraction_in_window(pd_obj, "right", times_ms,
                                     window_start_ms, window_end_ms)
        if "right" in eyes else float("nan")
    )

    if "left" not in eyes and "right" in eyes:
        selected = "right"
    elif "right" not in eyes and "left" in eyes:
        selected = "left"
    elif left_frac < right_frac:
        selected = "left"
    elif right_frac < left_frac:
        selected = "right"
    else:
        selected = fallback_eye

    return selected, {
        "left_blink_frac": round(left_frac, 4) if np.isfinite(left_frac) else float("nan"),
        "right_blink_frac": round(right_frac, 4) if np.isfinite(right_frac) else float("nan"),
        "selected_eye": selected,
        "window_start_ms": float(window_start_ms),
        "window_end_ms": float(window_end_ms),
    }
