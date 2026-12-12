"""
Pupil Preprocessing Pipeline — Wandering Mind Study
====================================================

Stage 1 of the pupillometry analysis pipeline.

Reads harmonized gaze .fif files (which contain LPD / RPD pupil channels
produced by data_harmonization) and applies the pre-registered preprocessing
chain using pypillometry (Mittner 2020).

Pre-registered preprocessing steps
------------------------------------
1.  Import & eye selection  — load LPD / RPD; select eye with fewer missing samples.
2.  Blink detection        — union of amplitude (samples < P80*(1-amp_frac)) and
                             derivative (|dPD/dt| > rate threshold) candidates.
                             Derivative catches sharp partial blinks whose
                             amplitude never crosses the absolute cutoff (the
                             "V-shape" hardware-saturation artefact at 60 Hz).
3.  Extend to baseline     — grow each candidate outward until signal returns
                             to P80*(1-extend_frac) so anchors land at baseline.
4.  Blink merge            — merge blinks < merge_distance_ms apart.
5.  Blink interpolation    — linear interpolation over merged blink segments.
6.  Low-pass filter        — Butterworth 2 Hz.
7.  Set events             — inject onsets for markers.
8.  Save & Plot            — PupilData pickle + BIDS companion files + QA PDF plot.

Output structure (stored under data/derivatives/)
-------------------------------------------------
data/derivatives/
└── sub-XX/
    └── ses-Y/
        └── pupil/
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_pupil.pkl   (PupilData continuous pickle)
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_pupil.json  (BIDS sidecar)
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_channels.tsv
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_events.tsv
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_events.json
            ├── sub-XX_ses-Y_task-Z_desc-preprocessing_qa.json
            └── qa/
                ├── sub-XX_ses-Y_task-Z_desc-pupil_timeseries.pdf   (before/after blink interpolation)
                ├── sub-XX_ses-Y_task-Z_desc-blinks_qa.pdf          (per-blink ±300 ms context)
                └── sub-XX_ses-Y_task-Z_desc-preprocessed_pupil.pdf (pypillometry segment overview)
Usage
-----
    python pupil_preprocessing.py                       # all subjects
    python pupil_preprocessing.py --subject 09 --session b --task sartvisual
    python pupil_preprocessing.py --config config.yaml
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

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402
import yaml                 # noqa: E402
import importlib.metadata
import matplotlib.pyplot as plt # noqa: E402
import pypillometry as pp   # noqa: E402
from pypillometry.intervals import Intervals as PpIntervals  # noqa: E402
from scipy.signal import medfilt  # noqa: E402

_PP_VERSION = importlib.metadata.version("pypillometry")

from utils.io_helpers import PupilDataFinder, load_pupil_raw, load_events_tsv  # noqa: E402
from utils.mne_to_pypillometry import build_pupildata_from_raw               # noqa: E402
from utils.qa_plots import run_pupil_qa                                      # noqa: E402
from utils.qa_report import (                                                # noqa: E402
    PupilQAReporter,
    STATUS_SUCCESS,
    STATUS_ERROR,
    STATUS_SKIPPED,
)

warnings.filterwarnings("ignore", message=".*does not conform to MNE naming.*")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(config_path: str | Path | None = None) -> dict:
    """Load YAML config, defaulting to config.yaml next to this script."""
    if config_path is None:
        config_path = _SCRIPT_DIR / "config.yaml"
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    def _abs(p: str) -> Path:
        return (_SCRIPT_DIR / p).resolve()

    cfg["project"]["data_root"] = _abs(cfg["project"]["data_root"])
    cfg["project"]["derivatives_root"] = _abs(cfg["project"]["derivatives_root"])
    return cfg


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def _out_dir(cfg: dict, subject: str, session: str) -> Path:
    """BIDS-compliant output directory: data/derivatives/sub-XX/ses-Y/pupil/"""
    base = Path(cfg["project"]["derivatives_root"])
    return base / f"sub-{subject}" / f"ses-{session}" / "pupil"


def _fname(subject: str, session: str, task: str, desc: str, suffix: str) -> str:
    return f"sub-{subject}_ses-{session}_task-{task}_desc-{desc}_{suffix}"


# ---------------------------------------------------------------------------
# BIDS companion file writers
# ---------------------------------------------------------------------------

def _write_preprocessing_sidecar(
    cfg: dict,
    path: Path,
    task: str,
    missing_stats: dict,
    sfreq: float,
    n_samples: int,
    n_events: int,
    overwrite: bool = True,
) -> None:
    """Write BIDS *_pupil.json sidecar for the preprocessed continuous signal."""
    if path.exists() and not overwrite:
        return
    blink_cfg = cfg["blink"]
    frz_cfg   = blink_cfg["freeze"]
    filt_cfg  = cfg["filter"]
    sidecar = {
        "TaskName": task,
        "Manufacturer": "Gazepoint GP3",
        "SamplingFrequency": sfreq,
        "RecordingDuration": round(n_samples / sfreq, 3),
        "RecordingType": "continuous",
        "PupilChannels": {"LPD": "Left Pupil Diameter (px)", "RPD": "Right Pupil Diameter (px)"},
        "SelectedEye": missing_stats["selected_eye"],
        "EyeSelection": "min_missing_samples",
        "LeftMissingPct": missing_stats["left_pct_missing"],
        "RightMissingPct": missing_stats["right_pct_missing"],
        "NEvents": n_events,
        "PipelineDescription": "pupil_preprocessing",
        "PypillometryVersion": _PP_VERSION,
        "PreprocessingSteps": [
            f"detect_zero_runs(min_duration_ms={blink_cfg['min_duration_ms']})",
            (f"detect_freeze_segments("
             f"threshold_frac={frz_cfg['threshold_frac']}, "
             f"max_std={frz_cfg['max_std']}, "
             f"min_duration_ms={frz_cfg['min_duration_ms']})"),
            (
                "detect_square_wave_artefacts("
                f"min_drop_units={blink_cfg['square_wave']['min_drop_units']}, "
                f"max_edge_samples={blink_cfg['square_wave']['max_edge_samples']}, "
                f"max_total_ms={blink_cfg['square_wave']['max_total_ms']}, "
                f"min_total_ms={blink_cfg['square_wave']['min_total_ms']}, "
                f"rebound_frac={blink_cfg['square_wave']['rebound_frac']})"
            ),
            "union(zero_runs_ix, square_wave_ix, freeze_ix)",
            (
                "extend_to_baseline("
                f"frac={blink_cfg['extend_threshold_frac']}, "
                f"max_ms={blink_cfg['max_extend_ms']})"
            ),
            f"merge(distance_ms={blink_cfg['merge_distance_ms']})",
            f"interpolate(type='{blink_cfg['interp_type']}')",
            f"pupil_lowpass_filter(cutoff={filt_cfg['lowpass_cutoff_hz']}, order={filt_cfg['lowpass_order']})",
        ],
    }
    with open(path, "w") as f:
        json.dump(sidecar, f, indent=2)


def _write_channels_tsv(
    missing_stats: dict,
    path: Path,
    sfreq: float,
    overwrite: bool = True,
) -> None:
    """Write *_channels.tsv with LPD / RPD channel info."""
    if path.exists() and not overwrite:
        return
    selected = missing_stats["selected_eye"]
    rows = [
        {
            "name": "LPD",
            "type": "PUPIL",
            "units": "px",
            "description": "Left pupil diameter",
            "sampling_frequency": sfreq,
            "selected": selected == "left",
            "missing_pct": missing_stats["left_pct_missing"],
        },
        {
            "name": "RPD",
            "type": "PUPIL",
            "units": "px",
            "description": "Right pupil diameter",
            "sampling_frequency": sfreq,
            "selected": selected == "right",
            "missing_pct": missing_stats["right_pct_missing"],
        },
    ]
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def _write_events_tsv(
    events_df: pd.DataFrame,
    tsv_path: Path,
    json_path: Path,
    overwrite: bool = True,
) -> None:
    """Write *_events.tsv + *_events.json (column sidecar)."""
    if tsv_path.exists() and not overwrite:
        return
    out = events_df[["onset", "duration", "trial_type"]].copy()
    out.to_csv(tsv_path, sep="\t", index=False)

    sidecar = {
        "onset": {"Description": "Event onset in seconds from recording start", "Units": "s"},
        "duration": {"Description": "Event duration in seconds (0 = instantaneous)", "Units": "s"},
        "trial_type": {"Description": "Harmonized annotation label from data_harmonization"},
    }
    with open(json_path, "w") as f:
        json.dump(sidecar, f, indent=2)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _set_events_from_df(pd_obj: pp.PupilData, events_df: pd.DataFrame) -> None:
    """Set all BIDS event onsets directly on the PupilData object."""
    valid = events_df.dropna(subset=["trial_type"])
    onsets_ms = (valid["onset"].values * 1000.0).astype(np.float64)
    labels = valid["trial_type"].values.astype(str)
    pd_obj.set_event_onsets(onsets_ms, labels)


def _total_nblinks(pd_obj: pp.PupilData) -> int:
    """
    Return total blink count across all eyes.
    
    pypillometry v2 returns a dict {eye: n_blinks} from nblinks(); v1
    returns an int.  This helper normalises both.
    """
    result = pd_obj.nblinks()
    if isinstance(result, dict):
        return sum(result.values())
    return int(result)


def _write_dataset_description(derivatives_root: Path) -> None:
    """Write top-level dataset_description.json if absent."""
    p = derivatives_root / "dataset_description.json"
    if p.exists():
        return
    derivatives_root.mkdir(parents=True, exist_ok=True)
    desc = {
        "Name": "Wandering Mind — Pupil Derivatives",
        "BIDSVersion": "1.9.0",
        "DatasetType": "derivative",
        "GeneratedBy": [
            {
                "Name": "pupil",
                "CodeURL": "Analysis/06_eyetracking/pupil/preprocessing/pupil_preprocessing.py",
            }
        ],
        "SourceDatasets": [{"URL": "../../results"}],
    }
    with open(p, "w") as f:
        json.dump(desc, f, indent=2)


def _detect_zero_runs(
    signal: np.ndarray,
    min_duration_samples: int,
) -> np.ndarray:
    """
    Detect blink intervals as contiguous runs of exactly-zero samples.

    Samples equal to 0.0 represent tracker-loss (pupil not visible to the
    Gazepoint GP3).  Values below the ``missing_threshold`` in the config
    (default 15 units) are already forced to 0.0 before this function is
    called, so MNE-resampling smear near zero is handled upstream.

    This is the preregistered base detector: only full track-loss events are
    flagged; physiological pupil dips are preserved.  The square-wave shape
    matcher (``_detect_square_wave_artefacts``) is unioned with these
    zero-runs to also catch fast partial-closure artefacts that never touch
    zero.

    Parameters
    ----------
    signal : np.ndarray, shape (n_samples,)
        Raw pupil signal with missing samples already zeroed.
    min_duration_samples : int
        Minimum run length to count as a blink event.

    Returns
    -------
    intervals : np.ndarray, shape (n_blinks, 2), dtype int
        [start_sample, end_sample) pairs (end exclusive, like a slice).
    """
    is_zero = signal == 0.0
    intervals: list[list[int]] = []
    n = len(signal)
    i = 0
    while i < n:
        if is_zero[i]:
            j = i
            while j < n and is_zero[j]:
                j += 1
            if j - i >= min_duration_samples:
                intervals.append([i, j])
            i = j
        else:
            i += 1
    return np.array(intervals, dtype=int) if intervals else np.zeros((0, 2), dtype=int)


def _detect_freeze_segments(
    signal: np.ndarray,
    sfreq: float,
    threshold_frac: float,
    max_std: float,
    min_duration_ms: float,
) -> np.ndarray:
    """
    Detect partial-occlusion freeze artefacts from the Gazepoint GP3.

    When the eyelid partially occludes the pupil without complete track-loss
    the GP3 repeats a constant sub-baseline value instead of outputting 0.
    Real pupil signal always exhibits hippus variability (std > ~0.5 units);
    a sustained flat segment below 65% of P80 is unambiguously a hardware
    artefact.

    Parameters
    ----------
    signal : np.ndarray
        Raw pupil signal (zeros already applied for missing samples).
    sfreq : float
        Sampling frequency (Hz).
    threshold_frac : float
        Segments below ``P80 * (1 - threshold_frac)`` are candidates.
    max_std : float
        Maximum intra-segment standard deviation to classify as frozen.
    min_duration_ms : float
        Minimum duration (ms) to flag.

    Returns
    -------
    np.ndarray, shape (n_events, 2), dtype int
        [start, end) sample index pairs.
    """
    valid = signal[signal > 0]
    if len(valid) < 10:
        return np.zeros((0, 2), dtype=int)

    p80 = float(np.percentile(valid, 80))
    threshold = p80 * (1.0 - threshold_frac)
    min_dur_samps = max(1, int(round(min_duration_ms * sfreq / 1000)))

    below = (signal < threshold) & (signal > 0)
    intervals: list[list[int]] = []
    n = len(signal)
    i = 0
    while i < n:
        if below[i]:
            j = i
            while j < n and below[j]:
                j += 1
            if j - i >= min_dur_samps:
                seg = signal[i:j]
                seg_valid = seg[seg > 0]
                if len(seg_valid) >= 3 and float(np.std(seg_valid)) <= max_std:
                    intervals.append([i, j])
            i = max(i + 1, j)
        else:
            i += 1
    return np.array(intervals, dtype=int) if intervals else np.zeros((0, 2), dtype=int)


def _detect_square_wave_artefacts(
    signal: np.ndarray,
    sfreq: float,
    min_drop_units: float,
    max_edge_samples: int,
    max_total_ms: float,
    min_total_ms: float,
    rebound_frac: float,
) -> tuple[np.ndarray, dict]:
    """
    Detect Gazepoint GP3 square-wave artefacts by matching their shape.

    Pattern being matched (the specific problematic form observed in the QA
    timeseries PDFs):

        baseline B  →  sharp DESCENT to valley V in ≤ ``max_edge_samples``
                       samples, with (B − V) ≥ ``min_drop_units``
                   →  (optionally noisy) valley for ≥ 0 samples
                   →  sharp ASCENT back to level ≥ V + rebound_frac·(B − V)
                       in ≤ ``max_edge_samples`` samples
        total duration (i → ascent_end) ∈ [min_total_ms, max_total_ms]

    Compared to a generic derivative-pair detector, this explicitly validates
    the V/U valley shape and its amplitude — not just that both directions
    of change exist within some window.  It rejects:

    * Slow physiological transients (descent / ascent edges span more than
      ``max_edge_samples``).
    * Sustained low-signal blocks (total duration exceeds ``max_total_ms``).
    * Isolated single-sample spikes with no valley (no ascent that recovers
      ``rebound_frac`` of the drop).
    * "Step" changes where signal drops but never recovers near baseline.
    * Shallow jitter where (B − V) is below ``min_drop_units``.

    Returns tight candidate intervals; ``_extend_blinks_to_baseline`` then
    grows each outward until signal returns to near-baseline so
    interpolation anchors sit at baseline level.

    Parameters
    ----------
    signal : np.ndarray, shape (n_samples,)
        Raw pupil signal.
    sfreq : float
        Sampling frequency (Hz).
    min_drop_units : float
        Minimum amplitude of the descent B − V.  Filters out shallow
        jitter that is not a real partial closure.
    max_edge_samples : int
        Maximum number of samples for either the descent or the ascent
        edge.  At 60 Hz, 3 samples ≈ 50 ms — still far faster than any
        physiological pupil transient.
    max_total_ms : float
        Maximum total artefact duration in ms.  Longer low-signal blocks
        are handled by the amplitude detector or QA-level bad-segment
        flagging, not here.
    min_total_ms : float
        Minimum total artefact duration in ms.  Excludes 1-sample sensor
        spikes (those have no measurable valley plateau and are irrelevant
        after the 2 Hz low-pass).
    rebound_frac : float
        Fraction of the descent magnitude that the ascent must recover for
        the candidate to be accepted.  0.7 means signal must return within
        30 % of baseline — guarantees a "valley" shape, not a step.

    Returns
    -------
    intervals : np.ndarray, shape (n_events, 2), dtype int
        ``[start, end)`` pairs in sample indices.
    info : dict
        ``{"min_drop_units": ..., "max_edge_samples": ..., ...}`` for QA.
    """
    n = len(signal)
    info = {
        "min_drop_units":   float(min_drop_units),
        "max_edge_samples": int(max_edge_samples),
        "max_total_ms":     float(max_total_ms),
        "min_total_ms":     float(min_total_ms),
        "rebound_frac":     float(rebound_frac),
    }
    if n < 4:
        return np.zeros((0, 2), dtype=int), info

    max_total_samps = max(2, int(round(max_total_ms * sfreq / 1000.0)))
    min_total_samps = max(1, int(round(min_total_ms * sfreq / 1000.0)))
    E = max(1, int(max_edge_samples))

    intervals: list[list[int]] = []
    i = 0
    while i < n - min_total_samps:
        B = float(signal[i])

        # --- Step 1: find a sharp descent from i to some j in [i+1, i+E]
        # Take the DEEPEST descent within the edge window (most conservative).
        best_j = -1
        best_V = B
        last_k = min(n - 1, i + E)
        for k in range(i + 1, last_k + 1):
            if B - signal[k] >= min_drop_units and signal[k] < best_V:
                best_V = float(signal[k])
                best_j = k

        if best_j < 0:
            i += 1
            continue

        drop = B - best_V
        rebound_target = best_V + rebound_frac * drop

        # --- Step 2: find the earliest ascent_end within the total window
        # such that signal[ascent_end] >= rebound_target AND the edge leading
        # into ascent_end is sharp (signal was still < rebound_target within
        # the prior E samples).
        search_end = min(n, i + max_total_samps + 1)
        ascent_end = -1
        for m in range(best_j + 1, search_end):
            if signal[m] >= rebound_target:
                # Ensure the ASCENT edge itself is sharp: at least one sample
                # in [m-E, m) must be < rebound_target.
                lo = max(best_j, m - E)
                if np.any(signal[lo:m] < rebound_target):
                    ascent_end = m
                    break
                # If everything in the edge window is already above target,
                # the recovery happened earlier: stop looking further.
                break

        if ascent_end < 0:
            i += 1
            continue

        total_samps = ascent_end - i + 1
        if total_samps < min_total_samps:
            i += 1
            continue

        intervals.append([int(i), int(ascent_end) + 1])
        i = ascent_end + 1

    arr = np.array(intervals, dtype=int) if intervals else np.zeros((0, 2), dtype=int)
    return arr, info


def _union_intervals(ix_a: np.ndarray, ix_b: np.ndarray) -> np.ndarray:
    """
    Compute the union of two sets of ``[start, end)`` interval arrays.

    Overlapping or touching intervals are merged into a single interval.
    Either input may be empty.

    Parameters
    ----------
    ix_a, ix_b : np.ndarray, shape (n, 2), dtype int
        Interval sets in sample indices.

    Returns
    -------
    np.ndarray, shape (m, 2), dtype int
        Sorted non-overlapping intervals covering every sample in either
        input set.
    """
    a = np.asarray(ix_a, dtype=int).reshape(-1, 2)
    b = np.asarray(ix_b, dtype=int).reshape(-1, 2)
    if len(a) == 0 and len(b) == 0:
        return np.zeros((0, 2), dtype=int)
    combined = np.vstack([a, b]) if (len(a) and len(b)) else (a if len(a) else b)
    combined = combined[np.argsort(combined[:, 0])]
    merged = [combined[0].tolist()]
    for start, end in combined[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return np.array(merged, dtype=int)


def _extend_blinks_to_baseline(
    signal: np.ndarray,
    intervals: np.ndarray,
    baseline_threshold: float,
    max_extend_samples: int,
) -> np.ndarray:
    """
    Extend each blink boundary backward/forward until signal >= baseline_threshold.

    Walks outward from each zero-run (or V-shape) boundary until the signal
    returns to near-baseline (>= baseline_threshold, e.g. 95% of P80), so the
    interpolation anchors land at baseline level and the full pre/post-blink
    slope is covered.

    If baseline is not reached within ``max_extend_samples``, the boundary
    stays exactly where the detector put it — there is NO fallback inflation.
    This prevents a single missed-baseline case from expanding a short blink
    into a multi-second mega-interval.

    Parameters
    ----------
    signal : np.ndarray, shape (n_samples,)
        Raw pupil signal.
    intervals : np.ndarray, shape (n_blinks, 2), dtype int
        Core blink intervals [start, end) in sample indices.
    baseline_threshold : float
        Signal level considered "back at baseline".
    max_extend_samples : int
        Maximum samples to search in each direction.

    Returns
    -------
    np.ndarray, shape (n_blinks, 2), dtype int
        Extended intervals (end still exclusive).
    """
    n = len(signal)
    extended = np.asarray(intervals, dtype=int).copy()

    for i, (idx_s, idx_e) in enumerate(extended):
        # Walk backward until signal is at/above baseline; no fallback
        new_s = idx_s
        for j in range(idx_s - 1, max(0, idx_s - max_extend_samples) - 1, -1):
            if signal[j] >= baseline_threshold:
                new_s = j + 1  # include the slope, anchor is at j
                break

        # Walk forward until signal is at/above baseline; no fallback
        new_e = idx_e
        for j in range(idx_e, min(n, idx_e + max_extend_samples)):
            if signal[j] >= baseline_threshold:
                new_e = j   # anchor is at j, interval is exclusive so stop here
                break

        extended[i, 0] = new_s
        extended[i, 1] = new_e

    return extended


def _merge_blink_intervals(
    intervals: np.ndarray,
    distance_samples: int,
) -> np.ndarray:
    """
    Merge blink intervals that are closer than distance_samples apart.

    Operates entirely in sample-index space.  pypillometry's blinks_merge()
    has an inverted unit formula (distance / fs * 1000 instead of
    distance * fs / 1000): at 61 Hz with distance=100 ms it yields ~1639
    samples (~27 s), collapsing an entire recording into 4 mega-intervals.
    This helper applies the correct conversion.

    Parameters
    ----------
    intervals : np.ndarray, shape (n_blinks, 2)
        Blink intervals as [start_sample, end_sample] pairs (sample indices,
        as returned by ``pd_obj.get_blinks()``).
    distance_samples : int
        Maximum gap in samples between adjacent blinks to merge.

    Returns
    -------
    np.ndarray, shape (n_merged, 2), dtype int
    """
    if len(intervals) == 0:
        return intervals
    arr = np.asarray(intervals, dtype=int)
    arr = arr[np.argsort(arr[:, 0])]   # guarantee sorted by start
    merged = [arr[0].tolist()]
    for start, end in arr[1:]:
        if start - merged[-1][1] <= distance_samples:
            merged[-1][1] = end         # extend current interval
        else:
            merged.append([start, end])
    return np.array(merged, dtype=int)


def _interpolate_blink_windows(
    signal:   np.ndarray,
    blink_ix: np.ndarray | None,
) -> np.ndarray:
    """
    Linearly interpolate over detected blink windows.

    Pre-registration: 'segments will be linearly interpolated'.

    Works in sample-index space: ``pd_obj.get_blinks()`` returns intervals
    as sample indices (confirmed by how set_blinks uses them as array slices).

    Bypasses pypillometry's pupil_blinks_interpolate() because v2.0a2 marks
    interpolated samples as masked, which causes scipy.signal.filtfilt to
    operate on the masked fill-value (~signal mean) → flat output.

    Boundary blinks (idx_s == 0 or idx_e >= n_samples) lack a valid anchor
    on one side.  Rather than leaving raw zeros in the signal — which would
    saturate the low-pass filter and contaminate downstream BPD/EPD fits —
    these are filled with a one-sided constant extrapolation from whichever
    anchor exists.  The blink event itself is still recorded upstream, so
    Blink Rate / Blink Duration features remain correct; only the pupil
    signal array is cleaned.

    Parameters
    ----------
    signal : np.ndarray, shape (n_samples,)
        Raw pupil signal; zero-valued samples mark blink windows.
    blink_ix : np.ndarray or None, shape (n_blinks, 2)
        Blink intervals [[start_sample, end_sample], …] as returned by
        ``pd_obj.get_blinks(eye, "pupil")`` (sample indices, not ms).

    Returns
    -------
    np.ndarray, shape (n_samples,)
        Copy of *signal* with each blink window replaced by a linear ramp
        between the clean sample before and the clean sample after.
        Boundary blinks are filled with a one-sided constant extrapolation.
    """
    if blink_ix is None or len(blink_ix) == 0:
        return signal.copy().astype(np.float64)

    signal_clean = signal.copy().astype(np.float64)
    n_boundary_filled = 0
    for idx_s, idx_e in np.atleast_2d(np.asarray(blink_ix, dtype=int)):
        n_samples = len(signal_clean)
        idx_s = max(0, int(idx_s))
        idx_e = min(n_samples, int(idx_e))
        if idx_e <= idx_s:
            continue
        has_left  = idx_s > 0
        has_right = idx_e < n_samples
        n = idx_e - idx_s
        if has_left and has_right:
            v0 = signal_clean[idx_s - 1]
            v1 = signal_clean[idx_e]
            signal_clean[idx_s:idx_e] = np.linspace(v0, v1, n + 2)[1:-1]
        elif has_right:
            # Recording-start blink: fill with the first post-blink sample
            # (one-sided constant extrapolation).  Preserves filter stability
            # and keeps BPD/EPD fits from seeing a synthetic zero plateau.
            signal_clean[idx_s:idx_e] = signal_clean[idx_e]
            n_boundary_filled += 1
        elif has_left:
            # Recording-end blink: fill with the last pre-blink sample.
            signal_clean[idx_s:idx_e] = signal_clean[idx_s - 1]
            n_boundary_filled += 1
        # Degenerate case (no anchor at all — entire recording is a blink)
        # would leave the window untouched; upstream QA catches this.

    if n_boundary_filled > 0:
        print(
            f"    [_interpolate_blink_windows] filled {n_boundary_filled}/"
            f"{len(blink_ix)} boundary blink(s) by one-sided constant "
            f"extrapolation (event still recorded; signal cleaned for filtering)."
        )
    return signal_clean


# ---------------------------------------------------------------------------
# Core: process one subject / session / task
# ---------------------------------------------------------------------------

def process_subject_session_task(
    subject: str,
    session: str,
    task: str,
    cfg: dict,
    reporter: PupilQAReporter,
) -> None:
    """
    Full preprocessing pipeline for a single recording.

    Steps
    -----
    1.  Load harmonized gaze .fif + events TSV.
    2.  Build PupilData (both eyes) and select eye with fewest missing samples.
    3.  Set events on PupilData for interval-based operations.
    4.  Detect blinks (zero-valued samples).
    5.  Merge blinks < 100 ms apart.
    6.  Linearly interpolate merged blink segments.
    7.  Apply 2 Hz Butterworth low-pass filter.
    8.  Save PupilData pickle + BIDS companion files.
    9.  Create and save pre-probe segments + metadata.
    10. Create and save evoked (trial-locked) segments + metadata.
    """
    reporter.start_subject(subject, session, task)
    t0 = time.time()

    verbose  = cfg.get("verbose", True)
    overwrite = cfg["project"].get("overwrite", True)

    out = _out_dir(cfg, subject, session)
    out.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  sub-{subject}  ses-{session}  task-{task}")
        print(f"{'='*60}")

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    finder = PupilDataFinder(cfg["project"]["data_root"])
    fif_path = finder.find_gaze_fif(subject, session, task)
    tsv_path = finder.find_events_tsv(subject, session, task)

    ch_cfg = cfg.get("pupil_channels", {})
    left_ch  = ch_cfg.get("left", "LPD")
    right_ch = ch_cfg.get("right", "RPD")

    raw = load_pupil_raw(fif_path)
    events_df = load_events_tsv(tsv_path)
    sfreq = raw.info["sfreq"]

    # Verify that at least one pupil channel is present
    has_left  = left_ch in raw.ch_names
    has_right = right_ch in raw.ch_names
    if not has_left and not has_right:
        msg = f"Neither {left_ch} nor {right_ch} found in {fif_path.name}"
        reporter.log_message(msg)
        reporter.finish_subject(STATUS_SKIPPED, msg)
        return

    if verbose:
        print(f"  Loaded: {raw.n_times} samples @ {sfreq:.0f} Hz")
        print(f"  Channels present — {left_ch}: {has_left}  {right_ch}: {has_right}")

    # ------------------------------------------------------------------
    # 2. Build PupilData + select eye
    # ------------------------------------------------------------------
    sel_cfg = cfg["eye_selection"]
    pd_obj, selected_eye, missing_stats = build_pupildata_from_raw(
        raw,
        missing_threshold=sel_cfg["missing_threshold"],
        left_ch=left_ch,
        right_ch=right_ch,
        name=f"sub-{subject}_ses-{session}_task-{task}",
    )
    times_ms = raw.times * 1000.0  # store for numpy segment extraction

    reporter.record_metric("sfreq_hz", sfreq)
    reporter.record_metric("n_samples", raw.n_times)
    reporter.record_metric("selected_eye", selected_eye)
    reporter.record_metric("left_pct_missing", missing_stats["left_pct_missing"])
    reporter.record_metric("right_pct_missing", missing_stats["right_pct_missing"])
    reporter.record_metric("n_events", len(events_df))

    if verbose:
        print(f"  Selected eye            : {selected_eye}")
        print(f"  Missing L/R             : {missing_stats['left_pct_missing']:.1f}% / {missing_stats['right_pct_missing']:.1f}%")

    # ------------------------------------------------------------------
    # 3. Set events on PupilData
    # ------------------------------------------------------------------
    _set_events_from_df(pd_obj, events_df)

    # Save a clean copy of the RAW data for the QA visualizations
    d_raw = pd_obj.copy()

    # ------------------------------------------------------------------
    # 4–7. Blink processing + filtering  (pre-registered)
    # ------------------------------------------------------------------
    blink_cfg = cfg["blink"]
    filt_cfg  = cfg["filter"]

    # Blink detection combines two complementary detectors whose intervals
    # are unioned before the extension/merge/interpolation pipeline:
    #
    #   (a) Amplitude — samples below P80*(1 - amp_frac).  Catches deep
    #       full-closure and strong partial-closure blinks.
    #   (b) Derivative — samples whose median-smoothed |dPD/dt| exceeds
    #       a physiological rate ceiling.  Catches the sharp partial blinks
    #       whose amplitude never crosses (a)'s absolute threshold but
    #       which the 2 Hz low-pass filter still renders as the V-shape
    #       artefacts visible in the pupil timeseries QA PDFs.
    #
    # Union is taken in sample-index space, then _extend_blinks_to_baseline
    # walks each interval outward until it returns to near-baseline so that
    # the interpolation anchors sit at baseline level.
    pupil_raw     = np.asarray(d_raw.data[selected_eye, "pupil"], dtype=np.float64)
    # pypillometry stores missing samples as NaN; restore to 0.0 so that
    # _detect_zero_runs can find the tracker-loss events.
    pupil_raw[np.isnan(pupil_raw)] = 0.0
    min_dur_samps = max(1, int(round(blink_cfg["min_duration_ms"] * sfreq / 1000)))
    zero_ix       = _detect_zero_runs(pupil_raw, min_dur_samps)

    sq_cfg = blink_cfg["square_wave"]
    if blink_cfg.get("detect_vshapes", True):
        sq_ix, sq_info = _detect_square_wave_artefacts(
            pupil_raw,
            sfreq=sfreq,
            min_drop_units=sq_cfg["min_drop_units"],
            max_edge_samples=sq_cfg["max_edge_samples"],
            max_total_ms=sq_cfg["max_total_ms"],
            min_total_ms=sq_cfg["min_total_ms"],
            rebound_frac=sq_cfg["rebound_frac"],
        )
    else:
        sq_ix = np.zeros((0, 2), dtype=int)

    frz_cfg = blink_cfg["freeze"]
    if blink_cfg.get("detect_freezes", True):
        freeze_ix = _detect_freeze_segments(
            pupil_raw,
            sfreq=sfreq,
            threshold_frac=frz_cfg["threshold_frac"],
            max_std=frz_cfg["max_std"],
            min_duration_ms=frz_cfg["min_duration_ms"],
        )
    else:
        freeze_ix = np.zeros((0, 2), dtype=int)

    detected_ix     = _union_intervals(_union_intervals(zero_ix, sq_ix), freeze_ix)
    n_blinks_before = len(detected_ix)
    reporter.record_metric("n_blinks_zero_runs",   len(zero_ix))
    reporter.record_metric("n_blinks_square_wave", len(sq_ix))
    reporter.record_metric("n_blinks_freeze",      len(freeze_ix))
    reporter.record_metric("n_blinks_detected",    n_blinks_before)

    if n_blinks_before > 0:
        p80           = float(np.percentile(pupil_raw[pupil_raw > 0], 80))
        extend_frac   = blink_cfg["extend_threshold_frac"]
        baseline_thr  = p80 * (1.0 - extend_frac)
        max_ext_samps = max(1, int(round(
            blink_cfg["max_extend_ms"] * sfreq / 1000
        )))
        distance_samples = max(1, int(round(
            blink_cfg["merge_distance_ms"] * sfreq / 1000
        )))

        # -- Physiological blinks (for Stage 2 blink_rate / blink_duration) -
        # Freeze segments are always excluded (GP3 tracker artefact, std≈0).
        # What else counts as a physiological blink is controlled by
        # blink.physio_blink_source in config.yaml:
        #   "zero_runs_only"        — only complete tracker-loss events
        #   "zero_runs_and_vshapes" — also includes V-shape partial closures
        physio_source = blink_cfg.get("physio_blink_source", "zero_runs_only")
        if physio_source == "zero_runs_and_vshapes":
            physio_raw_ix = _union_intervals(zero_ix, sq_ix)
        else:
            physio_raw_ix = zero_ix

        if len(physio_raw_ix) > 0:
            physio_ext = _extend_blinks_to_baseline(
                pupil_raw, physio_raw_ix, baseline_thr, max_ext_samps
            )
            physio_blinks_ix = _merge_blink_intervals(physio_ext, distance_samples)
        else:
            physio_blinks_ix = np.zeros((0, 2), dtype=int)

        physio_intervals_obj = PpIntervals(physio_blinks_ix, units=None)
        pd_obj.set_blinks(physio_intervals_obj, eyes=selected_eye, variables="pupil")
        reporter.record_metric("n_physio_blinks", len(physio_blinks_ix))

        # -- Full artefact union (for signal cleaning only) -----------------
        # All detected events (zero-runs + V-shapes + freezes) are used for
        # interpolation so the cleaned signal is free of all artefacts.
        # These intervals are NOT stored as blinks in PupilData.
        extended_ix = _extend_blinks_to_baseline(
            pupil_raw, detected_ix, baseline_thr, max_ext_samps
        )
        merged_blinks_ix = _merge_blink_intervals(extended_ix, distance_samples)

        n_blinks_after = len(merged_blinks_ix)
        reporter.record_metric("n_blinks_after_merge", n_blinks_after)

        d_blinks = pd_obj.copy()

        pupil_arr   = np.asarray(pd_obj.data[selected_eye, "pupil"], dtype=np.float64)
        pupil_clean = _interpolate_blink_windows(pupil_arr, merged_blinks_ix)
        pd_obj.data[selected_eye, "pupil"][:] = pupil_clean
    else:
        reporter.log_message("No blinks detected — skipping interpolation.")
        n_blinks_after = 0
        reporter.record_metric("n_blinks_after_merge", 0)
        d_blinks = pd_obj.copy()

    # Blink sample count — key data-quality metric.
    n_blink_samps = 0
    if n_blinks_after > 0:
        blink_intervals = d_blinks.get_blinks(selected_eye, "pupil")
        if blink_intervals is not None and len(blink_intervals) > 0:
            for idx_s, idx_e in np.atleast_2d(np.asarray(blink_intervals.intervals, dtype=int)):
                n_blink_samps += max(0, idx_e - idx_s)
    pct_blink_samps = round(100 * n_blink_samps / max(raw.n_times, 1), 2)
    reporter.record_metric("n_blink_samples",  n_blink_samps)
    reporter.record_metric("pct_blink_samples", pct_blink_samps)

    pd_obj.pupil_lowpass_filter(
        cutoff=filt_cfg["lowpass_cutoff_hz"],
        order=filt_cfg["lowpass_order"],
    )

    # Re-apply linear interpolation over blink windows AFTER the lowpass.
    # The lowpass filter (filtfilt) creates ringing artefacts at the sharp
    # transition between interpolated regions and real signal.  Overwriting
    # the blink windows with fresh linear interpolation after filtering
    # removes those ripples while preserving physiological fluctuations in
    # valid signal regions.
    if n_blinks_after > 0:
        post_filt = np.asarray(pd_obj.data[selected_eye, "pupil"], dtype=np.float64)
        post_filt = _interpolate_blink_windows(post_filt, merged_blinks_ix)
        pd_obj.data[selected_eye, "pupil"][:] = post_filt

    # ------------------------------------------------------------------
    # 7b. Valid-signal std — flat-signal QA metric
    # Computed on the final preprocessed signal outside all blink windows.
    # A std well below typical hippus amplitude indicates a GP3 calibration
    # loss or gaze outside the sensor range ("frozen" constant signal).
    # Stored here while the signal is in memory; downstream QA audit reads
    # this directly from the JSON report without reloading the pkl.
    # ------------------------------------------------------------------
    _final_sig = np.asarray(pd_obj.data[selected_eye, "pupil"], dtype=np.float64)
    _n_sig = len(_final_sig)
    _blink_mask_qa = np.zeros(_n_sig, dtype=bool)
    if n_blinks_before > 0:
        for _s, _e in merged_blinks_ix:
            _blink_mask_qa[max(0, int(_s)):min(_n_sig, int(_e))] = True
    _valid_sig = _final_sig[~_blink_mask_qa]
    _flat_min_valid_pct = cfg.get("qa_audit", {}).get("flat_signal_min_valid_pct", 30.0)
    _pct_valid = 100.0 * len(_valid_sig) / max(_n_sig, 1)
    if _pct_valid >= _flat_min_valid_pct and len(_valid_sig) >= 10:
        _valid_std_px: Optional[float] = round(float(np.std(_valid_sig)), 3)
    else:
        _valid_std_px = None
    reporter.record_metric("valid_signal_std_px", _valid_std_px)

    if verbose:
        print(f"  Zero-run blinks         : {len(zero_ix)} events  [blink + interpolate]")
        print(f"  V-shape partial blinks  : {len(sq_ix)} events  [blink + interpolate]")
        print(f"  Freeze artefacts        : {len(freeze_ix)} events "
              f"(thr=P80×{1-frz_cfg['threshold_frac']:.2f}, std<{frz_cfg['max_std']:.1f})  [interpolate only]")
        print(f"  Physiological blinks    : {len(physio_blinks_ix)} stored in PupilData")
        print(f"  V-shape detector params : drop≥{sq_cfg['min_drop_units']:.1f} u, "
              f"edge≤{sq_cfg['max_edge_samples']} samp, "
              f"dur∈[{sq_cfg['min_total_ms']:.0f},{sq_cfg['max_total_ms']:.0f}] ms, "
              f"rebound≥{sq_cfg['rebound_frac']:.2f}  → {len(sq_ix)} events")
        print(f"  Union (pre-extend)      : {n_blinks_before}")
        print(f"  Blinks after merge      : {n_blinks_after}")
        print(f"  Blink samples           : {n_blink_samps} ({pct_blink_samps:.1f}%)")

    # ------------------------------------------------------------------
    # 8. Save PupilData pickle + BIDS companion files
    # ------------------------------------------------------------------
    desc_tag = cfg.get("variant_name", "preprocessed")
    pre_base = _fname(subject, session, task, desc_tag, "pupil")
    pkl_path   = out / f"{pre_base}.pkl"
    json_path  = out / f"{pre_base}.json"
    chan_tsv   = out / _fname(subject, session, task, desc_tag, "channels.tsv")
    ev_tsv     = out / _fname(subject, session, task, desc_tag, "events.tsv")
    ev_json    = out / _fname(subject, session, task, desc_tag, "events.json")

    if overwrite or not pkl_path.exists():
        pd_obj.write_file(str(pkl_path))

    _write_preprocessing_sidecar(
        cfg, json_path, task, missing_stats, sfreq, raw.n_times, len(events_df), overwrite
    )
    _write_channels_tsv(missing_stats, chan_tsv, sfreq, overwrite)
    _write_events_tsv(events_df, ev_tsv, ev_json, overwrite)

    reporter.log_message(f"Saved PupilData pickle + companions: {pre_base}.*")

    # ------------------------------------------------------------------
    # 9. QA plots
    # ------------------------------------------------------------------
    qa_out  = out / "qa"
    stem_qa = f"sub-{subject}_ses-{session}_task-{task}_variant-{desc_tag}"

    # Skip if all three QA files already exist and overwrite is disabled
    qa_files = [
        qa_out / f"{stem_qa}_desc-pupil_timeseries.pdf",
        qa_out / f"{stem_qa}_desc-preprocessed_pupil.pdf",
    ]
    if not overwrite and all(p.exists() for p in qa_files):
        reporter.log_message("QA plots already exist — skipped (overwrite=false)")
    else:
        run_pupil_qa(
            d_raw        = d_raw,
            d_blinks     = d_blinks,
            pd_obj       = pd_obj,
            selected_eye = selected_eye,
            qa_dir       = qa_out,
            stem         = stem_qa,
            events_df    = events_df,
        )
        reporter.log_message(f"Saved QA plots → {qa_out.name}/")

    plt.close("all")  # prevent memory warnings in batch runs

    elapsed = round(time.time() - t0, 1)
    reporter.record_metric("elapsed_s", elapsed)

    # ------------------------------------------------------------------
    # 10. Per-subject QA metrics JSON
    # Written to the BIDS subject directory so that pupil_qa_audit.py can
    # discover all processed recordings across runs without relying on the
    # aggregated top-level QA JSON (which is overwritten on each run).
    # ------------------------------------------------------------------
    _qa_json_path = out / f"{_fname(subject, session, task, desc_tag, 'preprocessing_qa.json')}"
    _qa_record = {
        "subject":  subject,
        "session":  session,
        "task":     task,
        "variant":  desc_tag,
        "status":   "success",
        "metrics": {
            "selected_eye":        selected_eye,
            "left_pct_missing":    missing_stats["left_pct_missing"],
            "right_pct_missing":   missing_stats["right_pct_missing"],
            "n_events":            len(events_df),
            "n_blinks_after_merge": n_blinks_after,
            "pct_blink_samples":   pct_blink_samps,
            "valid_signal_std_px": _valid_std_px,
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

def process_all(cfg: dict, reporter: PupilQAReporter) -> None:
    """Auto-discover and process all subjects / sessions / tasks."""
    finder = PupilDataFinder(cfg["project"]["data_root"])

    tasks_include = set(cfg.get("tasks", []))
    tasks_skip    = set(cfg.get("skip_tasks", []))

    subjects          = cfg.get("subjects") or finder.list_subjects()
    sessions_override = cfg.get("sessions")

    for subject in subjects:
        sessions = sessions_override or finder.list_sessions(subject)
        for session in sessions:
            tasks = finder.list_tasks(subject, session)
            for task in tasks:
                if tasks_include and task not in tasks_include:
                    continue
                if task in tasks_skip:
                    continue
                process_subject_session_task(subject, session, task, cfg, reporter)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    """
    Construct the argument parser for the command-line interface.

    Returns
    -------
    argparse.ArgumentParser
        The configured parser for CLI arguments.
    """
    p = argparse.ArgumentParser(
        description="Pupil Preprocessing Pipeline — Wandering Mind Study"
    )
    p.add_argument(
        "--config", "-c",
        default=None,
        help="Path to config YAML (default: config.yaml next to this script)",
    )
    p.add_argument("--subject", "-s", default=None, help="Subject ID (e.g. 09)")
    p.add_argument("--session", "-e", default=None, help="Session ID (e.g. b)")
    p.add_argument("--task",    "-t", default=None, help="Task name (e.g. sartvisual)")
    return p


def _apply_variant(cfg: dict, variant: dict) -> dict:
    """
    Build a per-variant config by deep-merging variant overrides into cfg.

    The variant dict has shape::
        {"name": "...", "blink": {...}, ...}
    Top-level keys other than "name" are merged into cfg (one level deep).
    The "name" is stored as cfg["variant_name"] for output filenaming.
    """
    import copy
    cfg_v = copy.deepcopy(cfg)
    cfg_v["variant_name"] = variant["name"]
    cfg_v.pop("variants", None)  # avoid recursion
    for key, override in variant.items():
        if key == "name":
            continue
        if isinstance(override, dict) and isinstance(cfg_v.get(key), dict):
            cfg_v[key].update(override)
        else:
            cfg_v[key] = override
    return cfg_v


def main() -> None:
    """
    Primary execution entry point for Stage 1.

    Iterates over all `variants` defined in the config (or runs once with
    the base config if no variants are defined).  Each variant produces
    its own set of output files tagged with `desc-{variant_name}`.
    """
    args = _build_parser().parse_args()
    cfg  = load_config(args.config)

    _write_dataset_description(Path(cfg["project"]["derivatives_root"]))

    variants = cfg.get("variants") or [{"name": "preprocessed"}]

    for variant in variants:
        v_name = variant.get("name", "preprocessed")
        print(f"\n{'#'*70}")
        print(f"#  VARIANT: {v_name}")
        print(f"{'#'*70}")
        cfg_v = _apply_variant(cfg, variant)
        reporter = PupilQAReporter(prefix=f"pupil_preprocessing_{v_name}")

        if args.subject and args.session and args.task:
            process_subject_session_task(args.subject, args.session, args.task, cfg_v, reporter)
        else:
            if args.subject:
                cfg_v["subjects"] = [args.subject]
            if args.session:
                cfg_v["sessions"] = [args.session]
            process_all(cfg_v, reporter)

        reporter.print_summary()
        reporter.save(Path(cfg_v["project"]["derivatives_root"]))

        # Write consolidated QA summary CSV + HTML dashboard with pass/fail flags.
        # Uses the valid_signal_std_px metric recorded during processing (no pkl reload).
        qa_thresholds = cfg_v.get("qa_audit", {})
        if qa_thresholds:
            reporter.save_qa_summary_csv(
                qa_thresholds,
                Path(cfg_v["project"]["derivatives_root"]),
                variant_name=v_name,
            )


if __name__ == "__main__":
    main()
