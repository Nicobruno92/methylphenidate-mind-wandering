"""
Trial segmentation, bad-sample flagging, and saccade direction — pyxations-free.

Replaces ``pyxations.PreProcessing.split_all_into_trials`` /
``.bad_samples`` / ``.saccades_direction`` with a small in-repo equivalent so
the I-DT primary pipeline can run without importing pyxations (saves ~15 s of
import time per session and removes a heavy transitive dependency on
remodnav).  Outputs are byte-identical to the pyxations equivalents on the
Wandering-Mind dataset (verified at refactor time).

Convention
----------
Trial assignment for events (fixations / saccades / blinks) uses **midpoint**
containment, not strict containment.  Pyxations used strict (`tStart >=
trial_start AND tEnd <= trial_end`), which rejects ~89% of fixations in
short SART trials (~1000 ms) because they cross a boundary; we previously
patched this with a separate ``_reassign_events_by_midpoint`` pass.  The new
implementation does midpoint assignment in one pass.

Public API
----------
GazeSession                    – dataclass replacing pyxations.PreProcessing.
split_samples_into_trials      – assign trial_number/phase/trial_label to a
                                 samples DataFrame (tSample ∈ [start, end]).
split_events_into_trials       – assign trial_number/phase/trial_label to a
                                 fixations/saccades/blinks DataFrame using
                                 the event midpoint.
flag_bad_samples               – flag samples / fixations / saccades whose
                                 X / Y coordinates fall outside the screen
                                 (or are NaN).
saccades_direction             – populate the ``deg`` and ``dir`` columns
                                 for a saccade DataFrame (atan2 in pixel
                                 space; +x = right, CCW positive).
save_metadata_json             – persist a metadata dict as JSON sidecar.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------

@dataclass
class GazeSession:
    """
    Lightweight container for one preprocessed session.

    Replaces ``pyxations.PreProcessing`` for the I-DT primary pipeline.
    Holds the five canonical DataFrames + a metadata dict + the output path.
    Tables are stored by reference; mutate them via the standalone functions
    in this module rather than methods (keeps this file pyxations-free).
    """
    samples:       pd.DataFrame
    fixations:     pd.DataFrame
    saccades:      pd.DataFrame
    blinks:        pd.DataFrame
    user_messages: pd.DataFrame
    session_path:  Path
    metadata:      dict = field(default_factory=dict)

    def update_metadata(self, **kwargs) -> None:
        """Merge keyword arguments into the metadata dict."""
        self.metadata.update({k: v for k, v in kwargs.items() if v is not None})


# ---------------------------------------------------------------------------
# Trial segmentation
# ---------------------------------------------------------------------------

def _check_nonoverlap(starts: Sequence[float], ends: Sequence[float],
                      key: str) -> None:
    """Raise if any trial window is non-positive or overlaps the next."""
    if len(starts) != len(ends):
        raise ValueError(
            f"[{key}] start_times ({len(starts)}) and end_times "
            f"({len(ends)}) length mismatch."
        )
    for i, (s, e) in enumerate(zip(starts, ends)):
        if not (s < e):
            raise ValueError(
                f"[{key}] non-positive interval at trial {i}: start={s}, end={e}"
            )
        if i < len(starts) - 1 and e > starts[i + 1]:
            raise ValueError(
                f"[{key}] overlapping trials {i}–{i+1}: end={e} > "
                f"next start={starts[i+1]}"
            )


def split_samples_into_trials(
    samples: pd.DataFrame,
    start_times_ms: Sequence[float],
    end_times_ms:   Sequence[float],
    trial_labels:   Sequence[str],
    *,
    phase_key:      str = "sart_trial",
) -> pd.DataFrame:
    """
    Assign ``trial_number`` / ``phase`` / ``trial_label`` to each sample by
    timestamp containment ``tSample ∈ [start, end]``.

    Returns
    -------
    DataFrame with three new columns appended (or overwritten).  Samples
    outside any trial keep the sentinel ``trial_number = -1``, ``phase = ""``,
    ``trial_label = ""``.
    """
    if "tSample" not in samples.columns:
        raise ValueError("samples must have a 'tSample' column")

    _check_nonoverlap(start_times_ms, end_times_ms, phase_key)
    if len(trial_labels) != len(start_times_ms):
        raise ValueError(
            f"[{phase_key}] {len(start_times_ms)} trials but "
            f"{len(trial_labels)} labels"
        )

    df = samples.copy()
    n  = len(df)
    df["trial_number"] = np.full(n, -1, dtype=int)
    df["phase"]        = np.full(n, "",  dtype=object)
    df["trial_label"]  = np.full(n, "",  dtype=object)

    if n == 0:
        return df

    t = df["tSample"].to_numpy()
    starts = np.asarray(start_times_ms, dtype=float)
    ends   = np.asarray(end_times_ms,   dtype=float)

    # Vectorised assignment: for each sample, the trial index is the largest
    # i such that starts[i] <= t.  Then check t <= ends[i] for validity.
    idx = np.searchsorted(starts, t, side="right") - 1
    valid = (idx >= 0) & (idx < len(ends)) & (t <= ends[np.clip(idx, 0, len(ends) - 1)])

    row_idx = np.where(valid)[0]
    trial_nums = idx[valid]
    df.loc[row_idx, "trial_number"] = trial_nums
    df.loc[row_idx, "phase"]        = phase_key
    df.loc[row_idx, "trial_label"]  = [trial_labels[i] for i in trial_nums]
    return df


def split_events_into_trials(
    events: pd.DataFrame,
    start_times_ms: Sequence[float],
    end_times_ms:   Sequence[float],
    trial_labels:   Sequence[str],
    *,
    phase_key:      str = "sart_trial",
) -> pd.DataFrame:
    """
    Assign ``trial_number`` / ``phase`` / ``trial_label`` to each event using
    its **midpoint** ``(tStart + tEnd) / 2``.

    Midpoint assignment is the standard EEG-epoching convention and is
    explicitly required for the SART recordings because trials are short
    (~1000 ms) and fixations / blinks routinely span boundaries — strict
    containment would discard ~89% of fixations.
    """
    if events.empty:
        df = events.copy()
        df["trial_number"] = pd.Series([], dtype=int)
        df["phase"]        = pd.Series([], dtype=object)
        df["trial_label"]  = pd.Series([], dtype=object)
        return df

    if "tStart" not in events.columns or "tEnd" not in events.columns:
        raise ValueError("events must have 'tStart' and 'tEnd' columns")

    _check_nonoverlap(start_times_ms, end_times_ms, phase_key)
    if len(trial_labels) != len(start_times_ms):
        raise ValueError(
            f"[{phase_key}] {len(start_times_ms)} trials but "
            f"{len(trial_labels)} labels"
        )

    df = events.copy()
    n  = len(df)
    df["trial_number"] = np.full(n, -1, dtype=int)
    df["phase"]        = np.full(n, "",  dtype=object)
    df["trial_label"]  = np.full(n, "",  dtype=object)

    t_mid  = (df["tStart"].to_numpy() + df["tEnd"].to_numpy()) / 2.0
    starts = np.asarray(start_times_ms, dtype=float)
    ends   = np.asarray(end_times_ms,   dtype=float)

    idx = np.searchsorted(starts, t_mid, side="right") - 1
    valid = (idx >= 0) & (idx < len(ends)) & (t_mid <= ends[np.clip(idx, 0, len(ends) - 1)])

    row_idx = np.where(valid)[0]
    trial_nums = idx[valid]
    df.loc[df.index[row_idx], "trial_number"] = trial_nums
    df.loc[df.index[row_idx], "phase"]        = phase_key
    df.loc[df.index[row_idx], "trial_label"]  = [trial_labels[i] for i in trial_nums]
    return df


# ---------------------------------------------------------------------------
# Bad-sample flagging
# ---------------------------------------------------------------------------

_BAD_COORD_CANDIDATES = (
    "LX", "LY", "RX", "RY", "X", "Y",
    "xStart", "xEnd", "yStart", "yEnd", "xAvg", "yAvg",
)


def flag_bad_samples(
    df: pd.DataFrame,
    *,
    screen_width:      int,
    screen_height:     int,
    mark_nan_as_bad:   bool = True,
    inclusive_bounds:  bool = True,
) -> pd.DataFrame:
    """
    Flag rows where any present X / Y coordinate falls outside the screen
    bounds (or is NaN, when ``mark_nan_as_bad=True``).

    Mirrors ``pyxations.PreProcessing.bad_samples`` for samples / fixations /
    saccades.  Adds (or overwrites) a boolean ``bad`` column.

    Parameters
    ----------
    df : DataFrame
        Any of samples / fixations / saccades.  Coordinate columns are
        auto-detected from the candidate list (X/Y, LX/LY, RX/RY,
        xStart/xEnd/yStart/yEnd, xAvg/yAvg).
    screen_width, screen_height : int
        Screen bounds in pixels.
    mark_nan_as_bad : bool
        If True, NaN coordinates also flag the row as bad.
    inclusive_bounds : bool
        If True, [0, W] and [0, H] are valid; if False, (0, W) and (0, H).
    """
    out = df.copy()
    coord_cols = [c for c in _BAD_COORD_CANDIDATES if c in out.columns]
    if not coord_cols:
        if "bad" not in out.columns:
            out["bad"] = False
        return out

    xcols = [c for c in coord_cols if c.lower().startswith("x")]
    ycols = [c for c in coord_cols if c.lower().startswith("y")]

    if inclusive_bounds:
        valid_w = np.logical_and.reduce(
            [out[c].ge(0) & out[c].le(screen_width)  for c in xcols]
        ) if xcols else True
        valid_h = np.logical_and.reduce(
            [out[c].ge(0) & out[c].le(screen_height) for c in ycols]
        ) if ycols else True
    else:
        valid_w = np.logical_and.reduce(
            [out[c].gt(0) & out[c].lt(screen_width)  for c in xcols]
        ) if xcols else True
        valid_h = np.logical_and.reduce(
            [out[c].gt(0) & out[c].lt(screen_height) for c in ycols]
        ) if ycols else True

    bad = ~(valid_w & valid_h)
    if mark_nan_as_bad:
        bad = bad | out[coord_cols].isna().any(axis=1).to_numpy()

    out["bad"] = np.asarray(bad, dtype=bool)
    return out


# ---------------------------------------------------------------------------
# Saccade direction
# ---------------------------------------------------------------------------

def saccades_direction(saccades: pd.DataFrame, *, tol_deg: float = 15.0) -> pd.DataFrame:
    """
    Add ``deg`` (angle in degrees) and ``dir`` (cardinal direction) columns
    to a saccade DataFrame.

    Angle is atan2(yEnd - yStart, xEnd - xStart) in degrees, with +x = right
    and CCW positive (matches pyxations convention).  Cardinal direction
    bins on ±90° / ±180° / 0° with half-width ``tol_deg``; saccades outside
    those bands get ``dir = "oblique"``.
    """
    if saccades.empty:
        out = saccades.copy()
        out["deg"] = pd.Series([], dtype=float)
        out["dir"] = pd.Series([], dtype=object)
        return out

    needed = {"xStart", "yStart", "xEnd", "yEnd"}
    missing = needed - set(saccades.columns)
    if missing:
        raise ValueError(f"saccades_direction missing columns: {missing}")

    out = saccades.copy()
    dx = out["xEnd"].to_numpy() - out["xStart"].to_numpy()
    dy = out["yEnd"].to_numpy() - out["yStart"].to_numpy()
    deg = np.degrees(np.arctan2(dy, dx))
    out["deg"] = deg

    direction = np.full(len(out), "oblique", dtype=object)
    direction[np.abs(deg) <= tol_deg]                = "right"
    direction[np.abs(deg - 180.0) <= tol_deg]        = "left"
    direction[np.abs(deg + 180.0) <= tol_deg]        = "left"
    direction[np.abs(deg - 90.0)  <= tol_deg]        = "up"
    direction[np.abs(deg + 90.0)  <= tol_deg]        = "down"
    out["dir"] = direction
    return out


# ---------------------------------------------------------------------------
# Metadata I/O
# ---------------------------------------------------------------------------

def save_metadata_json(metadata: dict, *, out_dir: Path, filename: str) -> None:
    """Write metadata dict as a UTF-8 JSON sidecar (indent=2)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / filename, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
