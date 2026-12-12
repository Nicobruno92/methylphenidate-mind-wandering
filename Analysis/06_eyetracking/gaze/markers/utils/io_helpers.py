"""
I/O helpers for the Gaze Markers Pipeline.

Loads pyxations-native Feather files produced by Stage 1 (gaze_preprocessing).
No MNE dependency — data lives entirely in pandas DataFrames after loading.

Output structure produced by Stage 1:
    data/derivatives/sub-XX/ses-Y/gaze/
        sub-XX_ses-Y_task-Z_samples.feather
        sub-XX_ses-Y_task-Z_calib.feather
        sub-XX_ses-Y_task-Z_calib.json
        sub-XX_ses-Y_task-Z_metadata.json
        remodnav_events/
            sub-XX_ses-Y_task-Z_fix.feather
            sub-XX_ses-Y_task-Z_sacc.feather
            sub-XX_ses-Y_task-Z_blink.feather

Public API
----------
GazeDerivativesFinder  – locate Feather files for subject / session / task
load_session           – load all tables for one recording as a SessionData dict
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Temporal overlap + clipping helper
# ---------------------------------------------------------------------------

def _overlap_and_clip(
    events: pd.DataFrame,
    t_lo: float,
    t_hi: float,
) -> pd.DataFrame:
    """
    Return the subset of *events* whose [tStart, tEnd] window overlaps
    [t_lo, t_hi], with tStart/tEnd (and duration when present) clipped to the
    window boundaries.

    This is used by SessionData.get_trial() so that feature extraction sees
    the within-trial portion of each event rather than its full session-level
    duration.  In particular, long fixations that span many consecutive SART
    trials are correctly credited to each overlapping trial with their
    within-trial duration, rather than being assigned entirely to the one
    trial whose midpoint they happen to contain.

    Parameters
    ----------
    events : pd.DataFrame
        REMoDNaV fixations, saccades, or blink table.  Must have tStart and
        tEnd columns (milliseconds).  Rows without these columns are returned
        unchanged.
    t_lo, t_hi : float
        Trial window boundaries in milliseconds (from samples["tSample"]).

    Returns
    -------
    pd.DataFrame — subset of events overlapping the window, with tStart/tEnd/
    duration clipped.  Empty DataFrame (same columns) when no events overlap.
    """
    if events.empty:
        return events.copy()
    if "tStart" not in events.columns or "tEnd" not in events.columns:
        # Cannot do temporal selection — fall back to returning all events
        # (caller can filter further if needed).
        return events.copy()

    overlaps = (events["tStart"] <= t_hi) & (events["tEnd"] >= t_lo)
    if not overlaps.any():
        return pd.DataFrame(columns=events.columns)

    ev = events.loc[overlaps].copy()
    ev["tStart"] = ev["tStart"].clip(lower=t_lo)
    ev["tEnd"]   = ev["tEnd"].clip(upper=t_hi)
    if "duration" in ev.columns:
        ev["duration"] = ev["tEnd"] - ev["tStart"]
        # Clipping can produce zero-duration events at the exact boundary; drop them.
        ev = ev[ev["duration"] > 0].copy()

    return ev.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class SessionData:
    """
    All pyxations-native tables for one subject / session / task.

    Attributes
    ----------
    subject, session, task : str
    samples    : per-sample DataFrame
                 columns: tSample, X, Y, bad, phase, trial_number, trial_label,
                          probe_state_id
    fixations  : REMoDNaV / I-DT fixations
                 columns: tStart, tEnd, duration, xAvg, yAvg, ampDeg, vPeak,
                          eye, phase, trial_number, trial_label, bad,
                          probe_state_id
    saccades   : REMoDNaV saccades
                 columns: tStart, tEnd, duration, xStart, yStart, xEnd, yEnd,
                          ampDeg, vPeak, deg, dir, phase, trial_number,
                          trial_label, probe_state_id
    blinks     : blinks detected by Stage 1 preprocessing (LPV/RPV + coord dropout)
                 columns: tStart, tEnd, duration, phase, trial_number,
                          trial_label, probe_state_id
    probes     : THOUGHT_PROBE-locked state-epoch table (one row per probe)
                 columns: probe_id, probe_index, onset_ms, state_tmin_ms,
                          state_tmax_ms, onset_s, state_tmin_s, state_tmax_s,
                          ontask, probe_response, confidence, depth, trial_type
                 Empty DataFrame when no THOUGHT_PROBE events were present
                 (e.g. resting / narrative recordings).
    metadata   : dict loaded from metadata.json
    calib      : calibration accuracy DataFrame (empty if file absent)
    calib_summary : dict from calib.json (empty if absent)

    The dual-pipeline contract is:
        evoked path → uses ``trial_number`` (set by Stage 1 trial segmentation)
        state  path → uses ``probes`` + ``probe_state_id`` (set by Stage 1
                      compute_probe_state_windows / tag_events_with_probe_state)

    Both column families are populated by Stage 1 and are independent: the
    state path does NOT rely on trial_number to define its window.
    """
    subject:  str
    session:  str
    task:     str
    samples:      pd.DataFrame = field(default_factory=pd.DataFrame)
    fixations:    pd.DataFrame = field(default_factory=pd.DataFrame)
    saccades:     pd.DataFrame = field(default_factory=pd.DataFrame)
    blinks:       pd.DataFrame = field(default_factory=pd.DataFrame)
    probes:       pd.DataFrame = field(default_factory=pd.DataFrame)
    metadata:     dict = field(default_factory=dict)
    calib:        pd.DataFrame = field(default_factory=pd.DataFrame)
    calib_summary: dict = field(default_factory=dict)

    @property
    def sfreq(self) -> float:
        """
        Sampling frequency in Hz, as recorded per-session in the derivatives
        metadata JSON (METHODS §2.0 — the GP3 HD effective rate is ~61 Hz
        with subject-to-subject variability, not the nominal 150 Hz).
        Returns NaN when absent so that missing metadata surfaces loudly
        in downstream feature tables rather than being silently replaced
        with a fictitious fallback.
        """
        return float(self.metadata.get("sfreq_hz", float("nan")))

    @property
    def screen_width(self) -> int:
        return int(self.metadata.get("screen_width", 1920))

    @property
    def screen_height(self) -> int:
        return int(self.metadata.get("screen_height", 1080))

    def trial_numbers(self) -> list[int]:
        """Sorted list of valid trial numbers in the samples table."""
        if "trial_number" not in self.samples.columns:
            return []
        return sorted(
            int(v) for v in self.samples["trial_number"].dropna().unique()
            if int(v) >= 0
        )

    def get_trial(self, trial_number: int) -> "TrialData":
        """
        Slice all tables for one trial.

        Samples are sliced by trial_number (correctly assigned by Stage 1).

        Fixations, saccades, and blinks are selected by *temporal overlap* with
        the trial's sample window and clipped to that window.  Stage 1
        (_reassign_events_by_midpoint) assigns each event a single trial_number
        based on its temporal midpoint.  In the SART, participants frequently
        hold long fixations (5–20 s) spanning many consecutive 2-second trials,
        so midpoint assignment puts the entire fixation into one trial and leaves
        all surrounding trials with fixation_n=0.  Temporal overlap + duration
        clipping gives the scientifically correct per-trial feature: "was this
        event active during trial T, and for how long?"
        """
        def _slice_by_tn(df: pd.DataFrame) -> pd.DataFrame:
            if "trial_number" not in df.columns:
                return pd.DataFrame(columns=df.columns)
            return df[df["trial_number"] == trial_number].reset_index(drop=True)

        samples = _slice_by_tn(self.samples)

        # Derive trial time window from per-sample timestamps (reliable source).
        if len(samples) > 0 and "tSample" in samples.columns:
            t_lo = float(samples["tSample"].min())
            t_hi = float(samples["tSample"].max())
            fixations = _overlap_and_clip(self.fixations, t_lo, t_hi)
            saccades  = _overlap_and_clip(self.saccades,  t_lo, t_hi)
            blinks    = _overlap_and_clip(self.blinks,    t_lo, t_hi)
        else:
            # Fall back to trial_number slicing when sample timestamps are absent.
            fixations = _slice_by_tn(self.fixations)
            saccades  = _slice_by_tn(self.saccades)
            blinks    = _slice_by_tn(self.blinks)

        return TrialData(
            trial_number  = trial_number,
            samples       = samples,
            fixations     = fixations,
            saccades      = saccades,
            blinks        = blinks,
            sfreq         = self.sfreq,
            screen_width  = self.screen_width,
            screen_height = self.screen_height,
        )


@dataclass
class TrialData:
    """
    All pyxations tables sliced to a single SART trial.

    trial_label encodes the full trial_type string from the events TSV, e.g.:
        "go/correct/probe-2/trial-5/distance-3/ONTASK/about-task/…"
    Parse it to extract condition, accuracy, probe_id, distance, ontask, etc.
    """
    trial_number:  int
    samples:       pd.DataFrame
    fixations:     pd.DataFrame
    saccades:      pd.DataFrame
    blinks:        pd.DataFrame
    sfreq:         float = 250.0
    screen_width:  int   = 1920
    screen_height: int   = 1080

    @property
    def label(self) -> str:
        """Full trial_type string (from samples.trial_label)."""
        if "trial_label" in self.samples.columns and len(self.samples) > 0:
            return str(self.samples["trial_label"].iloc[0])
        return ""

    @property
    def duration_ms(self) -> float:
        if "tSample" in self.samples.columns and len(self.samples) > 1:
            return float(
                self.samples["tSample"].iloc[-1] - self.samples["tSample"].iloc[0]
            )
        return float("nan")

    def valid_samples(self) -> pd.DataFrame:
        """Return samples where bad == False (or all samples if column absent)."""
        if "bad" in self.samples.columns:
            return self.samples[~self.samples["bad"]].copy()
        return self.samples.copy()


# ---------------------------------------------------------------------------
# File finder
# ---------------------------------------------------------------------------

class GazeDerivativesFinder:
    """
    Locate pyxations Feather files under data/derivatives/.

    Expected layout (written by gaze_preprocessing.py):
        <derivatives_root>/sub-XX/ses-Y/gaze/
            sub-XX_ses-Y_task-Z_samples.feather
            remodnav_events/
                sub-XX_ses-Y_task-Z_fix.feather
                sub-XX_ses-Y_task-Z_sacc.feather
                sub-XX_ses-Y_task-Z_blink.feather
    """

    def __init__(self, derivatives_root: str | Path) -> None:
        self.root = Path(derivatives_root)

    def _gaze_dir(self, subject: str, session: str) -> Path:
        return self.root / f"sub-{subject}" / f"ses-{session}" / "gaze"

    def _stem(self, subject: str, session: str, task: str) -> str:
        return f"sub-{subject}_ses-{session}_task-{task}"

    def find_samples(self, subject: str, session: str, task: str) -> Path:
        p = self._gaze_dir(subject, session) / f"{self._stem(subject, session, task)}_samples.feather"
        if not p.exists():
            raise FileNotFoundError(f"samples.feather not found: {p}")
        return p

    def find_events(self, subject: str, session: str, task: str,
                    event_type: str) -> Path:
        """event_type: 'fix', 'sacc', or 'blink'"""
        p = (self._gaze_dir(subject, session) / "remodnav_events"
             / f"{self._stem(subject, session, task)}_{event_type}.feather")
        if not p.exists():
            raise FileNotFoundError(f"{event_type}.feather not found: {p}")
        return p

    def list_subjects(self) -> list[str]:
        return sorted(
            m.group(1)
            for d in self.root.glob("sub-*")
            if (m := re.match(r"^sub-(\w+)$", d.name)) and d.is_dir()
        )

    def list_sessions(self, subject: str) -> list[str]:
        return sorted(
            m.group(1)
            for d in (self.root / f"sub-{subject}").glob("ses-*")
            if (m := re.match(r"^ses-(\w+)$", d.name))
               and (d / "gaze").exists()
        )

    def list_tasks(self, subject: str, session: str) -> list[str]:
        return sorted(
            m.group(1)
            for f in self._gaze_dir(subject, session).glob("*_samples.feather")
            if (m := re.search(r"task-(\w+)_samples", f.name))
        )


# ---------------------------------------------------------------------------
# Session loader
# ---------------------------------------------------------------------------

def load_session(
    finder: GazeDerivativesFinder,
    subject: str,
    session: str,
    task: str,
) -> SessionData:
    """
    Load all pyxations Feather tables for one subject / session / task.

    Raises FileNotFoundError if samples.feather is absent (required).
    Missing REMoDNaV event files emit a UserWarning and use empty tables so
    that the pipeline can still compute raw-gaze features even when event
    detection did not produce output (e.g. very short recordings).
    """
    def _read(path: Path) -> pd.DataFrame:
        return pd.read_feather(str(path))

    def _read_if_exists(path: Path, label: str) -> pd.DataFrame:
        if not path.exists():
            warnings.warn(f"{label} not found — skipping", UserWarning, stacklevel=2)
            return pd.DataFrame()
        return _read(path)

    stem = f"sub-{subject}_ses-{session}_task-{task}"
    remodnav_dir = finder._gaze_dir(subject, session) / "remodnav_events"

    samples   = _read(finder.find_samples(subject, session, task))
    fixations = _read_if_exists(remodnav_dir / f"{stem}_fix.feather",   "fix.feather")
    saccades  = _read_if_exists(remodnav_dir / f"{stem}_sacc.feather",  "sacc.feather")
    blinks    = _read_if_exists(remodnav_dir / f"{stem}_blink.feather", "blink.feather")

    metadata: dict = {}
    stem     = f"sub-{subject}_ses-{session}_task-{task}"
    gaze_dir = finder._gaze_dir(subject, session)

    meta_path = gaze_dir / f"{stem}_metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            metadata = json.load(f)
    else:
        warnings.warn("metadata.json not found", UserWarning, stacklevel=2)

    calib = pd.DataFrame()
    calib_summary: dict = {}
    if (p := gaze_dir / f"{stem}_calib.feather").exists():
        calib = _read(p)
    if (p := gaze_dir / f"{stem}_calib.json").exists():
        with open(p) as f:
            calib_summary = json.load(f)

    # State-epoch (THOUGHT_PROBE-locked) probe table.  Stage 1 writes one
    # row per THOUGHT_PROBE with the pre-probe analysis window already
    # computed; Stage 2's state pipeline reads window bounds directly from
    # this file and slices samples/events without going through trial_number.
    probes = pd.DataFrame()
    probes_path = gaze_dir / f"{stem}_desc-state_probes.tsv"
    if probes_path.exists():
        probes = pd.read_csv(probes_path, sep="\t")
    else:
        warnings.warn(
            f"{probes_path.name} not found — state-epoch pipeline will be "
            "skipped for this session.  Re-run Stage 1 (gaze_preprocessing) "
            "to generate it.",
            UserWarning, stacklevel=2,
        )

    return SessionData(
        subject=subject, session=session, task=task,
        samples=samples, fixations=fixations,
        saccades=saccades, blinks=blinks, probes=probes,
        metadata=metadata,
        calib=calib, calib_summary=calib_summary,
    )
