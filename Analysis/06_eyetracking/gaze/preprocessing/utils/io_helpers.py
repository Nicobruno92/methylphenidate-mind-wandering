"""
I/O helpers for the Gaze Preprocessing Pipeline.

Provides:
- GazeDataFinder: locate harmonized gaze .fif and events TSV files
- load_gaze_raw:   load a gaze .fif with MNE, suppressing naming warnings
- load_events_tsv: load the companion events TSV as a pandas DataFrame
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path
from typing import Optional

import mne
import pandas as pd


# ---------------------------------------------------------------------------
# File finder
# ---------------------------------------------------------------------------

class GazeDataFinder:
    """
    Locate harmonized gaze files for a given subject / session / task.

    Expected directory layout (produced by data_harmonization):

        <data_root>/
          sub-<subject>/
            ses-<session>/
              gaze/
                sub-<subject>_ses-<session>_task-<task>_gaze.fif
                sub-<subject>_ses-<session>_task-<task>_events.tsv
                sub-<subject>_ses-<session>_task-<task>_events.json
                sub-<subject>_ses-<session>_task-<task>_gaze.json
    """

    def __init__(self, data_root: str | Path) -> None:
        self.data_root = Path(data_root)

    # ------------------------------------------------------------------
    # Single-file lookups
    # ------------------------------------------------------------------

    def find_gaze_fif(self, subject: str, session: str, task: str) -> Path:
        """Return path to the harmonized gaze .fif file (raises if missing)."""
        p = (
            self.data_root
            / f"sub-{subject}"
            / f"ses-{session}"
            / "gaze"
            / f"sub-{subject}_ses-{session}_task-{task}_gaze.fif"
        )
        if not p.exists():
            raise FileNotFoundError(f"Gaze .fif not found: {p}")
        return p

    def find_events_tsv(self, subject: str, session: str, task: str) -> Path:
        """Return path to the events TSV file (raises if missing)."""
        p = (
            self.data_root
            / f"sub-{subject}"
            / f"ses-{session}"
            / "gaze"
            / f"sub-{subject}_ses-{session}_task-{task}_events.tsv"
        )
        if not p.exists():
            raise FileNotFoundError(f"Events TSV not found: {p}")
        return p

    # ------------------------------------------------------------------
    # Discovery helpers
    # ------------------------------------------------------------------

    def list_subjects(self) -> list[str]:
        """Return sorted list of subject IDs found under data_root."""
        subjects = []
        for d in sorted(self.data_root.iterdir()):
            m = re.match(r"^sub-(\w+)$", d.name)
            if m and d.is_dir():
                subjects.append(m.group(1))
        return subjects

    def list_sessions(self, subject: str) -> list[str]:
        """Return sorted list of sessions available for a subject."""
        subj_dir = self.data_root / f"sub-{subject}"
        sessions = []
        if not subj_dir.exists():
            return sessions
        for d in sorted(subj_dir.iterdir()):
            m = re.match(r"^ses-(\w+)$", d.name)
            if m and d.is_dir():
                gaze_dir = d / "gaze"
                if gaze_dir.exists():
                    sessions.append(m.group(1))
        return sessions

    def list_tasks(self, subject: str, session: str) -> list[str]:
        """Return sorted list of tasks available for a subject/session."""
        gaze_dir = self.data_root / f"sub-{subject}" / f"ses-{session}" / "gaze"
        tasks = []
        if not gaze_dir.exists():
            return tasks
        for f in sorted(gaze_dir.iterdir()):
            m = re.search(r"task-(\w+)_gaze\.fif$", f.name)
            if m:
                tasks.append(m.group(1))
        return tasks


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_gaze_raw(
    fif_path: str | Path,
    preload: bool = True,
    verbose: bool = False,
) -> mne.io.BaseRaw:
    """
    Load a gaze .fif file produced by the data harmonization pipeline.

    Suppresses MNE's naming-convention warning (files are named *_gaze.fif
    instead of *_raw.fif by BIDS convention).

    Parameters
    ----------
    fif_path : path-like
        Path to the .fif file.
    preload : bool
        If True, load all data into RAM immediately.
    verbose : bool
        MNE verbosity flag.

    Returns
    -------
    mne.io.RawFIF
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*does not conform to MNE naming.*")
        raw = mne.io.read_raw_fif(str(fif_path), preload=preload, verbose=verbose)
    return raw


def load_events_tsv(tsv_path: str | Path) -> pd.DataFrame:
    """
    Load a BIDS events TSV file.

    Columns guaranteed: onset, duration, trial_type (others may be present).

    Parameters
    ----------
    tsv_path : path-like

    Returns
    -------
    pd.DataFrame with at least columns ['onset', 'duration', 'trial_type'].
    """
    df = pd.read_csv(str(tsv_path), sep="\t", dtype={"trial_type": str})
    # Drop rows with no trial_type (pure timing rows)
    df = df.dropna(subset=["trial_type"]).reset_index(drop=True)
    return df
