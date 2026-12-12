"""
I/O Helpers for the Pupil Preprocessing Pipeline.

Pupil channels (LPD, RPD) are embedded in the harmonized gaze .fif files
produced by data_harmonization.  This module locates those files and loads them.

Expected layout (produced by data_harmonization):

    <data_root>/
      sub-<subject>/
        ses-<session>/
          gaze/
            sub-<subject>_ses-<session>_task-<task>_gaze.fif
            sub-<subject>_ses-<session>_task-<task>_events.tsv
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import mne
import pandas as pd


# ---------------------------------------------------------------------------
# File finder
# ---------------------------------------------------------------------------

class PupilDataFinder:
    """
    Locate harmonized gaze .fif files containing pupil channels.

    Parameters
    ----------
    data_root : path-like
        Root directory of the BIDS-structured results (e.g., results/).
    """

    def __init__(self, data_root: str | Path) -> None:
        self.data_root = Path(data_root)

    def find_gaze_fif(self, subject: str, session: str, task: str) -> Path:
        """Return path to the harmonized gaze .fif (raises if missing)."""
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
        """Return path to the harmonized events TSV (raises if missing)."""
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

    def list_subjects(self) -> list[str]:
        """Return sorted list of subject IDs found under data_root."""
        subjects = []
        for d in sorted(self.data_root.iterdir()):
            m = re.match(r"^sub-(\w+)$", d.name)
            if m and d.is_dir():
                subjects.append(m.group(1))
        return subjects

    def list_sessions(self, subject: str) -> list[str]:
        """Return sorted sessions that have a gaze/ subfolder for this subject."""
        subj_dir = self.data_root / f"sub-{subject}"
        sessions = []
        if not subj_dir.exists():
            return sessions
        for d in sorted(subj_dir.iterdir()):
            m = re.match(r"^ses-(\w+)$", d.name)
            if m and d.is_dir() and (d / "gaze").exists():
                sessions.append(m.group(1))
        return sessions

    def list_tasks(self, subject: str, session: str) -> list[str]:
        """Return sorted list of tasks with gaze .fif files for a subject/session."""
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

def load_pupil_raw(
    fif_path: str | Path,
    preload: bool = True,
    verbose: bool = False,
) -> mne.io.BaseRaw:
    """
    Load a harmonized gaze .fif file suppressing MNE naming warnings.

    Parameters
    ----------
    fif_path : path-like
        Path to the .fif file.
    preload : bool
        Load all data into RAM.
    verbose : bool
        MNE verbosity.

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

    Returns a DataFrame with at least columns: onset, duration, trial_type.
    Rows without a trial_type are dropped.
    """
    df = pd.read_csv(str(tsv_path), sep="\t", dtype={"trial_type": str})
    df = df.dropna(subset=["trial_type"]).reset_index(drop=True)
    return df
