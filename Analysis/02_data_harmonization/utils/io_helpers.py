"""
I/O Helpers for Wandering Mind Data Harmonization Pipeline

This module provides helper classes for:
- Reading XDF/LSL files
- Setting up EEG montage (BC-32)
- Channel type configuration
- Data finding utilities
- Eyetracking utilities

Adapted for the wandering mind project with LSL-based data acquisition.
"""

import os
import glob
from typing import Optional, List

import mne
import numpy as np
from mne.preprocessing.eyetracking import Calibration


# =============================================================================
# MONTAGE HELPER
# =============================================================================

class MontageHelper:
    """
    Helper to set montage and channel types on Raw objects.
    
    Configured for the BC-32 electrode cap used in the wandering mind study.
    """

    # Channel renaming map (uppercase to standard 10-20 names)
    RENAME_MAP = {
        'FP1': 'Fp1',
        'FP2': 'Fp2',
        'FZ': 'Fz',
        'CZ': 'Cz',
        'PZ': 'Pz'
    }

    # Standard EEG channels in BC-32 montage
    EEG_CHANNELS = [
        'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
        'O1', 'O2', 'F7', 'F8', 'T7', 'T8', 'P7', 'P8',
        'Fz', 'Cz', 'Pz', 'FC1', 'FC2', 'CP1', 'CP2',
        'FC5', 'FC6', 'CP5', 'CP6', 'FT9', 'FT10', 'TP9', 'TP10'
    ]

    # Non-EEG channel types
    CHANNEL_TYPES = {
        'IO': 'misc',
        'ECG': 'ecg',
        'R_EYE': 'eog',
        'L_EYE': 'eog',
        'AUDIO': 'stim',
        'PHOTO': 'stim',
        'RESP': 'resp',
        'GSR': 'gsr',
        'triggerStream': 'stim'
    }

    # Channels to mark as bad and drop
    BAD_CHANNELS = ['IO', 'L_EYE']

    def __init__(
        self, 
        montage_filename: str = "BC-32.bvef", 
        line_freq_hz: Optional[int] = 50
    ) -> None:
        """
        Initialize MontageHelper.
        
        Parameters
        ----------
        montage_filename : str
            Name of the montage file (BC-32.bvef)
        line_freq_hz : int, optional
            Power line frequency in Hz (default: 50 for Europe)
        """
        self.montage_filename = montage_filename
        self.line_freq_hz = line_freq_hz

    def resolve_montage_path(self) -> str:
        """
        Resolve the full path to the montage file.
        
        Returns
        -------
        str
            Full path to the montage file
            
        Raises
        ------
        FileNotFoundError
            If montage file is not found
        """
        # Try multiple locations
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(script_dir, "utils", self.montage_filename),
            os.path.join(script_dir, self.montage_filename),
            os.path.join(script_dir, "..", "utils", self.montage_filename),
        ]
        
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        
        raise FileNotFoundError(
            f"Montage file not found: {self.montage_filename}. "
            f"Tried: {candidates}"
        )

    def _rename_channels(self, raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
        """
        Rename channels to standard 10-20 naming convention.
        
        Parameters
        ----------
        raw : mne.io.BaseRaw
            Raw data object
            
        Returns
        -------
        mne.io.BaseRaw
            Raw data with renamed channels
        """
        rename_dict = {}
        for old_name, new_name in self.RENAME_MAP.items():
            if old_name in raw.ch_names:
                rename_dict[old_name] = new_name
        
        if rename_dict:
            raw.rename_channels(rename_dict)
        
        return raw

    def _set_channel_types(self, raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
        """
        Set channel types for EEG and non-EEG channels.
        
        Parameters
        ----------
        raw : mne.io.BaseRaw
            Raw data object
            
        Returns
        -------
        mne.io.BaseRaw
            Raw data with correct channel types
        """
        channel_types = {}
        
        # Set EEG channels
        for ch_name in raw.ch_names:
            if ch_name in self.EEG_CHANNELS:
                channel_types[ch_name] = 'eeg'
            elif ch_name in self.CHANNEL_TYPES:
                channel_types[ch_name] = self.CHANNEL_TYPES[ch_name]
            elif ch_name.startswith('muerto'):
                channel_types[ch_name] = 'misc'
        
        if channel_types:
            raw.set_channel_types(channel_types)
        
        return raw

    def _mark_and_drop_bads(self, raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
        """
        Mark bad channels and drop them.
        
        Parameters
        ----------
        raw : mne.io.BaseRaw
            Raw data object
            
        Returns
        -------
        mne.io.BaseRaw
            Raw data with bad channels dropped
        """
        bads = []
        for ch in self.BAD_CHANNELS:
            if ch in raw.ch_names:
                bads.append(ch)
        
        # Also mark 'muerto' channels as bad
        for ch in raw.ch_names:
            if ch.startswith('muerto'):
                bads.append(ch)
        
        if bads:
            raw.info['bads'] = bads
            raw.drop_channels(raw.info['bads'])
        
        return raw

    def apply(self, raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
        """
        Apply full montage setup to raw data.
        
        Steps:
        1. Rename channels to standard names
        2. Set channel types
        3. Mark and drop bad channels
        4. Apply montage
        5. Set line frequency
        
        Parameters
        ----------
        raw : mne.io.BaseRaw
            Raw data object
            
        Returns
        -------
        mne.io.BaseRaw
            Raw data with montage applied
        """
        # Step 1: Rename channels
        raw = self._rename_channels(raw)
        
        # Step 2: Set channel types
        raw = self._set_channel_types(raw)
        
        # Step 3: Mark and drop bad channels
        raw = self._mark_and_drop_bads(raw)
        
        # Step 4: Apply montage
        montage_path = self.resolve_montage_path()
        montage = mne.channels.read_custom_montage(montage_path)
        raw.set_montage(montage)
        
        # Step 5: Set line frequency
        if self.line_freq_hz is not None:
            raw.info["line_freq"] = int(self.line_freq_hz)
        
        return raw


# =============================================================================
# DATA FINDER
# =============================================================================

class DataFinder:
    """
    Helper to locate input XDF/physio files following BIDS structure.
    
    Expected structure:
    results/sub-{subject}/ses-{session}/physio/sub-{subject}_ses-{session}_task-{task}_physio.xdf
    """

    def __init__(self, data_root: str) -> None:
        """
        Initialize DataFinder.
        
        Parameters
        ----------
        data_root : str
            Root directory containing BIDS-structured data
        """
        self.data_root = os.path.abspath(data_root)

    def find_xdf(self, subject: str, session: str, task: str) -> str:
        """
        Find XDF file for a given subject, session, and task.
        
        Parameters
        ----------
        subject : str
            Subject identifier (e.g., '02')
        session : str
            Session identifier (e.g., 'a')
        task : str
            Task name (e.g., 'sartauditiva')
            
        Returns
        -------
        str
            Full path to XDF file
            
        Raises
        ------
        FileNotFoundError
            If XDF file is not found
        """
        # Clean subject ID
        subject = str(subject).replace('sub-', '')
        
        # Build expected path
        physio_dir = os.path.join(
            self.data_root, 
            f"sub-{subject}", 
            f"ses-{session}", 
            "physio"
        )
        
        # Try exact match first
        xdf_pattern = f"sub-{subject}_ses-{session}_task-{task}_physio.xdf"
        xdf_path = os.path.join(physio_dir, xdf_pattern)
        
        if os.path.exists(xdf_path):
            return xdf_path
        
        # Try glob pattern
        glob_pattern = os.path.join(physio_dir, f"*task-{task}*.xdf")
        matches = glob.glob(glob_pattern)
        
        if matches:
            return matches[0]
        
        raise FileNotFoundError(
            f"No XDF file found for sub-{subject}, ses-{session}, task-{task}. "
            f"Tried: {xdf_path}"
        )

    def find_behavioral(self, subject: str, session: str, task: str) -> str:
        """
        Find behavioral CSV file for a given subject, session, and task.
        
        Parameters
        ----------
        subject : str
            Subject identifier
        session : str
            Session identifier
        task : str
            Task name
            
        Returns
        -------
        str
            Full path to behavioral CSV file
            
        Raises
        ------
        FileNotFoundError
            If behavioral file is not found
        """
        subject = str(subject).replace('sub-', '')
        
        beh_dir = os.path.join(
            self.data_root, 
            f"sub-{subject}", 
            f"ses-{session}", 
            "beh"
        )
        
        # Try exact match
        beh_pattern = f"sub-{subject}_ses-{session}_task-{task}_beh.csv"
        beh_path = os.path.join(beh_dir, beh_pattern)
        
        if os.path.exists(beh_path):
            return beh_path
        
        # Try glob
        glob_pattern = os.path.join(beh_dir, f"*task-{task}*beh.csv")
        matches = glob.glob(glob_pattern)
        
        if matches:
            return matches[0]
        
        raise FileNotFoundError(
            f"No behavioral file found for sub-{subject}, ses-{session}, task-{task}. "
            f"Tried: {beh_path}"
        )

    def list_subjects(self) -> List[str]:
        """
        List all subjects in the data root.
        
        Returns
        -------
        List[str]
            List of subject IDs (without 'sub-' prefix)
        """
        subjects = []
        for item in os.listdir(self.data_root):
            if item.startswith('sub-') and os.path.isdir(
                os.path.join(self.data_root, item)
            ):
                subjects.append(item.replace('sub-', ''))
        return sorted(subjects)

    def list_sessions(self, subject: str) -> List[str]:
        """
        List all sessions for a given subject.
        
        Parameters
        ----------
        subject : str
            Subject identifier
            
        Returns
        -------
        List[str]
            List of session IDs (without 'ses-' prefix)
        """
        subject = str(subject).replace('sub-', '')
        subject_dir = os.path.join(self.data_root, f"sub-{subject}")
        
        sessions = []
        if os.path.exists(subject_dir):
            for item in os.listdir(subject_dir):
                if item.startswith('ses-') and os.path.isdir(
                    os.path.join(subject_dir, item)
                ):
                    sessions.append(item.replace('ses-', ''))
        
        return sorted(sessions)

    def list_tasks(self, subject: str, session: str) -> List[str]:
        """
        List all tasks for a given subject and session.
        
        Parameters
        ----------
        subject : str
            Subject identifier
        session : str
            Session identifier
            
        Returns
        -------
        List[str]
            List of task names
        """
        import re
        
        subject = str(subject).replace('sub-', '')
        physio_dir = os.path.join(
            self.data_root, 
            f"sub-{subject}", 
            f"ses-{session}", 
            "physio"
        )
        
        tasks = []
        if os.path.exists(physio_dir):
            for f in os.listdir(physio_dir):
                if f.endswith('.xdf'):
                    match = re.search(r'task-([^_]+)', f)
                    if match:
                        tasks.append(match.group(1))
        
        return sorted(set(tasks))


def make_eyetracking_mapping(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    mapping_eyetrack = {
        'FPOGX': ('eyegaze', 'px', 'left', 'x'),
        'FPOGY': ('eyegaze', 'px', 'left', 'y'),
        'LPOGX': ('eyegaze', 'deg', 'left', 'x'),
        'LPOGY': ('eyegaze', 'deg', 'left', 'y'),
        'RPOGX': ('eyegaze', 'deg', 'right', 'x'),
        'RPOGY': ('eyegaze', 'deg', 'right', 'y'),
        'BPOGX': ('eyegaze', 'px', 'right', 'x'),
        'BPOGY': ('eyegaze', 'px', 'left', 'y'),
        'LPD': ('pupil', 'px', 'left'),
        'RPD': ('pupil', 'px', 'right'),
    }

    mapping_misc = {
        'TIME': 'misc',
        'TIMETICK': 'misc',
        'FPOGS': 'misc',
        'FPOGD': 'misc',
        'FPOGID': 'misc',
        'FPOGV': 'misc',
        'LPOGV': 'misc',
        'RPOGV': 'misc',
        'BPOGV': 'misc',
        'LPCX': 'misc',
        'LPCY': 'misc',
        'LPS': 'misc',
        'LPV': 'misc',
        'RPCX': 'misc',
        'RPCY': 'misc',
        'RPS': 'misc',
        'RPV': 'misc',
        'BKID': 'stim',
        'BKDUR': 'stim',
        'BKPMIN': 'misc',
    }

    raw = mne.preprocessing.eyetracking.set_channel_types_eyetrack(raw, mapping_eyetrack)
    raw.set_channel_types(mapping_misc)

    raw.info['bads'] = ['TIME', 'TIMETICK']
    raw.drop_channels(raw.info['bads'])

    return raw


def parse_calibration_file(file_path: str):
    positions = []
    gaze_left = []
    gaze_right = []
    avg_error = None
    valid_points = None

    with open(file_path, 'r') as file:
        lines = file.readlines()
        for i, line in enumerate(lines):
            if line.startswith('CALX'):
                _, x_value = line.strip().split(': ')
                try:
                    _, y_value = lines[i + 1].strip().split(': ')
                    positions.append([float(x_value), float(y_value)])
                except IndexError:
                    print("Unexpected end of file while reading CALX value.")
            elif line.startswith('LX'):
                try:
                    _, lx = line.strip().split(': ')
                    _, ly = lines[i + 1].strip().split(': ')
                    _, lv = lines[i + 2].strip().split(': ')
                    if int(lv) == 1:
                        gaze_left.append([float(lx), float(ly)])
                except IndexError:
                    print("Unexpected end of file while reading LX value.")

        for line in reversed(lines):
            if line.startswith('  AVE_ERROR'):
                avg_error = float(line.split(': ')[1])
            elif line.startswith('  VALID_POINTS'):
                valid_points = int(line.split(': ')[1])
            if avg_error is not None and valid_points is not None:
                break

    return positions, gaze_left, gaze_right, avg_error, valid_points


def setup_calibration(file_path: str, eye: str = 'left') -> Calibration:
    positions, gaze_left, gaze_right, avg_error, _ = parse_calibration_file(file_path)

    positions = np.array(positions)
    gaze_left = np.array(gaze_left)
    gaze_right = np.array(gaze_right)

    gaze = gaze_left if eye == 'left' else gaze_right
    offsets = np.linalg.norm(positions - gaze, axis=1)
    max_error = offsets.max()

    calibration = Calibration(
        onset=-10,
        model=f'HV{len(positions)}',
        eye=eye,
        avg_error=avg_error,
        max_error=max_error,
        positions=positions,
        offsets=offsets,
        gaze=gaze,
        screen_size=(0.531, 0.298),
        screen_distance=0.6,
        screen_resolution=(1920, 1080)
    )
    return calibration
