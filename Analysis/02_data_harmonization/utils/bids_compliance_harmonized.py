"""
Harmonized BIDS Compliance Utility for Wandering Mind Dataset

This module provides a unified BIDS-compliant I/O interface that supports:
- Multiple data types (EEG, gaze, behavioral)
- Sessions and runs
- Task-specific organization
- Comprehensive metadata handling
- Derivative data management

Combines functionality from both data harmonization and preprocessing pipelines.
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Optional, Union, Any

import mne
import numpy as np
import pandas as pd
from mne_bids import BIDSPath, write_raw_bids, read_raw_bids


class BIDSComplianceHarmonized:
    """
    Unified BIDS compliance handler for the wandering mind dataset.
    
    Supports raw data, epochs, evoked responses, and derivative data
    with full session/run/task hierarchy and comprehensive metadata.
    """

    def __init__(self, bids_root: str, dataset_name: Optional[str] = None) -> None:
        """
        Initialize BIDS compliance handler.
        
        Parameters
        ----------
        bids_root : str
            Root directory for BIDS dataset
        dataset_name : str, optional
            Name of the dataset for description file
        """
        self.bids_root = os.path.abspath(bids_root)
        self.dataset_name = dataset_name or "Wandering Mind Dataset"
        self._ensure_dataset_description()

    def _ensure_dataset_description(self) -> None:
        """Create dataset_description.json if it doesn't exist."""
        os.makedirs(self.bids_root, exist_ok=True)
        desc_path = os.path.join(self.bids_root, "dataset_description.json")
        if os.path.exists(desc_path):
            return
        
        content = {
            "Name": self.dataset_name,
            "BIDSVersion": "1.8.0",
            "DatasetType": "raw",
            "GeneratedBy": [
                {
                    "Name": "Wandering Mind Data Harmonization Pipeline",
                    "Version": "1.0",
                    "Description": "Harmonized BIDS-compliant data processing for wandering mind study",
                }
            ],
            "Date": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        with open(desc_path, "w") as f:
            json.dump(content, f, indent=2)

    def build_bids_path(
        self, 
        subject: str, 
        task: str, 
        session: Optional[str] = None,
        run: Optional[str] = None,
        datatype: str = "eeg",
        suffix: Optional[str] = None,
        extension: str = ".fif"
    ) -> BIDSPath:
        """
        Build a BIDS path with full session/run/task support.
        
        Parameters
        ----------
        subject : str
            Subject identifier (e.g., '01', 'sub-01')
        task : str
            Task name (e.g., 'rest', 'sart')
        session : str, optional
            Session identifier (e.g., '01', 'baseline')
        run : str, optional
            Run number (e.g., '01', '02')
        datatype : str
            Data type (e.g., 'eeg', 'gaze', 'beh')
        suffix : str, optional
            File suffix (defaults to datatype)
        extension : str
            File extension
        
        Returns
        -------
        BIDSPath
            Configured BIDS path object
        """
        # Clean subject ID
        subject = str(subject).replace('sub-', '')
        
        # Build BIDS path
        bids_path = BIDSPath(
            subject=subject,
            session=session,
            run=run,
            task=task,
            datatype=datatype,
            suffix=suffix or datatype,
            extension=extension,
            root=self.bids_root,
            check=False,
        )
        return bids_path

    def write_raw(
        self, 
        raw: mne.io.BaseRaw, 
        subject: str, 
        task: str,
        session: Optional[str] = None,
        run: Optional[str] = None,
        datatype: str = "eeg",
        overwrite: bool = True,
        format: str = "FIF"
    ) -> str:
        """
        Write raw data in BIDS-like format using FIF to preserve montage.
        
        Parameters
        ----------
        raw : mne.io.BaseRaw
            Raw data object
        subject : str
            Subject identifier
        task : str
            Task name
        session : str, optional
            Session identifier
        run : str, optional
            Run identifier
        datatype : str
            Data type (eeg, gaze, etc.)
        overwrite : bool
            Whether to overwrite existing files
        format : str
            Export format (default: FIF to preserve montage)
            
        Returns
        -------
        str
            Path to saved file
        """
        # Clean subject ID
        subject = str(subject).replace('sub-', '')
        
        if datatype == "eeg":
            # Build output directory following BIDS structure
            if session:
                out_dir = os.path.join(
                    self.bids_root, f"sub-{subject}", f"ses-{session}", "eeg"
                )
            else:
                out_dir = os.path.join(
                    self.bids_root, f"sub-{subject}", "eeg"
                )
            os.makedirs(out_dir, exist_ok=True)
            
            # Build filename following BIDS convention
            fname = self._make_bids_basename(
                subject=subject, session=session, task=task,
                run=run, suffix="eeg", extension=".fif"
            )
            out_path = os.path.join(out_dir, fname)
            
            # Save in FIF format (preserves montage/electrode positions)
            raw.save(out_path, overwrite=overwrite, verbose=False)
            
            # Write BIDS sidecar JSON
            sidecar = self._build_extended_sidecar(
                info=raw.info,
                task=task,
                recording_type="continuous",
                recording_duration=raw.times[-1] if raw.times is not None else None,
            )
            json_path = out_path.replace(".fif", ".json")
            with open(json_path, "w") as f:
                json.dump(sidecar, f, indent=2)
            
            # Write channels.tsv
            self._write_complete_channels_tsv(
                out_path=out_path,
                info=raw.info,
                bads_set=set(raw.info.get("bads", [])),
            )
        
        elif datatype == "gaze":
            # Handle gaze data - use FIF for consistency, same pattern as EEG
            if session:
                gaze_dir = os.path.join(
                    self.bids_root, f"sub-{subject}", f"ses-{session}", "gaze"
                )
            else:
                gaze_dir = os.path.join(
                    self.bids_root, f"sub-{subject}", "gaze"
                )
            os.makedirs(gaze_dir, exist_ok=True)

            gaze_basename = self._make_bids_basename(
                subject=subject, session=session, task=task,
                run=run, suffix="gaze", extension=".fif"
            )
            out_path = os.path.join(gaze_dir, gaze_basename)

            # Save in FIF format
            raw.save(out_path, overwrite=overwrite, verbose=False)

            # Write sidecar JSON (same approach as EEG)
            sidecar = self._build_extended_sidecar(
                info=raw.info,
                task=task,
                recording_type="continuous",
                recording_duration=raw.times[-1] if raw.times is not None else None,
            )
            json_path = out_path.replace(".fif", ".json")
            with open(json_path, "w") as f:
                json.dump(sidecar, f, indent=2)

            # Write channels.tsv (same approach as EEG)
            self._write_complete_channels_tsv(
                out_path=out_path,
                info=raw.info,
                bads_set=set(raw.info.get("bads", [])),
            )
        else:
            raise ValueError(f"Unknown datatype: {datatype}")

        # Write events for all data types (in the correct datatype directory)
        self._write_raw_events(
            bids_root=self.bids_root, subject=subject, task=task,
            session=session, run=run, raw=raw, datatype=datatype
        )
        
        return out_path

    def read_raw(
        self, 
        subject: str, 
        task: str,
        session: Optional[str] = None,
        run: Optional[str] = None,
        datatype: str = "eeg",
        preload: bool = False
    ) -> mne.io.BaseRaw:
        """
        Read raw BIDS data (FIF format preferred to preserve montage).
        
        Parameters
        ----------
        subject : str
            Subject identifier
        task : str
            Task name
        session : str, optional
            Session identifier
        run : str, optional
            Run identifier
        datatype : str
            Data type
        preload : bool
            Whether to preload data
        
        Returns
        -------
        mne.io.BaseRaw
            Loaded raw data with montage preserved
        """
        # Clean subject ID
        subject = str(subject).replace('sub-', '')
        
        # Build directory path
        if session:
            data_dir = os.path.join(
                self.bids_root, f"sub-{subject}", f"ses-{session}", datatype
            )
        else:
            data_dir = os.path.join(
                self.bids_root, f"sub-{subject}", datatype
            )
        
        # Build filename
        suffix = "gaze" if datatype == "gaze" else "eeg"
        fname_base = self._make_bids_basename(
            subject=subject, session=session, task=task,
            run=run, suffix=suffix, extension=""
        )
        # Remove trailing underscore if present
        fname_base = fname_base.rstrip('_')
        
        # Try FIF format first (preserves montage)
        fif_path = os.path.join(data_dir, fname_base + ".fif")
        if os.path.exists(fif_path):
            raw = mne.io.read_raw_fif(fif_path, preload=preload, verbose=False)
            return raw
        
        # Fallback: try BrainVision format (legacy files / recordings whose
        # harmonization step never produced the .fif — e.g., the 7 SART
        # recordings with failed trigger acquisition where harmonization
        # raised before write_raw could run).
        vhdr_path = os.path.join(data_dir, fname_base + ".vhdr")
        if os.path.exists(vhdr_path):
            raw = mne.io.read_raw_brainvision(vhdr_path, preload=preload, verbose=False)
            # read_raw_brainvision does NOT apply BIDS sidecar metadata, so
            # all channels default to 'eeg' type. Apply types from
            # _channels.tsv (BIDS sidecar) so downstream set_montage and
            # PyPREP get the right pick_types views, matching the behavior
            # of read_raw_bids.
            # BIDS channels.tsv has no _eeg suffix in its name (only the
            # data file does), so derive it from vhdr_path rather than
            # appending to fname_base which already includes "_eeg".
            channels_tsv_path = vhdr_path.replace("_eeg.vhdr", "_channels.tsv")
            if os.path.exists(channels_tsv_path):
                bids_to_mne_type = {
                    "EEG":    "eeg",
                    "ECG":    "ecg",
                    "EOG":    "eog",
                    "TRIG":   "stim",
                    "RESP":   "resp",
                    "GSR":    "gsr",
                    "MISC":   "misc",
                }
                channels_df = pd.read_csv(channels_tsv_path, sep="\t")
                # Strip BOM that may appear on the first column on Windows-saved files
                channels_df.columns = [c.lstrip("﻿") for c in channels_df.columns]
                channel_types_to_set = {
                    row["name"]: bids_to_mne_type[row["type"]]
                    for _, row in channels_df.iterrows()
                    if row["type"] in bids_to_mne_type
                    and row["name"] in raw.ch_names
                    # don't bother setting EEG (it's already the default)
                    and bids_to_mne_type[row["type"]] != "eeg"
                }
                if channel_types_to_set:
                    raw.set_channel_types(channel_types_to_set)
            return raw
        
        # Fallback: try using mne_bids read_raw_bids
        try:
            bids_path = self.build_bids_path(
                subject=subject, task=task, session=session, run=run, datatype=datatype
            )
            raw = read_raw_bids(bids_path=bids_path, verbose=False)
            if preload:
                try:
                    raw.load_data()
                except Exception:
                    pass
            return raw
        except Exception as e:
            raise FileNotFoundError(
                f"Could not find raw data for sub-{subject}, ses-{session}, "
                f"task-{task}, datatype-{datatype}. "
                f"Tried: {fif_path}, {vhdr_path}. Error: {e}"
            )

    def write_derivative_raw(
        self,
        raw: mne.io.BaseRaw,
        derivatives_root: str,
        subject: str,
        task: str,
        session: Optional[str] = None,
        run: Optional[str] = None,
        desc: Optional[str] = None,
        overwrite: bool = True,
        bad_channels_pre_interp: Optional[List[str]] = None
    ) -> str:
        """
        Write processed raw data to derivatives folder.
        
        Parameters
        ----------
        raw : mne.io.BaseRaw
            Raw data object to save
        derivatives_root : str
            Root directory for derivatives
        subject : str
            Subject identifier
        task : str
            Task name
        session : str, optional
            Session identifier
        run : str, optional
            Run identifier
        desc : str, optional
            Description suffix (e.g., 'icaClean', 'csd')
        overwrite : bool
            Whether to overwrite existing files
        bad_channels_pre_interp : List[str], optional
            List of bad channels before interpolation (for metadata)
        
        Returns
        -------
        str
            Path to saved file
        """
        out_dir = self._deriv_dir(
            derivatives_root, subject, session=session, datatype="eeg"
        )
        fname = self._make_deriv_fname(
            subject, task, session=session, run=run,
            suffix="eeg", desc=desc, extension=".fif"
        )
        out_path = os.path.join(out_dir, fname)
        raw.save(out_path, overwrite=overwrite)
        
        # Build sidecar metadata
        sidecar = self._build_extended_sidecar(
            info=raw.info,
            task=task,
            recording_type="continuous",
            recording_duration=raw.times[-1] if raw.times is not None else None,
        )
        
        # Add processing description
        if desc:
            sidecar["ProcessingDescription"] = desc
        
        # Add bad channels info if provided
        if bad_channels_pre_interp:
            sidecar["BadChannelsPreInterpolation"] = bad_channels_pre_interp
        
        with open(out_path.replace(".fif", ".json"), "w") as f:
            json.dump(sidecar, f, indent=2)

        # Write channels.tsv
        self._write_complete_channels_tsv(
            out_path=out_path,
            info=raw.info,
            bads_set=set(raw.info.get("bads", [])),
        )
        
        return out_path

    def write_derivative_epochs(
        self,
        epochs: mne.Epochs,
        derivatives_root: str,
        subject: str,
        task: str,
        session: Optional[str] = None,
        run: Optional[str] = None,
        desc: Optional[str] = None,
        overwrite: bool = True,
        condition_metadata: Optional[Dict[str, str]] = None
    ) -> str:
        """
        Write epoched data with comprehensive metadata.
        
        Parameters
        ----------
        epochs : mne.Epochs
            Epochs object to save
        derivatives_root : str
            Root directory for derivatives
        subject : str
            Subject identifier
        task : str
            Task name
        session : str, optional
            Session identifier
        run : str, optional
            Run identifier
        desc : str, optional
            Description suffix
        overwrite : bool
            Whether to overwrite existing files
        condition_metadata : dict, optional
            Additional condition metadata (stim, resp, mind, etc.)
        
        Returns
        -------
        str
            Path to saved file
        """
        out_dir = self._deriv_dir(
            derivatives_root, subject, session=session, datatype="eeg"
        )
        fname = self._make_deriv_fname(
            subject, task, session=session, run=run, 
            suffix="epo", desc=desc, extension=".fif"
        )
        out_path = os.path.join(out_dir, fname)
        epochs.save(out_path, overwrite=overwrite)
        
        # Build extended sidecar metadata
        epoch_len = float(epochs.tmax - epochs.tmin) if epochs.tmax is not None and epochs.tmin is not None else None
        total_duration = float(len(epochs)) * epoch_len if epoch_len is not None else None
        
        sidecar = self._build_extended_sidecar(
            info=epochs.info,
            task=task,
            recording_type="epoched",
            recording_duration=total_duration,
        )
        
        # Add epoch-specific fields
        sidecar.update({
            "EpochCount": int(len(epochs)),
            "Tmin": float(epochs.tmin),
            "Tmax": float(epochs.tmax),
        })
        
        # Add condition metadata if provided
        if condition_metadata:
            sidecar.update(condition_metadata)
        
        with open(out_path.replace(".fif", ".json"), "w") as f:
            json.dump(sidecar, f, indent=2)

        # Write channels.tsv
        self._write_complete_channels_tsv(
            out_path=out_path,
            info=epochs.info,
            bads_set=set(epochs.info.get("bads", [])),
        )

        # Write events.tsv
        self._write_epochs_events(out_path, epochs)
        
        return out_path

    def write_derivative_evoked(
        self,
        evoked: mne.Evoked,
        derivatives_root: str,
        subject: str,
        task: str,
        session: Optional[str] = None,
        run: Optional[str] = None,
        condition_metadata: Optional[Dict[str, str]] = None,
        overwrite: bool = True
    ) -> str:
        """
        Write evoked response with condition metadata.
        
        Parameters
        ----------
        evoked : mne.Evoked
            Evoked response to save
        derivatives_root : str
            Root directory for derivatives
        subject : str
            Subject identifier
        task : str
            Task name
        session : str, optional
            Session identifier
        run : str, optional
            Run identifier
        condition_metadata : dict, optional
            Condition metadata (stim, resp, mind, conf, immersion)
        overwrite : bool
            Whether to overwrite existing files
        
        Returns
        -------
        str
            Path to saved file
        """
        out_dir = self._deriv_dir(
            derivatives_root, subject, session=session, datatype="eeg"
        )
        
        # Create condition-based filename
        if condition_metadata:
            cond_str = "_".join([v for v in condition_metadata.values() if v])
            desc = f"cond-{cond_str}"
        else:
            desc = None
            
        fname = self._make_deriv_fname(
            subject, task, session=session, run=run,
            suffix="ave", desc=desc, extension=".fif"
        )
        out_path = os.path.join(out_dir, fname)
        evoked.save(out_path, overwrite=overwrite)
        
        # Build metadata
        sidecar = self._build_extended_sidecar(
            info=evoked.info,
            task=task,
            recording_type="average",
            recording_duration=None,
        )
        
        # Add evoked-specific fields
        sidecar.update({
            "Comment": evoked.comment or "Evoked response",
            "Nave": int(evoked.nave),
            "Tmin": float(evoked.tmin),
            "Tmax": float(evoked.tmax),
        })
        
        # Add condition metadata
        if condition_metadata:
            sidecar.update(condition_metadata)
        
        with open(out_path.replace(".fif", ".json"), "w") as f:
            json.dump(sidecar, f, indent=2)

        return out_path

    # ---------- Helper Methods ----------
    
    def _make_bids_basename(
        self, 
        subject: str, 
        session: Optional[str], 
        task: str, 
        run: Optional[str] = None,
        suffix: str = "eeg", 
        extension: str = ".vhdr"
    ) -> str:
        """Create BIDS-compliant basename with full hierarchy."""
        parts = [f"sub-{subject}"]
        
        if session:
            parts.append(f"ses-{session}")
        if task:
            parts.append(f"task-{task}")
        if run:
            parts.append(f"run-{run}")
            
        parts.append(f"{suffix}{extension}")
        return "_".join(parts)

    def _deriv_dir(
        self, 
        derivatives_root: str, 
        subject: str, 
        session: Optional[str] = None,
        datatype: str = "eeg"
    ) -> str:
        """Create derivatives directory path."""
        parts = [os.path.abspath(derivatives_root), f"sub-{subject}"]
        if session:
            parts.append(f"ses-{session}")
        parts.append(datatype)
        
        out_dir = os.path.join(*parts)
        os.makedirs(out_dir, exist_ok=True)
        return out_dir

    def _make_deriv_fname(
        self, 
        subject: str, 
        task: str, 
        session: Optional[str] = None,
        run: Optional[str] = None,
        suffix: str = "eeg", 
        desc: Optional[str] = None, 
        extension: str = ".fif"
    ) -> str:
        """Create derivative filename with full hierarchy."""
        parts = [f"sub-{subject}"]
        
        if session:
            parts.append(f"ses-{session}")
        if task:
            parts.append(f"task-{task}")
        if run:
            parts.append(f"run-{run}")
        if desc:
            parts.append(f"desc-{desc}")
            
        parts.append(f"{suffix}{extension}")
        return "_".join(parts)

    def _write_raw_events(
        self,
        bids_root: str,
        subject: str,
        task: str,
        session: Optional[str] = None,
        run: Optional[str] = None,
        raw: mne.io.BaseRaw = None,
        datatype: str = "eeg",
    ) -> None:
        """Write events.tsv and events.json for raw data."""
        try:
            annotations = getattr(raw, "annotations", None)
            if annotations is None or len(annotations) == 0:
                return

            sf = float(raw.info.get("sfreq", 0.0) or 0.0)
            _, event_id = mne.events_from_annotations(raw)
            id_map = {str(k): int(v) for k, v in event_id.items()} if event_id else {}

            # Check for TriggerCorrector dataframe
            tc_df = getattr(raw, '_trigger_corrector_df', None)

            rows = []
            for idx, ann in enumerate(annotations):
                desc = ann["description"]
                onset = float(ann["onset"])
                duration = float(ann["duration"]) if ann["duration"] is not None else 0.0
                sample = int(round(onset * sf)) if sf > 0 else 0
                value = id_map.get(str(desc), None)

                row = {
                    "onset": onset,
                    "duration": duration,
                    "sample": sample,
                    "value": value if value is not None else "n/a",
                    "trial_type": str(desc),
                }

                # Add extra columns from TriggerCorrector if available
                if tc_df is not None and idx < len(tc_df):
                    extra_cols = ['rt', 'stim_timestamp', 'response_timestamp',
                                  'rt_2nd', 'stim_timestamp_2nd', 'response_timestamp_2nd',
                                  'correctness']
                    for col in extra_cols:
                        if col in tc_df.columns:
                            val = tc_df.iloc[idx][col]
                            if pd.notna(val):
                                if hasattr(val, 'isoformat'):
                                    row[col] = val.isoformat()
                                else:
                                    row[col] = val
                            else:
                                row[col] = None

                rows.append(row)

            df = pd.DataFrame(rows)

            # Build events file path in the correct datatype directory
            events_dir = os.path.join(
                os.path.abspath(bids_root), f"sub-{subject}"
            )
            if session:
                events_dir = os.path.join(events_dir, f"ses-{session}")
            events_dir = os.path.join(events_dir, datatype)
            
            events_basename = self._make_bids_basename(
                subject=subject, session=session, task=task, run=run,
                suffix="events", extension=".tsv"
            )
            events_tsv = os.path.join(events_dir, events_basename)
            
            os.makedirs(os.path.dirname(events_tsv), exist_ok=True)
            df.to_csv(events_tsv, sep="\t", index=False)

            # Write JSON sidecar
            events_json = events_tsv.replace(".tsv", ".json")
            meta = {
                "onset": {
                    "Description": (
                        "Onset (in seconds) of the event from the beginning of the first datapoint. "
                        "Negative onsets account for events before the first stored data point."
                    ),
                    "Units": "s",
                },
                "duration": {
                    "Description": (
                        "Duration of the event in seconds from onset. Must be zero, positive, or 'n/a' if unavailable. "
                        "A zero value indicates an impulse event."
                    ),
                    "Units": "s",
                },
                "sample": {
                    "Description": "The event onset time in number of sampling points. First sample is 0.",
                },
                "value": {
                    "Description": "The event code (also known as trigger code or event ID) associated with the event.",
                },
                "trial_type": {
                    "Description": "The type, category, or name of the event.",
                },
            }
            if id_map:
                meta["event_id"] = id_map
            with open(events_json, "w") as f:
                json.dump(meta, f, indent=2)
        except Exception:
            pass

    def _write_gaze_metadata(self, gaze_filepath: str, raw: mne.io.BaseRaw, task: str) -> None:
        """Write gaze-specific metadata."""
        gaze_metadata = {
            "TaskName": task,
            "Manufacturer": "Gazepoint GP3",
            "PowerLineFrequency": "n/a",
            "SamplingFrequency": raw.info['sfreq'],
            "SoftwareFilters": "n/a",
            "RecordingDuration": raw.times[-1],
            "RecordingType": "continuous",
            "GazeChannelCount": len(raw.ch_names)
        }
        
        # Derive JSON path from FIF filepath (strip extension and add .json)
        base, _ = os.path.splitext(gaze_filepath)
        metadata_path = base + '.json'
        with open(metadata_path, 'w') as f:
            json.dump(gaze_metadata, f, indent=4)

    def _write_epochs_events(self, out_path: str, epochs: mne.Epochs) -> None:
        """Write events.tsv for epochs."""
        try:
            ev = np.array(epochs.events)
            if ev.size:
                sf = float(epochs.info["sfreq"])
                onsets = ev[:, 0] / sf
                durations = np.zeros(len(onsets))
                ids = ev[:, 2]
                
                # Reverse map to strings if available
                id_to_desc = {v: k for k, v in (epochs.event_id or {}).items()}
                descriptions = [id_to_desc.get(int(i), str(int(i))) for i in ids]
                
                df = pd.DataFrame({
                    "onset": onsets,
                    "duration": durations,
                    "description": descriptions,
                    "event_id": ids.astype(int),
                })
                
                tsv_path = out_path.replace(".fif", "_events.tsv")
                df.to_csv(tsv_path, sep="\t", index=False)
                
                # Save mapping JSON
                meta_path = tsv_path.replace(".tsv", ".json")
                with open(meta_path, "w") as f:
                    json.dump(
                        {"event_id": {str(k): int(v) for k, v in (epochs.event_id or {}).items()}}, 
                        f, indent=2
                    )
        except Exception:
            pass

    def _write_complete_channels_tsv(
        self, 
        out_path: str, 
        info: mne.Info, 
        bads_set: Optional[set[str]] = None
    ) -> None:
        """Write comprehensive channels.tsv file."""
        try:
            channel_names = list(info.get("ch_names", []))
            if not channel_names:
                return

            sampling_frequency = float(info.get("sfreq", 0.0) or 0.0)
            low_cutoff = info.get("highpass", None)
            high_cutoff = info.get("lowpass", None)

            def _describe_and_units(channel_type: str) -> tuple[str, str]:
                ch = (channel_type or "").upper()
                if ch == "EEG":
                    return "ElectroEncephaloGram", "µV"
                if ch == "EOG":
                    return "ElectroOculoGram", "µV"
                if ch == "EMG":
                    return "ElectroMyoGram", "µV"
                if ch == "ECG":
                    return "ElectroCardioGram", "µV"
                if ch == "EOG":
                    return "ElectroOculoGram", "µV"
                return ch if ch else "unknown", "µV"

            rows = []
            bads = set(bads_set or [])
            for idx, name in enumerate(channel_names):
                ch_type = mne.io.pick.channel_type(info, idx)
                desc, units = _describe_and_units(ch_type)
                status = "bad" if name in bads else "good"
                status_desc = "pre-interpolation bad" if status == "bad" else "n/a"
                rows.append({
                    "name": name,
                    "type": ch_type.upper() if isinstance(ch_type, str) else str(ch_type),
                    "units": units,
                    "low_cutoff": float(low_cutoff) if low_cutoff is not None else None,
                    "high_cutoff": float(high_cutoff) if high_cutoff is not None else None,
                    "description": desc,
                    "sampling_frequency": sampling_frequency,
                    "status": status,
                    "status_description": status_desc,
                })

            df = pd.DataFrame(rows)
            tsv_path = out_path.replace(".fif", "_channels.tsv")
            df.to_csv(tsv_path, sep="\t", index=False)
        except Exception:
            pass

    def _compute_channel_type_counts(self, info: mne.Info) -> dict[str, int]:
        """Compute counts per channel type from MNE info."""
        counts: dict[str, int] = {}
        for idx, _ in enumerate(info.get("chs", [])):
            try:
                t = mne.channel_type(info, idx)
            except Exception:
                t = "unknown"
            t_u = t.upper() if isinstance(t, str) else str(t)
            counts[t_u] = counts.get(t_u, 0) + 1
        return counts

    def _build_extended_sidecar(
        self, 
        info: mne.Info, 
        task: str, 
        recording_type: str, 
        recording_duration: Optional[float]
    ) -> dict:
        """Build extended JSON sidecar fields shared across derivatives."""
        counts = self._compute_channel_type_counts(info)
        sidecar = {
            "TaskName": task,
            "Manufacturer": info.get("manufacturer", "n/a") or "n/a",
            "PowerLineFrequency": info.get("line_freq", None),
            "SamplingFrequency": info.get("sfreq", None),
            "SoftwareFilters": "n/a",
            "RecordingDuration": float(recording_duration) if recording_duration is not None else None,
            "RecordingType": recording_type,
            "EEGReference": "n/a",
            "EEGGround": info.get("custom_ref_applied", "n/a") if isinstance(info.get("custom_ref_applied", None), str) else "n/a",
            "EEGPlacementScheme": "based on the extended 10/20 system",
            "EEGChannelCount": counts.get("EEG", 0),
            "EOGChannelCount": counts.get("EOG", 0),
            "ECGChannelCount": counts.get("ECG", 0),
            "EMGChannelCount": counts.get("EMG", 0),
            "MiscChannelCount": counts.get("MISC", 0),
            "TriggerChannelCount": counts.get("STIM", 0) + counts.get("TRIG", 0),
        }
        return sidecar

    # ---------- Reading Methods ----------
    
    def read_derivative_epochs(
        self,
        derivatives_root: str,
        subject: str,
        task: str,
        session: Optional[str] = None,
        run: Optional[str] = None,
        desc: Optional[str] = None,
        preload: bool = False,
        proj: Union[bool, str] = True,
    ) -> mne.Epochs:
        """
        Read derivative epochs.
        
        Parameters
        ----------
        derivatives_root : str
            Root directory for derivatives
        subject : str
            Subject identifier
        task : str
            Task name
        session : str, optional
            Session identifier
        run : str, optional
            Run identifier
        desc : str, optional
            Description suffix
        preload : bool
            Whether to preload data
        proj : bool or str
            Whether to apply projections
        
        Returns
        -------
        mne.Epochs
            Loaded epochs
        """
        out_dir = self._deriv_dir(
            derivatives_root, subject, session=session, datatype="eeg"
        )
        fname = self._make_deriv_fname(
            subject, task, session=session, run=run,
            suffix="epo", desc=desc, extension=".fif"
        )
        path = os.path.join(out_dir, fname)
        
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        
        try:
            epochs = mne.read_epochs(path, proj=proj, preload=preload, verbose=False)
        except TypeError:
            # Older MNE versions may not support proj kwarg
            epochs = mne.read_epochs(path, preload=preload, verbose=False)
        return epochs

    def read_derivative_evoked(
        self,
        derivatives_root: str,
        subject: str,
        task: str,
        session: Optional[str] = None,
        run: Optional[str] = None,
        condition_metadata: Optional[Dict[str, str]] = None
    ) -> Optional[mne.Evoked]:
        """
        Read derivative evoked response.
        
        Parameters
        ----------
        derivatives_root : str
            Root directory for derivatives
        subject : str
            Subject identifier
        task : str
            Task name
        session : str, optional
            Session identifier
        run : str, optional
            Run identifier
        condition_metadata : dict, optional
            Condition metadata for filename construction
        
        Returns
        -------
        mne.Evoked or None
            Loaded evoked response or None if not found
        """
        out_dir = self._deriv_dir(
            derivatives_root, subject, session=session, datatype="eeg"
        )
        
        # Create condition-based filename
        if condition_metadata:
            cond_str = "_".join([v for v in condition_metadata.values() if v])
            desc = f"cond-{cond_str}"
        else:
            desc = None
            
        fname = self._make_deriv_fname(
            subject, task, session=session, run=run,
            suffix="ave", desc=desc, extension=".fif"
        )
        path = os.path.join(out_dir, fname)
        
        if os.path.exists(path):
            evoked = mne.read_evokeds(path, verbose=False)
            return evoked[0] if evoked else None
        else:
            print(f"Evoked file not found: {path}")
            return None


# ---------- Convenience Functions ----------
# Maintain backward compatibility with original function-based interface

def make_bids_basename(
    subject: str, 
    session: Optional[str], 
    task: str, 
    suffix: str, 
    extension: str, 
    desc: Optional[str] = None,
    run: Optional[str] = None
) -> str:
    """
    Create a BIDS-compliant basename (backward compatibility function).
    
    Parameters
    ----------
    subject : str
        Subject ID
    session : str or None
        Session ID
    task : str
        Task name
    suffix : str
        Data suffix (e.g., 'eeg', 'gaze')
    extension : str
        File extension
    desc : str, optional
        Description
    run : str, optional
        Run number
    
    Returns
    -------
    str
        BIDS-compliant basename
    """
    parts = [f"sub-{subject}"]
    
    if session:
        parts.append(f"ses-{session}")
    if task:
        parts.append(f"task-{task}")
    if run:
        parts.append(f"run-{run}")
    if desc:
        parts.append(f"desc-{desc}")
        
    parts.append(f"{suffix}{extension}")
    return "_".join(parts)


def save_raw_bids_compliant(
    subject: str, 
    session: str, 
    task: str, 
    data_type: str, 
    raw: mne.io.BaseRaw, 
    root_folder: str,
    run: Optional[str] = None
) -> None:
    """
    Save raw data in BIDS-compliant format (backward compatibility function).
    
    Parameters
    ----------
    subject : str
        Subject ID
    session : str
        Session ID
    task : str
        Task name
    data_type : str
        Data type (e.g., 'eeg', 'gaze')
    raw : mne.io.Raw
        Raw data to be saved
    root_folder : str
        Root folder for BIDS data
    run : str, optional
        Run number
    """
    bids_handler = BIDSComplianceHarmonized(root_folder)
    bids_handler.write_raw(
        raw=raw, 
        subject=subject, 
        task=task, 
        session=session, 
        run=run,
        datatype=data_type
    )


def save_epoched_bids(
    epoched_data: mne.Epochs, 
    root_path: str, 
    subject: str, 
    session: str, 
    task: str, 
    data: str, 
    desc: Optional[str], 
    events: np.ndarray, 
    event_id: Dict[str, int],
    run: Optional[str] = None
) -> None:
    """
    Save epoched data in BIDS format (backward compatibility function).
    
    Parameters
    ----------
    epoched_data : mne.Epochs
        The epoched data to be saved
    root_path : str
        The root path of the BIDS dataset
    subject : str
        Subject ID
    session : str
        Session ID
    task : str
        Task name
    data : str
        Data type
    desc : str, optional
        Descriptor for the dataset
    events : np.ndarray
        Events array
    event_id : dict
        Event ID mapping
    run : str, optional
        Run number
    """
    if not isinstance(epoched_data, mne.Epochs):
        raise ValueError("epoched_data must be an instance of mne.Epochs")
    
    bids_handler = BIDSComplianceHarmonized(root_path)
    bids_handler.write_derivative_epochs(
        epochs=epoched_data,
        derivatives_root=root_path,
        subject=subject,
        task=task,
        session=session,
        run=run,
        desc=desc
    )


def save_evoked(
    evoked: mne.Evoked, 
    derivatives_folder: str, 
    subject: str, 
    session: str, 
    task: str, 
    data: str, 
    stim: str, 
    resp: str, 
    mind: str, 
    conf: str, 
    immersion: str,
    run: Optional[str] = None
) -> str:
    """
    Save evoked object with condition metadata (backward compatibility function).
    
    Parameters
    ----------
    evoked : mne.Evoked
        The evoked object to save
    derivatives_folder : str
        Root folder where the data will be saved
    subject : str
        The subject ID
    session : str
        The session ID
    task : str
        The task name
    data : str
        The type of data
    stim : str
        The stimulus condition
    resp : str
        The response condition
    mind : str
        The mind condition
    conf : str
        The confidence condition
    immersion : str
        The immersion condition
    run : str, optional
        Run number
    
    Returns
    -------
    str
        The full path to the saved file
    """
    condition_metadata = {
        "stim": stim,
        "resp": resp,
        "mind": mind,
        "conf": conf,
        "immersion": immersion
    }
    
    bids_handler = BIDSComplianceHarmonized(derivatives_folder)
    return bids_handler.write_derivative_evoked(
        evoked=evoked,
        derivatives_root=derivatives_folder,
        subject=subject,
        task=task,
        session=session,
        run=run,
        condition_metadata=condition_metadata
    )


def load_evoked(
    derivatives_folder: str, 
    subject: str, 
    session: str, 
    task: str, 
    data: str, 
    stim: str, 
    resp: str, 
    mind: str, 
    conf: str, 
    immersion: str,
    run: Optional[str] = None
) -> Optional[mne.Evoked]:
    """
    Load evoked object with condition metadata (backward compatibility function).
    
    Parameters
    ----------
    derivatives_folder : str
        Root folder where the data is stored
    subject : str
        The subject ID
    session : str
        The session ID
    task : str
        The task name
    data : str
        The type of data
    stim : str
        The stimulus condition
    resp : str
        The response condition
    mind : str
        The mind condition
    conf : str
        The confidence condition
    immersion : str
        The immersion condition
    run : str, optional
        Run number
    
    Returns
    -------
    mne.Evoked or None
        The loaded evoked object, or None if file does not exist
    """
    condition_metadata = {
        "stim": stim,
        "resp": resp,
        "mind": mind,
        "conf": conf,
        "immersion": immersion
    }
    
    bids_handler = BIDSComplianceHarmonized(derivatives_folder)
    return bids_handler.read_derivative_evoked(
        derivatives_root=derivatives_folder,
        subject=subject,
        task=task,
        session=session,
        run=run,
        condition_metadata=condition_metadata
    )


def read_epochs(
    root_path: str, 
    subject: str, 
    session: str, 
    task: str, 
    data: str, 
    desc: Optional[str] = None,
    run: Optional[str] = None
) -> tuple[mne.Epochs, np.ndarray]:
    """
    Read epoched data from BIDS-compliant file (backward compatibility function).
    
    Parameters
    ----------
    root_path : str
        Root path to the BIDS dataset
    subject : str
        Subject ID
    session : str
        Session ID
    task : str
        Task name
    data : str
        Data type, e.g., 'eeg' or 'gaze'
    desc : str, optional
        Description for the data
    run : str, optional
        Run number
    
    Returns
    -------
    tuple
        (epochs, events) - The loaded epochs object and events array
    """
    bids_handler = BIDSComplianceHarmonized(root_path)
    epochs = bids_handler.read_derivative_epochs(
        derivatives_root=root_path,
        subject=subject,
        task=task,
        session=session,
        run=run,
        desc=desc
    )
    
    # Load events from the accompanying TSV file
    out_dir = bids_handler._deriv_dir(root_path, subject, session=session, datatype=data)
    events_fname = bids_handler._make_deriv_fname(
        subject, task, session=session, run=run,
        suffix="events", desc=desc, extension=".tsv"
    )
    events_path = os.path.join(out_dir, events_fname)
    
    if os.path.exists(events_path):
        events_df = pd.read_csv(events_path, sep='\t')
        events = events_df[['onset', 'duration', 'description']].values
    else:
        events = epochs.events
    
    return epochs, events
