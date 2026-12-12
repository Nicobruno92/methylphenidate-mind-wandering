"""
Data Harmonization Pipeline for Wandering Mind EEG Study

This script reads raw XDF/LSL data, applies marker correction, sets up the
montage, and writes BIDS-compliant output ready for preprocessing.

The pipeline:
1. Reads XDF files from physio directory
2. Corrects marker timings using behavioral data
3. Applies BC-32 montage
4. Resamples if needed
5. Writes BIDS-compliant EEG and gaze data

Usage:
    python data_harmonization.py --config config.yaml
    python data_harmonization.py --subject 02 --session a --task sartauditiva
"""

import os
import sys
from typing import Dict, Any, List, Optional

import mne

# YAML config
try:
    import yaml
except ImportError as exc:
    raise ImportError(
        "PyYAML is required. Please install with `pip install pyyaml`."
    ) from exc

# Add paths for imports
_this_dir = os.path.dirname(os.path.abspath(__file__))
_utils_dir = os.path.join(_this_dir, "utils")
if _utils_dir not in sys.path:
    sys.path.insert(0, _utils_dir)
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)

# Import from utils/io_helpers
import importlib.util
_io_helpers_path = os.path.join(_utils_dir, "io_helpers.py")
_spec = importlib.util.spec_from_file_location("utils_io_helpers", _io_helpers_path)
_io_helpers_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_io_helpers_module)
DataFinder = _io_helpers_module.DataFinder
MontageHelper = _io_helpers_module.MontageHelper
make_eyetracking_mapping = _io_helpers_module.make_eyetracking_mapping
from bids_compliance_harmonized import BIDSComplianceHarmonized
from marker_correction import (
    correct_raw_markers,
    load_beh_data,
    harmonize_annotations,
    annotate_bad_rest_periods,
    annotate_probe_rest_periods,
    annotate_bad_rest_probe_periods,
)
from exceptions import BehNotFound, InconsistentAnnotationsWithBeh
from utils.qa_report import HarmonizationQAReport


# =============================================================================
# CONFIGURATION
# =============================================================================

# Default configuration (can be overridden by config.yaml)
DEFAULT_CONFIG = {
    "project": {
        "data_root": "../../results",
        "bids_root": "../../results",
        "dataset_name": "Wandering Mind EEG Dataset",
        "montage": "BC-32.bvef",
        "resample_hz": 500,
        "line_freq_hz": 50,
        "overwrite": True,
    },
    "tasks": ["sartauditiva", "sartvisual"],
    "skip_tasks": ["narrative", "resting"],
    "correct_markers": True,
}


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Parameters
    ----------
    config_path : str
        Path to YAML configuration file
        
    Returns
    -------
    dict
        Configuration dictionary
    """
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    
    # Merge with defaults
    merged = DEFAULT_CONFIG.copy()
    if cfg:
        for key, value in cfg.items():
            if isinstance(value, dict) and key in merged:
                merged[key].update(value)
            else:
                merged[key] = value
    
    # Resolve paths relative to project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    
    # Update paths using project_root instead of assuming cwd
    if "data_root" in merged["project"]:
        # if path starts with .., adjust it based on script_dir, else assume it's relative to project_root if not absolute
        merged["project"]["data_root"] = os.path.normpath(os.path.join(script_dir, merged["project"]["data_root"]))
    if "bids_root" in merged["project"]:
        merged["project"]["bids_root"] = os.path.normpath(os.path.join(script_dir, merged["project"]["bids_root"]))
        
    return merged


def read_xdf_streams(xdf_path: str) -> tuple:
    """
    Read XDF file and extract EEG and gaze streams.
    
    Parameters
    ----------
    xdf_path : str
        Path to XDF file
        
    Returns
    -------
    tuple
        (raw_eeg, raw_gaze, stream_info) or (raw_eeg, None, stream_info)
    """
    import sys
    import numpy.core.records
    sys.modules['numpy.rec'] = numpy.core.records
    import pyxdf
    from mnelab.io.xdf import read_raw_xdf
    
    streams, header = pyxdf.load_xdf(xdf_path)
    
    # Find EEG stream
    stream_eeg = next(
        (s for s in streams if s['info']['type'][0] == "EEG"), 
        None
    )
    if stream_eeg is None:
        raise ValueError(f"No EEG stream found in {xdf_path}")
    
    stream_eeg_id = stream_eeg['info']['stream_id']
    
    # Find gaze stream (optional)
    stream_gaze = next(
        (s for s in streams if s['info']['type'][0] == "gaze"), 
        None
    )
    stream_gaze_id = stream_gaze['info']['stream_id'] if stream_gaze else None
    
    # Read raw data
    raw_eeg = read_raw_xdf(xdf_path, stream_ids=[stream_eeg_id], preload=True)
    
    raw_gaze = None
    if stream_gaze_id:
        try:
            raw_gaze = read_raw_xdf(
                xdf_path, stream_ids=[stream_gaze_id], preload=True
            )
        except Exception as e:
            print(f"[WARN] Could not read gaze stream: {e}")
    
    stream_info = {
        "eeg_stream_id": stream_eeg_id,
        "gaze_stream_id": stream_gaze_id,
        "n_eeg_channels": len(stream_eeg['info']['desc'][0]['channels'][0]['channel']),
        "eeg_sfreq": float(stream_eeg['info']['nominal_srate'][0]),
    }
    
    return raw_eeg, raw_gaze, stream_info


def process_subject_session_task(
    cfg: Dict[str, Any],
    subject: str,
    session: str,
    task: str
) -> Dict[str, Any]:
    """
    Process a single subject-session-task combination.
    
    Parameters
    ----------
    cfg : dict
        Configuration dictionary
    subject : str
        Subject identifier
    session : str
        Session identifier
    task : str
        Task name
        
    Returns
    -------
    dict
        Processing result with status and any errors
    """
    result = {
        "subject": subject,
        "session": session,
        "task": task,
        "status": "success",
        "message": None,
        "n_eeg_channels": None,
        "sfreq_original": None,
        "sfreq_final": None,
        "n_annotations": None,
        "has_gaze": False,
        "marker_correction_applied": False,
        "annotation_harmonization_applied": False,
        "bad_rest_annotation_applied": False,
        "probe_rest_annotation_applied": False,
    }
    
    project = cfg["project"]
    data_root = project["data_root"]
    bids_root = project["bids_root"]
    montage_filename = project.get("montage", "BC-32.bvef")
    resample_hz = int(project.get("resample_hz", 500))
    line_freq_hz = project.get("line_freq_hz", 50)
    overwrite = bool(project.get("overwrite", True))
    correct_markers = cfg.get("correct_markers", True)
    
    # Initialize helpers
    finder = DataFinder(data_root)
    montage_helper = MontageHelper(montage_filename, line_freq_hz)
    bids_handler = BIDSComplianceHarmonized(
        bids_root=bids_root, 
        dataset_name=project.get("dataset_name")
    )
    
    try:
        # Step 1: Find XDF file
        xdf_path = finder.find_xdf(subject, session, task)
        print(f"[INFO] Reading XDF: {xdf_path}")
        
        # Step 2: Read XDF streams
        raw_eeg, raw_gaze, stream_info = read_xdf_streams(xdf_path)
        print(f"[INFO] EEG: {len(raw_eeg.ch_names)} channels, "
              f"{raw_eeg.info['sfreq']} Hz")
        
        # Store stream info in result
        result["n_eeg_channels"] = stream_info["n_eeg_channels"]
        result["sfreq_original"] = stream_info["eeg_sfreq"]
        result["has_gaze"] = raw_gaze is not None
        
        # Step 3: Set subject info
        subject_id = int(subject) if subject.isdigit() else hash(subject) % 10000
        raw_eeg.info['subject_info'] = {'id': subject_id}
        if raw_gaze is not None:
            raw_gaze.info['subject_info'] = {'id': subject_id}
        
        # Step 4: Correct markers using behavioral data
        if correct_markers and task not in cfg.get("skip_tasks", []):
            # Get marker correction deltas from config
            marker_cfg = cfg.get("marker_correction", {})
            auditive_delta = marker_cfg.get("auditive_delta", 0.21)
            visual_delta = marker_cfg.get("visual_delta", 0.96)
            
            try:
                beh_data = load_beh_data(data_root, subject, session, task, 'beh')
                raw_eeg, partial_info = correct_raw_markers(
                    raw_eeg, beh_data, task,
                    auditive_delta=auditive_delta,
                    visual_delta=visual_delta
                )
                result["marker_correction_applied"] = True
                
                if partial_info and partial_info.get('is_partial'):
                    n_matched = partial_info['n_matched']
                    n_expected = partial_info['n_expected']
                    seq_ratio = partial_info.get('sequence_match_ratio', 1.0)
                    print(f"[INFO] Markers partially corrected: {n_matched}/{n_expected} matched, "
                          f"sequence validation: {seq_ratio*100:.1f}%")
                    result["status"] = "partial"
                    result["message"] = (
                        f"Partial marker match: {n_matched}/{n_expected} annotations matched, "
                        f"sequence validated ({seq_ratio*100:.1f}%)"
                    )
                    result["n_markers_matched"] = n_matched
                    result["n_markers_expected"] = n_expected
                    result["sequence_match_ratio"] = seq_ratio
                else:
                    print(f"[INFO] Markers corrected using behavioral data")
                
                # Sync gaze annotations with EEG
                if raw_gaze is not None:
                    raw_gaze.set_annotations(raw_eeg.annotations)
                
                # Apply annotation harmonization if enabled
                harmonization_cfg = cfg.get("annotation_harmonization", {})
                if harmonization_cfg.get("enabled", False):
                    ontask_labels = harmonization_cfg.get("ontask_labels", ["on-task"])
                    confidence_map = harmonization_cfg.get("confidence_map", {})
                    depth_map = harmonization_cfg.get("depth_map", {})

                    raw_eeg = harmonize_annotations(
                        raw_eeg,
                        ontask_labels=ontask_labels,
                        confidence_map=confidence_map,
                        depth_map=depth_map,
                        verbose=cfg.get("verbose", True)
                    )
                    result["annotation_harmonization_applied"] = True

                    # Add BAD_rest annotations for thought-probe answering periods
                    # (from THOUGHT_PROBE onset to first fixation after it).
                    raw_eeg = annotate_bad_rest_probe_periods(
                        raw_eeg,
                        verbose=cfg.get("verbose", True)
                    )

                    # Sync harmonized annotations to gaze
                    if raw_gaze is not None:
                        raw_gaze.set_annotations(raw_eeg.annotations)
                
                # Apply BAD_rest annotation if enabled
                bad_rest_cfg = cfg.get("bad_rest_annotation", {})
                if bad_rest_cfg.get("enabled", True):
                    block_start = bad_rest_cfg.get("block_start_label", "BLOCK_START")
                    block_end = bad_rest_cfg.get("block_end_label", "BLOCK_END")
                    raw_eeg = annotate_bad_rest_periods(
                        raw_eeg,
                        block_start_label=block_start,
                        block_end_label=block_end,
                        verbose=cfg.get("verbose", True)
                    )
                    result["bad_rest_annotation_applied"] = True
                    
                    # Sync BAD_rest annotations to gaze
                    if raw_gaze is not None:
                        raw_gaze.set_annotations(raw_eeg.annotations)

                # Apply probe-gap BAD_rest annotation if enabled
                probe_rest_cfg = cfg.get("probe_rest_annotation", {})
                if probe_rest_cfg.get("enabled", False):
                    probe_prefix = probe_rest_cfg.get("probe_label_prefix", "THOUGHT-PROBE")
                    raw_eeg = annotate_probe_rest_periods(
                        raw_eeg,
                        probe_label_prefix=probe_prefix,
                        verbose=cfg.get("verbose", True)
                    )
                    result["probe_rest_annotation_applied"] = True

                    # Sync probe-gap BAD_rest annotations to gaze
                    if raw_gaze is not None:
                        raw_gaze.set_annotations(raw_eeg.annotations)

            except BehNotFound:
                print(f"[WARN] Behavioral data not found for {task}, "
                      "skipping marker correction")
            except InconsistentAnnotationsWithBeh as e:
                print(f"[WARN] Marker correction failed: {e.message}")
                result["message"] = f"Marker correction issue: {e.message}"
        
        # Step 5: Apply montage
        raw_eeg = montage_helper.apply(raw_eeg)
        print(f"[INFO] Montage applied: {montage_filename}")
        
        # Step 6: Resample if needed
        if raw_eeg.info["sfreq"] != resample_hz:
            print(f"[INFO] Resampling EEG from {raw_eeg.info['sfreq']} Hz "
                  f"to {resample_hz} Hz")
            raw_eeg.resample(sfreq=resample_hz)
            if raw_gaze is not None:
                gaze_sfreq = raw_gaze.info["sfreq"]
                if gaze_sfreq > resample_hz:
                    # Downsample only — never upsample gaze.
                    # Binary validity channels (LPV, RPV) and integer-stepping
                    # channels (BKID, BKDUR) are destroyed by sinc upsampling.
                    print(f"[INFO] Downsampling gaze from {gaze_sfreq} Hz "
                          f"to {resample_hz} Hz")
                    raw_gaze.resample(sfreq=resample_hz)
                else:
                    print(f"[INFO] Keeping gaze at native {gaze_sfreq} Hz "
                          f"(no upsampling)")
        
        result["sfreq_final"] = raw_eeg.info["sfreq"]
        result["n_annotations"] = len(raw_eeg.annotations)
        
        # Step 7: Write BIDS-compliant data
        print(f"[INFO] Writing BIDS: sub-{subject}, ses-{session}, task-{task}")
        
        # Write EEG
        bids_handler.write_raw(
            raw=raw_eeg,
            subject=subject,
            task=task,
            session=session,
            datatype="eeg",
            overwrite=overwrite
        )
        
        # Write gaze if available
        if raw_gaze is not None:
            try:
                raw_gaze = make_eyetracking_mapping(raw_gaze)
            except Exception:
                pass
            
            bids_handler.write_raw(
                raw=raw_gaze,
                subject=subject,
                task=task,
                session=session,
                datatype="gaze",
                overwrite=overwrite
            )
        
        print(f"[OK] Saved sub-{subject}_ses-{session}_task-{task}")
        
    except FileNotFoundError as e:
        result["status"] = "skipped"
        result["message"] = str(e)
        print(f"[SKIP] {e}")
        
    except Exception as e:
        result["status"] = "error"
        result["message"] = str(e)
        import traceback; traceback.print_exc(); print(f"[ERROR] {e}")
    
    return result


def process_all(
    cfg: Dict[str, Any],
    qa_report: Optional[HarmonizationQAReport] = None,
    generate_subject_reports: bool = True
) -> List[Dict[str, Any]]:
    """
    Process all subjects, sessions, and tasks based on configuration.
    
    Parameters
    ----------
    cfg : dict
        Configuration dictionary
    qa_report : HarmonizationQAReport, optional
        QA report object to log results to
        
    Returns
    -------
    list
        List of processing results
    """
    project = cfg["project"]
    data_root = project["data_root"]
    
    finder = DataFinder(data_root)
    results = []
    
    # Get subjects from config or discover
    subjects_cfg = cfg.get("subjects", None)
    if subjects_cfg:
        if isinstance(subjects_cfg, str):
            # Parse string like "(02 03 04)" or "02 03 04"
            subjects_str = subjects_cfg.strip()
            if subjects_str.startswith("(") and subjects_str.endswith(")"):
                subjects_str = subjects_str[1:-1]
            subjects = [
                s.strip() for s in subjects_str.replace(",", " ").split() 
                if s.strip()
            ]
        else:
            subjects = [str(s) for s in subjects_cfg]
    else:
        subjects = finder.list_subjects()
    
    # Get sessions from config or discover per subject
    sessions_cfg = cfg.get("sessions", None)
    
    # Get tasks
    tasks = cfg.get("tasks", ["sartauditiva", "sartvisual"])
    skip_tasks = cfg.get("skip_tasks", ["narrative", "resting"])
    
    print(f"[INFO] Processing {len(subjects)} subjects")
    print(f"[INFO] Tasks: {tasks}")
    
    # Track per-subject reports
    subject_reports: Dict[str, HarmonizationQAReport] = {}
    
    for subject in subjects:
        # Get sessions for this subject
        if sessions_cfg:
            sessions = sessions_cfg if isinstance(sessions_cfg, list) else [sessions_cfg]
        else:
            sessions = finder.list_sessions(subject)
        
        # Create per-subject report if enabled
        if generate_subject_reports:
            subject_output_dir = os.path.join(project["bids_root"], f"sub-{subject}")
            os.makedirs(subject_output_dir, exist_ok=True)
            subject_reports[subject] = HarmonizationQAReport(
                output_dir=subject_output_dir,
                report_name=f"harmonization_qa_sub-{subject}",
            )
        
        for session in sessions:
            for task in tasks:
                if task in skip_tasks:
                    print(f"[SKIP] Skipping {task} task")
                    continue
                
                result = process_subject_session_task(cfg, subject, session, task)
                results.append(result)
                
                # Add to global QA report if provided
                if qa_report is not None:
                    qa_report.add_result(result)
                
                # Add to per-subject report
                if subject in subject_reports:
                    subject_reports[subject].add_result(result)
        
        # Save per-subject report after processing all sessions/tasks for this subject
        if subject in subject_reports:
            subject_reports[subject].save_all()
    
    return results


def print_summary(results: List[Dict[str, Any]]) -> None:
    """Print processing summary."""
    success = sum(1 for r in results if r["status"] == "success")
    skipped = sum(1 for r in results if r["status"] == "skipped")
    errors = sum(1 for r in results if r["status"] == "error")
    
    print("\n" + "=" * 60)
    print("PROCESSING SUMMARY")
    print("=" * 60)
    print(f"  Success: {success}")
    print(f"  Skipped: {skipped}")
    print(f"  Errors:  {errors}")
    print("=" * 60)
    
    if errors > 0:
        print("\nErrors:")
        for r in results:
            if r["status"] == "error":
                print(f"  - sub-{r['subject']}_ses-{r['session']}_task-{r['task']}: "
                      f"{r['message']}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Data harmonization pipeline for Wandering Mind EEG"
    )
    parser.add_argument(
        "--config", 
        default="./config.yaml", 
        help="Path to YAML config file"
    )
    parser.add_argument("--subject", help="Process only this subject")
    parser.add_argument("--session", help="Process only this session")
    parser.add_argument("--task", help="Process only this task")
    parser.add_argument(
        "--no-qa-report",
        action="store_true",
        help="Disable QA report generation"
    )
    args = parser.parse_args()
    
    # Load config
    if os.path.exists(args.config):
        cfg = load_config(args.config)
    else:
        print(f"[WARN] Config file not found: {args.config}, using defaults")
        cfg = DEFAULT_CONFIG.copy()
    
    project = cfg["project"]
    bids_root = project["bids_root"]
    
    # Single subject/session/task mode
    if args.subject and args.session and args.task:
        result = process_subject_session_task(
            cfg, args.subject, args.session, args.task
        )
        print_summary([result])
        
        if not args.no_qa_report:
            # Per-subject report: in subject folder (groups all sessions/tasks)
            subject_output_dir = os.path.join(bids_root, f"sub-{args.subject}")
            os.makedirs(subject_output_dir, exist_ok=True)

            subject_report = HarmonizationQAReport(
                output_dir=subject_output_dir,
                report_name=f"harmonization_qa_sub-{args.subject}",
            )
            subject_report.add_result(result)
            subject_paths = subject_report.save_all()

            # Global report: saved at the BIDS root (parent of all subjects)
            global_report = HarmonizationQAReport(
                output_dir=bids_root,
                report_name="harmonization_qa_report",
            )
            global_report.add_result(result)
            global_paths = global_report.save_all()

            print("\n[QA REPORT] Saved/updated per-subject report:")
            for fmt, path in subject_paths.items():
                print(f"  - {fmt.upper()}: {path}")

            print("\n[QA REPORT] Saved/updated global report:")
            for fmt, path in global_paths.items():
                print(f"  - {fmt.upper()}: {path}")
        return
    
    # Process all - create cumulative QA report at BIDS root
    qa_report = None
    if not args.no_qa_report:
        qa_report = HarmonizationQAReport(
            output_dir=bids_root,
            report_name="harmonization_qa_report"
        )
    
    results = process_all(cfg, qa_report=qa_report)
    
    # Save cumulative QA report
    if qa_report is not None:
        saved_paths = qa_report.save_all()
        qa_report.print_summary()
        print(f"\n[QA REPORT] Saved cumulative report to:")
        for fmt, path in saved_paths.items():
            print(f"  - {fmt.upper()}: {path}")
    else:
        print_summary(results)


if __name__ == "__main__":
    main()
