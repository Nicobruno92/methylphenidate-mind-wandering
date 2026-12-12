"""Compute per-subject, per-channel PTP thresholds for slow-wave detection.

This script implements the reference-condition thresholding strategy from
Andrillon et al. 2021 / Pinggal et al. 2022:

    "the amplitude threshold of the top 10% of the largest waves recorded in
    the placebo session ... was used to define large-amplitude slow waves
    in all sessions."

For each subject:
1. Identifies the Placebo (Control) session via the blinding CSV.
2. Loads desc-sleep epoch files for both SART tasks of that session.
3. Re-references to the configured mastoid channels.
4. Detects all slow-wave candidates with the *exact* detection backend used
   downstream by the SlowWavesDetection marker (junifer_eeg).
5. Applies the same post-detection filters as the marker (frequency,
   positive-peak amplitude, max PTP) — but does NOT apply the percentile.
6. Computes the per-channel PTP percentile across the surviving wave pool.
7. Writes a single CSV consumed by SlowWavesDetection via
   `ptp_thresholds_path` (columns: subject, channel, ptp_threshold).

The script is deterministic and side-effect free except for the output CSV.

Usage
-----
python compute_thresholds.py --config config.yaml [--subject sub-03]
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mne
import numpy as np
import pandas as pd
import yaml

from junifer_eeg.markers.slow_waves_detection._slow_waves_detection_base import (
    SlowWavesDetectionBase,
)


# =============================================================================
# Config / IO helpers
# =============================================================================

def load_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML config."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_project_root() -> Path:
    """Resolve project root via git CLI (avoids GitPython dependency)."""
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(result.stdout.strip())


def parse_blinding(blinding_path: Path) -> Dict[str, str]:
    """Map subject id (sub-XX) to placebo session letter ('a' or 'b').

    Blinding CSV format: ``Sujeto,Sobre A,Sobre B`` with values
    ``Control`` (placebo) or ``Dosis`` (treatment).
    """
    df = pd.read_csv(blinding_path)
    mapping: Dict[str, str] = {}
    for _, row in df.iterrows():
        sujeto = str(row["Sujeto"]).strip()
        if not sujeto.upper().startswith("S"):
            raise ValueError(f"Unexpected subject id format in blinding: {sujeto!r}")
        n = int(sujeto[1:])
        sub_id = f"sub-{n:02d}"
        sobre_a = str(row["Sobre A"]).strip().lower()
        sobre_b = str(row["Sobre B"]).strip().lower()
        if sobre_a == "control":
            mapping[sub_id] = "a"
        elif sobre_b == "control":
            mapping[sub_id] = "b"
        else:
            raise ValueError(
                f"No Control session for {sujeto}: Sobre A={sobre_a!r}, "
                f"Sobre B={sobre_b!r}"
            )
    return mapping


def find_subject_fif_paths(
    derivatives_dir: Path,
    subject: str,
    session: str,
    tasks: List[str],
    epoch_desc: str,
) -> List[Path]:
    """Locate all desc-sleep .fif files for one subject/session, across tasks."""
    ses_dir = derivatives_dir / subject / f"ses-{session}" / "eeg"
    paths: List[Path] = []
    for task in tasks:
        fif = (
            ses_dir
            / f"{subject}_ses-{session}_task-{task}_desc-{epoch_desc}_epo.fif"
        )
        if fif.exists():
            paths.append(fif)
    return paths


def find_any_session_fif_paths(
    derivatives_dir: Path,
    subject: str,
    tasks: List[str],
    epoch_desc: str,
    sessions: Tuple[str, ...] = ("a", "b"),
) -> Tuple[str, List[Path]]:
    """Find desc-sleep .fif files in any available session.

    Returns ``(session_letter, paths)`` for the first session with any files,
    or ``(None, [])`` if no session has data. Used as fallback when the
    Placebo session is unavailable so we can still emit a (non-Pinggal-
    compliant) threshold for downstream uses that explicitly opt in.
    """
    for sess in sessions:
        paths = find_subject_fif_paths(
            derivatives_dir=derivatives_dir,
            subject=subject,
            session=sess,
            tasks=tasks,
            epoch_desc=epoch_desc,
        )
        if paths:
            return sess, paths
    return None, []


# =============================================================================
# Detection (delegates to junifer_eeg)
# =============================================================================

def re_reference(
    epochs: mne.BaseEpochs, reference_channels: Tuple[str, ...]
) -> mne.BaseEpochs:
    """Re-reference to mastoid channels matching SlowWavesDetectionBase."""
    missing = [ch for ch in reference_channels if ch not in epochs.ch_names]
    if missing:
        raise ValueError(
            f"Reference channels not found in epochs: {missing}. "
            f"Available: {epochs.ch_names[:5]}..."
        )
    epochs_copy = epochs.copy()
    ref_data = epochs_copy.get_data(picks=list(reference_channels)).mean(axis=1)
    ref_data = ref_data[:, np.newaxis, :]
    epochs_copy._data -= ref_data
    return epochs_copy


def detect_waves_in_epochs(
    epochs: mne.BaseEpochs,
    detection_method: str,
    freq_sw: Tuple[float, float],
    amp_ptp_initial: float,
    filter_design: str = "chebyshev2",
) -> Tuple[pd.DataFrame, Dict[int, np.ndarray], float]:
    """Detect raw slow-wave events in one Epochs object.

    Returns
    -------
    wave_df : pd.DataFrame
        Long-format DataFrame (one row per detected wave) with columns
        matching SlowWavesDetectionBase output for the chosen backend.
    filtered_per_epoch : Dict[int, np.ndarray]
        Bandpass-filtered, re-referenced signal in µV per epoch index, with
        shape (n_channels, n_samples). Required to apply the
        proximity-to-artifact rule downstream.
    sf : float
        Sampling frequency of the (possibly post-resampled) signal.
    """
    sw_base = SlowWavesDetectionBase()
    sf = epochs.info["sfreq"]
    ch_names = epochs.ch_names
    chan2idx = {ch: i for i, ch in enumerate(ch_names)}

    if detection_method == "custom":
        event_dfs, filtered_per_epoch = sw_base._detect_with_custom_method(
            epochs_copy=epochs,
            sf=sf,
            ch_names=ch_names,
            chan2idx=chan2idx,
            freq_sw=freq_sw,
            amp_ptp_initial=amp_ptp_initial,
            filter_design=filter_design,
        )
    elif detection_method == "yasa":
        event_dfs, filtered_per_epoch = sw_base._detect_with_yasa(
            epochs_copy=epochs,
            sf=sf,
            ch_names=ch_names,
            chan2idx=chan2idx,
            freq_sw=freq_sw,
            amp_ptp_initial=amp_ptp_initial,
            need_filtered=True,
        )
    else:
        raise ValueError(
            f"Unknown detection_method={detection_method!r}; expected 'custom' or 'yasa'"
        )

    if not event_dfs:
        return pd.DataFrame(), filtered_per_epoch, sf
    return pd.concat(event_dfs, ignore_index=True), filtered_per_epoch, sf


def apply_basic_filters(
    sw_df: pd.DataFrame,
    freq_threshold: float,
    artifact_threshold: float,
    max_ptp_amplitude: float,
) -> pd.DataFrame:
    """Apply the same pre-percentile filters as `_apply_dynamic_threshold`.

    Filters mirror Junifer's marker logic so the threshold pool is computed on
    exactly the same wave population that the marker will see at inference time
    (modulo the percentile step itself).
    """
    if sw_df.empty:
        return sw_df

    # Rule 1: high-frequency rejection
    sw_df = sw_df[sw_df["Frequency"] <= freq_threshold].copy()
    if sw_df.empty:
        return sw_df

    # Rule 2: max PTP cap
    sw_df = sw_df[sw_df["PTP"] < max_ptp_amplitude].copy()
    if sw_df.empty:
        return sw_df

    # Rule 3: positive-peak artifact rejection (column name varies by backend)
    pos_peak_col: Optional[str] = None
    if "ValPosPeak" in sw_df.columns:
        pos_peak_col = "ValPosPeak"
    elif "PosPeak" in sw_df.columns:
        pos_peak_col = "PosPeak"
    if pos_peak_col is not None:
        sw_df = sw_df[sw_df[pos_peak_col] < artifact_threshold].copy()

    return sw_df


def compute_subject_thresholds(
    fif_paths: List[Path],
    detection: Dict[str, Any],
    filters: Dict[str, Any],
    percentile: float,
) -> pd.DataFrame:
    """Run detection across all .fif files and return per-channel thresholds.

    The threshold pool mirrors **all** filters that Junifer's
    `_apply_dynamic_threshold` will apply at inference time (frequency cap,
    positive-peak artifact cap, max PTP cap, and the optional proximity-to-
    artifact rule when configured), so the percentile is computed on the same
    wave population the marker will see in step 1.

    Returns DataFrame with columns ``channel`` and ``ptp_threshold``.
    """
    reference_channels = tuple(detection["reference_channels"])
    freq_sw = tuple(detection["freq_sw"])
    amp_ptp_initial = float(detection["amp_ptp_initial"])
    detection_method = detection["method"]
    filter_design = detection.get("filter_design", "chebyshev2")

    proximity_amplitude = filters.get("proximity_amplitude")
    proximity_window = float(filters.get("proximity_window", 1.0))

    sw_base = SlowWavesDetectionBase()

    all_waves: List[pd.DataFrame] = []
    for fif_path in fif_paths:
        print(f"  Loading {fif_path.name}")
        epochs = mne.read_epochs(fif_path, preload=True, verbose=False)
        # Pick EEG channels only (matches Junifer's filter_to_eeg_channels)
        epochs = epochs.pick_types(eeg=True)
        epochs_ref = re_reference(epochs, reference_channels)
        wave_df, filtered_per_epoch, sf = detect_waves_in_epochs(
            epochs=epochs_ref,
            detection_method=detection_method,
            freq_sw=freq_sw,
            amp_ptp_initial=amp_ptp_initial,
            filter_design=filter_design,
        )
        n_raw = len(wave_df)

        # Apply per-wave amplitude/frequency rules first (fast, no signal needed)
        wave_df = apply_basic_filters(
            wave_df,
            freq_threshold=float(filters["freq_threshold"]),
            artifact_threshold=float(filters["artifact_threshold"]),
            max_ptp_amplitude=float(filters["max_ptp_amplitude"]),
        )

        # Apply proximity-to-artifact rule (Pinggal 2022) — needs the
        # post-filter, post-reference signal that detect_waves_in_epochs
        # returned alongside the wave events.
        if proximity_amplitude is not None and not wave_df.empty:
            n_pre_prox = len(wave_df)
            wave_df = sw_base._apply_proximity_filter(
                sw_df=wave_df,
                filtered_per_epoch=filtered_per_epoch,
                sf=sf,
                proximity_amplitude=float(proximity_amplitude),
                proximity_window=proximity_window,
            )
            n_post_prox = len(wave_df)
            print(
                f"    detected {n_raw} raw → {n_pre_prox} after basic filters "
                f"→ {n_post_prox} after proximity (±{proximity_window}s, "
                f"{proximity_amplitude} µV)"
            )
        else:
            print(f"    detected {n_raw} raw → {len(wave_df)} after basic filters")

        wave_df["source_file"] = fif_path.name
        all_waves.append(wave_df)

    filtered = (
        pd.concat(all_waves, ignore_index=True)
        if all_waves
        else pd.DataFrame()
    )
    if filtered.empty:
        raise RuntimeError(
            f"No waves survived filtering across files: "
            f"{[p.name for p in fif_paths]}"
        )

    print(f"  pooled (post all filters): {len(filtered)} waves")

    grouped = filtered.groupby("Channel")["PTP"]
    thr = (
        grouped.quantile(percentile / 100.0)
        .rename("ptp_threshold")
        .to_frame()
        .assign(n_waves_used=grouped.size())
        .reset_index()
        .rename(columns={"Channel": "channel"})
    )
    return thr


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-subject, per-channel PTP thresholds for slow-wave "
            "detection using the Placebo session as reference."
        )
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).parent / "config.yaml"),
        help="Path to YAML config",
    )
    parser.add_argument(
        "--subject",
        default=None,
        help="Process only this subject (e.g., sub-03). If omitted, all.",
    )
    args = parser.parse_args()

    project_root = get_project_root()
    cfg = load_config(Path(args.config))

    project = cfg["project"]
    derivatives_dir = project_root / project["derivatives_dir"]
    blinding_path = project_root / project["blinding_file"]
    output_csv = project_root / project["output_csv"]
    tasks: List[str] = list(cfg["tasks"])
    epoch_desc: str = cfg["epoch_desc"]
    detection: Dict[str, Any] = cfg["detection"]
    filters: Dict[str, Any] = cfg["filters"]
    percentile: float = float(cfg["percentile"])
    cfg_subjects = cfg.get("subjects")

    placebo_map = parse_blinding(blinding_path)

    if args.subject is not None:
        subjects_to_run = [args.subject]
    elif cfg_subjects:
        subjects_to_run = list(cfg_subjects)
    else:
        subjects_to_run = sorted(placebo_map.keys())

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: List[pd.DataFrame] = []
    skipped: List[str] = []
    fallback_used: List[str] = []

    for subject in subjects_to_run:
        print(f"\n=== {subject} ===")
        if subject not in placebo_map:
            print(f"  [SKIP] {subject} not in blinding file")
            skipped.append(subject)
            continue
        placebo_session = placebo_map[subject]
        print(f"  Placebo session: ses-{placebo_session}")

        fif_paths = find_subject_fif_paths(
            derivatives_dir=derivatives_dir,
            subject=subject,
            session=placebo_session,
            tasks=tasks,
            epoch_desc=epoch_desc,
        )
        threshold_source = "placebo"
        threshold_session = placebo_session
        if not fif_paths:
            # Fallback: any session that has desc-sleep data. NOT Pinggal-
            # compliant for this subject — flagged so downstream analyses
            # can exclude these subjects from the placebo-controlled stats.
            print(
                f"  [WARN] No desc-{epoch_desc} .fif in placebo ses-{placebo_session}; "
                "falling back to any available session"
            )
            fb_session, fb_paths = find_any_session_fif_paths(
                derivatives_dir=derivatives_dir,
                subject=subject,
                tasks=tasks,
                epoch_desc=epoch_desc,
            )
            if not fb_paths:
                print(f"  [SKIP] No desc-{epoch_desc} .fif files in any session")
                skipped.append(subject)
                continue
            fif_paths = fb_paths
            threshold_source = "fallback_non_placebo"
            threshold_session = fb_session
            fallback_used.append(subject)
            print(f"  Using fallback session: ses-{fb_session} ({len(fb_paths)} files)")

        thr_df = compute_subject_thresholds(
            fif_paths=fif_paths,
            detection=detection,
            filters=filters,
            percentile=percentile,
        )
        thr_df.insert(0, "subject", subject)
        thr_df["placebo_session"] = placebo_session
        thr_df["threshold_session"] = threshold_session
        thr_df["threshold_source"] = threshold_source
        thr_df["percentile"] = percentile
        rows.append(thr_df)
        print(
            f"  → {len(thr_df)} channel thresholds "
            f"(median PTP threshold = {thr_df['ptp_threshold'].median():.2f} µV, "
            f"source = {threshold_source})"
        )

    if not rows:
        raise RuntimeError("No subjects processed; nothing to write.")

    out_df = pd.concat(rows, ignore_index=True)
    out_df.to_csv(output_csv, index=False)

    print("\n" + "=" * 60)
    print(f"Wrote {len(out_df)} rows for {out_df['subject'].nunique()} subjects")
    print(f"Output: {output_csv}")
    if fallback_used:
        print(
            f"Fallback (non-placebo source) for {len(fallback_used)} subjects: "
            f"{fallback_used}"
        )
        print(
            "  → mark these in downstream analyses; they are NOT Pinggal-"
            "compliant references."
        )
    if skipped:
        print(f"Skipped (no desc-{epoch_desc} data anywhere): {skipped}")


if __name__ == "__main__":
    main()
