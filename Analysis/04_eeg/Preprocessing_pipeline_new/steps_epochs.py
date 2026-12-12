"""Epoch construction utilities used by the preprocessing pipeline.

This module isolates the logic that builds:
- Evoked (ERP) epochs around task events
- Pre-probe state epochs (windowed segments before THOUGHT-PROBE)
- Pre-probe sleep epochs (long windows before THOUGHT-PROBE)

THOUGHT-PROBE markers are created during data harmonization and mark
the onset of thought probe presentations to participants.

Keeping epoch creation here improves readability and testability.
"""

from typing import Dict, List, Optional

import mne
import numpy as np


def make_evoked_epochs(
    raw: mne.io.BaseRaw,
    events: np.ndarray,
    event_id: Dict[str, int],
    tmin: float,
    tmax: float,
    baseline: Optional[tuple],
    reject_by_annotation: bool,
    reject: Optional[Dict[str, float]] = None,
) -> Optional[mne.Epochs]:
    """Create evoked (ERP) epochs.

    Parameters
    - raw: MNE Raw object (already cleaned, projector applied if desired)
    - events: events array as returned by mne.events_from_annotations
    - event_id: mapping of event labels to numerical codes
    - tmin, tmax: epoch window
    - baseline: baseline tuple or None
    - reject_by_annotation: honor BAD_* annotations
    - reject: dict of rejection thresholds for coarse artifact rejection
              (e.g., {'eeg': 500e-6}). Applied before AutoReject.

    Returns
    - Epochs instance (preloaded for AutoReject compatibility), or None if no events
    
    Raises
    - ValueError: if events array is empty or event_id has no matching events
    """
    # Validate inputs before creating epochs
    if events is None or len(events) == 0:
        raise ValueError(
            "No events found in data. Check that events.tsv exists and contains "
            "valid event markers, or that annotations are properly set."
        )
    
    if not event_id:
        raise ValueError(
            "event_id is empty. No event types match the requested filter criteria."
        )
    
    # Filter events to only those present in event_id
    event_codes_requested = set(event_id.values())
    events_matching = events[np.isin(events[:, 2], list(event_codes_requested))]
    
    if len(events_matching) == 0:
        raise ValueError(
            f"No events match the requested event_id. "
            f"Requested event codes: {event_codes_requested}. "
            f"Available event codes in data: {set(events[:, 2])}"
        )
    
    return mne.Epochs(
        raw=raw,
        events=events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=baseline,
        reject=reject,
        reject_by_annotation=reject_by_annotation,
        event_repeated="drop",
        preload=True,  # Required for AutoReject
        verbose=False,
    )


# Probe annotation patterns to search for (in priority order)
# THOUGHT_PROBE is the new harmonized format from data_harmonization
# THOUGHT-PROBE (hyphen) is kept for backwards compatibility with older files
# Legacy patterns are kept for exact matches to avoid matching
# content_probe_response, confidence_probe, etc.
PROBE_PATTERNS = ["THOUGHT_PROBE", "THOUGHT-PROBE"]
# Legacy patterns that require exact match (not startswith)
LEGACY_EXACT_PATTERNS = ["content_probe"]


def _ensure_bins_and_label(tail: str) -> str:
    """Ensure probe tail includes bin tokens and an ontask/offtask label.

    Only applied to legacy numeric-format probe tails (not harmonized
    ONTASK/OFFTASK format).

    Parameters
    ----------
    tail : str
        Portion after 'THOUGHT_PROBE/' such as
        'onoff41/selfother38/valence46/time51/confidence62/average44/probe1'

    Returns
    -------
    str
        Tail augmented to include '/onoffBinX', '/selfotherBinX', ...
        tokens if missing, and '/ontask' or '/offtask' inferred from
        onoff value.
    """
    if not isinstance(tail, str) or not tail:
        return tail

    parts = [
        p for p in tail.split('/') if isinstance(p, str) and len(p) > 0
    ]

    dim_vals: dict = {k: None for k in [
        'onoff', 'selfother', 'valence', 'time', 'confidence', 'average']}
    for p in parts:
        for key in dim_vals.keys():
            if p.startswith(key):
                digits = ''.join(ch for ch in p if ch.isdigit())
                if digits:
                    dim_vals[key] = int(digits)
    onoff_val = dim_vals['onoff']

    existing_bin_prefixes = {
        q.split('Bin')[0] + 'Bin' for q in parts if 'Bin' in q
    }
    for key, val in dim_vals.items():
        if val is None:
            continue
        prefix = f"{key}Bin"
        if prefix in existing_bin_prefixes:
            continue
        parts.append(f"{prefix}{1 if val >= 50 else 0}")

    has_label = any(q in ['ontask', 'offtask'] for q in parts)
    if (not has_label) and (onoff_val is not None):
        parts.append('ontask' if onoff_val >= 50 else 'offtask')

    return '/'.join(parts)


def make_state_preprobe_epochs(
    raw: mne.io.BaseRaw,
    pre_probe_s: float,
    mini_epoch_s: float,
    overlap_s: float,
    reject: Optional[Dict[str, float]] = None,
) -> Optional[mne.Epochs]:
    """Create pre-probe state epochs anchored to probe events.

    Behavior
    - For each annotation whose description starts with "THOUGHT-PROBE",
      "content_probe", or "THOUGHT_PROBE", define a pre-probe window 
      [probe - pre_probe_s, probe).
    - Split that big window into overlapping mini-epochs of length
      mini_epoch_s with step (mini_epoch_s - overlap_s).
    - For each mini-epoch, add an annotation to the Raw indicating the
      offset from the probe onset (negative seconds) and retain the
      full probe identification string from the original annotation.

    The returned mne.Epochs contains the mini-epochs with event_ids
    preserving the full probe information. The auxiliary annotations 
    are added to the provided Raw in-place for provenance.
    """

    ann = raw.annotations
    if ann is None or len(ann) == 0:
        return None

    # Identify probes and carry their full identification suffix
    tp_records = []  # (onset, probe_tail)

    for onset, desc in zip(ann.onset, ann.description):
        if not isinstance(desc, str):
            continue
        
        # Check for harmonized THOUGHT-PROBE pattern (startswith)
        matched_pattern = None
        for pattern in PROBE_PATTERNS:
            if desc.startswith(pattern):
                matched_pattern = pattern
                break
        
        # If no match, check legacy patterns (exact match only)
        if not matched_pattern:
            for pattern in LEGACY_EXACT_PATTERNS:
                if desc == pattern:
                    matched_pattern = pattern
                    break
        
        if matched_pattern:
            # Keep everything after the pattern to retain identification
            # For harmonized format: THOUGHT-PROBE/probe-N/ONTASK/content/confidence/depth
            # probe_tail will be: probe-N/ONTASK/content/confidence/depth
            if "/" in desc:
                probe_tail = desc.split("/", 1)[1]
                # Only apply legacy bin/label processing for old numeric formats
                # Skip for harmonized format which already has ONTASK/OFFTASK
                if not any(x in probe_tail for x in ['ONTASK', 'OFFTASK']):
                    probe_tail = _ensure_bins_and_label(probe_tail)
            else:
                probe_tail = ""
            tp_records.append((float(onset), probe_tail))

    if not tp_records:
        return None

    # Remove previously created state/preprobe annotations to avoid duplication
    keep_idx = [
        i
        for i, d in enumerate(ann.description)
        if not (isinstance(d, str) and d.startswith("state/preprobe"))
    ]
    if len(keep_idx) != len(ann):
        raw.set_annotations(
            mne.Annotations(
                onset=[ann.onset[i] for i in keep_idx],
                duration=[ann.duration[i] for i in keep_idx],
                description=[ann.description[i] for i in keep_idx],
                orig_time=ann.orig_time,
            )
        )
        ann = raw.annotations

    step = max(0.01, float(mini_epoch_s) - float(overlap_s))

    # Build annotations to append for big window and mini-epochs
    new_onsets: List[float] = []
    new_durs: List[float] = []
    new_desc: List[str] = []
    
    # Track statistics for diagnostics
    n_probes_total = len(tp_records)
    n_probes_truncated = 0
    n_windows_created = 0

    for tp_onset, probe_tail in tp_records:
        start = max(0.0, tp_onset - float(pre_probe_s))
        stop = tp_onset
        big_dur = max(0.0, stop - start)
        if big_dur <= 0.0:
            continue
        
        # Track if this probe's window is truncated
        if tp_onset < float(pre_probe_s):
            n_probes_truncated += 1

        # Big preprobe window annotation
        new_onsets.append(start)
        new_durs.append(big_dur)
        big_label = "state/preprobe_big/" + (
            f"THOUGHT_PROBE/{probe_tail}" if probe_tail else "THOUGHT_PROBE"
        )
        new_desc.append(big_label)

        # Sliding mini-epochs within the big window
        t = start
        while t + float(mini_epoch_s) <= stop + 1e-6:
            # Annotation for this mini-epoch with delta time to probe
            delta_sec = t - tp_onset  # negative value
            win_label = (
                f"state/preprobe_win/dt={delta_sec:.2f}/"
                + (
                    f"THOUGHT_PROBE/{probe_tail}"
                    if probe_tail
                    else "THOUGHT_PROBE"
                )
            )
            new_onsets.append(float(t))
            new_durs.append(float(mini_epoch_s))
            new_desc.append(win_label)
            n_windows_created += 1

            t += step

    # If we didn't add any mini-window annotations, nothing to epoch
    if not new_onsets:
        return None
    
    # Print diagnostics about window creation
    print(f"  State window creation: {n_probes_total} probes found")
    if n_probes_truncated > 0:
        print(f"    WARNING: {n_probes_truncated} probes truncated (occurred <{pre_probe_s}s into recording)")
    print(f"    Created {n_windows_created} mini-windows (step={step:.2f}s)")

    # Append new annotations in a single set_annotations call to keep orig_time
    ann = raw.annotations
    extra = mne.Annotations(
        onset=new_onsets,
        duration=new_durs,
        description=new_desc,
        orig_time=ann.orig_time if ann is not None else None,
    )
    raw.set_annotations(ann + extra if ann is not None else extra)

    # Build events from annotations so each mini-window keeps full description
    events_all, id_map_all = mne.events_from_annotations(raw, event_id='auto')
    # Only keep our mini-window labels
    filtered_map = {
        k: v
        for k, v in id_map_all.items()
        if isinstance(k, str) and k.startswith('state/preprobe_win/')
    }
    if not filtered_map:
        return None
    events, event_id = mne.events_from_annotations(raw, event_id=filtered_map)

    # Create epochs with verbose output to see rejections
    epochs = mne.Epochs(
        raw=raw,
        events=events,
        event_id=event_id,
        tmin=0.0,
        tmax=float(mini_epoch_s),
        baseline=None,
        reject=reject,
        reject_by_annotation=True,
        event_repeated="drop",
        preload=True,  # Required for AutoReject
        verbose=False,
    )
    
    # Log rejection statistics
    n_created = len(event_id)
    n_kept = len(epochs)
    n_dropped = n_created - n_kept
    if n_dropped > 0:
        print(f"  State epochs: {n_kept}/{n_created} kept ({n_dropped} dropped by reject/annotations)")
    
    return epochs



def make_sleep_preprobe_epochs(
    raw: mne.io.BaseRaw,
    pre_probe_s: float,
    reject: Optional[Dict[str, float]] = None,
    reject_by_annotation: bool = True,
) -> Optional[mne.Epochs]:

    ann = raw.annotations
    if ann is None or len(ann) == 0:
        return None

    tp_records = []

    for onset, desc in zip(ann.onset, ann.description):
        if not isinstance(desc, str):
            continue

        # Check for harmonized THOUGHT-PROBE pattern (startswith)
        matched_pattern = None
        for pattern in PROBE_PATTERNS:
            if desc.startswith(pattern):
                matched_pattern = pattern
                break
        
        # If no match, check legacy patterns (exact match only)
        if not matched_pattern:
            for pattern in LEGACY_EXACT_PATTERNS:
                if desc == pattern:
                    matched_pattern = pattern
                    break
        
        if matched_pattern:
            # Keep everything after the pattern to retain identification
            # For harmonized format: THOUGHT-PROBE/probe-N/ONTASK/content/confidence/depth
            # probe_tail will be: probe-N/ONTASK/content/confidence/depth
            if "/" in desc:
                probe_tail = desc.split("/", 1)[1]
                # Only apply legacy bin/label processing for old numeric formats
                # Skip for harmonized format which already has ONTASK/OFFTASK
                if not any(x in probe_tail for x in ['ONTASK', 'OFFTASK']):
                    probe_tail = _ensure_bins_and_label(probe_tail)
            else:
                probe_tail = ""
            tp_records.append((float(onset), probe_tail))

    if not tp_records:
        return None

    keep_idx = [
        i
        for i, d in enumerate(ann.description)
        if not (isinstance(d, str) and d.startswith("sleep/preprobe"))
    ]
    if len(keep_idx) != len(ann):
        raw.set_annotations(
            mne.Annotations(
                onset=[ann.onset[i] for i in keep_idx],
                duration=[ann.duration[i] for i in keep_idx],
                description=[ann.description[i] for i in keep_idx],
                orig_time=ann.orig_time,
            )
        )
        ann = raw.annotations

    new_onsets: List[float] = []
    new_durs: List[float] = []
    new_desc: List[str] = []

    for tp_onset, probe_tail in tp_records:
        if float(tp_onset) < float(pre_probe_s):
            continue
        start = float(tp_onset) - float(pre_probe_s)
        dur = float(pre_probe_s)
        new_onsets.append(start)
        new_durs.append(dur)
        label = "sleep/preprobe_win/" + (
            f"THOUGHT-PROBE/{probe_tail}" if probe_tail else "THOUGHT-PROBE"
        )
        new_desc.append(label)

    if not new_onsets:
        return None

    ann = raw.annotations
    extra = mne.Annotations(
        onset=new_onsets,
        duration=new_durs,
        description=new_desc,
        orig_time=ann.orig_time if ann is not None else None,
    )
    raw.set_annotations(ann + extra if ann is not None else extra)

    events_all, id_map_all = mne.events_from_annotations(raw, event_id='auto')
    filtered_map = {
        k: v
        for k, v in id_map_all.items()
        if isinstance(k, str) and k.startswith('sleep/preprobe_win/')
    }
    if not filtered_map:
        return None
    events, event_id = mne.events_from_annotations(raw, event_id=filtered_map)

    epochs = mne.Epochs(
        raw=raw,
        events=events,
        event_id=event_id,
        tmin=0.0,
        tmax=float(pre_probe_s),
        baseline=None,
        reject=reject,
        reject_by_annotation=reject_by_annotation,
        event_repeated="drop",
        preload=True,
        verbose=False,
    )

    # Log rejection statistics
    n_created = len(event_id)
    n_kept = len(epochs)
    n_dropped = n_created - n_kept
    if n_dropped > 0:
        print(f"  Sleep epochs: {n_kept}/{n_created} kept ({n_dropped} dropped by reject/annotations)")

    return epochs

