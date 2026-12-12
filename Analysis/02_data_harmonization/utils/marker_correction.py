import mne
import os
import numpy as np
from scipy.signal import find_peaks
from scipy.fft import fft, fftfreq
import re
import pandas as pd
from utils.exceptions import BehNotFound, InconsistentAnnotationsWithBeh, StimChannelNotFound, PartialAnnotationMatch

def correct_raw_markers(
    raw, 
    beh_data, 
    task, 
    auditive_delta: float = 0.21, 
    visual_delta: float = 0.96
):
    """
    Correct markers in the raw data based on the behavioral data, and onset times.

    Parameters
    ----------
    raw : mne.io.Raw
        MNE Raw object.
    beh_data : pandas.DataFrame
        DataFrame with behavioral data.
    task : str
        Task identifier.
    auditive_delta : float
        Empirical timing correction for auditory tasks (seconds).
        Used when stim channel is unavailable or noisy.
    visual_delta : float
        Empirical timing correction for visual tasks (seconds).
        Used when stim channel is unavailable or noisy.

    Returns
    -------
    tuple
        (raw, partial_info) where:
        - raw: mne.io.Raw with corrected markers
        - partial_info: dict with keys 'is_partial', 'n_matched', 'n_expected' or None if full match
    """
    auditive_empirical_delta = auditive_delta
    visual_empirical_delta = visual_delta
    total_markers = 468

    if task == "resting":
        return raw, None

    channel_stim_name = 'AUDIO' if task != "sartvisual" else 'PHOTO'
    descriptions_to_filter = [r"\d+"] if task == "narrative" else ['GO', 'NOGO']
    filtered_annotations, filtered_ids = filter_annotations(raw, descriptions_to_filter)
    sampling_rate = raw.info['sfreq']
    is_manually_corrected = False

    new_marker_descriptions = propagate_and_generate_marker_names(beh_data, task)
    is_partial_match = False
    n_annotations_raw = len(filtered_annotations.onset)
    n_markers_beh = len(new_marker_descriptions)

    # Problem 1: Number of markers in the raw data does not match with the number of markers in the behavioral data
    if n_annotations_raw != n_markers_beh:
        if n_annotations_raw == 0:
            print("-----------------------------")
            print(f"Tarea: {task}. No se han encontrado marcadores en el archivo de EEG")
            print("-----------------------------\n")
            raise InconsistentAnnotationsWithBeh(
                f"Number of annotations does not match with markers in Beh Data. "
                f"Found {n_annotations_raw} annotations in Raw and {n_markers_beh} markers in beh. "
                f"Se intentará agregar los marcadores de la tarea manualmente"
            )
        elif 0 < n_annotations_raw < n_markers_beh:
            # Partial match: validate sequence alignment before accepting
            # Compare GO/NOGO sequence from Raw annotations vs Beh data
            sequence_match_ratio = 1.0
            if task not in ("narrative",):
                raw_sequence = [desc.upper() for desc in filtered_annotations.description]
                beh_sequence = [desc.split('/')[0].upper() for desc in new_marker_descriptions[:n_annotations_raw]]
                
                n_seq_matching = sum(1 for r, b in zip(raw_sequence, beh_sequence) if r == b)
                sequence_match_ratio = n_seq_matching / n_annotations_raw if n_annotations_raw > 0 else 0
                
                if sequence_match_ratio < 0.20:
                    raise InconsistentAnnotationsWithBeh(
                        f"Partial match rejected: sequence mismatch. "
                        f"Only {n_seq_matching}/{n_annotations_raw} ({sequence_match_ratio*100:.1f}%) markers match. "
                        f"Found {n_annotations_raw} annotations in Raw and {n_markers_beh} markers in beh"
                    )
                
                print("-----------------------------")
                print(f"Tarea: {task}. Coincidencia parcial VALIDADA: {n_annotations_raw} anotaciones en Raw, "
                      f"{n_markers_beh} marcadores en beh. Secuencia coincide {n_seq_matching}/{n_annotations_raw} ({sequence_match_ratio*100:.1f}%).")
                print("-----------------------------\n")
            else:
                print("-----------------------------")
                print(f"Tarea: {task}. Coincidencia parcial: {n_annotations_raw} anotaciones en Raw, "
                      f"{n_markers_beh} marcadores en beh. Se usarán los primeros {n_annotations_raw} marcadores.")
                print("-----------------------------\n")
            
            new_marker_descriptions = new_marker_descriptions[:n_annotations_raw]
            is_partial_match = True
            partial_sequence_match_ratio = sequence_match_ratio
        else:
            # More annotations in Raw than in Beh - try inverse partial match
            # Find where the beh sequence matches within the raw annotations
            sequence_match_ratio = 1.0
            matched_indices = None
            
            if task not in ("narrative",):
                raw_sequence = [desc.upper() for desc in filtered_annotations.description]
                beh_sequence = [desc.split('/')[0].upper() for desc in new_marker_descriptions]
                
                # Try to find the best alignment of beh_sequence within raw_sequence
                best_start = 0
                best_match_count = 0
                
                # Slide beh_sequence over raw_sequence to find best match position
                for start_idx in range(n_annotations_raw - n_markers_beh + 1):
                    raw_window = raw_sequence[start_idx:start_idx + n_markers_beh]
                    match_count = sum(1 for r, b in zip(raw_window, beh_sequence) if r == b)
                    if match_count > best_match_count:
                        best_match_count = match_count
                        best_start = start_idx
                
                sequence_match_ratio = best_match_count / n_markers_beh if n_markers_beh > 0 else 0
                
                if sequence_match_ratio < 0.20:
                    raise InconsistentAnnotationsWithBeh(
                        f"Inverse partial match rejected: sequence mismatch. "
                        f"Best alignment only matched {best_match_count}/{n_markers_beh} ({sequence_match_ratio*100:.1f}%) markers. "
                        f"Found {n_annotations_raw} annotations in Raw and {n_markers_beh} markers in beh"
                    )
                
                # Use only the matched window from raw annotations
                matched_indices = list(range(best_start, best_start + n_markers_beh))
                
                print("-----------------------------")
                print(f"Tarea: {task}. Coincidencia parcial INVERSA VALIDADA: {n_annotations_raw} anotaciones en Raw, "
                      f"{n_markers_beh} marcadores en beh. Usando anotaciones {best_start} a {best_start + n_markers_beh - 1}. "
                      f"Secuencia coincide {best_match_count}/{n_markers_beh} ({sequence_match_ratio*100:.1f}%).")
                print("-----------------------------\n")
                
                # Update filtered_annotations to only include matched window
                matched_onsets = [filtered_annotations.onset[i] for i in matched_indices]
                matched_durations = [filtered_annotations.duration[i] for i in matched_indices]
                matched_descriptions = [filtered_annotations.description[i] for i in matched_indices]
                
                filtered_annotations = mne.Annotations(
                    onset=matched_onsets,
                    duration=matched_durations,
                    description=matched_descriptions,
                    orig_time=filtered_annotations.orig_time
                )
                
                # Update filtered_ids to match
                filtered_ids = [filtered_ids[i] for i in matched_indices]
                
            else:
                # For narrative, just take the first n_markers_beh annotations
                print("-----------------------------")
                print(f"Tarea: {task}. Coincidencia parcial inversa: {n_annotations_raw} anotaciones en Raw, "
                      f"{n_markers_beh} marcadores en beh. Se usarán las primeras {n_markers_beh} anotaciones.")
                print("-----------------------------\n")
                
                matched_onsets = list(filtered_annotations.onset[:n_markers_beh])
                matched_durations = list(filtered_annotations.duration[:n_markers_beh])
                matched_descriptions = list(filtered_annotations.description[:n_markers_beh])
                
                filtered_annotations = mne.Annotations(
                    onset=matched_onsets,
                    duration=matched_durations,
                    description=matched_descriptions,
                    orig_time=filtered_annotations.orig_time
                )
                filtered_ids = filtered_ids[:n_markers_beh]
            
            is_partial_match = True
            partial_sequence_match_ratio = sequence_match_ratio

    # Maximum acceptable std for stim channel corrections (seconds)
    # Normal std is ~0.015s, anything above 0.05s indicates noisy/broken channel
    max_acceptable_std = 0.05
    
    try:
        stim_channel_signal_values = get_stim_channel_data(raw, channel_stim_name)
        marker_times = adjust_markers(stim_channel_signal_values, filtered_annotations.onset, sampling_rate)
    # Problem 2: Stim channel not found
    except StimChannelNotFound:
        print("-----------------------------")
        print(f"Tarea: {task}. No se ha encontrado el canal de estímulo. Se corregirán los onsets teniendo en cuenta el error promedio")
        print("-----------------------------\n")

        if task == "sartvisual":
            marker_times = filtered_annotations.onset + visual_empirical_delta
        else:
            marker_times = filtered_annotations.onset + auditive_empirical_delta
        
        is_manually_corrected = True

    unique_times = set(marker_times)

    # Problem 3a: Noisy stim channel - repeated times (same peak found multiple times)
    if len(unique_times) < len(marker_times):
        print("-----------------------------")
        print(f"Tarea: {task}. Se han encontrado tiempos repetidos. Es posible que el canal de estímulo no haya funcionado bien. Se corregirán los onsets teniendo en cuenta el error promedio")
        print("-----------------------------\n")
        
        if task == "sartvisual":
            marker_times = filtered_annotations.onset + visual_empirical_delta
        else:
            marker_times = filtered_annotations.onset + auditive_empirical_delta
        
        is_manually_corrected = True
    
    # Problem 3b: Noisy stim channel - high variance in corrections
    if not is_manually_corrected:
        corrections = np.array(marker_times) - np.array(filtered_annotations.onset)
        correction_std = np.std(corrections)
        
        if correction_std > max_acceptable_std:
            print("-----------------------------")
            print(f"Tarea: {task}. Alta variabilidad en correcciones (std={correction_std:.4f}s > {max_acceptable_std}s). Canal de estímulo ruidoso. Se corregirán los onsets teniendo en cuenta el error promedio")
            print("-----------------------------\n")
            
            if task == "sartvisual":
                marker_times = filtered_annotations.onset + visual_empirical_delta
            else:
                marker_times = filtered_annotations.onset + auditive_empirical_delta
            
            is_manually_corrected = True
    
    if not is_manually_corrected:
        average_correction = np.mean(marker_times - filtered_annotations.onset)
        std_correction = np.std(marker_times - filtered_annotations.onset)
        print("-----------------------------")
        print(f"Tarea: {task}. Se han corregido exitosamente los onsets. Delta = Onset_New - Onset_Old. Promedio: {average_correction}. Desvío estándar: {std_correction}")
        print("-----------------------------\n")

    new_annotations = create_new_annotations(raw, filtered_annotations.onset, False, [], new_marker_descriptions, marker_times)
    raw.annotations.delete(filtered_ids)
    raw.set_annotations(raw.annotations + new_annotations)

    partial_info = None
    if is_partial_match:
        partial_info = {
            'is_partial': True,
            'n_matched': n_annotations_raw,
            'n_expected': n_markers_beh,
            'sequence_match_ratio': partial_sequence_match_ratio
        }

    return raw, partial_info

def load_data(results_folder, subject, session, task, data):
    """Load data from a FIF file.
    
    Parameters:
    results_folder (str): Path to the results folder.
    subject (str): Subject identifier.
    session (str): Session identifier.
    task (str): Task identifier.
    data (str): Data type (Ej: 'eeg').
    
    Returns:
    mne.io.Raw: MNE Raw object with the loaded data.
    """
    filename = f"sub-{subject}/ses-{session}/{data}/sub-{subject}_ses-{session}_task-{task}_{data}.fif"
    file_path = os.path.join(results_folder, filename)
    return mne.io.read_raw(file_path, verbose=True, preload=True)

def load_beh_data(results_folder, subject, session, task, data):
    """Load Behavioral data from a CSV file.
    
    Parameters:
    results_folder (str): Path to the results folder.
    subject (str): Subject identifier.
    session (str): Session identifier.
    task (str): Task identifier.
    data (str): Data type (Ej: 'eeg').
    
    Returns:
    pandas.DataFrame: DataFrame with the loaded data.
    """
    filename = f"sub-{subject}/ses-{session}/{data}/sub-{subject}_ses-{session}_task-{task}_{data}.csv"
    file_path = os.path.join(results_folder, filename)
    try:
        return pd.read_csv(file_path)
    except FileNotFoundError:
        raise BehNotFound()



def filter_annotations(raw, descriptions):
    """Filter annotations in the data based on specified descriptions.
    
    Parameters:
    raw (mne.io.Raw): MNE Raw object.
    descriptions (list): List of descriptions to filter (e.g., ['GO', 'NOGO']). They can be strings
    or Regex patterns.
    
    Returns:
    tuple[mne.Annotations, list]: Tuple with the filtered annotations and their indices.
    """
    filtered_annotations = mne.Annotations(onset=[], duration=[], description=[])
    ids = []
    for id, annotation in enumerate(raw.annotations):
        if annotation['description'] in descriptions \
        or any(
            re.match(description, annotation['description']) for description in descriptions
        ):
            filtered_annotations.append(annotation['onset'], annotation['duration'], annotation['description'])
            ids.append(id)
    

    return filtered_annotations, ids

def get_stim_channel_data(raw, channel_name):
    """Get data from the specified audio channel.
    
    Parameters:
    raw (mne.io.Raw): MNE Raw object with data.
    channel_name (str): Name of the stim channel.
    
    Returns:
    array: Values of the stim signal.
    """

    try:
        channel_index = mne.pick_channels(raw.info['ch_names'], include=[channel_name])
        audio_channel_data = raw[channel_index]
        audio_signal_values = audio_channel_data[0][0]

        return audio_signal_values

    except ValueError:
        raise StimChannelNotFound()

def adjust_markers(stim_channel_signal_values, marker_onsets, sampling_rate):
    """Adjust markers based on peaks in the audio channel.
    
    Parameters:
    stim_channel_signal_values (array): Values of the stim signal.
    marker_onsets (array): Array with marker times.
    sampling_rate (float): Sampling rate of the data.
    
    Returns:
    list: List of adjusted marker times.
    """
    adjusted_marker_indices = []
    peaks, _ = find_peaks(np.abs(stim_channel_signal_values), height=np.quantile(np.abs(stim_channel_signal_values), q=0.95))
    
    for marker_time in marker_onsets:
        marker_index = int(marker_time * sampling_rate)
        closest_peak_index = peaks[np.argmin(np.abs(peaks - marker_index))]
        adjusted_marker_indices.append(closest_peak_index)
    
    return [idx / sampling_rate for idx in adjusted_marker_indices]

def propagate_and_generate_marker_names(df_beh, task):
    """Propagate non GO/NO GO information and generate marker names based on the CSV file.
    
    Parameters:
    df_beh (pandas.DataFrame): DataFrame with behavioral data.
    task (str): Task identifier.
    
    Returns:
    list: List of marker names.
    """
    marker_names = []
    
    if task == "narrative":
        for _, row in df_beh.iterrows():
            if pd.notna(row['segment']):
                current_segment = row["segment"]
                current_probe_response = row['probe_response']
                current_confidence_response = row['confidence_response']
                current_depth_response = row['depth_response']
                marker_name = f"segment-{int(current_segment)}/{current_probe_response}/{current_confidence_response}/{current_depth_response}"
                marker_names.append(marker_name)
        return marker_names
    else:
        current_segment = df_beh['probe_key'].notna().sum()
        current_probe_response = None
        current_confidence_response = None
        current_depth_response = None
        distance_to_segment_end = 0

        for _, row in df_beh[::-1].iterrows():
            condition = row['condition']

            if pd.notna(row['probe_key']):
                distance_to_segment_end = 0
                current_probe_response = row['probe_response']
                current_confidence_response = row['confidence_response']
                current_depth_response = row['depth_response']
                current_segment -= 1
            
            if condition in ['go', 'nogo']:
                distance_to_segment_end += 1
                is_correct = row["stim"] == 3 and row["key_response"] != "space" or row["stim"] != 3 and row["key_response"] == "space"
                thisTrialN = row[".thisTrialN"]
                marker_name = f"{condition}/{'correct' if is_correct else 'incorrect'}/segment-{int(current_segment)}/{int(distance_to_segment_end)},{int(thisTrialN)}/{current_probe_response}/{current_confidence_response}/{current_depth_response}"
                marker_names.append(marker_name)
        
        return marker_names[::-1]

def create_new_annotations(
        raw: mne.io.Raw, 
        marker_onsets: list,
        should_include_old_markers: bool,
        old_marker_descriptions: list,
        new_marker_descriptions: list,
        adjusted_marker_times: list
    ):
    """Create new annotations based on the adjusted markers.
    
    Parameters:
    raw (mne.io.Raw): MNE Raw object.
    marker_onsets (list): List of marker times.
    should_include_old_markers (bool): Whether to include old markers in the new annotations.
    old_marker_descriptions (list): List of old marker descriptions.
    new_marker_descriptions (list): List of new marker descriptions.
    adjusted_marker_times (list): List of adjusted marker times.
    
    Returns:
    mne.Annotations: New annotations based on the adjusted markers.
    """
    sampling_rate = raw.info['sfreq']
    old_marker_indices = [int(time * sampling_rate) for time in marker_onsets]

    if should_include_old_markers:
        total_markers = len(old_marker_indices) + len(adjusted_marker_times)
    else:
        total_markers = len(adjusted_marker_times)
    
    events = np.matrix([[None] * 3] * total_markers) # 3 columnas: onset, duration, event_description
    
    for i, idx in enumerate(adjusted_marker_times):
        events[i] = [int(idx * sampling_rate), 0, new_marker_descriptions[i]]

    if should_include_old_markers:
        for i, idx in enumerate(old_marker_indices, start=len(adjusted_marker_times)):
            events[i] = [idx, 0, old_marker_descriptions[i - len(adjusted_marker_times)]]

    event_times = events[:, 0] / sampling_rate
    annotations_description = np.asarray(events[:, 2]).flatten().tolist()
    
    # Use the same orig_time as the raw annotations to allow concatenation
    orig_time = raw.annotations.orig_time if raw.annotations else None
    new_annotations = mne.Annotations(
        onset=np.asarray(event_times).flatten().tolist(), 
        duration=np.zeros(len(event_times)), 
        description=annotations_description,
        orig_time=orig_time
    )
    
    return new_annotations

### Manual Marker Addition functions

def _remove_consecutive_times(times):
    times_desc = np.array(times)[::-1]
    diff = np.diff(times_desc, prepend=np.inf)
    indices = diff < -2

    return times_desc[indices][::-1].tolist()

def add_sinusoidal_markers(raw, channel_name, duration, threshold=0.5):
    """Add markers to the raw object based on sinusoidal waves in the narrative task audio channel.
    Used only if the narrative task audio channel does not have markers.
    
    Parameters:
    raw (mne.io.Raw): MNE Raw object.
    channel_name (str): Name of the audio channel.
    duration (float): Duration of the sinusoidal wave in seconds.
    threshold (float): Amplitude threshold for detecting sinusoidal waves.
    
    Returns:
    mne.io.Raw: Raw object with new sinusoidal markers added.
    """
    audio_signal_values = get_stim_channel_data(raw, channel_name)
    sampling_rate = raw.info['sfreq']
    signal_length = len(audio_signal_values)
    window_size = int(sampling_rate * duration)
    detected_times = []

    for start in range(0, signal_length - window_size, window_size // 2):  # Slide window
        segment = audio_signal_values[start:start + window_size]
        yf = fft(segment)
        xf = fftfreq(window_size, 1 / sampling_rate)
        amplitudes = np.abs(yf)
        significant_amplitudes = amplitudes[xf > 0]
        peak_index = np.argmax(significant_amplitudes)
        peak_amplitude = significant_amplitudes[peak_index]

        if peak_amplitude > threshold * np.max(amplitudes) and np.sum(significant_amplitudes > (threshold * peak_amplitude)) <= 3:
            detected_times.append(start / sampling_rate)

    detected_times = _remove_consecutive_times(detected_times)
    new_annotations = mne.Annotations(onset=detected_times, duration=[0] * len(detected_times), description=['Sinusoidal Wave'] * len(detected_times))
    raw.set_annotations(raw.annotations + new_annotations)
    
    return raw

# =============================================================================
# BAD_REST ANNOTATION
# =============================================================================

def annotate_bad_rest_periods(
    raw,
    block_start_label: str = "BLOCK_START",
    block_end_label: str = "BLOCK_END",
    bad_rest_label: str = "BAD_rest",
    verbose: bool = True
) -> 'mne.io.Raw':
    """
    Annotate periods outside of task blocks as BAD_rest.
    
    This function marks all time periods that are NOT between BLOCK_START and
    BLOCK_END annotations as BAD_rest. These periods typically contain:
    - Pre-task preparation
    - Inter-block rest periods where participants can move
    - Post-task periods
    
    These BAD_rest annotations will be automatically excluded by MNE during
    epoching when reject_by_annotation=True, and can be dropped early in
    preprocessing to avoid contaminating ASR, PyPREP, or ICA.
    
    Parameters
    ----------
    raw : mne.io.Raw
        MNE Raw object with annotations.
    block_start_label : str
        Annotation description marking block start (default: "BLOCK_START").
    block_end_label : str
        Annotation description marking block end (default: "BLOCK_END").
    bad_rest_label : str
        Label for bad rest annotations (default: "BAD_rest").
    verbose : bool
        Print summary of annotated periods.
        
    Returns
    -------
    mne.io.Raw
        Raw object with BAD_rest annotations added.
        
    Notes
    -----
    The function identifies task blocks by pairing BLOCK_START with the next
    BLOCK_END. Any time outside these paired blocks is marked as BAD_rest.
    
    Data is NOT deleted - only annotated. Downstream processing can choose
    to drop these segments or keep them.
    """
    annotations = raw.annotations
    descriptions = list(annotations.description)
    onsets = list(annotations.onset)
    
    # Find all block start and end times
    block_starts = []
    block_ends = []
    
    for i, desc in enumerate(descriptions):
        if desc == block_start_label:
            block_starts.append(float(onsets[i]))
        elif desc == block_end_label:
            block_ends.append(float(onsets[i]))
    
    if verbose:
        print(f"[BAD_REST] Found {len(block_starts)} BLOCK_START and {len(block_ends)} BLOCK_END annotations")
        print(f"[BAD_REST] BLOCK_START times: {[f'{t:.1f}' for t in sorted(block_starts)]}")
        print(f"[BAD_REST] BLOCK_END times: {[f'{t:.1f}' for t in sorted(block_ends)]}")
    
    if not block_starts or not block_ends:
        if verbose:
            print(f"[BAD_REST] No {block_start_label}/{block_end_label} annotations found. "
                  "Skipping BAD_rest annotation.")
        return raw
    
    # Sort both lists to ensure proper pairing
    block_starts.sort()
    block_ends_sorted = sorted(block_ends)  # Keep original for iteration
    
    # Get recording boundaries (needed for fallback)
    recording_end = raw.times[-1]
    
    # Pair block starts with their corresponding ends
    # Each BLOCK_START should be followed by the next BLOCK_END in time
    # If no BLOCK_END is found, use the next BLOCK_START or recording end as fallback
    task_intervals = []
    used_ends = set()
    
    for i, start in enumerate(block_starts):
        # Find the first BLOCK_END after this BLOCK_START that hasn't been used
        end = None
        for e in block_ends_sorted:
            if e > start and e not in used_ends:
                end = e
                break
        
        if end is not None:
            task_intervals.append((start, end))
            used_ends.add(end)
        else:
            # No BLOCK_END found - use next BLOCK_START or recording end as fallback
            # This handles cases where experiment ends before logging BLOCK_END
            if i + 1 < len(block_starts):
                # Use next BLOCK_START as implicit end
                fallback_end = block_starts[i + 1]
                if verbose:
                    print(f"[BAD_REST] Warning: No BLOCK_END for BLOCK_START at {start:.1f}s, "
                          f"using next BLOCK_START at {fallback_end:.1f}s as implicit end")
            else:
                # Last block - use recording end
                fallback_end = recording_end
                if verbose:
                    print(f"[BAD_REST] Warning: No BLOCK_END for last BLOCK_START at {start:.1f}s, "
                          f"using recording end at {fallback_end:.1f}s as implicit end")
            task_intervals.append((start, fallback_end))
    
    if not task_intervals:
        if verbose:
            print("[BAD_REST] Could not pair BLOCK_START with BLOCK_END. "
                  "Skipping BAD_rest annotation.")
        return raw
    
    # Sort intervals by start time
    task_intervals.sort(key=lambda x: x[0])
    
    # Get recording start (recording_end already defined above for fallback)
    recording_start = 0.0
    
    # Find gaps (periods outside task blocks)
    bad_rest_onsets = []
    bad_rest_durations = []
    
    # Gap before first block
    first_block_start = task_intervals[0][0]
    if first_block_start > recording_start:
        bad_rest_onsets.append(recording_start)
        bad_rest_durations.append(first_block_start - recording_start)
    
    # Gaps between blocks
    for i in range(len(task_intervals) - 1):
        current_end = task_intervals[i][1]
        next_start = task_intervals[i + 1][0]
        if next_start > current_end:
            bad_rest_onsets.append(current_end)
            bad_rest_durations.append(next_start - current_end)
    
    # Gap after last block
    last_block_end = task_intervals[-1][1]
    if recording_end > last_block_end:
        bad_rest_onsets.append(last_block_end)
        bad_rest_durations.append(recording_end - last_block_end)
    
    # Add BAD_rest annotations
    if bad_rest_onsets:
        new_annotations = mne.Annotations(
            onset=bad_rest_onsets,
            duration=bad_rest_durations,
            description=[bad_rest_label] * len(bad_rest_onsets),
            orig_time=annotations.orig_time
        )
        raw.set_annotations(annotations + new_annotations)
        
        total_bad_duration = sum(bad_rest_durations)
        total_task_duration = sum(end - start for start, end in task_intervals)
        
        if verbose:
            print(f"[BAD_REST] Task blocks found: {len(task_intervals)}")
            for i, (start, end) in enumerate(task_intervals):
                print(f"[BAD_REST]   Block {i+1}: {start:.1f}s - {end:.1f}s (duration: {end-start:.1f}s)")
            print(f"[BAD_REST] Added {len(bad_rest_onsets)} BAD_rest annotations:")
            for i, (onset, dur) in enumerate(zip(bad_rest_onsets, bad_rest_durations)):
                print(f"[BAD_REST]   Rest {i+1}: {onset:.1f}s - {onset+dur:.1f}s (duration: {dur:.1f}s)")
            print(f"[BAD_REST] Total BAD_rest duration: {total_bad_duration:.1f}s")
            print(f"[BAD_REST] Total task duration: {total_task_duration:.1f}s")
            print(f"[BAD_REST] Recording duration: {recording_end:.1f}s")
    else:
        if verbose:
            print("[BAD_REST] No rest periods found outside task blocks")
    
    return raw


def annotate_probe_rest_periods(
    raw,
    probe_label_prefix: str = "THOUGHT-PROBE",
    trial_label_prefixes: tuple = ("go/", "nogo/"),
    bad_rest_label: str = "BAD_rest",
    verbose: bool = True
) -> 'mne.io.Raw':
    """
    Annotate the period between each thought probe and the first subsequent
    go/nogo trial as BAD_rest.

    During thought-probe responses participants talk aloud, which contaminates
    the EEG signal. This function marks that window so it can be excluded the
    same way inter-block rest periods are excluded.

    Parameters
    ----------
    raw : mne.io.Raw
        MNE Raw object with harmonized annotations.
    probe_label_prefix : str
        Prefix (or exact label) that identifies thought-probe annotations
        (default: "THOUGHT-PROBE").
    trial_label_prefixes : tuple of str
        Prefixes that identify the first go/nogo trial after the probe
        (default: ("go/", "nogo/")).
    bad_rest_label : str
        Label for the BAD annotations that will be added (default: "BAD_rest").
    verbose : bool
        Print a summary of annotated periods.

    Returns
    -------
    mne.io.Raw
        Raw object with additional BAD_rest annotations covering each
        probe-to-trial gap.

    Notes
    -----
    The BAD_rest window starts at the onset of the THOUGHT-PROBE annotation
    and ends at the onset of the first go/nogo trial that follows it.
    Data is NOT deleted – only annotated.
    """
    descriptions = list(raw.annotations.description)
    onsets = list(raw.annotations.onset)

    bad_rest_onsets = []
    bad_rest_durations = []

    for i, desc in enumerate(descriptions):
        if not desc.startswith(probe_label_prefix):
            continue

        probe_onset = float(onsets[i])

        # Find the first go/nogo trial that comes after this probe
        next_trial_onset = None
        for j in range(i + 1, len(descriptions)):
            if any(descriptions[j].startswith(pfx) for pfx in trial_label_prefixes):
                next_trial_onset = float(onsets[j])
                break

        if next_trial_onset is None:
            if verbose:
                print(f"[PROBE_REST] No trial found after probe at {probe_onset:.1f}s – skipping")
            continue

        duration = next_trial_onset - probe_onset
        if duration <= 0:
            if verbose:
                print(f"[PROBE_REST] Warning: non-positive duration ({duration:.3f}s) "
                      f"for probe at {probe_onset:.1f}s – skipping")
            continue

        bad_rest_onsets.append(probe_onset)
        bad_rest_durations.append(duration)

    if bad_rest_onsets:
        new_annotations = mne.Annotations(
            onset=bad_rest_onsets,
            duration=bad_rest_durations,
            description=[bad_rest_label] * len(bad_rest_onsets),
            orig_time=raw.annotations.orig_time
        )
        raw.set_annotations(raw.annotations + new_annotations)

        if verbose:
            total_bad = sum(bad_rest_durations)
            print(f"[PROBE_REST] Added {len(bad_rest_onsets)} BAD_rest probe-gap annotations")
            for k, (onset, dur) in enumerate(zip(bad_rest_onsets, bad_rest_durations)):
                print(f"[PROBE_REST]   Gap {k+1}: {onset:.1f}s → {onset+dur:.1f}s "
                      f"(duration: {dur:.1f}s)")
            print(f"[PROBE_REST] Total excluded duration: {total_bad:.1f}s")
    else:
        if verbose:
            print("[PROBE_REST] No probe-to-trial gaps found")

    return raw


def drop_bad_rest_segments(
    raw,
    bad_rest_label: str = "BAD_rest",
    verbose: bool = True
) -> 'mne.io.Raw':
    """
    Drop segments annotated as BAD_rest from the Raw object.
    
    This function creates a copy of the Raw data with BAD_rest segments
    removed. Use this early in preprocessing to prevent rest periods from
    contaminating ASR, PyPREP bad channel detection, or ICA fitting.
    
    Parameters
    ----------
    raw : mne.io.Raw
        MNE Raw object with BAD_rest annotations.
    bad_rest_label : str
        Label identifying bad rest annotations (default: "BAD_rest").
    verbose : bool
        Print summary of dropped segments.
        
    Returns
    -------
    mne.io.Raw
        Raw object with BAD_rest segments removed.
        
    Notes
    -----
    This function uses MNE's crop functionality to extract only the good
    segments. The returned Raw object will have discontinuous time points
    but annotations are preserved and adjusted.
    """
    annotations = raw.annotations
    descriptions = list(annotations.description)
    onsets = list(annotations.onset)
    durations = list(annotations.duration)
    
    # Find BAD_rest segments
    bad_segments = []
    for i, desc in enumerate(descriptions):
        if desc == bad_rest_label:
            start = float(onsets[i])
            end = start + float(durations[i])
            bad_segments.append((start, end))
    
    if not bad_segments:
        if verbose:
            print("[DROP_BAD_REST] No BAD_rest segments found")
        return raw
    
    # Sort by start time
    bad_segments.sort(key=lambda x: x[0])
    
    # Calculate good segments (inverse of bad segments)
    recording_start = 0.0
    recording_end = raw.times[-1]
    
    good_segments = []
    current_pos = recording_start
    
    for bad_start, bad_end in bad_segments:
        if bad_start > current_pos:
            good_segments.append((current_pos, bad_start))
        current_pos = max(current_pos, bad_end)
    
    if current_pos < recording_end:
        good_segments.append((current_pos, recording_end))
    
    if not good_segments:
        if verbose:
            print("[DROP_BAD_REST] Warning: No good segments remain after dropping BAD_rest")
        return raw
    
    # Concatenate good segments
    raw_segments = []
    for start, end in good_segments:
        segment = raw.copy().crop(tmin=start, tmax=end)
        raw_segments.append(segment)
    
    if len(raw_segments) == 1:
        raw_clean = raw_segments[0]
    else:
        raw_clean = mne.concatenate_raws(raw_segments)
    
    total_dropped = sum(end - start for start, end in bad_segments)
    total_kept = sum(end - start for start, end in good_segments)
    
    if verbose:
        print(f"[DROP_BAD_REST] Dropped {len(bad_segments)} BAD_rest segments")
        print(f"[DROP_BAD_REST] Total dropped: {total_dropped:.1f}s")
        print(f"[DROP_BAD_REST] Total kept: {total_kept:.1f}s")
        print(f"[DROP_BAD_REST] Original duration: {recording_end:.1f}s")
    
    return raw_clean


# =============================================================================
# ANNOTATION HARMONIZATION
# =============================================================================

def parse_trial_annotation(description: str) -> dict:
    """
    Parse a trial annotation string into its components.
    
    Expected format for trials:
    go/correct/segment-0/10,8/on-task/very confident/a little immersed
    nogo/incorrect/segment-14/31,5/spontaneous/very confident/very immersed
    
    Expected format for probes:
    depth_probe, confidence_probe, content_probe, etc.
    
    Parameters
    ----------
    description : str
        The annotation description string.
        
    Returns
    -------
    dict
        Parsed components with keys:
        - trial_type: 'go' or 'nogo' (or None for non-trial events)
        - accuracy: 'correct' or 'incorrect' (or None)
        - segment: int (probe number)
        - trial_in_segment: int (positive count within segment)
        - distance_to_probe: int (negative count to segment end)
        - content: str (thought probe response)
        - confidence: str (confidence level)
        - depth: str (immersion level)
        - is_trial: bool
        - is_probe: bool
        - original: str (original description preserved)
    """
    result = {
        'trial_type': None,
        'accuracy': None,
        'segment': None,
        'trial_in_segment': None,
        'distance_to_probe': None,
        'content': None,
        'confidence': None,
        'depth': None,
        'is_trial': False,
        'is_probe': False,
        'original': description
    }
    
    parts = description.split('/')
    
    # Check if this is a trial (go/nogo)
    if len(parts) >= 7 and parts[0].lower() in ('go', 'nogo'):
        result['is_trial'] = True
        result['trial_type'] = parts[0].lower()
        result['accuracy'] = parts[1].lower()
        
        # Parse segment number from "segment-N"
        segment_part = parts[2]
        if segment_part.startswith('segment-'):
            result['segment'] = int(segment_part.replace('segment-', ''))
        
        # Parse trial counts "N,M" where N=trial_in_segment, M=distance_to_probe
        counts_part = parts[3]
        if ',' in counts_part:
            trial_num, distance = counts_part.split(',')
            result['trial_in_segment'] = int(trial_num)
            result['distance_to_probe'] = int(distance)
        
        # Parse thought probe dimensions
        result['content'] = parts[4] if len(parts) > 4 else None
        result['confidence'] = parts[5] if len(parts) > 5 else None
        result['depth'] = parts[6] if len(parts) > 6 else None
    
    # Check if this is a probe event
    elif any(probe_type in description.lower() for probe_type in 
             ['depth_probe', 'confidence_probe', 'content_probe', 'thought_probe']):
        result['is_probe'] = True
    
    return result


def harmonize_trial_annotation(
    parsed: dict,
    ontask_labels: list = None,
    total_in_segment: int = None,
    probe_number_override: int = None,
    content_override: str = None,
    confidence_override: str = None,
    depth_override: str = None,
    confidence_map: dict = None,
    depth_map: dict = None,
) -> str:
    """
    Create a harmonized annotation string from parsed components.

    Output format:
    go/correct/probe-N/trial-M/distance-D/ONTASK/content/confidence/depth/confN/depthM
    """
    if ontask_labels is None:
        ontask_labels = ['on-task']

    if not parsed['is_trial']:
        return parsed['original']

    # Apply overrides for probe identity and response labels
    probe_num = probe_number_override if probe_number_override is not None else parsed['segment']
    content = content_override if content_override is not None else parsed['content']
    confidence = confidence_override if confidence_override is not None else parsed['confidence']
    depth = depth_override if depth_override is not None else parsed['depth']

    # Map text responses to numeric values if maps provided
    conf_num = 'unknown'
    if confidence_map and confidence and confidence.lower() in confidence_map:
        conf_num = confidence_map[confidence.lower()]
    
    depth_num = 'unknown'
    if depth_map and depth and depth.lower() in depth_map:
        depth_num = depth_map[depth.lower()]

    # Determine ONTASK/OFFTASK
    task_status = 'ONTASK' if content and content.lower() in [l.lower() for l in ontask_labels] else 'OFFTASK'

    # trial_in_segment (X) is the *backward* count from the probe:
    X = parsed['trial_in_segment']
    total = total_in_segment if (total_in_segment is not None and total_in_segment > 0) else X

    # trial-M : forward count from segment start (1 = first)
    trial_num = total - X + 1

    # distance-D : backward count to probe, ending at 0
    distance_num = X - 1

    parts = [
        parsed['trial_type'],        # go/nogo
        parsed['accuracy'],          # correct/incorrect
        f"probe-{probe_num}",        # probe-N
        f"trial-{trial_num}",        # trial-M
        f"distance-{distance_num}",  # distance-D
        task_status,                 # ONTASK/OFFTASK
        content or 'unknown',        # content
        confidence or 'unknown',          # confidence (text)
        depth or 'unknown',               # depth (text)
        f"confidence{conf_num}",          # numeric confidence
        f"depth{depth_num}"               # numeric depth
    ]

    return '/'.join(parts)


def harmonize_probe_annotation(
    description: str,
    probe_number: int,
    content: str = None,
    confidence: str = None,
    depth: str = None,
    ontask_labels: list = None,
    confidence_map: dict = None,
    depth_map: dict = None,
) -> str:
    """
    Create a harmonized annotation for thought probe events.

    Output format:
    THOUGHT_PROBE/probe-N/ONTASK/content/confidence/depth/confidenceN/depthM
    """
    if ontask_labels is None:
        ontask_labels = ['on-task']

    task_status = 'ONTASK' if content and content.lower() in [l.lower() for l in ontask_labels] else 'OFFTASK'

    # Map text responses to numeric values if maps provided
    conf_num = 'unknown'
    if confidence_map and confidence and confidence.lower() in confidence_map:
        conf_num = confidence_map[confidence.lower()]
    
    depth_num = 'unknown'
    if depth_map and depth and depth.lower() in depth_map:
        depth_num = depth_map[depth.lower()]

    parts = [
        'THOUGHT_PROBE',
        f"probe-{probe_number}",
        task_status,
        content or 'unknown',
        confidence or 'unknown',      # confidence (text)
        depth or 'unknown',           # depth (text)
        f"confidence{conf_num}",      # numeric confidence
        f"depth{depth_num}"           # numeric depth
    ]

    return '/'.join(parts)


def harmonize_annotations(
    raw,
    ontask_labels: list = None,
    confidence_map: dict = None,
    depth_map: dict = None,
    verbose: bool = True
) -> 'mne.io.Raw':
    """
    Harmonize all annotations in a Raw object to standardized format.

    This function:
    1. Parses existing trial annotations (go/nogo events).
    2. Restructures them with standardized fields.
    3. Adds numeric confidence and depth labels (e.g. /conf5/depth4/).
    4. Marks thought probe events with THOUGHT_PROBE prefix.
    """
    if ontask_labels is None:
        ontask_labels = ['on-task']

    annotations = raw.annotations
    new_descriptions = []
    n_trials_harmonized = 0
    n_probes_harmonized = 0

    # ---------------------------------------------------------------------- #
    # Pre-computation pass                                                     #
    # ---------------------------------------------------------------------- #

    # Find the time of the first trial so we can identify practice probes
    all_trial_onsets = [
        float(o)
        for o, d in zip(annotations.onset, annotations.description)
        if d.startswith(('go/', 'nogo/')) or 'segment-' in d
    ]
    first_trial_time = min(all_trial_onsets) if all_trial_onsets else -1.0

    # 1. Collect per-segment info from backward-propagated trial annotations.
    current_probe_info = {}
    segment_totals = {}  # segment -> max backward count = total trials

    for desc in annotations.description:
        parsed = parse_trial_annotation(desc)
        if parsed['is_trial'] and parsed['segment'] is not None:
            K = parsed['segment']
            X = parsed['trial_in_segment']
            current_probe_info[K] = {
                'content': parsed['content'],
                'confidence': parsed['confidence'],
                'depth': parsed['depth'],
            }
            segment_totals[K] = max(segment_totals.get(K, 0), X)

    # When a practice probe is present in the behavioral CSV it occupies
    # segment 0 in the backward counter, pushing real-probe segments to 1..N.
    # cp_times and content_probe_counter are 0-indexed (real probes only), so
    # add probe_segment_offset to align them with current_probe_info keys.
    probe_segment_offset = min(current_probe_info.keys()) if current_probe_info else 0

    # Detect which label to use as the probe trigger.
    # 'content_probe' is preferred (probe display onset).
    # If absent (EEG failed to log probe display trigger), fall back to
    # 'content_probe_response' so THOUGHT_PROBE events are still generated.
    # This can happen when the parallel port fired for the response but not
    # for the question display (observed in sub-02).
    has_content_probe = any(d == 'content_probe' for d in annotations.description)
    probe_trigger_label = 'content_probe' if has_content_probe else 'content_probe_response'

    if not has_content_probe and verbose:
        response_count = sum(1 for d in annotations.description if d == 'content_probe_response')
        print(
            f"[HARMONIZE] Warning: 'content_probe' events absent "
            f"({response_count} 'content_probe_response' found). "
            "Falling back to 'content_probe_response' as probe trigger. "
            "THOUGHT_PROBE onset times will reflect response timing, not display onset."
        )

    # 2. Sorted list of probe onset times (excluding practice probes).
    cp_times = sorted([
        float(onset)
        for onset, desc in zip(annotations.onset, annotations.description)
        if desc == probe_trigger_label and float(onset) > first_trial_time
    ])

    def get_next_cp_index(trial_onset: float) -> int:
        """Index of the first valid content_probe event *after* trial_onset."""
        for i, cp_t in enumerate(cp_times):
            if cp_t > trial_onset:
                return i
        return max(len(cp_times) - 1, 0)

    # ---------------------------------------------------------------------- #
    # Main harmonization pass                                                  #
    # ---------------------------------------------------------------------- #
    content_probe_counter = 0

    for onset_val, desc in zip(annotations.onset, annotations.description):
        parsed = parse_trial_annotation(desc)

        if parsed['is_trial']:
            # Probe number = index of the next content_probe after this trial.
            next_cp_idx = get_next_cp_index(float(onset_val))

            # Probe response data from the temporally aligned probe.
            probe_info = current_probe_info.get(next_cp_idx + probe_segment_offset, {})

            # Total trials in the CSV segment (for correct trial numbering).
            total = segment_totals.get(parsed['segment'], parsed['trial_in_segment'])

            new_desc = harmonize_trial_annotation(
                parsed,
                ontask_labels=ontask_labels,
                total_in_segment=total,
                probe_number_override=next_cp_idx,
                content_override=probe_info.get('content'),
                confidence_override=probe_info.get('confidence'),
                depth_override=probe_info.get('depth'),
                confidence_map=confidence_map,
                depth_map=depth_map,
            )
            new_descriptions.append(new_desc)
            n_trials_harmonized += 1

        elif desc == probe_trigger_label:
            if float(onset_val) < first_trial_time:
                # It's a practice probe. Label it as such and do not increment counter.
                new_desc = harmonize_probe_annotation(
                    description=desc,
                    probe_number="practice",
                    content="practice",
                    confidence="practice",
                    depth="practice",
                    ontask_labels=ontask_labels,
                    confidence_map=confidence_map,
                    depth_map=depth_map,
                )
                new_descriptions.append(new_desc)
                n_probes_harmonized += 1
            else:
                # Thought-probe event.
                probe_info = current_probe_info.get(content_probe_counter + probe_segment_offset, {})
                new_desc = harmonize_probe_annotation(
                    description=desc,
                    probe_number=content_probe_counter,
                    content=probe_info.get('content'),
                    confidence=probe_info.get('confidence'),
                    depth=probe_info.get('depth'),
                    ontask_labels=ontask_labels,
                    confidence_map=confidence_map,
                    depth_map=depth_map,
                )
                new_descriptions.append(new_desc)
                n_probes_harmonized += 1
                content_probe_counter += 1

        elif 'probe' in desc.lower():
            new_descriptions.append(desc)

        else:
            new_descriptions.append(desc)
    
    # ... (rest of the function for setting annotations and logging)
    # Create new annotations with harmonized descriptions
    new_annotations = mne.Annotations(
        onset=annotations.onset,
        duration=annotations.duration,
        description=new_descriptions,
        orig_time=annotations.orig_time,
    )
    raw.set_annotations(new_annotations)

    if verbose:
        print(f"[HARMONIZE] Harmonized {n_trials_harmonized} trial annotations")
        print(f"[HARMONIZE] Harmonized {n_probes_harmonized} THOUGHT_PROBE annotations")
        print(f"[HARMONIZE] ONTASK labels: {ontask_labels}")
        if probe_segment_offset > 0:
            print(
                f"[HARMONIZE] Practice probe detected in behavioral CSV: "
                f"segment offset = {probe_segment_offset}. "
                f"Real-probe segments aligned to cp_times indices."
            )
        if first_trial_time != -1.0:
            all_cp_times = [
                float(onset)
                for onset, desc in zip(annotations.onset, annotations.description)
                if desc == 'content_probe'
            ]
            n_pretask = sum(1 for t in all_cp_times if t < first_trial_time)
            if n_pretask > 0:
                print(
                    f"[HARMONIZE] Detected {n_pretask} pre-task probe(s) before first "
                    f"trial event → handled as 'practice' probe"
                )

    return raw


def annotate_bad_rest_probe_periods(
    raw,
    probe_label_prefixes: tuple = ('THOUGHT_PROBE', 'THOUGHT-PROBE'),
    fixation_label: str = 'fixation',
    bad_rest_label: str = 'BAD_rest',
    verbose: bool = True,
) -> 'mne.io.Raw':
    """
    Add BAD_rest annotations covering thought-probe answering periods.

    For each THOUGHT_PROBE (or THOUGHT-PROBE) annotation, marks the time from
    that probe's onset to the first fixation-cross event after it as BAD_rest.
    This captures the inter-block period during which participants respond to
    the thought-probe questionnaire, ensuring it is excluded from EEG analysis.

    Parameters
    ----------
    raw : mne.io.Raw
        MNE Raw object with annotations (must have been through
        harmonize_annotations so THOUGHT_PROBE labels are present).
    probe_label_prefixes : tuple of str
        Annotation description prefixes that identify thought-probe events.
        Handles both 'THOUGHT_PROBE' and legacy 'THOUGHT-PROBE' variants.
    fixation_label : str
        Description of fixation-cross annotations (default: 'fixation').
    bad_rest_label : str
        Label for the new BAD_rest annotations (default: 'BAD_rest').
    verbose : bool
        Print a summary.

    Returns
    -------
    mne.io.Raw
        Raw object with BAD_rest probe-period annotations added.
    """
    annotations = raw.annotations
    onsets = np.array([float(o) for o in annotations.onset])
    descriptions = list(annotations.description)

    bad_rest_onsets = []
    bad_rest_durations = []

    for onset, desc in zip(onsets, descriptions):
        if not any(desc.startswith(prefix) for prefix in probe_label_prefixes):
            continue

        probe_time = float(onset)

        # Find the first fixation after this probe.
        next_fix_time = None
        for next_onset, next_desc in zip(onsets, descriptions):
            if float(next_onset) > probe_time and next_desc == fixation_label:
                next_fix_time = float(next_onset)
                break

        if next_fix_time is None:
            # No fixation found – mark until recording ends.
            next_fix_time = float(raw.times[-1])

        duration = next_fix_time - probe_time
        if duration > 0:
            bad_rest_onsets.append(probe_time)
            bad_rest_durations.append(duration)

    if bad_rest_onsets:
        new_annotations = mne.Annotations(
            onset=bad_rest_onsets,
            duration=bad_rest_durations,
            description=[bad_rest_label] * len(bad_rest_onsets),
            orig_time=annotations.orig_time,
        )
        raw.set_annotations(annotations + new_annotations)
        if verbose:
            total_dur = sum(bad_rest_durations)
            print(
                f"[BAD_REST_PROBES] Added {len(bad_rest_onsets)} BAD_rest "
                f"probe-period annotations (total: {total_dur:.1f}s)"
            )
    else:
        if verbose:
            print("[BAD_REST_PROBES] No thought-probe annotations found; "
                  "no probe-period BAD_rest added")

    return raw


def add_pleateau_markers(raw, channel_name, duration, threshold=0.5):
    """Add markers to the raw object based on plateau waves in the narrative task audio channel.
    Used only if the narrative task audio channel does not have markers.
    
    Parameters:
    raw (mne.io.Raw): MNE Raw object.
    channel_name (str): Name of the audio channel.
    duration (float): Duration of the plateau wave in seconds.
    threshold (float): Amplitude threshold for detecting plateau waves.
    
    Returns:
    mne.io.Raw: Raw object with new plateau markers added.
    """
    audio_signal_values = get_stim_channel_data(raw, channel_name)
    sampling_rate = raw.info['sfreq']
    diff_signal = np.diff(audio_signal_values)

    detected_times = []
    for idx, value in enumerate(diff_signal):
        if value > threshold and diff_signal[idx + 1] < -threshold:
            detected_times.append((idx + 1) / sampling_rate)
    
    new_annotations = mne.Annotations(onset=detected_times, duration=[0] * len(detected_times), description=['GO'] * len(detected_times))
    raw.set_annotations(raw.annotations + new_annotations)
    
    return raw
