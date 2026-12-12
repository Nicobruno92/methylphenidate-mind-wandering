# Gaze Feature Extraction (Markers) Pipeline

Stage 2 of the gaze analysis pipeline for the Wandering Mind study.

## What it does

Reads preprocessed epoch `.fif` files from `data/derivatives/` and computes
per-epoch gaze features, producing BIDS-compatible TSV files in `data/features/`.

### Processing per epoch

1. **Blink preprocessing**: detect invalid samples (gaze ≤ 0 or > 1 normalized),
   merge blinks within 100 ms of each other, linearly interpolate.
2. **Fixation detection (I-DT)**: cluster gaze into fixations using the
   Dispersion-Threshold Identification algorithm (Salvucci & Goldberg, 2000).
3. **Saccade derivation**: saccades are derived from inter-fixation intervals
   (amplitude, velocity, direction).
4. **Feature extraction**: compute all metrics listed below.

### Features computed

| Group | Feature | Description |
|---|---|---|
| Fixation | `fixation_n` | Number of I-DT fixations |
| | `fixation_duration_mean/std` | Fixation duration (ms) |
| | `fixation_duration_total` | Total fixation time (ms) |
| | `fixation_location_rate` | Fraction of fixations inside central ROI |
| Saccade | `saccade_n` | Number of saccades |
| | `saccade_amplitude_mean/std` | Saccade amplitude (px) |
| | `saccade_velocity_mean` | Mean saccade velocity (px/ms) |
| | `saccade_angle_mean/std` | Saccade direction (deg, 0=right, CCW+) |
| Blink | `blink_n` | Number of blinks per epoch |
| | `blink_duration_mean` | Mean blink duration (ms) |
| | `blink_rate` | Blinks per minute |
| Gaze | `gaze_x/y_mean/std` | Mean and std of gaze position (normalized) |
| | `gaze_path_length_px` | Total scanpath length (px) |

### Probe aggregation (evoked epochs only)

Mirrors the EEG `aggregate_probes` pattern.  For each probe, selects the
last N go trials (configurable, default N=5, i.e. distance 0–4) and
aggregates features using trimmed mean.  Produces one row per probe with
the same probe-level metadata (ontask, confidence, depth, …).

---

## Output structure

```
data/features/
└── sub-XX/
    └── ses-Y/
        └── gaze/
            ├── sub-XX_ses-Y_task-Z_desc-probe-epochs_features.tsv
            │   Features per pre-probe epoch (17 rows for sub-06/ses-a).
            ├── sub-XX_ses-Y_task-Z_desc-probe-epochs_features.json
            ├── sub-XX_ses-Y_task-Z_desc-evoked-epochs_features.tsv
            │   Features per trial-locked epoch (~468 rows).
            ├── sub-XX_ses-Y_task-Z_desc-evoked-epochs_features.json
            ├── sub-XX_ses-Y_task-Z_desc-aggregated-probes_features.tsv
            │   Last N trials averaged per probe (one row per probe).
            └── sub-XX_ses-Y_task-Z_desc-aggregated-probes_features.json
```

---

## Usage

```bash
# Single recording
bash run_local.sh --subject 06 --session a --task sartvisual

# All subjects
bash run_local.sh

# Custom config
python gaze_markers.py --config config.yaml --subject 06 --session a --task sartvisual
```

---

## Configuration

All parameters are in [`config.yaml`](config.yaml).

| Section | Key | Description |
|---|---|---|
| `blink` | `merge_interval_ms` | Gap threshold for merging blinks (ms) |
| `fixation_detection` | `min_duration_ms` | I-DT minimum fixation duration (ms) |
| `fixation_detection` | `dispersion_threshold_px` | I-DT max spatial dispersion (px) |
| `central_roi` | — | Screen region for fixation_location_rate |
| `aggregation` | `n_trials_before_probe` | N trials to aggregate per probe |
| `aggregation` | `method` | Aggregation method (trimmean/mean/median) |

---

## Dependencies

Same `eyetracking` conda environment as the preprocessing stage.
Additional: `scipy` (for trimmed mean).
