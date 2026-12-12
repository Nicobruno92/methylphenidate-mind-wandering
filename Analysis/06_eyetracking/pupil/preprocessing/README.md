# Pupil Preprocessing Pipeline

Stage 1 of the pupillometry analysis pipeline for the Wandering Mind study.

## What it does

Reads the harmonized gaze `.fif` files produced by
[`Analysis/02_data_harmonization/`](../../../02_data_harmonization/) and applies
the pre-registered artifact-rejection and filtering chain using
[pypillometry](https://ihrke.github.io/pypillometry/) (Mittner, 2020).

### Steps

1. **Load** harmonized gaze `.fif` + events TSV for each subject/session/task.
2. **Eye selection** — compute the fraction of missing (zero-valued) samples
   in each channel (LPD, RPD); retain the eye with fewer missing samples for
   all subsequent steps.  Both eyes are passed to pypillometry so that the
   selection is transparent and reproducible.
3. **Missing-value threshold** — pupil values strictly below 15.0 px are
   treated as sensor loss and forced to exactly 0.0 prior to building the
   pypillometry object.  This recovers MNE resampling artefacts that smear
   sharp zero boundaries into small positive values.
4. **Blink detection** — zero-valued samples of ≥ 20 ms duration are labelled
   as blinks (`pupil_blinks_detect(blink_val=0.0, min_duration=20)`).
5. **Blink merging** — blinks separated by < 100 ms are fused into a single
   contiguous artefact region (`blinks_merge_close(distance=100, units='ms')`).
   This prevents the partial-opening signal at blink edges from being treated
   as valid data.
6. **Linear interpolation** — missing segments spanning each merged blink are
   reconstructed with linear interpolation (`pupil_blinks_interpolate`).
7. **Low-pass filter** — a 2nd-order zero-phase Butterworth filter at 2 Hz
   removes high-frequency mechanical noise while preserving slow pupil
   dynamics relevant to cognitive load and mind-wandering.
8. **Set events** — BIDS event onsets are injected into the PupilData object
   for downstream epoch-locked computations in Stage 2.
9. **Save** preprocessed PupilData pickle + BIDS companion files.
10. **QA plots** — three PDF visualisations (raw signal with detected blinks,
    blink boundaries after merging, final filtered signal) are written to
    `qa/`.

---

## Output structure

```
data/derivatives/
├── dataset_description.json
├── pupil_preprocessing_qa_report.json   ← per-subject QA log
├── pupil_preprocessing_qa_report.html   ← human-readable QA
└── sub-XX/
    └── ses-Y/
        └── pupil/
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_pupil.pkl
            │   pypillometry PupilData object (Python pickle).
            │   Contains the fully preprocessed continuous signal,
            │   detected blink intervals, and event onsets in ms.
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_pupil.json
            │   BIDS recording sidecar (sfreq, duration, selected eye,
            │   missing %, preprocessing chain description).
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_channels.tsv
            │   BIDS channel table (LPD, RPD, type, units, selected,
            │   missing_pct, sampling_frequency).
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_events.tsv
            │   BIDS events (onset [s], duration, trial_type).
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_events.json
            │   Column-level sidecar for events TSV.
            └── qa/
                ├── sub-XX_ses-Y_task-Z_desc-preprocessed_raw_qa.pdf
                │   Raw signal with detected blink regions highlighted.
                ├── sub-XX_ses-Y_task-Z_desc-preprocessed_blinks_qa.pdf
                │   Blink boundaries after merging (pre-interpolation).
                └── sub-XX_ses-Y_task-Z_desc-preprocessed_filtered_qa.pdf
                    Final preprocessed signal (post-filter).
```

---

## Usage

```bash
# Full pipeline — all subjects auto-discovered
bash run_local.sh

# Single subject (all sessions and tasks)
bash run_local.sh --subject 06

# Single recording
bash run_local.sh --subject 06 --session a --task sartvisual

# Custom config path
python pupil_preprocessing.py --config config.yaml --subject 06 --session a
```

To run both Stage 1 and Stage 2 in sequence, use the master script at the
`pupil/` root:

```bash
bash ../run_pipeline.sh
```

---

## Configuration

All parameters are in [`config.yaml`](config.yaml). Nothing is hardcoded
in the Python scripts.

| Section | Key | Default | Description |
|---|---|---|---|
| `project` | `data_root` | `../../../../results` | Root of harmonized gaze .fif inputs |
| `project` | `derivatives_root` | `../../../../data/derivatives` | Root for pipeline outputs |
| `project` | `overwrite` | `true` | Overwrite existing output files |
| `pupil_channels` | `left` / `right` | `LPD` / `RPD` | MNE channel names for pupil diameter |
| `eye_selection` | `missing_threshold` | `15.0` | Values < threshold are zeroed (px) |
| `blink` | `min_duration_ms` | `20` | Minimum blink duration to detect (ms) |
| `blink` | `merge_distance_ms` | `100` | Max gap for merging adjacent blinks (ms) |
| `blink` | `interp_type` | `linear` | Interpolation method over blink spans |
| `filter` | `lowpass_cutoff_hz` | `2.0` | Butterworth low-pass cutoff (Hz) |
| `filter` | `lowpass_order` | `2` | Filter order |
| `tasks` | — | `[sartvisual, sartauditiva]` | Tasks to process |
| `skip_tasks` | — | `[narrative, resting]` | Tasks to skip |

---

## Methodological rationale

### Sampling rate

The sampling rate is read directly from `raw.info["sfreq"]` of the MNE Raw
object and is **never assumed or hardcoded**.  Gazepoint GP3 recordings in
this dataset have a nominal rate of approximately 60–75 Hz.  All
time-sensitive parameters (blink merge distance, filter cutoff) are specified
in absolute milliseconds or Hz, not in samples, to remain invariant to the
actual sampling rate.

### Eye selection

Automatic binocular comparison minimises experimenter degrees of freedom.
Selecting the eye with fewer missing samples reduces the proportion of
interpolated data in all downstream analyses.  The selection is logged in
the BIDS sidecar (`SelectedEye`, `LeftMissingPct`, `RightMissingPct`) and
in the QA report for full transparency.

### Blink detection and merging (pre-registered)

Zero-valued samples arise from Gazepoint firmware setting the pupil diameter
to 0 when the eye is not reliably tracked (closed eye, partial blink, or
tracking loss).  A minimum duration of 20 ms is applied to avoid flagging
single-sample noise transients as blinks.

The 100 ms merge threshold is pre-registered and follows the recommendation
of Knapen et al. (2016): the partial reopening signal between two closely
spaced blinks produces a spurious low-amplitude transient that biases the
subsequent interpolation if treated as valid data.

### Low-pass filter (pre-registered)

A 2 Hz Butterworth low-pass is applied after interpolation.  This cutoff
preserves pupil dilation dynamics relevant to cognitive load, arousal, and
mind-wandering (which occur at < 0.5 Hz) while removing high-frequency
mechanical noise from the tracker optics.  A 2nd-order zero-phase
(`filtfilt`) implementation is used to avoid phase distortion.

---

## Dependencies

Python environment: `eyetracking` conda env.

Key packages:
- [`pypillometry`](https://ihrke.github.io/pypillometry/) ≥ 2.0a2 — blink detection, interpolation, filtering
- [`mne`](https://mne.tools/) ≥ 1.6 — .fif loading, channel access
- `numpy`, `pandas`, `scipy`, `matplotlib`, `pyyaml`

---

## References

Knapen, T., de Gee, J. W., Brascamp, J., Nuiten, S., Colony, S., &
Theeuwes, J. (2016). Cognitive and ocular factors jointly determine pupil
responses under equiluminance. *PLOS ONE*, 11(5), e0155574.

Mittner, M. (2020). pypillometry: A Python package for pupillometric analyses.
*Journal of Open Source Software*, 5(51), 2348.
