# Pupillometry Pipeline — Wandering Mind Study

Three-stage pipeline for processing pupil diameter data recorded with the
Gazepoint GP3 eye tracker.  Inputs are harmonized gaze `.fif` files (LPD/RPD
channels) produced by `Analysis/02_data_harmonization/`.

## Pipeline overview

| Stage | Script | Input | Output |
|---|---|---|---|
| 1 — Preprocessing | `preprocessing/pupil_preprocessing.py` | harmonized `.fif` | preprocessed PupilData pickle + BIDS companions |
| 2 — Markers | `markers/pupil_markers.py` | Stage 1 pickle | BPD, EPD, blink feature TSVs |
| 3 — Statistics | `stats/pupil_stats.py` | Stage 2 TSVs | LMM results, figures *(not yet implemented)* |

## Quick start

```bash
# Run both Stage 1 and Stage 2 for all subjects
bash run_pipeline.sh

# Single subject
bash run_pipeline.sh --subject 06

# Single recording
bash run_pipeline.sh --subject 06 --session a --task sartvisual

# One stage only
bash run_pipeline.sh --stage 1
bash run_pipeline.sh --stage 2
```

## Directory structure

```
pupil/
├── run_pipeline.sh                   Master script (Stage 1 + Stage 2)
├── pupillometry_description.md       This file
├── preprocessing/
│   ├── pupil_preprocessing.py        Stage 1 — blink removal, filtering
│   ├── config.yaml                   All preprocessing parameters
│   ├── run_local.sh                  Stage 1 standalone runner
│   ├── README.md                     Stage 1 documentation
│   └── utils/
│       ├── io_helpers.py             File discovery and loading
│       ├── mne_to_pypillometry.py    MNE Raw → PupilData conversion
│       └── qa_report.py              Per-subject QA reporting
├── markers/
│   ├── pupil_markers.py              Stage 2 — BPD, EPD, blink features
│   ├── config.yaml                   All marker parameters
│   ├── run_local_markers.sh          Stage 2 standalone runner
│   └── README.md                     Stage 2 documentation
└── stats/
    ├── pupil_stats.py                Stage 3 — group LMMs (stub)
    ├── config.yaml                   Statistical model parameters
    └── README.md                     Stage 3 documentation
```

## Data flow

```
results/sub-XX/ses-Y/gaze/
  sub-XX_ses-Y_task-Z_gaze.fif          (harmonized, contains LPD + RPD)
  sub-XX_ses-Y_task-Z_events.tsv
          │
          ▼  Stage 1: preprocessing
data/derivatives/sub-XX/ses-Y/pupil/
  *_desc-preprocessed_pupil.pkl         (PupilData: blink-free, 2 Hz LP)
  *_desc-preprocessed_pupil.json        (BIDS sidecar)
  *_desc-preprocessed_events.tsv
  *_desc-preprocessed_channels.tsv
  qa/  *_raw_qa.pdf
       *_blinks_qa.pdf
       *_filtered_qa.pdf
          │
          ▼  Stage 2: markers
data/features/sub-XX/ses-Y/pupil/
  *_desc-probe_features.tsv             (per-probe: BPD, blink rate/duration)
  *_desc-evoked_features.tsv            (per-trial: EPD, blink rate/duration)
data/derivatives/sub-XX/ses-Y/pupil/qa/
  *_desc-erpds_qa.pdf                   (condition ERPD plots)
          │
          ▼  Stage 3: statistics (pre-registered, not yet implemented)
data/stats/pupil/
  probe_lmm_results.tsv / .json
  temporal_lmm_results.tsv / .json
  figures/
```

## Pre-registered analysis decisions

### Eye selection
The eye with the lower percentage of missing (zero-valued) samples is
selected automatically.  The decision is logged in the BIDS sidecar
(`SelectedEye`, `LeftMissingPct`, `RightMissingPct`) and in the QA report.

### Blink preprocessing
Zero-valued samples ≥ 20 ms are labelled as blinks.  Blinks separated by
< 100 ms are merged before interpolation to avoid treating partial-opening
transients as valid data (Knapen et al., 2016).  Missing spans are filled
with linear interpolation.

### Low-pass filter
2nd-order zero-phase Butterworth at 2 Hz, applied after interpolation.

### Tonic baseline (BPD)
Iterative B-spline lower-envelope fitted at 10 Hz
(`envelope_iter_bspline_2`, Stan/cmdstanpy back-end); value extracted at
probe onset.

### Phasic response (EPD)
Erlang-gamma GLM at 50 Hz (shape n = 10.1, time-to-peak = 930 ms,
Hoeks & Levelt 1993); per-trial beta coefficient extracted.

## Environment

Python environment: `eyetracking` conda env.

Key packages: `pypillometry ≥ 2.0a2`, `mne ≥ 1.6`, `cmdstanpy`,
`numpy`, `pandas`, `scipy`, `matplotlib`, `pyyaml`.

## References

Hoeks, B., & Levelt, W. J. M. (1993). Pupillary dilation as a measure of
attention. *Behavior Research Methods*, 25(1), 16–26.

Knapen, T., de Gee, J. W., Brascamp, J., Nuiten, S., Colony, S., &
Theeuwes, J. (2016). Cognitive and ocular factors jointly determine pupil
responses under equiluminance. *PLOS ONE*, 11(5), e0155574.

Mittner, M. (2020). pypillometry: A Python package for pupillometric analyses.
*Journal of Open Source Software*, 5(51), 2348.
