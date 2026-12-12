# Pupil Markers / Feature Extraction Pipeline

Stage 2 of the pupillometry analysis pipeline for the Wandering Mind study.

## What it does

Reads the preprocessed PupilData pickle produced by Stage 1 and computes
the pre-registered pupillometry features for each subject, session, and task:

- **Base Pupil Diameter (BPD)** — tonic component, extracted per pre-probe epoch.
- **Evoked Pupil Diameter (EPD)** — phasic component, extracted per trial.
- **Blink metrics** — count and duration per epoch window.
- **ERPD visualization** — condition-separated event-related pupil dilation
  plots for visual quality assessment.

### Processing steps

1. **Load** preprocessed PupilData pickle + events TSV from Stage 1 outputs.
2. **Eye restriction** — drop the discarded eye from the pypillometry object
   to halve computation time in heavy model fitting steps.
3. **ERPD plots** — compute and plot condition-averaged pupil responses for
   `go` and `nogo` trials separately; save to `qa/`.
4. **BPD (tonic baseline) estimation** — downsample to 10 Hz and fit the
   iterative B-spline lower-envelope model; upsample back to the original
   rate via linear interpolation (see methodological detail below).
5. **Blink interval extraction** — recover blink onset/offset timestamps from
   the preprocessed PupilData for epoch-level blink counting.
6. **EPD (phasic response) estimation** — downsample to 50 Hz and fit an
   Erlang-gamma General Linear Model; extract per-trial regression coefficients
   (see methodological detail below).
7. **Per-probe feature extraction** — for each `THOUGHT_PROBE` event: extract
   the BPD at probe onset, count blinks in the 12-second pre-probe window,
   and compute mean blink duration.
8. **Per-trial feature extraction** — for each `go/` and `nogo/` trial: extract
   the EPD coefficient, count blinks in the 0–1500 ms post-stimulus window,
   and compute mean blink duration.
9. **Save** feature TSV files to `data/features/`.

---

## Output structure

```
data/derivatives/sub-XX/ses-Y/pupil/
└── qa/
    └── sub-XX_ses-Y_task-Z_desc-erpds_qa.pdf
        Condition-separated ERPD plots (go / nogo), baseline-corrected.

data/features/
└── sub-XX/
    └── ses-Y/
        └── pupil/
            ├── sub-XX_ses-Y_task-Z_desc-probe_features.tsv
            │   One row per THOUGHT_PROBE event.
            │   Columns: probe_id, onset, trial_type, bpd_baseline_px,
            │             blink_rate, blink_duration_ms
            └── sub-XX_ses-Y_task-Z_desc-evoked_features.tsv
                One row per go/nogo trial event.
                Columns: trial_id, onset, trial_type, epd_glm_coef,
                          blink_rate, blink_duration_ms
```

### Column descriptions

| Column | File | Description |
|---|---|---|
| `probe_id` | probe | Sequential probe identifier (e.g. `probe_1`) |
| `onset` | both | Event onset in seconds from recording start |
| `trial_type` | both | BIDS trial_type label (e.g. `THOUGHT_PROBE`, `go/hit`) |
| `bpd_baseline_px` | probe | Tonic baseline value (px) at probe onset from B-spline envelope |
| `epd_glm_coef` | evoked | Per-trial phasic amplitude (arbitrary units) from GLM |
| `blink_rate` | both | Number of blinks in the analysis window |
| `blink_duration_ms` | both | Mean blink duration in the analysis window (ms) |

---

## Usage

```bash
# Full Stage 2 — all subjects auto-discovered from derivatives
bash run_local_markers.sh

# Single subject
bash run_local_markers.sh --subject 06

# Single recording
bash run_local_markers.sh --subject 06 --session a --task sartvisual

# Custom config path
python pupil_markers.py --config config.yaml --subject 06 --session a
```

To run the complete pipeline (Stage 1 then Stage 2), use the master script at
the `pupil/` root:

```bash
bash ../run_pipeline.sh                    # both stages, all subjects
bash ../run_pipeline.sh --stage 2          # Stage 2 only
bash ../run_pipeline.sh --subject 06       # both stages, sub-06 only
```

---

## Configuration

All parameters are in [`config.yaml`](config.yaml).

| Section | Key | Default | Description |
|---|---|---|---|
| `project` | `derivatives_root` | `../../../../data/derivatives` | Stage 1 output root (input for Stage 2) |
| `project` | `features_root` | `../../../../data/features` | Output root for feature TSVs |
| `tasks` | — | `[sartvisual, sartauditiva]` | Tasks to process |
| `skip_tasks` | — | `[narrative, resting]` | Tasks to skip |
| `events` | `probe_label` | `THOUGHT_PROBE` | trial_type string identifying probe events |
| `events` | `trial_prefixes` | `[go/, nogo/]` | Prefixes identifying SART trial events |
| `erpds` | `baseline_win` | `[-200, 0]` | Baseline window for ERPD correction (ms) |
| `erpds` | `interval` | `[-500, 1500]` | Analysis window for ERPD plot (ms) |
| `probes` | `tmin_ms` / `tmax_ms` | `-12000` / `0` | Pre-probe window for BPD and blink metrics |
| `probes.bpd_calculation` | `method` | `envelope_iter_bspline_2` | pypillometry baseline method |
| `probes.bpd_calculation` | `downsample_hz` | `10.0` | Sampling rate for BPD model fitting |
| `evoked` | `response_win` | `[0, 1500]` | Post-stimulus window for blink metrics (ms) |
| `evoked.epd_calculation` | `downsample_hz` | `50.0` | Sampling rate for EPD GLM |
| `evoked.epd_calculation` | `glm_npar` | `10.1` | Erlang-gamma shape parameter (n) |
| `evoked.epd_calculation` | `glm_tmax_ms` | `930` | Erlang-gamma time-to-peak (ms) |

---

## Methodological rationale

### Base Pupil Diameter — tonic component (pre-registered)

BPD tracks slow, tonic fluctuations in pupil diameter reflecting sustained
arousal, cognitive load, and mind-wandering states.  These fluctuations occur
on a timescale of seconds and are superimposed on faster phasic responses to
individual stimuli.

**Algorithm**: `envelope_iter_bspline_2` (pypillometry).  The signal is
downsampled to 10 Hz before model fitting to reduce computation time and
to ensure numerical stability of the Stan-compiled B-spline sampler
(cmdstanpy back-end).  The method iteratively fits a cubic B-spline to the
lower envelope of the signal — anchoring to pupil minima that correspond to
resting baseline — and uses an asymmetric Laplace loss to resist upward
excursions from stimulus-driven dilation.  The resulting 10 Hz baseline curve
is interpolated back to the original sampling rate via `numpy.interp`.

**BPD value per probe**: the instantaneous baseline value at the probe onset
sample (`numpy.searchsorted` on the time vector), representing the participant's
tonic arousal level at the moment they reported their mental state.

### Evoked Pupil Diameter — phasic component (pre-registered)

EPD captures the stimulus-locked pupil dilation response reflecting transient
cognitive engagement with individual SART trials (go and nogo).

**Algorithm**: Erlang-gamma General Linear Model (pypillometry `pupil_estimate_response`).
A canonical Erlang-gamma impulse response function with fixed parameters
(shape n = 10.1, time-to-peak = 930 ms) is convolved with a delta-function
regressor at each trial onset.  The GLM is estimated on a 50 Hz downsampled
copy of the signal to improve computational tractability.  The tonic baseline
(estimated in the BPD step) is injected into the pypillometry object before
GLM fitting so that the model decomposes the signal into tonic and phasic
components.

**EPD value per trial**: the per-trial beta coefficient (`epd_glm_coef`) from
the GLM, reflecting the amplitude of the phasic response relative to the
tonic baseline.  Positive values indicate dilation; negative values indicate
constriction.

The Erlang-gamma parameters (n = 10.1, tmax = 930 ms) were fixed following
Hoeks & Levelt (1993) as implemented in pypillometry, and are consistent with
the pre-registered analysis plan.

### Blink metrics (pre-registered)

Blink onset and offset timestamps are retrieved from the preprocessed PupilData
object (set during Stage 1).  For each analysis window (pre-probe for BPD rows;
0–1500 ms post-stimulus for EPD rows), blinks overlapping the window are
identified and two metrics are computed:

- **`blink_rate`**: total count of blinks whose interval overlaps the window.
- **`blink_duration_ms`**: mean duration of those blinks clipped to the window
  boundaries, in milliseconds.

Both metrics are included as nuisance covariates in the Stage 3 LMMs to
account for the confounding effect of blink-related pupil artefacts on
BPD/EPD estimates.

---

## Dependencies

Same `eyetracking` conda environment as Stage 1.

Additional packages used by pypillometry model fitting:
- `cmdstanpy` — Stan back-end for B-spline baseline estimation
- `scipy` — Erlang-gamma convolution

---

## References

Hoeks, B., & Levelt, W. J. M. (1993). Pupillary dilation as a measure of
attention: A quantitative system analysis. *Behavior Research Methods,
Instruments, & Computers*, 25(1), 16–26.

Mittner, M. (2020). pypillometry: A Python package for pupillometric analyses.
*Journal of Open Source Software*, 5(51), 2348.

de Gee, J. W., Knapen, T., & Donner, T. H. (2014). Decision-related pupil
dilation reflects upcoming choice and individual bias. *PNAS*, 111(5), E618–E625.
