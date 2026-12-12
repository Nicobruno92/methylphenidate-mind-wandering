# Gaze Preprocessing Pipeline

Stage 1 of the eyetracking analysis pipeline for the Wandering Mind study.

## What it does

Takes the harmonized gaze `.fif` files produced by
[`Analysis/02_data_harmonization/`](../../../02_data_harmonization/) and outputs
clean, epoched gaze data ready for marker computation.

### Steps

1. **Load** harmonized gaze `.fif` + events TSV (one recording per subject/session/task).
2. **Convert** to [pyxations](https://neuroliaa.github.io/pyxations/) format:
   - `samples` — binocular gaze (BPOGX/BPOGY), normalized [0,1] → pixels.
   - `fixations` — reconstructed from Gazepoint FPOG channels (FPOGID / FPOGS / FPOGD).
   - `blinks` — reconstructed from BKID / BKDUR channels.
   - `user_messages` — events TSV mapped to pyxations message format.
3. **Quality control** via pyxations:
   - `bad_samples`: marks samples with gaze outside screen bounds as `bad`.
4. **Annotate** the MNE Raw object with `BAD_gaze_oob` for all bad samples.
5. **Save preprocessed gaze** (BPOGX/BPOGY only, bad annotations embedded).
6. **Create pre-probe epochs** — 12 s window ending at each `THOUGHT_PROBE`.
7. **Create evoked epochs** — −0.5 s to +1.5 s around each SART trial onset.
8. **Save session metadata** JSON and QA report.

> **Note:** Pupil channels (LPD/RPD) are intentionally excluded from this
> pipeline. They will be handled in a separate `pupil/` preprocessing stage.

---

## Output structure

Mirrors the BIDS layout used for EEG (`results/sub-XX/ses-Y/eeg/`):

```
data/derivatives/
├── dataset_description.json        ← BIDS derivatives dataset description
├── qa_report.json                  ← global QA summary
├── qa_report.html                  ← human-readable QA
└── sub-XX/
    └── ses-Y/
        └── gaze/
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_gaze.fif
            │   Continuous gaze (BPOGX/BPOGY) with BAD_gaze_oob annotations.
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_gaze.json
            │   BIDS recording sidecar (sfreq, duration, bad %, …).
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_channels.tsv
            │   BIDS channel table (name, type, units, status).
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_events.tsv
            │   All annotations as BIDS events (onset, duration, trial_type).
            ├── sub-XX_ses-Y_task-Z_desc-preprocessed_events.json
            │   Column-level sidecar for events TSV.
            │
            ├── sub-XX_ses-Y_task-Z_desc-probe-epochs_gaze.fif
            │   MNE Epochs: −12 s to 0 s relative to each THOUGHT_PROBE.
            │   Metadata: probe_id, ontask, content, confidence, depth.
            ├── sub-XX_ses-Y_task-Z_desc-probe-epochs_gaze.json
            │   Epochs sidecar (tmin, tmax, n_epochs, metadata columns).
            │
            ├── sub-XX_ses-Y_task-Z_desc-evoked-epochs_gaze.fif
            │   MNE Epochs: −0.5 s to +1.5 s relative to each SART trial.
            │   Metadata: condition, accuracy, probe_id, trial_num,
            │              distance, ontask, content, confidence, depth.
            ├── sub-XX_ses-Y_task-Z_desc-evoked-epochs_gaze.json
            │   Epochs sidecar.
            │
            ├── sub-XX_ses-Y_task-Z_desc-preprocessing_pyxations.json
            │   pyxations session metadata + QC statistics.
            ├── preprocessing_recipe.json       ← pyxations recipe log
            └── preprocessing_provenance.json   ← pyxations provenance log
```

---

## Usage

```bash
# All subjects (auto-discovered)
bash run_local.sh

# Single subject
bash run_local.sh --subject 06

# Single recording
bash run_local.sh --subject 06 --session a --task sartvisual

# Custom config
python gaze_preprocessing.py --config config.yaml --subject 06 --session a --task sartvisual
```

---

## Configuration

All parameters are in [`config.yaml`](config.yaml).  Key settings:

| Section | Key | Description |
|---|---|---|
| `project` | `screen_width/height` | Gazepoint GP3 stimulus display (1920×1080) |
| `eye_selection` | `mode` | Which eye to use: `binocular` (default), `min_missing`, `left`, `right`. See **Eye selection** below. |
| `eye_selection` | `binocular`/`left`/`right` | Per-eye channel definitions (X / Y / validity). |
| `preprocessing` | `mark_bad_samples` | Enable out-of-bounds sample detection |
| `epochs.pre_probe` | `tmin`, `tmax` | Pre-probe window (default −12 s to 0 s) |
| `epochs.evoked` | `tmin`, `tmax` | Trial window (default −0.5 s to +1.5 s) |
| `tasks` | — | Tasks to process (sartvisual, sartauditiva) |

### Eye selection

The `eye_selection.mode` config flag controls which Gazepoint POG channels feed
into REMoDNaV.  The pipeline supports four modes (mirroring the pupil pipeline's
eye-selection rule): `binocular`, `min_missing`, `left`, `right`.

**Default = `binocular` (BPOGX/BPOGY).** This is forced by an empirical
constraint of the Wandering Mind GP3 recordings: in **59 of 73** sartvisual
sessions inspected (2026-04-29), the per-eye channels `LPOGX/LPOGY` and
`RPOGX/RPOGY` are clamped to a tiny range near the origin (typical max <
0.05 on a [0,1] coordinate space) — even when the per-eye validity flag
`LPOGV` / `RPOGV` reads 1 ("tracked correctly").  Only the binocular
firmware-combined channels `BPOGX/BPOGY` carry usable screen-coordinate
gaze across the cohort.  This is a hardware/firmware behaviour of the GP3
in the study acquisition setup (the LSL streamer pushes raw API values
verbatim — see `01_experiment/.../LSLGazepoint.py`), **not** an artefact of
data harmonization or of the analysis pipeline.

Empirical consequence of running `mode: "min_missing"` on this dataset:
sample X is constrained to [0, 50] px on a 1920-px screen, fixations
collapse to xAvg ≈ 16 px with mean duration ≈ 1.6 s, and saccade detection
fails entirely — REMoDNaV sees no movement and never fires.  The
infrastructure (`select_gaze_eye()`, per-eye missing computation,
`validity_channels` parameter) remains in place and works correctly; it is
ready to activate the moment the harmonized .fif files contain real per-eye
POG (e.g. on a future re-acquisition or a different cohort).

This produces a **methodological asymmetry** with the pupil pipeline,
which *does* select the eye with fewer missing samples (`LPD` vs `RPD`,
both well-formed channels in this dataset).  This asymmetry is documented
in `METHODS.md`.

---

## Environment

Python environment: `eyetracking` conda env.

Key dependencies:
- [`pyxations`](https://neuroliaa.github.io/pyxations/) — gaze preprocessing & quality control
- [`mne`](https://mne.tools/) ≥ 1.10 — data loading, epoching, BIDS I/O
- `pandas`, `numpy`, `pyyaml`

---

## Epoch types in detail

### Pre-probe epochs (`desc-probe-epochs_gaze.fif`)

Captures the 12 seconds of gaze behaviour immediately before the participant
reports their mental state.  This window is used to study how gaze metrics
(fixation stability, position variability) relate to mind-wandering.

Each epoch is annotated with the probe outcome (ONTASK/OFFTASK, content,
confidence, depth) in the `metadata` attribute of the MNE Epochs object.

### Evoked epochs (`desc-evoked-epochs_gaze.fif`)

Time-locked to each SART digit appearance.  Captures where participants were
looking when each stimulus appeared and how quickly fixation re-stabilised.

Metadata includes trial condition (go/nogo), accuracy, probe block id,
trial number within the block, and probe-level mindstate labels.
