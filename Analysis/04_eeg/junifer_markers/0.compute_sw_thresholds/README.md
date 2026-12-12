# Step 0 — Per-subject PTP thresholds for slow-wave detection

This step precedes Junifer (`1.markers_h5_creation`) for the slow-wave pipeline.
It implements the Andrillon 2021 / Pinggal 2022 reference-condition strategy:

> *"the amplitude threshold of the top 10% of the largest waves recorded in the
> placebo session ... was used to define large-amplitude slow waves in all
> sessions."*

## Why this exists

Junifer's `SlowWavesDetection` marker can apply an adaptive PTP percentile, but
that percentile is computed *within* a single Junifer element (one
subject/session/task .fif file). For a treatment design (Placebo vs
Methylphenidate counterbalanced across sessions a/b), recomputing the
threshold per session couples it to the pharmacological state and partially
masks or inflates condition effects.

This step computes the threshold **once per subject from the Placebo session**
(pooled across both SART tasks of that day) and writes a single CSV that
Junifer loads in step 1 via `ptp_thresholds_path`.

## Files

| File | Purpose |
|------|---------|
| `config.yaml` | Detection/filter parameters (must match step 1's `config_sleep.yaml`) |
| `compute_thresholds.py` | Computes per-subject, per-channel thresholds |
| `slurm_compute_thresholds.sh` | SLURM wrapper |

## How it works

1. Parse `data/data_collection/blinding.csv` → map each subject to their
   Placebo (`Control`) session letter.
2. For each subject, load both SART task `desc-sleep` epoch files of that
   session.
3. Re-reference to TP9/TP10 (matching step 1).
4. Run the **same detection backend** as Junifer's `SlowWavesDetection`
   (imported directly from `junifer_eeg`).
5. Apply the same post-detection filters as the marker
   (`Frequency ≤ 7 Hz`, `PosPeak < 75 µV`, `PTP < 150 µV`) — but **not** the
   percentile.
6. Compute the per-channel PTP percentile (default 90) across the surviving
   wave pool.
7. Write `data/features/sw_thresholds/placebo_sw_thresholds.csv` with columns:
   `subject`, `channel`, `ptp_threshold`, `placebo_session`, `percentile`.

## Running

Local test, single subject:

```bash
cd 0.compute_sw_thresholds
python compute_thresholds.py --config config.yaml --subject sub-03
```

All subjects on the cluster:

```bash
sbatch slurm_compute_thresholds.sh
```

Single subject on the cluster:

```bash
SUBJECT=sub-03 sbatch slurm_compute_thresholds.sh
```

## Output

`data/features/sw_thresholds/placebo_sw_thresholds.csv`:

```csv
subject,channel,ptp_threshold,placebo_session,percentile
sub-01,Fp1,42.7,a,90.0
sub-01,Fp2,41.3,a,90.0
...
```

This file is referenced verbatim from
`1.markers_h5_creation/config_sleep.yaml` via the `ptp_thresholds_path`
parameter on every `SlowWavesDetection` marker entry.

## Coupling with step 1

The detection/filter parameters in `config.yaml` here MUST match those in
`1.markers_h5_creation/config_sleep.yaml`. Any drift between the two means
the pool used to compute the threshold differs from the pool the marker
filters at inference time, breaking the semantics.

The mandatory shared parameters:

| Parameter | Value |
|-----------|-------|
| `detection_method` | `"custom"` |
| `freq_sw` | `[1.0, 10.0]` |
| `amp_ptp_initial` | `15.0` |
| `freq_threshold` | `7.0` |
| `artifact_threshold` | `75.0` |
| `max_ptp_amplitude` | `150.0` |
| `reference_channels` | `["TP9", "TP10"]` |
| `ptp_percentile` | `90.0` |
