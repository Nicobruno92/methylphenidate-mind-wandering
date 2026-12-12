# Expected data layout

The code expects the following layout under the repository root. None of it is distributed here.

| Path | Content | Produced by / source |
|---|---|---|
| `results/sub-XX/ses-{a,b}/...` | Raw acquisition per participant/session (`.xdf` physiology/EEG/eye tracking, behaviour CSV), BIDS-like | `01_experiment/` |
| `results/metadata.csv`, `results/participants.tsv`, `results/validation_log.json` | Session metadata and per-signal QA flags | `Analysis/03_scales/`, harmonization |
| `data/data_collection/blinding.csv` | Treatment allocation (**sole source of `treatment`**) | unblinding sheet |
| `data/scales/` | Scored questionnaires (`escalas_*_puntuadas.csv`, `scales_per_session.csv`) | `Analysis/03_scales/` |
| `derivatives/`, `data/derivatives/` | Harmonized and preprocessed EEG epochs (`*_epo.fif`), pupil/gaze derivatives and QA tables | `02_*`, `04_eeg`, `06_eyetracking` |
| `data/features/` | Junifer HDF5 markers and per-probe aggregates, pupil/gaze markers, peripheral features | `04_eeg/junifer_markers`, `06_eyetracking/*/markers`, `07_peripheral/markers` |
| `data/processed/` | Unified probe-level tables (`valid_probe_data.csv`, `valid_trial_data.csv`, `{peripheral,pupil,gaze}/unified_*.csv`, modulator tables) | `05_behavioral/scripts/00_prepare_dataset.py`, `*/stats/00_prepare_*` |

Probe-level tables carry participant (two-digit id), session (`a`/`b`), task, probe index, `probe_response`
(`on-task`, `about-task`, `distracted`, `deliberate`, `spontaneous`, `blank`) and `treatment` (`Placebo`/`Methylphenidate`); exact column names per
stage are given in the docstring of each `00_prepare_*` script.

Stage outputs (`Analysis/*/outputs/`) are regenerated and not archived.
