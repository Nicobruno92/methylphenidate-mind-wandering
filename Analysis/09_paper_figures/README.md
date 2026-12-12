# 09 Paper figures and tables

Builds every figure and LaTeX table of the paper from the outputs of stages 04-08. All paths are relative to `Analysis/`; settings (inputs, style, colours, sizes) are in `config.yaml`.

Run from `Analysis/`:
1. `cache_signals.py` and `cache_signals_supp.py [stage ...]` (stages `rt`, `peripheral`, `erp`, `pupil`, `pupil_bpd`; the pupil baseline array is `cache_bpd_array.sbatch`) extract and cache signal time courses to `outputs/cache/*.npz`. SLURM wrappers: `cache_*.sbatch` (edit the environment paths).
2. `make_paper_figures.py` writes `outputs/figures/*.pdf|png` and `outputs/source_data/*.csv`.
3. `make_paper_tables.py` writes `outputs/tables/*.tex` from the same source data, so tables and figures cannot disagree.

| Output | Input stage |
|---|---|
| `fig_H1_mental_states`, `tab_mental_states.tex` | 05 `01_treatment_analysis` |
| `fig_H3_marker_matrix`, `tab_H3.tex` | stepped-model and LRT tables of 04, 05 (`05_rt_markers`, `06_error_markers/n5`), 06 (`03_state_confirmatory`, pupil), 07 |
| `fig_H3_signals_eeg`, `figS_signals_eeg_p1_tbr` | 04 `markers_analysis/outputs/confirmatory` + cached ERP/topographies |
| `fig_H3_signals_arousal`, `figS_signals_pupil`, `figS_signals_variability`, `figS_behaviour` | cached signals from `data/processed/valid_trial_data.csv`, pupil derivatives and epochs |
| `fig_reversal_exploratory` | 08 `outputs/confirmatory/stats` |
| `figS_time_on_task`, `figS_modality`, `figS_perceived_drug`, `figS_depth_confidence`, `figS_error_windows`, `figS_vtc` | 05 outputs `07_*`, `08_*`, `02_*`/`14_*`, `03_*`/`13_*`, `06_error_markers/window_sensitivity`, `12_vtc_analysis` |
| `fig_supp_moderators`, `tab_moderators.tex` | 05 `outputs/exploratory/<moderator>` |
| `tab_outcomes.tex` | 05 outputs of the same figures |

Two paper figures are drawn outside this code: the study-design (methods) figure and, for the power analysis, the plots stored in `../10_power_analysis/`.
