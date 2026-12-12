# 05 Behaviour and mental-state analyses

`run_paper_analyses.sh` runs everything below in order (Python + R from the active environment; requires `data/processed/` inputs, see top-level `DATA.md`).
Settings: `config.yaml`; shared code: `utils/` (data loading, preprocessing, statistics, plotting, reporting; R counterparts `preprocessing.R`, `stats.R`, `reporting.R`).

| Script(s) | Analysis | Outputs (`outputs/<name>/`) | Paper |
|---|---|---|---|
| `scripts/00_prepare_dataset.py` | Merge trial/probe data, treatment (from `blinding.csv`) and belief; exclusions; writes `data/processed/valid_*.csv` | `data/processed/` | all |
| `01_treatment_analysis` (`.R` GEE, `.py`) | H1 mental-state propensity ~ treatment (multinomial GEE, ref = on-task) | `01_treatment_analysis/` | H1, Fig. H1 |
| `02_belief_analysis` | Belief (perceived drug) vs actual treatment | `02_belief_analysis/` | Supplement |
| `03_depth_analysis` | Thought depth x treatment | `03_depth_interaction/` | Supplement |
| `05_rt_markers_analysis.py` | RT mean/RTCV, stepped LMMs | `05_rt_markers/` | H3 |
| `06_error_markers_analysis.py`, `06d_*` | Omission/commission/total error; `06d` fits the binomial GLMM (primary for omission and commission) | `06_error_markers/n5/` (confirmatory), `n10/` | H3 |
| `06c_*`, `06h_*` | Pre-probe window sensitivity and beta trajectory | `06_error_markers/window_sensitivity/` | Supplement |
| `07_time_on_task_analysis`, `07b_*`, `07c_*` | Time on task (sart order, block x time), performance LMMs, companion summary table | `07_time_on_task/` | H1a, Supplement |
| `08_modality_analysis` | Visual vs auditory SART | `08_modality_analysis/` | H1b, Supplement |
| `12_vtc_analysis.py` | Variance-time-course zones | `12_vtc_analysis/` | Supplement |
| `13_confidence_analysis` | Confidence prompt x treatment | `13_confidence_analysis/` | Supplement |
| `14_perceived_drug_modulator` | Perceived drug as moderator (exploratory) | `14_perceived_drug_modulator/` | Supplement |
| `exploratory/01_exploratory_modulators` | Sleep and ADHD-symptom moderators of the MPH effect (exploratory) | `exploratory/<moderator>/` | Supplement |
| `make_depth_confidence_summary.py` | Depth x confidence summary figure | `summary_figures/` | Supplement |

Model selection follows the convention in the top-level README (`M1_additive` floor, interaction only if `M2_vs_M1` is significant).
Figures draw treatment as methylphenidate = solid, placebo = hatched, with the canonical state colours and abbreviations (OT, AbT, DIS, dMW, sMW, MB).
