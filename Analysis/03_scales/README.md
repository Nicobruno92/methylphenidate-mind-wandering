# 03 Scales and metadata

Scores the psychometric questionnaires and builds the session-level metadata used by every later stage.

Run `run_scales_pipeline.sh` (order matters):

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `build_metadata.py` | `results/Tareas exp mind-wandering.xlsx` (sheet *Experimento*) | `results/metadata.csv` (wide, one row per participant); **`belief`** comes from here |
| 2 | `score_baseline_scales.py` | `data/scales/escalas basales MW.csv` | `data/scales/escalas_basales_puntuadas.csv` |
| 3 | `score_pre_scales.py` | `data/scales/escalas pre MW.xlsx` | `data/scales/escalas_pre_puntuadas.csv` |
| 4 | `score_post_scales.py` | `data/scales/escalas Post MW.csv` | `data/scales/escalas_post_puntuadas.csv` |
| 5 | `merge_scales.py` | metadata (wide), scored scales, `data/data_collection/blinding.csv` | `results/metadata.csv` (long), `data/scales/scales_per_session.csv`; **`treatment`** comes from `blinding.csv` |
| 6 | `build_bids_companions.py` | metadata | `results/metadata.json`, `participants.tsv`, `participants.json` |

`treatment` (actual allocation, from `blinding.csv`) and `belief` (what the participant believed they received, from the task spreadsheet) are different
variables and are never derived from each other. `merge_scales.py` must run after `build_metadata.py` in the same invocation.

`demographics_analysis.py` (not part of the run script) produces the demographic/psychometric summary of Table 1.
`adaptar_escalas.py` is a helper to adapt scale files. Raw questionnaire exports and participant tables are not distributed.
