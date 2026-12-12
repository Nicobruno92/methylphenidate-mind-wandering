#!/bin/bash
#SBATCH --job-name=paperfig_bpd
#SBATCH --partition=compute
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --array=0-131%40
#SBATCH --output=09_paper_figures/outputs/cache/bpd_parts_%A_%a.log
# Linked entrypoint: 09_paper_figures/cache_signals_supp.py pupil_bpd_one <task id> (run from Analysis/).
# One recording per task: re-estimates the tonic baseline pupil (pupil_markers.py BPD signal).
# Array size = recordings of the pupil LMM input (132). Combine afterwards with the pupil_bpd stage
# (cache_signals_supp.sbatch or: sbatch --dependency=afterok:<array id> ...).
cd "$SLURM_SUBMIT_DIR"
python 09_paper_figures/cache_signals_supp.py pupil_bpd_one "$SLURM_ARRAY_TASK_ID"
