#!/bin/bash
#SBATCH --job-name=paperfig_supp
#SBATCH --partition=compute
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=09_paper_figures/outputs/cache/cache_signals_supp_%j.log
# Linked entrypoint: 09_paper_figures/cache_signals_supp.py (run from Analysis/)
# Envs: plots for rt / peripheral / erp (mne); eyetracking for pupil (02_pupil_signal_plots imports pypillometry)
cd "$SLURM_SUBMIT_DIR"
python 09_paper_figures/cache_signals_supp.py rt peripheral erp
python 09_paper_figures/cache_signals_supp.py pupil pupil_bpd
