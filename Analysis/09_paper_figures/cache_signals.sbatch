#!/bin/bash
#SBATCH --job-name=paperfig_signals
#SBATCH --partition=compute
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=09_paper_figures/outputs/cache/cache_signals_%j.log
# Linked entrypoint: 09_paper_figures/cache_signals.py (run from Analysis/)
# Env: plots (has mne + ptitprince, which make_signal_combined_plot imports; eeg env lacks ptitprince)
cd "$SLURM_SUBMIT_DIR"
python 09_paper_figures/cache_signals.py
