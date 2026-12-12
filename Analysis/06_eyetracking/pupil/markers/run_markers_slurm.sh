#!/bin/bash
# =============================================================================
# WANDERING MIND — PUPIL MARKERS SLURM JOB ARRAY
# =============================================================================
# Stage 2 of the pupillometry pipeline: BPD, EPD, and blink feature extraction.
# One job per (subject × session × task) combination.
#
# Prerequisites:
#   Stage 1 (pupil_preprocessing.py) must have run and produced .pkl files
#   under data/derivatives/sub-XX/ses-Y/pupil/.
#
# Usage:
#   sbatch run_markers_slurm.sh
#   sbatch --array=0-3 run_markers_slurm.sh    # test on first 4 jobs
#
# Each job runs one (sub, ses, task) tuple.  Jobs without a Stage 1 pickle
# are skipped automatically by the Python script.
#
# Timing: ~15-20 min/job locally (Stan BPD + GLM EPD). On cluster expect
# ~5-10 min/job. Wall time set to 2 h as safe margin.
# =============================================================================

#SBATCH --job-name=WM_pupil_markers
#SBATCH --output=<PATH_TO_REPO>/Analysis/06_eyetracking/pupil/markers/logs/markers_%A_%a.out
#SBATCH --error=<PATH_TO_REPO>/Analysis/06_eyetracking/pupil/markers/logs/markers_%A_%a.err
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --chdir=<PATH_TO_REPO>/Analysis/06_eyetracking/pupil/markers

# subjects × sessions × tasks = 42 × 2 × 2 = 168 combinations (index 0–167)
# Jobs for missing subjects/sessions are skipped by the Python script.
# %20 limits concurrency to 20 simultaneous jobs.
#SBATCH --array=0-167%20

# -----------------------------------------------------------------------------
# SETUP
# -----------------------------------------------------------------------------
mkdir -p logs

# Single-thread all numerical libraries to avoid cluster CPU contention
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export KMP_AFFINITY=disabled
export MPLBACKEND=Agg

# Isolate cmdstanpy model cache per job to prevent compile-time race conditions
export CMDSTAN_TMPDIR="/tmp/cmdstan_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$CMDSTAN_TMPDIR"

module load proxy

echo "=========================================="
echo "WANDERING MIND — PUPIL MARKERS"
echo "=========================================="
echo "Job ID      : $SLURM_JOB_ID"
echo "Array Task  : $SLURM_ARRAY_TASK_ID"
echo "Node        : $(hostname)"
echo "Date        : $(date)"
echo "=========================================="

# -----------------------------------------------------------------------------
# CONDA ACTIVATION
# -----------------------------------------------------------------------------
set +u
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    . "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
    . "$HOME/miniforge3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    . "$HOME/anaconda3/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    module load anaconda3 || module load miniconda3 || true
fi

conda activate eyetracking || { echo "[ERROR] Could not activate eyetracking env"; exit 1; }
set -u

# -----------------------------------------------------------------------------
# SUBJECT / SESSION / TASK MAPPING
# -----------------------------------------------------------------------------
subjects=(01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 \
          21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42)
sessions=(a b)
tasks=(sartvisual sartauditiva)

n_sessions=${#sessions[@]}   # 2
n_tasks=${#tasks[@]}         # 2
n_per_subject=$((n_sessions * n_tasks))  # 4

subject_idx=$((SLURM_ARRAY_TASK_ID / n_per_subject))
remainder=$((SLURM_ARRAY_TASK_ID % n_per_subject))
session_idx=$((remainder / n_tasks))
task_idx=$((remainder % n_tasks))

if (( subject_idx >= ${#subjects[@]} )); then
    echo "Subject index $subject_idx out of range. Exiting."
    exit 0
fi

subject=${subjects[$subject_idx]}
session=${sessions[$session_idx]}
task=${tasks[$task_idx]}

echo "Processing  : sub-${subject}  ses-${session}  task-${task}"

# -----------------------------------------------------------------------------
# PRECOMPILE STAN MODEL (serialized across array jobs via flock)
# All jobs share the same compiled binary; only the first one to arrive compiles.
# -----------------------------------------------------------------------------
STAN_FILE="$HOME/miniforge3/envs/eyetracking/lib/python3.10/site-packages/pypillometry/stan/baseline_model_asym_laplac.stan"
STAN_LOCK="/tmp/cmdstan_compile_wm.lock"

echo "Ensuring Stan model is compiled..."
flock -x "${STAN_LOCK}" python -c "
import cmdstanpy
m = cmdstanpy.CmdStanModel(stan_file='${STAN_FILE}')
print('Stan model ready:', m.exe_file)
"
echo "Stan model ready."

# -----------------------------------------------------------------------------
# RUN MARKERS PIPELINE
# -----------------------------------------------------------------------------
SCRIPT_DIR="<PATH_TO_REPO>/Analysis/06_eyetracking/pupil/markers"
CONFIG_FILE="${SCRIPT_DIR}/config.yaml"
MARKERS_SCRIPT="${SCRIPT_DIR}/pupil_markers.py"

echo "Script      : ${MARKERS_SCRIPT}"
echo "Config      : ${CONFIG_FILE}"
echo "------------------------------------------"

srun --cpu-bind=none --ntasks=1 python "${MARKERS_SCRIPT}" \
    --config  "${CONFIG_FILE}" \
    --subject "${subject}" \
    --session "${session}" \
    --task    "${task}"

exit_code=$?

# Clean up per-job Stan temp dir
rm -rf "$CMDSTAN_TMPDIR"

echo "=========================================="
echo "Finished with exit code: ${exit_code}"
echo "Date: $(date)"
echo "=========================================="

exit $exit_code
