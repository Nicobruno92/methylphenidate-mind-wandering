# 06 Eye tracking: pupil and gaze

Both modalities follow the same three steps, each with its own folder, `config.yaml`, README and SLURM scripts:

| Step | `pupil/` | `gaze/` |
|---|---|---|
| `preprocessing/` | Blink handling, baseline/tonic pupil, QA (`pupil_preprocessing.py`, `pupil_qa_audit.py`) | Calibration, segmentation, QA (`gaze_preprocessing.py`, `gaze_qa_audit.py`) |
| `markers/` | Per-probe pupil markers: baseline and evoked pupil diameter (BPD, EPD), blink rate and duration (`pupil_markers.py`) | Fixation count, duration and location rate with an I-DT detector (`gaze_markers.py`) |
| `stats/` | `00_prepare_pupil_dataset.py`, `01_pupil_lmm.py`, `02_pupil_signal_plots.py` (run with `run_pupil_pipeline.sh`) | `00_prepare_gaze_dataset.py`, `02_gaze_state_lmm.py` (Gaussian LMM), `02b_gaze_state_binomial_glmm.{py,R}` (beta-binomial GLMM), `run_gaze_pipeline.sh` |

Confirmatory gaze results use the full inter-probe segment (`outputs/03_state_confirmatory`). `fixation_location_rate` is modelled with a beta-binomial GLMM
(`glmmTMB`) because consecutive fixations are autocorrelated; `fixation_n` and `fixation_duration_mean` use Gaussian LMMs. Pupil preprocessing needs `pypillometry`.
See `pupil/pupillometry_description.md` for the pupil pipeline description.
