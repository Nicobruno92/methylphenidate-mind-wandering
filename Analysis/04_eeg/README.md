# 04 EEG

| Sub-stage | Folder | What it does |
|---|---|---|
| 1 | `Preprocessing_pipeline_new/` | Preprocessing of the harmonized recordings (filtering, bad-channel handling, ASR, ICA, epoching around probes and stimuli). Entry: `preprocessing_pipeline.py` (SLURM: `run_preprocessing_slurm.sh`); parameters in `config.yaml`. Has its own README. |
| 2 | `junifer_markers/` | EEG markers with [junifer_eeg](https://github.com/neurometers/junifer_eeg) following the NICE marker framework. `run_full_pipeline.sh` chains `0.compute_sw_thresholds` (slow-wave amplitude thresholds from the placebo pool), `1.markers_h5_creation` (one HDF5 per element, SLURM array) and `2.aggregate_probes` (per-probe aggregation by region of interest). `3.topomaps` draws marker topographies used by the signal figures. |
| 3 | `markers_analysis/` | Confirmatory EEG models. `python run_eeg_markers_analysis.py` fits the stepped LMMs (M0/M1/M2) per preregistered marker and writes `outputs/confirmatory/stats/`; `make_signal_combined_plot.py` holds the loaders and plotting used by the paper's EEG signal figures. Marker definitions, ROIs and task filters are in `config.yaml`. |
| (helper) | `ERPs_new/helpers.py` | ERP loading helpers imported by the figure code. |

Notes
- The Junifer reader used by the aggregation step is distributed with the `junifer-eeg` packages (`reader_picnic`); install them separately.
- Marker statistics use absolute band power; the preregistered markers (P1, P3b, alpha/theta frontal and posterior, theta/beta) are listed in `markers_analysis/config.yaml`.
- Plotting code imports `ptitprince` and shared helpers from `../05_behavioral/utils/`.
