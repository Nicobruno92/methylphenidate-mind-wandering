# 07 Peripheral physiology (ECG, EDA, respiration)

1. `preprocessing/mne_to_neurokit.py` converts harmonized recordings for NeuroKit2.
2. `markers/run_markers.sh` runs `feature_extraction.py` (EDA decomposition into tonic SCL and phasic SCR, respiration rate and variability, ECG heart rate and HRV, on epochs that
   pass the per-signal QA flags of `results/validation_log.json`) and `finalize_peripheral.py` (merges per-session feature tables into `data/features/peripheral/`).
   Parameters: `config.yaml`. On a cluster, split extraction per subject with `--subjects`.
3. `stats/run_peripheral_pipeline.sh`: `00_prepare_peripheral_dataset.py` (merge with `blinding.csv`, QA filter, unified probe-level table),
   `01_peripheral_lmm.py` (stepped LMMs, confirmatory), `02_peripheral_signal_plots.py` (signal plots used by the arousal figure). Parameters: `stats/config.yaml`.

Run extraction in the `peripherals` environment and the statistics in `plots`.
