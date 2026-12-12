# Wandering Mind EEG Preprocessing Pipeline

This folder contains the complete preprocessing and harmonization pipeline for the Wandering Mind EEG study. It is designed to take raw BrainVision files, convert them into a BIDS-compliant format, and perform a fully deterministic preprocessing routine (from continuous data to clean epochs).

---

## 📌 What it does

The pipeline operates in two main stages: **Harmonization** and **Preprocessing**.

### Stage 1: Data Harmonization (`data_harmonization.py`)
1. **Reads Raw Data**: Locates BrainVision `.vhdr` files (even with malformed `.vmrk/.eeg` references).
2. **Standardizes Montage**: Applies standard montages (e.g., `CACS-64_withREF.bvef`) and identifies EOG channels (`VEOG`/`HEOG`).
3. **Event Recoding**: Recodes triggers based on thought probe responses, adding binary labels (e.g., `ONTASK`/`OFFTASK`, `valenceBin1`) while strictly preserving original onsets and durations.
4. **Resampling**: Enforces a single target sampling rate.
5. **BIDS Export**: Writes the standardized raw data into a BIDS `raw/` directory, optionally integrating metadata into `participants.tsv` and `participants.json`.

### Stage 2: Deterministic Preprocessing (`preprocessing_pipeline.py`)
This stage is strictly **deterministic**. There are no silent fallback methods; all operations are strictly defined by the configuration and will fail explicitly rather than quietly altering the scientific method.
1. **Filtering**: Applies immediate zero-phase FIR notch filtering.
2. **Bad Period Exclusion**: Respects harmonized annotations and excludes pre-defined `BAD_rest` periods from ICA fitting and epoching.
3. **Bad Channel Detection**: Uses quantitative metrics (flat/saturation) and `pyprep` to detect bad channels. Interpolation is delayed until post-ICA.
4. **Deterministic ICA**: Uses a single configured ICA method (e.g., `infomax` or `picard`) with a fixed random seed for reproducibility. 
5. **Component Exclusion**: Automatically excludes artifactual ICs based on EOG/ECG/muscle heuristics combined with ICLabel.
6. **Epoching & AutoReject**: Extracts evoked epochs and pre-probe state windows. Applies AutoReject deterministically for final cleaning.
7. **Quantitative QA**: Generates extensive HTML reports and standard `.csv` metrics to objectively determine if a subject-task run passes or fails.

---

## ⚙️ Key Components

- **`config.yaml`**: The single source of truth for all pipeline settings (paths, thresholds, ICA methods, random seeds).
- **`data_harmonization.py`**: The entry point for converting proprietary formats into BIDS Raw.
- **`preprocessing_pipeline.py`**: The entry point for taking BIDS Raw data and outputting clean, ICA-corrected epochs.
- **`bids_compliance.py`**: Handles all BIDS-compliant read/write operations and dataset description management.
- **`io_helpers.py`**: Contains robust loaders, event recoders, and montage appliers.
- **`metadata_helpers.py`**: Manages the integration of external metadata (e.g., `metadata_experiment.csv`) into the BIDS structure.

---

## 🚀 How to Run

### 1. Installation & Environment
Use your existing `eeg` environment. If you need to create one:
```bash
conda create -n eeg python=3.10 -y
conda activate eeg
pip install mne mne-bids pyyaml numpy pandas pyprep autoreject mne-icalabel
```

### 2. Configuration (`config.yaml`)
Before running, ensure `config.yaml` is set up correctly. Key areas include:
- `project.data_root`, `project.raw_root`, `project.derivatives_root`: Paths to your data storage.
- `project.sr_target`: The target sampling rate.
- `ica.method` & `ica.random_state`: Ensure these are set for reproducible ICA.
- `qa_thresholds`: Defines the tolerances for passing/failing QA.

### 3. Execution

**Run Harmonization (Raw -> BIDS):**
```bash
# Run for all subjects defined in config
python data_harmonization.py --config config.yaml

# Run for a specific subject and task
python data_harmonization.py --config config.yaml --subject 02 --task Sart1
```

**Run Preprocessing (BIDS -> Clean Epochs):**
```bash
# Run for all subjects defined in config
python preprocessing_pipeline.py --config config.yaml

# Run for a specific subject and task
python preprocessing_pipeline.py --config config.yaml --subject 02 --task Sart1
```

---

## 🚦 Quality Assurance (QA) & Pass/Fail Criteria

To ensure high data quality, the preprocessing pipeline implements strict pass/fail criteria.
The pipeline computes a decision per subject-task, recorded in:
- **Per-run**: `derivatives/sub-<ID>/sub-<ID>_task-<TASK>_qa_metrics.csv`
- **Global**: `derivatives/qa_summary.csv` 

A run **fails** if it meets any of the conditions explicitly defined in `config.yaml` under `pass_criteria.fail_on_flags`. Typical flags include:
- `max_bad_channels_ratio`: Too many channels required interpolation.
- `max_bad_epochs_ratio`: AutoReject had to drop too many epochs.
- `max_ica_excluded_ratio`: Too many ICA components were marked as artifacts.
- `min_line_noise_db_improvement`: The notch filter failed to suppress line noise adequately.
- `ocular_ic_required`: EOG was present, but ICA failed to find an ocular component.

You should seamlessly use `qa_summary.csv` to filter `passed == True` for any subsequent group-level analysis.

---

## 🏷 Harmonized Annotations & Event Labels

During the harmonization phase, event markers are enriched to facilitate downstream analysis:
- **`BAD_rest`**: Blocks between trials are automatically marked to prevent them from corrupting ICA or baseline statistics.
- **`THOUGHT_PROBE`**: Aggregated at each probe onset, containing all sub-responses (e.g., `THOUGHT_PROBE/onoff91/selfother51/valence72/time68/confidence76/average71/probe15`).
- **Trial States**: `go`/`nogo` trials are assigned `/ontask` or `/offtask` suffixes based on whether their corresponding probe rating exceeds the `thought_thresholds.onoff` config limit.
- **Binarized Tokens**: Appended to both trials and probes (e.g., `valenceBin1`, `gonogoBin0`) making it extremely easy to epoch data by condition using standard `mne.events_from_annotations`.

---

## 🛠 Troubleshooting & Development

- **Silent Failures do not exist**: If the pipeline encounters an issue (e.g., ICA fails to converge), it will crash explicitly rather than falling back to a different algorithm. If this happens, adjust the `max_iter` or `method` in the config, or double-check the raw data quality.
- **BIDS Version Conflict**: If MNE-BIDS complains about an existing `dataset_description.json`, ensure your output folder is clean, or you are intentionally overwriting an existing dataset.
- **Modifying the Code**:
  - Keep BIDS logic in `bids_compliance.py`.
  - Keep loading, event recoding, and montaging in `io_helpers.py`.
  - Prefer adding new logic as configuration toggles in `config.yaml` rather than hardcoding.
