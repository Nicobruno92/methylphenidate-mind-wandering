# Wandering Mind Data Harmonization Pipeline

This folder contains the data harmonization pipeline for the Wandering Mind EEG study.

## What it does

The main goal of this pipeline is to take the raw, raw-recorded data (XDF files containing EEG and Eyetracking streams) and convert them into a standardized, clean, BIDS-compliant format that is ready for further preprocessing and analysis. 

Specifically, the pipeline performs the following steps:
1. **Reads Raw Data**: Extracts EEG and gaze data streams from XDF files.
2. **Synchronizes and Corrects Markers**: Loads behavioral data and aligns the original EEG trigger markers with the more accurate behavioral timings, compensating for known hardware/software delays.
3. **Harmonizes Annotations**: Transforms event markers into a standardized format (e.g., standardizing trial information, probe details, and adding `ONTASK`/`OFFTASK` binary classifications).
4. **Annotates Rest Periods**: Automatically marks periods outside of task blocks as `BAD_rest` so they can be easily excluded during downstream preprocessing.
5. **Standardizes Montage**: Applies a standard electrode montage mapping (`BC-32.bvef`).
6. **Resamples Data**: Standardizes the sampling frequency across all subjects and sessions (default: 500 Hz).
7. **BIDS Export**: Writes the cleaned and synchronized EEG and gaze data into a BIDS-compliant directory structure.
8. **Quality Assurance**: Generates automated QA reports summarizing the success, partial success, or failure of harmonization for each subject.

## How it works

The core of the pipeline is driven by the Python script `data_harmonization.py` and its configuration file `config.yaml`.

### Required Files & Structure
- `config.yaml`: The central configuration file where you can define the input/output paths, the target subjects/sessions/tasks, marker correction parameters, and annotation settings.
- `data_harmonization.py`: The main Python script that orchestrates the data loading, correction, and exporting.
- `utils/`: Contains helper modules for finding files (`io_helpers.py`), BIDS formatting (`bids_compliance_harmonized.py`), correcting markers (`marker_correction.py`), and generating reports (`qa_report.py`).
- `run_harmonization_local.sh`: A bash script to run the synchronization sequentially on a local machine (useful for debugging and testing).
- `run_harmonization_slurm.sh`: A bash script to submit the harmonization as an array job on a Slurm cluster.

### Basic Usage

You can run the pipeline directly using Python:

```bash
# Run over all subjects defined in config.yaml
python data_harmonization.py --config config.yaml

# Run for a specific subject, session, and task
python data_harmonization.py --subject 02 --session a --task sartauditiva
```

Alternatively, you can use the provided shell scripts:

**Local Interactive Run:**
Modify the `subjects`, `sessions`, and `tasks` arrays inside `run_harmonization_local.sh`, then execute:
```bash
bash run_harmonization_local.sh
```

**Cluster Run (Slurm):**
Modify the configurations in `run_harmonization_slurm.sh`, then submit:
```bash
sbatch run_harmonization_slurm.sh
```

## Further Documentation

- For deep details regarding the annotation conversions and the `ONTASK`/`OFFTASK` classifications, see `ANNOTATION_HARMONIZATION.md`.
- Ensure all required packages are accessible via your Conda environment (e.g., typically `eeg`). If working on a cluster, ensure the proxy is loaded (`module load proxy`) before installing any missing pyyaml or mne-lab packages.
