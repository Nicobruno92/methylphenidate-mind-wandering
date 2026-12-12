"""
Build the experiment metadata file from the data collection Excel workbook.

Reads 'Tareas exp mind-wandering (1).xlsx' (sheets: Experimento, Observaciones)
and produces a clean, analysis-ready CSV with one row per participant.

Derived temporal variables (minutes from dose) are added for each task in
each session so that researchers can characterize exactly when in the
post-dose timeline each EEG/behavioral block was recorded.

Input : data/data_collection/Tareas exp mind-wandering (1).xlsx
Output: data/data_collection/metadata.csv

Usage
-----
conda run -n eeg python Analysis/03_scales/build_metadata.py
"""

# === Imports ===
import os
import re
import git
import datetime
import numpy as np
import pandas as pd

# === Configuration ===
project_root = git.Repo(".", search_parent_directories=True).working_tree_dir

INPUT_FILE  = os.path.join(
    project_root, "results", "Tareas exp mind-wandering.xlsx"
)
OUTPUT_FILE = os.path.join(project_root, "results", "metadata.csv")

# Rows 0-1 are the two-level header; rows 2-45 are S01-S44
DATA_ROWS = slice(2, 46)

# Column index → clean name mapping (from Experimento sheet)
# Semana Previa (cols 1-4 are screening checklist — not needed in metadata)
COL_NAMES = {
    0:  "subject_code",          # "S01", "S02", ...
    6:  "dominant_hand",
    7:  "weight_raw",
    8:  "height_m",
    # Session A
    10: "date_A",
    11: "consent_ok_A",
    12: "dose_time_A",
    13: "sleep_hours_raw_A",
    14: "eeg_ok_A",
    15: "exg5_ok_A",
    16: "pre_scales_ok_A",
    17: "probe_training_ok_A",
    18: "sart1_modality_A",
    19: "sart1_time_A",
    20: "treatment_A",
    21: "resting_time_A",
    22: "narrative_time_A",
    23: "sart2_modality_A",
    24: "sart2_time_A",
    25: "post_scales_time_A",
    26: "eeg_power_ok_A",
    # Session B
    28: "date_B",
    29: "dose_time_B",
    30: "sleep_hours_raw_B",
    31: "eeg_ok_B",
    32: "exg5_ok_B",
    33: "pre_scales_ok_B",
    34: "sart1_modality_B",
    35: "sart1_time_B",
    36: "treatment_B",
    37: "resting_time_B",
    38: "narrative_time_B",
    39: "sart2_modality_B",
    40: "sart2_time_B",
    41: "post_scales_time_B",
    42: "eeg_power_ok_B",
}

# Task time columns by session — used for delta computation
TASK_TIME_COLS = {
    "A": {
        "sart1":       "sart1_time_A",
        "resting":     "resting_time_A",
        "narrative":   "narrative_time_A",
        "sart2":       "sart2_time_A",
        "post_scales": "post_scales_time_A",
    },
    "B": {
        "sart1":       "sart1_time_B",
        "resting":     "resting_time_B",
        "narrative":   "narrative_time_B",
        "sart2":       "sart2_time_B",
        "post_scales": "post_scales_time_B",
    },
}


# === Helper functions ===

def clean_weight(val) -> float:
    """Parse weight values stored as integers, floats, or messy strings like '80Kg'.

    Parameters
    ----------
    val : any
        Raw cell value from Excel.

    Returns
    -------
    float
        Weight in kg, or NaN when unparseable.
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    # Strip letters and whitespace, keep numeric characters and decimal point
    cleaned = re.sub(r"[^\d.]", "", str(val))
    return float(cleaned) if cleaned else np.nan


def parse_sleep_hours(val) -> float:
    """Parse sleep-hours cells that may be integers or time-formatted values.

    Excel sometimes formats "8:30" as a time cell (datetime.time(8, 30))
    rather than the float 8.5.  Both representations are handled.

    Parameters
    ----------
    val : int, float, or datetime.time
        Raw cell value.

    Returns
    -------
    float
        Sleep duration in hours (fractional), or NaN.
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if isinstance(val, datetime.time):
        return val.hour + val.minute / 60
    return float(val)


def format_time(val) -> str | None:
    """Format a datetime.time as 'HH:MM', return None for NaN/missing."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, datetime.time):
        return val.strftime("%H:%M")
    return None


def time_to_minutes(t: datetime.time) -> float | None:
    """Convert a datetime.time to minutes since midnight."""
    if t is None or not isinstance(t, datetime.time):
        return None
    return t.hour * 60 + t.minute + t.second / 60


def delta_minutes(dose_val, task_val) -> float:
    """Minutes from dose_time to task_time (both datetime.time objects).

    Parameters
    ----------
    dose_val : datetime.time or NaN
        Time the dose was administered.
    task_val : datetime.time or NaN
        Time the task started.

    Returns
    -------
    float
        Elapsed minutes, or NaN when either value is missing.
    """
    dose_min = time_to_minutes(dose_val)
    task_min = time_to_minutes(task_val)
    if dose_min is None or task_min is None:
        return np.nan
    return task_min - dose_min


def standardize_hand(val) -> str | None:
    """Map 'Der'/'Izq' to 'right'/'left'."""
    mapping = {"Der": "right", "Izq": "left"}
    return mapping.get(val, None)


def standardize_treatment(val) -> str | None:
    """Normalize treatment label to lowercase English."""
    if pd.isna(val) or val is None:
        return None
    mapping = {
        "Metilfenidato": "methylphenidate",
        "Placebo": "placebo",
    }
    return mapping.get(str(val).strip(), str(val).strip().lower())


def standardize_modality(val) -> str | None:
    """Map 'visual'/'auditivo' to 'visual'/'auditory'."""
    if pd.isna(val) or val is None:
        return None
    mapping = {"visual": "visual", "auditivo": "auditory"}
    return mapping.get(str(val).strip(), str(val).strip())


# === Main ===

def main() -> None:
    """Load, clean, enrich, and save experiment metadata."""
    xl = pd.ExcelFile(INPUT_FILE)

    # --- Load Experimento sheet ---
    raw = xl.parse("Experimento", header=None).iloc[DATA_ROWS].reset_index(drop=True)
    df = raw[list(COL_NAMES.keys())].rename(columns=COL_NAMES).copy()

    # Remove placeholder rows (subjects who never enrolled — all booleans are False)
    df = df[df["subject_code"].str.startswith("S", na=False)].copy()

    # --- Subject ID ---
    # "S01" → 1, "S44" → 44
    df["subject_id"] = df["subject_code"].str.lstrip("S").astype(int)

    # --- Anthropometrics ---
    df["dominant_hand"] = df["dominant_hand"].apply(standardize_hand)
    df["weight_kg"]     = df["weight_raw"].apply(clean_weight)
    df["height_m"]      = pd.to_numeric(df["height_m"], errors="coerce")
    df["bmi"]           = (df["weight_kg"] / df["height_m"] ** 2).round(1)

    # --- Session dates ---
    df["date_A"] = pd.to_datetime(df["date_A"], errors="coerce").dt.date
    df["date_B"] = pd.to_datetime(df["date_B"], errors="coerce").dt.date

    # A session is considered completed only when unblinding (treatment) occurred
    df["session_A_complete"] = df["treatment_A"].notna() & (
        df["treatment_A"].isin(["Placebo", "Metilfenidato"])
    )
    df["session_B_complete"] = df["treatment_B"].notna() & (
        df["treatment_B"].isin(["Placebo", "Metilfenidato"])
    )
    df["both_sessions_complete"] = df["session_A_complete"] & df["session_B_complete"]

    # Set date_B to NaT when session B was never completed (Excel sometimes
    # copies date_A into the B column as a placeholder)
    df.loc[~df["session_B_complete"], "date_B"] = None

    df["inter_session_days"] = (
        pd.to_datetime(df["date_B"]) - pd.to_datetime(df["date_A"])
    ).dt.days

    # --- Sleep hours ---
    df["sleep_hours_A"] = df["sleep_hours_raw_A"].apply(parse_sleep_hours)
    df["sleep_hours_B"] = df["sleep_hours_raw_B"].apply(parse_sleep_hours)

    # --- Treatment ---
    df["treatment_A"] = df["treatment_A"].apply(standardize_treatment)
    df["treatment_B"] = df["treatment_B"].apply(standardize_treatment)

    # --- SART modalities ---
    for col in ["sart1_modality_A", "sart2_modality_A", "sart1_modality_B", "sart2_modality_B"]:
        df[col] = df[col].apply(standardize_modality)

    # --- Time columns: format as HH:MM strings for storage ---
    time_cols = [
        "dose_time_A", "sart1_time_A", "resting_time_A",
        "narrative_time_A", "sart2_time_A", "post_scales_time_A",
        "dose_time_B", "sart1_time_B", "resting_time_B",
        "narrative_time_B", "sart2_time_B", "post_scales_time_B",
    ]
    # Keep raw time objects for delta computation, then format
    raw_times = {col: df[col].copy() for col in time_cols}
    for col in time_cols:
        df[col] = df[col].apply(format_time)

    # --- Temporal distances (minutes from dose to each task) ---
    for sess in ("A", "B"):
        dose_raw = raw_times[f"dose_time_{sess}"]
        for task, task_col in TASK_TIME_COLS[sess].items():
            task_raw = raw_times[task_col]
            df[f"delta_min_dose_to_{task}_{sess}"] = [
                delta_minutes(d, t) for d, t in zip(dose_raw, task_raw)
            ]

    # --- Observaciones sheet ---
    obs_raw = xl.parse("Observaciones", header=None).iloc[2:].reset_index(drop=True)
    obs_raw.columns = ["subject_code", "obs_A", "obs_B", "exp_changes"]
    obs_raw["subject_id"] = obs_raw["subject_code"].str.lstrip("S").astype(int)
    obs_raw = obs_raw[["subject_id", "obs_A", "obs_B", "exp_changes"]]
    # Replace NaN with empty string for clarity
    for col in ["obs_A", "obs_B", "exp_changes"]:
        obs_raw[col] = obs_raw[col].fillna("").str.strip()

    df = df.merge(obs_raw, on="subject_id", how="left")

    # --- Select and order final columns ---
    final_cols = [
        "subject_id",
        # Anthropometrics
        "dominant_hand", "weight_kg", "height_m", "bmi",
        # Session A
        "date_A", "treatment_A", "sleep_hours_A",
        "eeg_ok_A", "exg5_ok_A", "pre_scales_ok_A", "probe_training_ok_A",
        "sart1_modality_A", "sart2_modality_A",
        "dose_time_A", "sart1_time_A", "resting_time_A",
        "narrative_time_A", "sart2_time_A", "post_scales_time_A",
        "delta_min_dose_to_sart1_A", "delta_min_dose_to_resting_A",
        "delta_min_dose_to_narrative_A", "delta_min_dose_to_sart2_A",
        "delta_min_dose_to_post_scales_A",
        "eeg_power_ok_A", "session_A_complete",
        # Session B
        "date_B", "treatment_B", "sleep_hours_B",
        "eeg_ok_B", "exg5_ok_B", "pre_scales_ok_B",
        "sart1_modality_B", "sart2_modality_B",
        "dose_time_B", "sart1_time_B", "resting_time_B",
        "narrative_time_B", "sart2_time_B", "post_scales_time_B",
        "delta_min_dose_to_sart1_B", "delta_min_dose_to_resting_B",
        "delta_min_dose_to_narrative_B", "delta_min_dose_to_sart2_B",
        "delta_min_dose_to_post_scales_B",
        "eeg_power_ok_B", "session_B_complete",
        # Derived
        "inter_session_days", "both_sessions_complete",
        # Notes
        "obs_A", "obs_B", "exp_changes",
    ]

    out = df[final_cols].sort_values("subject_id").reset_index(drop=True)

    # --- Plausibility checks ---
    assert out["subject_id"].between(1, 44).all(), "Unexpected subject IDs"
    assert out["subject_id"].nunique() == len(out), "Duplicate subject IDs"

    valid_delta = out["delta_min_dose_to_sart1_A"].dropna()
    assert (valid_delta > 0).all(), "Negative dose-to-SART1 deltas in session A"
    assert (valid_delta < 300).all(), "Implausibly large dose-to-SART1 deltas (> 5h)"

    print(f"Subjects: {len(out)}")
    print(f"Both sessions complete: {out['both_sessions_complete'].sum()}")
    print(f"Session A only: {(out['session_A_complete'] & ~out['session_B_complete']).sum()}")
    print(f"Inter-session interval: {out['inter_session_days'].mean():.1f} ± {out['inter_session_days'].std():.1f} days")
    print(f"Mean dose→SART1 (A): {out['delta_min_dose_to_sart1_A'].mean():.0f} min")
    print(f"Mean dose→SART1 (B): {out['delta_min_dose_to_sart1_B'].mean():.0f} min")

    out.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(out)} rows × {len(out.columns)} columns → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
