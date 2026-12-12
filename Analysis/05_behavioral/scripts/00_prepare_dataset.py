#!/usr/bin/env python3
"""
00 - Prepare Dataset
====================

This script is the single source of truth for loading behavioral data,
merging treatment/belief information, filtering participants based on
valid probe counts, and exporting a clean dataset for all subsequent
Python and R analysis scripts.

Outputs:
  - data/processed/valid_trial_data.csv (all cleaned trials)
  - data/processed/valid_probe_data.csv (only the probe rows)
  - data/processed/filtering_report.json (detailed record of excluded subjects)
"""

import os
import sys
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import (
    REPO_ROOT, RESULTS_FOLDER, SUBJECTS, SESSIONS, TASKS,
    MIN_PROBE_RESPONSES, RT_OUTLIER_METHOD, RT_OUTLIER_THRESHOLD
)
from utils.data_loading import (
    load_beh_data, standardize_session_column, merge_treatment_and_belief,
    merge_sart_order, compute_time_on_task,
    propagate_kss, propagate_drug_key, merge_sleep_hours, apply_rt_outlier_removal,
    load_pharmacokinetic_columns,
)
from utils.preprocessing import filter_participants

OUTPUT_DIR = os.path.join(REPO_ROOT, "data", "processed")


def report_missing_files():
    """Manually check for missing files to build the report before loading."""
    missing_files = []
    subjects_with_data = set()
    
    for subject in SUBJECTS:
        for session in SESSIONS:
            for task in TASKS:
                file_name = f"sub-{subject}_ses-{session}_task-{task}_beh.csv"
                file_path = os.path.join(
                    REPO_ROOT, RESULTS_FOLDER,
                    f"sub-{subject}", f"ses-{session}", "beh", file_name
                )
                if not os.path.exists(file_path):
                    missing_files.append((subject, file_name))
                else:
                    subjects_with_data.add(subject)
                    
    missing_by_sub = defaultdict(list)
    for sub, fname in missing_files:
        missing_by_sub[sub].append(fname)
        
    totally_missing = [s for s in SUBJECTS if s not in subjects_with_data]
    partially_missing = {s: missing_by_sub[s] for s in missing_by_sub if s in subjects_with_data}
    
    return totally_missing, partially_missing


def main():
    print("=" * 80)
    print("00 - PREPARE UNIFIED DATASET")
    print("=" * 80)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Identify missing files
    print("\n1. Scanning for files...")
    totally_missing, partially_missing = report_missing_files()
    
    print(f"  Found {len(totally_missing)} totally missing subjects.")
    print(f"  Found {len(partially_missing)} partially missing subjects.")
    
    # 2. Load data
    print("\n2. Loading data...")
    # load_beh_data will print its own summary, that's fine.
    df = load_beh_data(REPO_ROOT, RESULTS_FOLDER, SUBJECTS, SESSIONS, TASKS, "beh")
    if df.empty:
        print("ERROR: No data loaded.")
        sys.exit(1)
        
    df = standardize_session_column(df)
    
    # 3. Merge Blinding, SART order, KSS, and Sleep info
    print("\n3. Merging metadata (Blinding, SART order, KSS, Sleep hours)...")
    df = merge_treatment_and_belief(df)
    df = merge_sart_order(df)
    df = compute_time_on_task(df)
    df = propagate_kss(df)
    df = propagate_drug_key(df)
    df = merge_sleep_hours(df)
    
    # 4. Apply RT outlier removal
    print(f"\n4. Applying RT outlier removal ({RT_OUTLIER_METHOD}, threshold={RT_OUTLIER_THRESHOLD})...")
    df = apply_rt_outlier_removal(df, method=RT_OUTLIER_METHOD, threshold=RT_OUTLIER_THRESHOLD)
    
    # 5. Filter participants
    print(f"\n5. Filtering participants (min {MIN_PROBE_RESPONSES} probes per session)...")
    # We will modify filter_participants to return df, removal_reasons!
    df_valid, removal_reasons = filter_participants(
        df, 
        min_probe_responses=MIN_PROBE_RESPONSES, 
        treatment_var="treatment", 
        verbose=True
    )
    
    # 5. Calculate correct_belief (subject must be correct in all sessions)
    print("\n5. Calculating belief accuracy (correct across all available sessions)...")
    valid_sessions = df_valid.drop_duplicates(subset=["ID", "session"]).dropna(subset=["treatment", "belief"])
    valid_sessions["correct_guess"] = valid_sessions["treatment"] == valid_sessions["belief"]

    # Subject-level correct belief (must be correct across all available sessions)
    subject_correct = valid_sessions.groupby("ID")["correct_guess"].all().reset_index()
    subject_correct = subject_correct.rename(columns={"correct_guess": "correct_belief"})
    df_valid = df_valid.merge(subject_correct, on="ID", how="left")

    # Map to Correct/Failed strings for consistency
    df_valid["correct_belief"] = df_valid["correct_belief"].map({True: "Correct", False: "Failed"})

    final_subjects = sorted(df_valid["ID"].dropna().unique().tolist())
    
    print(f"\nFinal dataset contains {len(final_subjects)} subjects.")
    
    # 5. Extract trial data and probe-only data
    trial_data_path = os.path.join(OUTPUT_DIR, "valid_trial_data.csv")
    probe_data_path = os.path.join(OUTPUT_DIR, "valid_probe_data.csv")
    
    print("\n5. Saving unified datasets...")
    df_valid.to_csv(trial_data_path, index=False)
    
    # Probes only: distance_to_segment_end == 0 selects the last Go/NoGo trial
    # before each probe, which carries the propagated probe_response.
    probe_mask = (df_valid["distance_to_segment_end"] == 0) & (df_valid["probe_response"].notna())
    df_probes = df_valid[probe_mask].copy()
    
    # Logic check: each segment end (row before probe) should carry a probe_response.
    # We only drop if probe_response is truly missing for that probe segment.
    # 'dropped_probes' in this context was confusingly counting all trial rows that carried 
    # a propagated response but weren't the final row.
    df_probes.to_csv(probe_data_path, index=False)

    print(f"  ✓ Saved trial-level data ({len(df_valid)} rows) to {trial_data_path}")
    print(f"  ✓ Saved probe-level data ({len(df_probes)} rows) to {probe_data_path}")

    # 6. Build pharmacokinetic probe data (probe-level + anthropometrics + dose timing)
    print("\n6. Building pharmacokinetic probe dataset...")
    pharma_cols = load_pharmacokinetic_columns()
    # Ensure ID types align before merge
    df_probes_copy = df_probes.copy()
    df_probes_copy["ID"] = pd.to_numeric(df_probes_copy["ID"], errors="coerce")
    df_pharma = df_probes_copy.merge(pharma_cols, on=["ID", "session"], how="left")
    # Assign per-probe dose timing: each probe gets the delta from the SART it belongs to.
    if "sart_order" in df_pharma.columns:
        df_pharma["tiempo_dosis_sart_min"] = np.where(
            df_pharma["sart_order"] == 1,
            df_pharma["tiempo_dosis_sart1_min"],
            np.where(
                df_pharma["sart_order"] == 2,
                df_pharma["tiempo_dosis_sart2_min"],
                np.nan,  # unexpected sart_order value → NaN (surfaces the issue)
            ),
        )
    pharma_path = os.path.join(OUTPUT_DIR, "pharmacokinetic_probe_data.csv")
    df_pharma.to_csv(pharma_path, index=False)
    print(f"  ✓ Saved pharmacokinetic probe data ({len(df_pharma)} rows) to {pharma_path}")

    # 8. Save filtering report
    # Coerce numpy scalar keys/values to native Python types so json.dump works
    report = {
        "expected_n": int(len(SUBJECTS)),
        "final_n": int(len(final_subjects)),
        "totally_missing": [str(s) for s in totally_missing],
        "partially_missing": {str(k): v for k, v in partially_missing.items()},
        "removed_during_filtering": {str(k): v for k, v in removal_reasons.items()},
        "final_subjects": [str(s) for s in final_subjects],
    }

    report_path = os.path.join(OUTPUT_DIR, "filtering_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
        
    print(f"  ✓ Saved filtering report to {report_path}")
    print("\n" + "=" * 80)
    print("✓ DATASET PREPARATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
