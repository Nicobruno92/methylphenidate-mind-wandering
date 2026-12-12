#!/usr/bin/env python3
"""
00 — Prepare Peripheral Dataset
===============================

Stage 3 setup script for the peripheral physiology pipeline (ECG / EDA / RSP).

Loads the per-probe aggregated feature CSV produced by the peripheral
feature-extraction pipeline (Stage 2), merges treatment assignment from
``blinding.csv``, applies a per-modality QA filter from
``results/validation_log.json`` (when enabled), and writes a unified
probe-level dataset for the LMM analysis.

The resulting CSV uses the column contract shared with the pupil / gaze /
EEG markers pipelines:

    ID, session, task, probe_index, probe_response, treatment,
    <feature columns>

so that ``Analysis/05_behavioral/utils.run_stepped_lmm`` can be reused.

Outputs
-------
data/processed/peripheral/unified_probe_data.csv
data/processed/peripheral/filtering_report.json

Usage
-----
    conda activate peripherals
    python Analysis/07_peripheral/stats/00_prepare_peripheral_dataset.py
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

# === PROJECT ROOT ============================================================
# stats/ -> peripheral/ -> Analysis/ -> repo root
_STATS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT: Path = _STATS_DIR.parents[2]

# === CONFIGURATION ===========================================================
_CFG_PATH = _STATS_DIR / "config.yaml"
with open(_CFG_PATH) as _f:
    _CFG = yaml.safe_load(_f)

AGGREGATED_CSV: Path = PROJECT_ROOT / _CFG["project"]["aggregated_csv"]
PROCESSED_DIR:  Path = PROJECT_ROOT / _CFG["project"]["processed_dir"]
TREATMENT_FILE: Path = PROJECT_ROOT / _CFG["project"]["treatment_file"]
VALIDATION_LOG: Path = PROJECT_ROOT / _CFG["project"]["validation_log"]

SUBJECTS: List[str] = [f"{i:02d}" for i in range(*_CFG["subjects_range"])]
SESSIONS: List[str] = _CFG["sessions"]
TASKS:    List[str] = _CFG["tasks"]
KEY_MENTAL_STATES: List[str] = _CFG["key_mental_states"]

QA_EXCLUDE_ON: str = _CFG.get("qa_filter", {}).get("exclude_on", "any")
QA_ON_MISSING: str = _CFG.get("qa_filter", {}).get("on_missing", "exclude")
MARKER_MODALITIES: Dict[str, str] = _CFG.get("marker_modalities", {})

MIN_PROBES_PER_SESSION: int = _CFG["min_probes_per_session"]


# === TREATMENT LOADING =======================================================

def load_treatment(treatment_file: Path) -> pd.DataFrame:
    """Load blinding.csv and return long-format (ID, session, treatment).

    Mirrors the loader used in the EEG markers pipeline.
    """
    raw = pd.read_csv(treatment_file)
    raw["ID"] = raw["Sujeto"].str.extract(r"(\d+)").astype(int)
    clean = (
        raw[["ID", "Sobre A", "Sobre B"]]
        .rename(columns={"Sobre A": "a", "Sobre B": "b"})
        .replace("Dosis", "Methylphenidate")
        .replace("Control", "Placebo")
    )
    long = clean.melt(
        id_vars=["ID"], value_vars=["a", "b"],
        var_name="session", value_name="treatment",
    )
    return long


# === QA FILTER ===============================================================

def load_validation_log(path: Path) -> Dict:
    """Return the parsed validation_log.json or an empty dict if missing."""
    if not path.exists():
        print(f"  [qa_filter] validation_log not found at {path} -> disabled.")
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def build_modality_qa_table(log: Dict) -> pd.DataFrame:
    """Flatten validation_log.json to a per-(subject, session, task, modality) table.

    Returns
    -------
    pd.DataFrame with columns ID, session, task, modality, category.
    """
    rows = []
    for subj, files in log.get("subjects", {}).items():
        if not isinstance(files, dict):
            continue
        for file_key, entry in files.items():
            if not isinstance(entry, dict):
                continue
            try:
                session, task = file_key.split("_", 1)
            except ValueError:
                continue
            for modality, mdata in entry.items():
                if isinstance(mdata, dict) and "category" in mdata:
                    rows.append({
                        "ID":       int(subj),
                        "session":  session.lower(),
                        "task":     task,
                        "modality": modality,
                        "category": mdata["category"],
                    })
    return pd.DataFrame(rows)


def apply_qa_filter(
    df: pd.DataFrame,
    qa: pd.DataFrame,
    feature_columns: List[str],
    marker_modalities: Dict[str, str],
    on_missing: str = "exclude",
) -> pd.DataFrame:
    """Mask feature values whose underlying modality was flagged as bad.

    For every (subject, session, task) we look up the modality QA verdict
    and set feature values from "bad" modalities to NaN. The probe row is
    retained if any feature still has a valid value, so the LMMs see only
    clean data per marker.

    Parameters
    ----------
    df:
        Probe-level dataframe (must have ID/session/task columns).
    qa:
        Output of :func:`build_modality_qa_table`.
    feature_columns:
        Numeric feature columns to potentially mask.
    marker_modalities:
        Mapping from feature column -> modality ('ecg' / 'eda' / 'resp').
    on_missing:
        ``"exclude"`` -> mask features with no QA record.
        ``"include"`` -> keep features with no QA record.
    """
    if qa.empty:
        print("  [qa_filter] no QA records -> filter skipped.")
        return df

    df = df.copy()
    df["session"] = df["session"].astype(str).str.lower()
    df["ID"] = df["ID"].astype(int)

    qa_lookup = (
        qa.set_index(["ID", "session", "task", "modality"])["category"]
          .to_dict()
    )

    n_masked = {mod: 0 for mod in {"ecg", "eda", "resp"}}
    for feat in feature_columns:
        modality = marker_modalities.get(feat)
        if modality is None:
            continue
        # Build a per-row verdict for this feature's modality
        verdicts = [
            qa_lookup.get((row.ID, row.session, row.task, modality))
            for row in df.itertuples(index=False)
        ]
        verdicts = pd.Series(verdicts, index=df.index, dtype="object")
        is_bad = verdicts.eq("bad")
        is_missing = verdicts.isna()
        mask = is_bad | (is_missing if on_missing == "exclude" else False)
        n_masked[modality] += int(mask.sum())
        df.loc[mask, feat] = np.nan

    for mod, n in n_masked.items():
        print(f"  [qa_filter] modality={mod}: masked {n} feature-cells.")
    return df


# === MAIN ====================================================================

def main() -> None:
    print("=" * 80)
    print("00 — PREPARE PERIPHERAL DATASET")
    print("=" * 80)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load aggregated features ──────────────────────────────────────────
    assert AGGREGATED_CSV.exists(), (
        f"Aggregated CSV not found: {AGGREGATED_CSV}\n"
        "Run Analysis/07_peripheral/markers/feature_extraction.py first."
    )
    print(f"\nLoading {AGGREGATED_CSV.relative_to(PROJECT_ROOT)} ...")
    df = pd.read_csv(AGGREGATED_CSV)
    print(f"   {len(df)} probes × {df.shape[1]} columns.")

    # ── Standardise key columns ───────────────────────────────────────────
    # subject -> zero-padded string ID
    df["ID"] = df["subject"].astype(int)
    df["session"] = df["session"].astype(str).str.lower()

    # probe_response : map content (mental_state) directly; drop sleep/unknown
    df["probe_response"] = df["content"]
    df = df[df["probe_response"].isin(KEY_MENTAL_STATES)].copy()
    print(f"   After filtering to key mental states: {len(df)} probes.")

    # probe_index from probe_id ("probe-N" -> int)
    df["probe_index"] = (
        df["probe_id"].astype(str).str.extract(r"probe-(\d+)").astype("Int64")
    )

    # Restrict to configured subjects/sessions/tasks
    df = df[df["ID"].isin([int(s) for s in SUBJECTS])]
    df = df[df["session"].isin(SESSIONS)]
    df = df[df["task"].isin(TASKS)].copy()
    print(f"   After subject/session/task filter: {len(df)} probes.")

    # ── Treatment merge ───────────────────────────────────────────────────
    print(f"\nMerging treatment from {TREATMENT_FILE.relative_to(PROJECT_ROOT)} ...")
    treat = load_treatment(TREATMENT_FILE)
    df = df.merge(treat, on=["ID", "session"], how="left")
    n_no_treat = df["treatment"].isna().sum()
    if n_no_treat:
        print(f"   {n_no_treat} probes without treatment assignment -> dropped.")
    df = df.dropna(subset=["treatment"]).copy()
    print(f"   {len(df)} probes after treatment merge.")

    # ── QA filter (per-modality category from validation_log.json) ────────
    feature_columns = [c for c in df.columns if c in MARKER_MODALITIES]
    if QA_EXCLUDE_ON not in (None, "none", False):
        print(f"\nApplying QA filter (exclude_on={QA_EXCLUDE_ON}, on_missing={QA_ON_MISSING}) ...")
        log = load_validation_log(VALIDATION_LOG)
        qa  = build_modality_qa_table(log)
        df = apply_qa_filter(
            df, qa, feature_columns, MARKER_MODALITIES, on_missing=QA_ON_MISSING,
        )
    else:
        print("\n[qa_filter] disabled (exclude_on=none).")

    # ── Per-subject minimum probes -----------------------------------------
    counts = df.groupby(["ID", "session"]).size().rename("n").reset_index()
    bad = counts[counts["n"] < MIN_PROBES_PER_SESSION]
    if not bad.empty:
        keys = list(zip(bad["ID"], bad["session"]))
        print(
            f"\nDropping {len(keys)} subject-sessions with <"
            f"{MIN_PROBES_PER_SESSION} probes."
        )
        mask = list(zip(df["ID"], df["session"]))
        df = df[[k not in keys for k in mask]].copy()

    # ── Final tidy + save ─────────────────────────────────────────────────
    keep = (
        ["ID", "session", "task", "probe_index", "probe_response", "treatment"]
        + sorted(feature_columns)
    )
    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy()
    out["ID"] = out["ID"].astype(str).str.zfill(2)

    out_csv = PROCESSED_DIR / "unified_probe_data.csv"
    out.to_csv(out_csv, index=False)
    print(f"\n✓ Saved {len(out)} probes -> {out_csv.relative_to(PROJECT_ROOT)}")

    # ── Filtering report ─────────────────────────────────────────────────
    report = {
        "input_csv":            str(AGGREGATED_CSV.relative_to(PROJECT_ROOT)),
        "n_probes_input":       int(len(df)),
        "n_probes_output":      int(len(out)),
        "n_subjects":           int(out["ID"].nunique()),
        "n_sessions":           int(out.groupby("ID")["session"].nunique().sum()),
        "feature_columns":      sorted(feature_columns),
        "qa_exclude_on":        QA_EXCLUDE_ON,
        "qa_on_missing":        QA_ON_MISSING,
        "min_probes_per_session": MIN_PROBES_PER_SESSION,
    }
    report_path = PROCESSED_DIR / "filtering_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"✓ Saved filtering report -> {report_path.relative_to(PROJECT_ROOT)}")

    print("\n" + "=" * 80)
    print("✓ STAGE 00 COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
