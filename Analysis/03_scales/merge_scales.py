"""
Merge all scored scales and session metadata into a single metadata file.

Produces two outputs:
  - scales_per_session.csv : compact, one row per (subject, session).
                             Pre + post scales + treatment only. Useful for
                             quick access to the repeated-measure variables.
  - results/metadata.csv   : comprehensive, one row per (subject, session).
                             All baseline demographics and scale scores
                             (repeated per session) + pre/post scales +
                             full session metadata (treatment, timing, EEG).
                             This is the canonical dataset for the project.

Inputs
------
data/scales/escalas_basales_puntuadas.csv
data/scales/escalas_pre_puntuadas.csv
data/scales/escalas_post_puntuadas.csv
data/data_collection/metadata.csv

Outputs
-------
data/scales/scales_per_session.csv
results/metadata.csv

Data quality warnings
---------------------
- Rows with missing subject_id or session are dropped (cannot be linked).
- Within-file (subject, session) duplicates: the most complete row is kept.
- Across-subject basales duplicates: the most recent submission is kept
  (SurveyMonkey exports in reverse-chronological order).

Usage
-----
conda run -n eeg python Analysis/03_scales/merge_scales.py
"""

# === Imports ===
import os
import git
import pandas as pd

# === Configuration ===
project_root = git.Repo(".", search_parent_directories=True).working_tree_dir

_sc = os.path.join(project_root, "data", "scales")
_dc = os.path.join(project_root, "data", "data_collection")

BASALES_FILE    = os.path.join(_sc, "escalas_basales_puntuadas.csv")
PRE_FILE        = os.path.join(_sc, "escalas_pre_puntuadas.csv")
POST_FILE       = os.path.join(_sc, "escalas_post_puntuadas.csv")
METADATA_FILE   = os.path.join(project_root, "results", "metadata.csv")
BLINDING_FILE   = os.path.join(_dc, "blinding.csv")
UNBLINDING_FILE = os.path.join(_dc, "Unblinding.csv")

OUT_PER_SESSION = os.path.join(_sc, "scales_per_session.csv")
OUT_METADATA    = os.path.join(project_root, "results", "metadata.csv")

# Columns to keep from metadata as per-subject constants (no _A/_B suffix)
META_SUBJECT_COLS = [
    "subject_id",
    "dominant_hand", "weight_kg", "height_m", "bmi",
    "inter_session_days", "both_sessions_complete",
    "exp_changes",
]


# === Helper functions ===

def coerce_subject_id(df: pd.DataFrame) -> pd.DataFrame:
    """Convert subject_id to nullable int, coercing non-numeric to NaN.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a 'subject_id' column.

    Returns
    -------
    pd.DataFrame
        Copy with subject_id as Int64.
    """
    df = df.copy()
    df["subject_id"] = (
        pd.to_numeric(df["subject_id"], errors="coerce").astype("Int64")
    )
    return df


def drop_incomplete_rows(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Drop rows missing subject_id or session, with a warning.

    Parameters
    ----------
    df : pd.DataFrame
        Survey response DataFrame.
    name : str
        Label used in the warning message.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame.
    """
    n_before = len(df)
    df = df.dropna(subset=["subject_id", "session"])
    n_dropped = n_before - len(df)
    if n_dropped:
        print(
            f"WARNING [{name}]: dropped {n_dropped} row(s) "
            "with missing subject_id or session"
        )
    return df


def dedup_by_completeness(
    df: pd.DataFrame, key: list[str], name: str
) -> pd.DataFrame:
    """Keep the most complete row when duplicates share the same key.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    key : list[str]
        Column(s) that define uniqueness.
    name : str
        Label used in the warning message.

    Returns
    -------
    pd.DataFrame
        Deduplicated DataFrame.
    """
    dup_mask = df.duplicated(key, keep=False)
    dup_keys = df.loc[dup_mask, key].drop_duplicates()
    if len(dup_keys):
        print(
            f"WARNING [{name}]: duplicate rows for "
            f"{dup_keys.to_dict('records')}. Keeping most complete."
        )
    df = df.copy()
    df["_n_valid"] = df.notna().sum(axis=1)
    df = (
        df.sort_values("_n_valid", ascending=False)
        .drop_duplicates(subset=key, keep="first")
        .drop(columns="_n_valid")
    )
    return df


def pivot_metadata_long(meta: pd.DataFrame) -> pd.DataFrame:
    """Reshape wide metadata to long format (one row per subject-session).

    Columns ending in _A or _B become session-generic names with a new
    'session' column ('A' or 'B'). Per-subject columns without a suffix
    are repeated in both session rows.

    Parameters
    ----------
    meta : pd.DataFrame
        Metadata in wide format (one row per subject).

    Returns
    -------
    pd.DataFrame
        Long-format metadata with one row per (subject_id, session).
    """
    subject_cols = [c for c in meta.columns if not c.endswith(("_A", "_B"))]
    rows = []
    for sess in ("A", "B"):
        sess_specific = {
            col: col[:-2]  # strip trailing _A or _B
            for col in meta.columns
            if col.endswith(f"_{sess}")
        }
        sub = (
            meta[subject_cols + list(sess_specific.keys())]
            .rename(columns=sess_specific)
            .copy()
        )
        sub["session"] = sess
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


# === Main ===

def main() -> None:
    """Load, clean, merge, validate, and save all datasets."""
    # --- Load ---
    basales    = coerce_subject_id(pd.read_csv(BASALES_FILE))
    
    # Pre/Post might not exist if they haven't been scored yet
    if os.path.exists(PRE_FILE):
        pre = coerce_subject_id(pd.read_csv(PRE_FILE))
        pre = drop_incomplete_rows(pre, "pre")
        pre = dedup_by_completeness(pre, ["subject_id", "session"], "pre")
    else:
        print(f"WARNING: {PRE_FILE} not found. Proceeding without pre-scales.")
        pre = pd.DataFrame(columns=["subject_id", "session"])

    if os.path.exists(POST_FILE):
        post = coerce_subject_id(pd.read_csv(POST_FILE))
        post = drop_incomplete_rows(post, "post")
        post = dedup_by_completeness(post, ["subject_id", "session"], "post")
    else:
        print(f"WARNING: {POST_FILE} not found. Proceeding without post-scales.")
        post = pd.DataFrame(columns=["subject_id", "session"])

    meta       = coerce_subject_id(pd.read_csv(METADATA_FILE))
    # unblinding = pd.read_csv(UNBLINDING_FILE)
    blinding   = pd.read_csv(BLINDING_FILE)

    # Treatment: authoritative source is blinding.csv (sealed envelopes).
    # The Experimento sheet value can have transcription errors, so we override it.
    blinding["subject_id"] = pd.to_numeric(
        blinding["Sujeto"].str.extract(r"(\d+)")[0], errors="coerce"
    ).astype("Int64")
    treatment_long = blinding.melt(
        id_vars=["subject_id"], value_vars=["Sobre A", "Sobre B"],
        var_name="session", value_name="treatment",
    )
    treatment_long["session"] = treatment_long["session"].map({"Sobre A": "A", "Sobre B": "B"})
    treatment_long["treatment"] = treatment_long["treatment"].map(
        {"Dosis": "methylphenidate", "Control": "placebo"}
    )

    # Belief: what participants thought they received (from Experimento sheet).
    # If metadata.csv is the original wide output of build_metadata.py, extract
    # from treatment_A/B (which mirror the Experimento sheet before blinding
    # override). If metadata.csv was already merged (long format), the belief
    # column is preserved directly.
    if all(c in meta.columns for c in ("treatment_A", "treatment_B")):
        belief_long = meta.melt(
            id_vars=["subject_id"], value_vars=["treatment_A", "treatment_B"],
            var_name="session", value_name="belief"
        )
        belief_long["session"] = belief_long["session"].str.extract(r"_([AB])$")
    elif all(c in meta.columns for c in ("subject_id", "session", "belief")):
        belief_long = meta[["subject_id", "session", "belief"]].copy()
    else:
        print("WARNING: Cannot determine belief from metadata; setting to NaN.")
        belief_long = pd.DataFrame(columns=["subject_id", "session", "belief"])

    # --- Clean survey files ---
    # (Cleaned during loading if existing)

    # Basales: keep most recent submission per subject
    dup_mask = basales.duplicated("subject_id", keep=False)
    dup_ids = sorted(
        basales.loc[dup_mask, "subject_id"].dropna().unique().tolist()
    )
    if dup_ids:
        print(
            f"WARNING [basales]: duplicate subject_ids {dup_ids}. "
            "Keeping most recent submission (first row per subject)."
        )
    basales = basales.drop_duplicates(subset="subject_id", keep="first")

    # --- Build scales_per_session (treatment_long as base + pre + post + core metadata) ---
    # We use treatment_long (from blinding.csv) as the skeleton to ensure EVERY
    # subject/session with an assignment is preserved, even if they lack surveys.
    per_session = treatment_long.merge(pre, on=["subject_id", "session"], how="left")
    per_session = per_session.merge(post, on=["subject_id", "session"], how="left")

    # Add session-level metadata (sleep, EEG quality) for quick reference.
    # metadata.csv may be wide (fresh from build_metadata.py, with _A/_B suffixed
    # columns) or already long (from a prior merge run, with a 'session' column).
    _meta_is_wide = "sleep_hours_A" in meta.columns
    if _meta_is_wide:
        meta_core = meta[
            ["subject_id", "sleep_hours_A", "sleep_hours_B", "eeg_ok_A", "eeg_ok_B"]
        ].copy()
        meta_core_long = pivot_metadata_long(meta_core)
    else:
        meta_core_long = meta[["subject_id", "session", "sleep_hours", "eeg_ok"]].copy()

    per_session = per_session.merge(
        meta_core_long, on=["subject_id", "session"], how="left"
    )
    # treatment is already there as we used treatment_long as outer/left base
    per_session = per_session.merge(
        belief_long, on=["subject_id", "session"], how="left"
    )
    per_session = (
        per_session
        .sort_values(["subject_id", "session"])
        .reset_index(drop=True)
    )
    per_session.to_csv(OUT_PER_SESSION, index=False)

    # --- Build metadata (everything in one place) ---
    if _meta_is_wide:
        # Exclude treatment_A/B — overridden by blinding.csv
        meta_for_pivot = meta.drop(
            columns=[c for c in meta.columns if c in ("treatment_A", "treatment_B")],
            errors="ignore",
        )
        meta_long = pivot_metadata_long(meta_for_pivot)
    else:
        # Already long; drop columns that will be re-attached via other merges
        # (treatment from blinding, belief, and per-session survey scores).
        _drop_cols = [
            c for c in meta.columns
            if c in ("treatment", "belief", "STAI_E", "PANAS_PA", "PANAS_NA",
                     "PSS_total", "GSQS_15", "IMI_enjoyment", "IMI_value",
                     "IMI_choice", "DEQ_feel", "DEQ_high", "DEQ_dislike",
                     "DEQ_like", "DEQ_more")
        ]
        meta_long = meta.drop(columns=_drop_cols, errors="ignore")
    
    # Start with all potential assignments
    metadata = treatment_long.copy()

    # Baseline scales (subject-level constants).
    # In wide mode, basales is merged separately; in long mode it is already
    # embedded in meta_long (the previous merge run already joined them).
    if _meta_is_wide:
        metadata = metadata.merge(basales, on="subject_id", how="left")

    # Pre/post session scales
    metadata = metadata.merge(pre, on=["subject_id", "session"], how="left")
    metadata = metadata.merge(post, on=["subject_id", "session"], how="left")

    # Session metadata (date, timing, EEG quality, obs, etc.) plus subject-
    # level constants when in long mode (basales already embedded).
    metadata = metadata.merge(meta_long, on=["subject_id", "session"], how="left")

    # Belief (participant's guess about treatment)
    metadata = metadata.merge(belief_long, on=["subject_id", "session"], how="left")
    metadata = (
        metadata
        .sort_values(["subject_id", "session"])
        .reset_index(drop=True)
    )
    metadata.to_csv(OUT_METADATA, index=False)

    # --- Summary ---
    n_rows, n_cols = per_session.shape
    print(f"\nscales_per_session : {n_rows} rows x {n_cols} cols")
    print(f"  subjects : {per_session['subject_id'].nunique()}")

    n_rows_m, n_cols_m = metadata.shape
    print(f"\nmetadata     : {n_rows_m} rows x {n_cols_m} cols")
    print(
        f"  subjects : {metadata['subject_id'].nunique()}  |  "
        f"sessions : {dict(metadata['session'].value_counts())}"
    )
    print(
        f"\nTreatment distribution:\n"
        f"{metadata['treatment'].value_counts(dropna=False).to_string()}"
    )

    # --- Integrity checks ---
    assert metadata["subject_id"].notna().all(), \
        "NaN subject_ids in metadata"
    assert metadata["session"].isin(["A", "B"]).all(), \
        "Unexpected session values in metadata"
    n_dup = metadata.duplicated(["subject_id", "session"]).sum()
    assert n_dup == 0, f"{n_dup} duplicate (subject_id, session) rows"


if __name__ == "__main__":
    main()
