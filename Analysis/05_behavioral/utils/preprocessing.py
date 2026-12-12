"""
Shared preprocessing utilities for behavioral analysis pipeline.

This module provides standardized functions for:
- Participant filtering
- Proportion computation
- Data preparation for statistical analysis

All analysis scripts (01-09) should use these functions to ensure
consistent data handling across the pipeline.
"""

from typing import List, Optional, Tuple
import pandas as pd
import numpy as np

from .config import MIN_PROBE_RESPONSES, KEY_MENTAL_STATES


def filter_participants(
    df: pd.DataFrame,
    min_probe_responses: int = MIN_PROBE_RESPONSES,
    treatment_var: str = "treatment",
    verbose: bool = True
) -> pd.DataFrame:
    """
    Remove participants with insufficient probe responses per session.

    This is the standard participant filtering function used across all
    analysis scripts. It ensures that only participants with complete
    data are included in the analysis.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with columns: ID, session, probe_response, 
        distance_to_segment_end.
    min_probe_responses : int
        Minimum number of valid probe responses required per session.
        Default from config.yaml.
    treatment_var : str
        Name of the treatment variable column. Used to check for
        missing treatment assignments.
    verbose : bool
        If True, print filtering summary.

    Returns
    -------
    pd.DataFrame
        Filtered dataframe with only complete participants.

    Notes
    -----
    A participant is excluded if ANY of their sessions has fewer than
    `min_probe_responses` valid probe responses.
    """
    # Count valid probe responses per participant-session
    probe_counts = (
        df[(df["probe_response"].notna()) & (df["distance_to_segment_end"] == 0)]
        .groupby(["ID", "session"]).size()
    )

    # Get all participant-session combinations
    participant_sessions = (
        df[df["ID"].notna() & df["session"].notna()]
        .groupby("ID")["session"].unique()
    )

    # Identify participants to remove and track reasons
    to_remove = set()
    removal_reasons = {}
    
    for pid, sessions in participant_sessions.items():
        for ses in sessions:
            count = probe_counts.get((pid, ses), 0)
            if count < min_probe_responses:
                to_remove.add(pid)
                removal_reasons[pid] = f"Insufficient valid probes in session {ses} ({count} < {min_probe_responses})"
                break

    # Also remove participants with missing treatment assignment
    if treatment_var in df.columns:
        missing_treatment = df[df[treatment_var].isna()]["ID"].unique()
        for pid in missing_treatment:
            to_remove.add(pid)
            # If already removed for probes, append reason
            if pid in removal_reasons:
                removal_reasons[pid] += f" AND missing treatment assignment '{treatment_var}'"
            else:
                removal_reasons[pid] = f"Missing treatment assignment '{treatment_var}'"

    # Apply filter
    n_initial = df["ID"].nunique()
    df_out = df[~df["ID"].isin(to_remove) & df["ID"].notna()].copy()
    n_final = df_out["ID"].nunique()

    if verbose:
        print(f"  Filtered: {n_initial} -> {n_final} participants "
              f"(removed {n_initial - n_final})")
        if to_remove:
            print("  --- Subjects Removed from Analysis ---")
            for pid in sorted(list(to_remove)):
                print(f"    - sub-{pid}: {removal_reasons[pid]}")
            print("  --------------------------------------")

    return df_out, removal_reasons


def compute_proportions(
    df: pd.DataFrame,
    group_vars: List[str],
    treatment_var: str = "treatment",
    probe_response_col: str = "probe_response"
) -> pd.DataFrame:
    """
    Compute mental state proportions per subject and grouping variables.

    This is the standard proportion computation function used across all
    analysis scripts. It computes the proportion of each mental state
    within each combination of grouping variables.

    Parameters
    ----------
    df : pd.DataFrame
        Behavioral data with probe responses.
    group_vars : List[str]
        Variables to group by (e.g., ["ID", "treatment"]).
    treatment_var : str
        Name of the treatment variable column.
    probe_response_col : str
        Name of the probe response column.

    Returns
    -------
    pd.DataFrame
        Proportions by grouping variables and probe_response.
        Columns: group_vars + [probe_response, count, total, proportion]

    Examples
    --------
    >>> props = compute_proportions(df, ["ID", "treatment"])
    >>> props = compute_proportions(df, ["ID", "treatment", "adhd_group"])
    """
    # Filter to valid probe trials only
    probe_trials = df[
        (df["distance_to_segment_end"] == 0) &
        (df[treatment_var].notna()) &
        (df[probe_response_col].notna())
    ].copy()

    # Count responses per group
    count_vars = group_vars + [probe_response_col]
    counts = (
        probe_trials.groupby(count_vars)
        .size()
        .reset_index(name="count")
    )

    # Compute totals per group (excluding probe_response)
    totals = (
        counts.groupby(group_vars)["count"]
        .sum()
        .reset_index(name="total")
    )

    # Merge and compute proportions
    props = counts.merge(totals, on=group_vars)
    props["proportion"] = props["count"] / props["total"]

    return props


def compute_proportions_by_treatment(
    df: pd.DataFrame,
    treatment_var: str = "treatment"
) -> pd.DataFrame:
    """
    Compute mental state proportions per subject and treatment.

    Convenience wrapper for compute_proportions with standard grouping.

    Parameters
    ----------
    df : pd.DataFrame
        Behavioral data with probe responses.
    treatment_var : str
        Name of the treatment variable column.

    Returns
    -------
    pd.DataFrame
        Proportions by ID, treatment, and probe_response.
    """
    return compute_proportions(df, ["ID", treatment_var], treatment_var)


def compute_proportions_by_moderator(
    df: pd.DataFrame,
    moderator_var: str,
    treatment_var: str = "treatment"
) -> pd.DataFrame:
    """
    Compute mental state proportions per subject, treatment, and moderator.

    Used for interaction analyses (e.g., treatment × ADHD, treatment × depth).

    Parameters
    ----------
    df : pd.DataFrame
        Behavioral data with probe responses.
    moderator_var : str
        Name of the moderator variable column (e.g., "adhd_group", "depth_category").
    treatment_var : str
        Name of the treatment variable column.

    Returns
    -------
    pd.DataFrame
        Proportions by ID, treatment, moderator, and probe_response.
    """
    # Filter to valid moderator values
    df_valid = df[df[moderator_var].notna()].copy()
    return compute_proportions(df_valid, ["ID", treatment_var, moderator_var], treatment_var)


def export_trial_level_data(
    df: pd.DataFrame,
    output_path: str,
    treatment_var: str = "treatment",
    additional_vars: Optional[List[str]] = None,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Export probe-level data for R statistical analysis.

    This function prepares and exports trial-level data in a format
    suitable for R companion scripts (GEE, ordinal models, etc.).

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with behavioral data.
    output_path : str
        Path to save the CSV file.
    treatment_var : str
        Name of the treatment variable column.
    additional_vars : List[str], optional
        Additional variables to include in export.
    verbose : bool
        If True, print export summary.

    Returns
    -------
    pd.DataFrame
        Exported trial-level data.
    """
    # Filter to valid probe trials
    probe_trials = df[
        (df["distance_to_segment_end"] == 0) &
        (df["probe_response"].notna()) &
        (df[treatment_var].notna())
    ].copy()

    # Standard columns to export
    cols_to_export = [
        "ID", "session", treatment_var,
        "probe_response", "block", "segment", "task"
    ]

    # Add additional variables if specified
    if additional_vars:
        cols_to_export.extend(additional_vars)

    # Filter to available columns
    cols_available = [c for c in cols_to_export if c in probe_trials.columns]

    # Export
    trial_data = probe_trials[cols_available].copy()
    trial_data = trial_data.dropna(subset=["probe_response", treatment_var])
    trial_data.to_csv(output_path, index=False)

    if verbose:
        print(f"  Exported {len(trial_data)} probe-level observations to {output_path}")

    return trial_data


def prepare_data_for_analysis(
    df: pd.DataFrame,
    treatment_var: str = "treatment",
    filter_mental_states: Optional[List[str]] = None,
    verbose: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Standard data preparation pipeline for analysis scripts.

    This function performs the standard preprocessing steps:
    1. Filter participants with insufficient data
    2. Filter to key mental states
    3. Compute proportions

    Parameters
    ----------
    df : pd.DataFrame
        Raw behavioral data with treatment and belief merged.
    treatment_var : str
        Name of the treatment variable column.
    filter_mental_states : List[str], optional
        Mental states to include. Default: KEY_MENTAL_STATES from config.
    verbose : bool
        If True, print progress messages.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (filtered_df, proportions_df)
    """
    if filter_mental_states is None:
        filter_mental_states = KEY_MENTAL_STATES

    # Step 1: Filter participants
    df_filtered, _ = filter_participants(df, treatment_var=treatment_var, verbose=verbose)

    # Step 2: Compute proportions
    props = compute_proportions_by_treatment(df_filtered, treatment_var)

    # Step 3: Filter to key mental states
    props_filtered = props[props["probe_response"].isin(filter_mental_states)].copy()

    if verbose:
        print(f"  Computed proportions for {len(filter_mental_states)} mental states")

    return df_filtered, props_filtered


def get_descriptive_stats(
    props: pd.DataFrame,
    group_vars: List[str],
    value_col: str = "proportion"
) -> pd.DataFrame:
    """
    Compute descriptive statistics for proportions.

    Parameters
    ----------
    props : pd.DataFrame
        Proportions dataframe from compute_proportions.
    group_vars : List[str]
        Variables to group by for summary statistics.
    value_col : str
        Column to summarize.

    Returns
    -------
    pd.DataFrame
        Summary statistics (mean, std, count) per group.
    """
    return (
        props.groupby(group_vars)[value_col]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
