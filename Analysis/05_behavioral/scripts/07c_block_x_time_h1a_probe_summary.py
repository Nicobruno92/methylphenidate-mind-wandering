#!/usr/bin/env python3
"""
07c - Block x SART Time: H1a + Probe Companion Table
=====================================================

Consolidates the 4 canonical results reported for the block x SART time
analysis (mindstate panel G/H/I/J of
``combined_temporal_gee_sart_order_x_time_on_sart`` / ``per_model_sart_order_x_time_on_sart``,
plus the matching 4-row performance mini-forests) into a single tidy CSV, so
the numbers behind those figures can be cited directly when writing up
results instead of being re-derived from ~9 separate ``all_coefficients.csv``
files.

The 4 canonical effects, in additive/interaction pairs:

    Additive SART Order          <- M1_additive, sart_order (PREREGISTERED H1a)
    Interaction SART Order (H1a) <- M2_interaction, sart_order (PREREGISTERED H1a)
    Additive Probe                <- M1_additive, sart_order_x_time_on_sart (exploratory)
    Interaction SART x Probe      <- M2_interaction, sart_order_x_time_on_sart (exploratory)

Rows 1-2 read the PREREGISTERED categorical sart_order model
(``mental_state``/marker ``~ treatment * sart_order``) so they match the
confirmatory H1a analysis exactly; rows 3-4 read the compound
sart_order_x_time_on_sart model — the exploratory extension with a continuous
within-block probe-position predictor. See
``create_combined_block_x_time_gee_plot`` (utils/plotting.py) and
``create_per_model_overview_figures`` (07b_time_on_task_performance_lmm.py),
which plot exactly these same 4 effects.

No models are (re-)fit here — this script only reads already-fit
coefficient tables and reshapes them.

Output
------
    figures/combined/per_model_sart_order_x_time_on_sart_companion.csv

Usage
-----
    python scripts/07c_block_x_time_h1a_probe_summary.py
"""

import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    TIME_ON_TASK_FIGURES_DIR, TIME_ON_TASK_STATS_DIR, STATISTICS_CONFIG,
    KEY_MENTAL_STATES, normalize_gee_results,
)

# =============================================================================
# CONFIGURATION
# =============================================================================

STATS_DIR: str = TIME_ON_TASK_STATS_DIR
OUT_PATH: str = os.path.join(
    TIME_ON_TASK_FIGURES_DIR, "combined",
    "per_model_sart_order_x_time_on_sart_companion.csv",
)

_MPH = "C(treatment, Treatment('Placebo'))[T.Methylphenidate]"
_SART_ORDER_COL = "C(sart_order, Treatment(1))[T.2]"

MEASURES: List[Dict] = STATISTICS_CONFIG["time_on_task_performance_lmm"]["measures"]

# (effect_label, model, mindstate_coef_prefix, performance_coef, source_subdir)
EFFECT_DEFS: List[Dict] = [
    {
        "effect": "Additive SART Order",
        "model": "M1_additive",
        "mindstate_coef_prefix": "sart_order2",
        "performance_coef": _SART_ORDER_COL,
        "source_subdir": "sart_order",
    },
    {
        "effect": "Interaction SART Order (H1a)",
        "model": "M2_interaction",
        "mindstate_coef_prefix": "treatmentMethylphenidate:sart_order2",
        "performance_coef": f"{_MPH}:{_SART_ORDER_COL}",
        "source_subdir": "sart_order",
    },
    {
        "effect": "Additive Probe",
        "model": "M1_additive",
        "mindstate_coef_prefix": "time_on_sart_z",
        "performance_coef": "time_on_sart_z",
        "source_subdir": "sart_order_x_time_on_sart",
    },
    {
        "effect": "Interaction SART x Probe",
        "model": "M2_interaction",
        "mindstate_coef_prefix": "treatmentMethylphenidate:time_on_sart_z",
        "performance_coef": f"{_MPH}:time_on_sart_z",
        "source_subdir": "sart_order_x_time_on_sart",
    },
]

TIDY_COLUMNS: List[str] = [
    "measure", "measure_type", "effect", "model", "coefficient",
    "estimate", "se", "ci_lower", "ci_upper",
    "or", "or_ci_lower", "or_ci_upper",
    "pvalue", "pvalue_corrected", "significant_corrected", "source_csv",
]


# =============================================================================
# I/O
# =============================================================================

def load_mindstate_coefs(source_subdir: str) -> pd.DataFrame:
    """
    Load and normalise the mindstate GEE coefficient table for one model.

    Parameters
    ----------
    source_subdir : str
        Either ``"sart_order"`` (preregistered H1a) or
        ``"sart_order_x_time_on_sart"`` (compound, exploratory).

    Returns
    -------
    pd.DataFrame
        Normalised coefficient table with a ``mental_state`` column.
    """
    path = os.path.join(STATS_DIR, source_subdir, "all_coefficients.csv")
    return normalize_gee_results(pd.read_csv(path))


def load_performance_coefs(output_subdir: str, source_subdir: str) -> pd.DataFrame:
    """
    Load the performance LMM coefficient table for one measure x model.

    Parameters
    ----------
    output_subdir : str
        Measure's output subdirectory (e.g. ``"rtcv"``).
    source_subdir : str
        Either ``"sart_order"`` or ``"sart_order_x_time_on_sart"``.

    Returns
    -------
    pd.DataFrame
        Raw coefficient table (already carries a ``measure`` column).
    """
    path = os.path.join(STATS_DIR, output_subdir, source_subdir, "all_coefficients.csv")
    return pd.read_csv(path)


# =============================================================================
# COMPUTATION
# =============================================================================

def build_mindstate_rows() -> List[Dict]:
    """
    Extract the 4 canonical effects for every mental state (mindstate GEE).

    Returns
    -------
    list of dict
        One dict per (mental_state, effect) row, in ``TIDY_COLUMNS`` shape.
    """
    coefs_by_subdir = {
        subdir: load_mindstate_coefs(subdir)
        for subdir in {d["source_subdir"] for d in EFFECT_DEFS}
    }

    rows: List[Dict] = []
    for state in KEY_MENTAL_STATES:
        for edef in EFFECT_DEFS:
            coefs = coefs_by_subdir[edef["source_subdir"]]
            match = coefs[
                (coefs["model"] == edef["model"])
                & (coefs["mental_state"] == state)
                & coefs["coefficient"].str.startswith(edef["mindstate_coef_prefix"], na=False)
            ]
            if match.empty:
                continue
            r = match.iloc[0]
            rows.append({
                "measure": state,
                "measure_type": "mindstate",
                "effect": edef["effect"],
                "model": edef["model"],
                "coefficient": r["coefficient"],
                "estimate": r["estimate"],
                "se": r["se"],
                "ci_lower": r["ci_lower"],
                "ci_upper": r["ci_upper"],
                "or": np.exp(r["estimate"]),
                "or_ci_lower": np.exp(r["ci_lower"]),
                "or_ci_upper": np.exp(r["ci_upper"]),
                "pvalue": r["pvalue"],
                "pvalue_corrected": r.get("pvalue_corrected", r["pvalue"]),
                "significant_corrected": bool(r.get("significant", False)),
                "source_csv": os.path.join(
                    "stats", edef["source_subdir"], "all_coefficients.csv"
                ),
            })
    return rows


def build_performance_rows() -> List[Dict]:
    """
    Extract the 4 canonical effects for every performance measure (LMM).

    Returns
    -------
    list of dict
        One dict per (measure, effect) row, in ``TIDY_COLUMNS`` shape.
    """
    rows: List[Dict] = []
    for meas_cfg in MEASURES:
        output_subdir = meas_cfg["output_subdir"]
        coefs_by_subdir = {
            subdir: load_performance_coefs(output_subdir, subdir)
            for subdir in {d["source_subdir"] for d in EFFECT_DEFS}
        }
        for edef in EFFECT_DEFS:
            coefs = coefs_by_subdir[edef["source_subdir"]]
            match = coefs[
                (coefs["model"] == edef["model"])
                & (coefs["coefficient"] == edef["performance_coef"])
            ]
            if match.empty:
                continue
            r = match.iloc[0]
            rows.append({
                "measure": meas_cfg["name"],
                "measure_type": "performance",
                "effect": edef["effect"],
                "model": edef["model"],
                "coefficient": r["coefficient"],
                "estimate": r["estimate"],
                "se": r["se"],
                "ci_lower": r["ci_lower"],
                "ci_upper": r["ci_upper"],
                "or": np.nan,  # standardised LMM beta, not a log-odds -> no OR
                "or_ci_lower": np.nan,
                "or_ci_upper": np.nan,
                "pvalue": r["pvalue"],
                "pvalue_corrected": r.get("pvalue_corrected", r["pvalue"]),
                "significant_corrected": bool(r.get("significant_corrected", r.get("significant", False))),
                "source_csv": os.path.join(
                    "stats", output_subdir, edef["source_subdir"], "all_coefficients.csv"
                ),
            })
    return rows


def build_companion_table() -> pd.DataFrame:
    """
    Assemble the full tidy companion table (mindstate + performance rows).

    Returns
    -------
    pd.DataFrame
        Columns per ``TIDY_COLUMNS``, ordered measure_type -> measure -> effect.
    """
    rows = build_mindstate_rows() + build_performance_rows()
    df = pd.DataFrame(rows, columns=TIDY_COLUMNS)
    effect_order = [d["effect"] for d in EFFECT_DEFS]
    df["effect"] = pd.Categorical(df["effect"], categories=effect_order, ordered=True)
    df = df.sort_values(["measure_type", "measure", "effect"]).reset_index(drop=True)
    df["effect"] = df["effect"].astype(str)
    return df


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    """Build and save the block x SART time H1a + probe companion CSV."""
    df = build_companion_table()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"✓ Companion table saved: {OUT_PATH}")
    print(f"  {len(df)} rows ({df['measure'].nunique()} measures x {len(EFFECT_DEFS)} effects)")
    n_sig = int(df["significant_corrected"].sum())
    print(f"  {n_sig} significant (corrected) rows")


if __name__ == "__main__":
    main()
