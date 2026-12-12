#!/usr/bin/env python3
"""
06h - Error Markers: MPH / mental-state beta trajectory across pre-probe windows
==================================================================================

Reads the M1_additive stepped-model coefficients already computed by
``06c_error_markers_window_lmm.py`` for every pre-probe window (n05, n10,
n20, full -- see ``error_markers.window_sensitivity.windows`` in
config.yaml) and plots how the treatment (MPH) coefficient and each
mental-state coefficient move as the window widens -- one figure per
(measure, model family), since the two families live on different scales
(log-odds for the binomial GLMM, z-scored rate for the Gaussian LMM).

This is a visual companion to ``06c``'s ``window_treatment_comparison.csv``
(treatment only): it adds the mental-state coefficients and puts every
coefficient on one x-axis (window size) so the trend -- and where a
coefficient crosses into/out of significance -- is visible at a glance.

Does not refit any model; purely reads the CSVs ``06c`` already wrote to
``outputs/06_error_markers/window_sensitivity/{n05,n10,n20,full}/`` (GLMM)
and ``.../lmm_gaussian/`` (Gaussian).

Run AFTER 06c_error_markers_window_lmm.py.

Run:
    python Analysis/05_behavioral/scripts/06h_error_markers_beta_trajectory.py
"""

import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import ERROR_MARKERS_BASE_DIR, KEY_MENTAL_STATES, COLORS, save_figure
from utils.plotting import ABOUT_TASK_COLOR, get_significance_symbol

# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_DIR: str = os.path.join(ERROR_MARKERS_BASE_DIR, "window_sensitivity")
FIGURES_DIR: str = os.path.join(BASE_DIR, "figures")

ERROR_MARKERS: List[str] = ["omission_rate", "commission_rate", "total_error_rate"]
ERR_LABELS: Dict[str, str] = {
    "omission_rate":    "Omission Rate",
    "commission_rate":  "Commission Rate",
    "total_error_rate": "Total Error Rate",
}

# Model families 06c fits per window, and where their stats live relative
# to each window's directory (see error_markers_window_dirs()'s n{N}/ vs.
# n{N}/lmm_gaussian/ split, mirrored here without the n{N} nesting).
MODEL_SUBDIR: Dict[str, str] = {"glmm": "", "gaussian": "lmm_gaussian"}
MODEL_YLABEL: Dict[str, str] = {
    "glmm": "GLMM coefficient (β), M1_additive -- log-odds",
    "gaussian": "LMM coefficient (β), M1_additive -- z-scored rate",
}

# Window tags in display order; the x-axis is categorical (windows are not
# evenly spaced -- full is not literally "N=inf" trials), matching how 06c
# names its per-window output folders.
WINDOW_TAGS: List[str] = ["n05", "n10", "n20", "full"]
WINDOW_LABELS: Dict[str, str] = {"n05": "N=5", "n10": "N=10", "n20": "N=20", "full": "Full"}

TRT_COLOR = "#4DBBD5"
STATE_ORDER = list(KEY_MENTAL_STATES)
STATE_COLORS: Dict[str, str] = {
    s: list(COLORS.values())[i % len(COLORS)] for i, s in enumerate(STATE_ORDER)
}
if "about-task" in STATE_COLORS:
    STATE_COLORS["about-task"] = ABOUT_TASK_COLOR  # avoid collision with TRT_COLOR (MPH)

ALPHA_SIG = 1.0
ALPHA_NS = 0.35


# =============================================================================
# DATA LOADING
# =============================================================================

def _coef_label(coefficient: str, effect_type: str) -> str:
    """
    Map a raw coefficient name to a display label, for either model family.

    The two fitters name coefficients differently -- the Gaussian LMM
    (statsmodels) writes ``treatment[T.Methylphenidate]`` /
    ``mental_state[T.about-task]``; the binomial GLMM (R/lme4) writes
    ``treatmentMethylphenidate`` / ``mental_stateabout-task`` (no brackets).
    ``effect_type`` (present in both fitters' output) tells us which prefix
    to strip, so the same label extraction works for both.

    Parameters
    ----------
    coefficient : str
        Raw coefficient name.
    effect_type : str
        One of ``"treatment"``, ``"mental_state"``, ... (fitter-assigned).

    Returns
    -------
    str
        ``"Methylphenidate"`` for the treatment effect, or the bare mental
        state name (e.g. ``"about-task"``) otherwise.
    """
    if effect_type == "treatment":
        return "Methylphenidate"
    state = coefficient.split("mental_state", 1)[1]
    return state.replace("[T.", "").rstrip("]")


def load_window_coefficients(measure: str, model: str) -> pd.DataFrame:
    """
    Load M1_additive treatment + mental-state coefficients for one measure
    and model family, across every window already computed by 06c.

    Parameters
    ----------
    measure : str
        Error marker column name (e.g. ``"commission_rate"``).
    model : {"glmm", "gaussian"}
        Which of 06c's two model families to read.

    Returns
    -------
    pd.DataFrame
        One row per (window, coefficient) with ``estimate``, ``ci_lower``,
        ``ci_upper``, ``pvalue_corrected``, ``significant_corrected``.
    """
    rows = []
    for tag in WINDOW_TAGS:
        csv_path = os.path.join(BASE_DIR, tag, MODEL_SUBDIR[model], "stats", "lmm_stepped_results.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"{csv_path} not found -- run 06c_error_markers_window_lmm.py first."
            )
        df = pd.read_csv(csv_path)
        sub = df[
            (df["measure"] == measure)
            & (df["model"] == "M1_additive")
            & (df["effect_type"].isin(["treatment", "mental_state"]))
        ].copy()
        sub["window"] = tag
        rows.append(sub)
    out = pd.concat(rows, ignore_index=True)
    out["coef_label"] = out.apply(
        lambda r: _coef_label(r["coefficient"], r["effect_type"]), axis=1
    )
    return out


# =============================================================================
# PLOTTING
# =============================================================================

def plot_beta_trajectory(coefs: pd.DataFrame, model: str) -> plt.Figure:
    """
    Plot beta (with 95% CI) vs. pre-probe window, one line per coefficient.

    Parameters
    ----------
    coefs : pd.DataFrame
        Output of ``load_window_coefficients``.
    model : {"glmm", "gaussian"}
        Which model family this is, to pick the y-axis label/scale.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))
    x_pos = {tag: i for i, tag in enumerate(WINDOW_TAGS)}
    ax.axhline(0, color="#666666", lw=1.2, ls="--", alpha=0.6, zorder=1)

    series = [("Methylphenidate", TRT_COLOR)] + [
        (s, STATE_COLORS[s]) for s in STATE_ORDER if s in STATE_COLORS and s != "on-task"
    ]

    for label, color in series:
        sub = coefs[coefs["coef_label"] == label].set_index("window")
        sub = sub.reindex(WINDOW_TAGS)
        if sub["estimate"].isna().all():
            continue
        xs = [x_pos[t] for t in WINDOW_TAGS]
        ys = sub["estimate"].to_numpy()
        lo = sub["ci_lower"].to_numpy()
        hi = sub["ci_upper"].to_numpy()

        ax.plot(xs, ys, color=color, lw=1.6, alpha=0.55, zorder=2,
                 label=label, marker="none")
        ax.fill_between(xs, lo, hi, color=color, alpha=0.12, zorder=1)

        for x, y, l, h, sig, p_corr in zip(
            xs, ys, lo, hi,
            sub["significant_corrected"].fillna(False).to_numpy(bool),
            sub["pvalue_corrected"].to_numpy(float),
        ):
            if np.isnan(y):
                continue
            a = ALPHA_SIG if sig else ALPHA_NS
            ax.plot([x, x], [l, h], color=color, lw=2.0, alpha=a, zorder=3)
            ax.scatter(
                x, y, color=color if sig else "white",
                edgecolors=color, s=70, linewidths=1.6, alpha=a, zorder=4,
            )
            symbol = get_significance_symbol(p_corr) if not np.isnan(p_corr) else "ns"
            # Anchor the label past the whisker tip on the side away from
            # zero, so it never collides with the CI bar or another series.
            y_anchor, va = (h, "bottom") if y >= 0 else (l, "top")
            ax.annotate(
                symbol, xy=(x, y_anchor),
                xytext=(0, 4 if va == "bottom" else -4), textcoords="offset points",
                ha="center", va=va, fontsize=9 if symbol != "ns" else 7.5,
                fontweight="bold" if symbol != "ns" else "normal",
                color=color, alpha=max(a, 0.75), zorder=5,
            )

    ax.set_xticks(list(x_pos.values()))
    ax.set_xticklabels([WINDOW_LABELS[t] for t in WINDOW_TAGS], fontsize=12)
    ax.set_xlabel("Pre-probe window", fontsize=13, fontweight="bold")
    ax.set_ylabel(MODEL_YLABEL[model], fontsize=13, fontweight="bold")
    # No ax.set_title/suptitle -- measure and model are encoded in the
    # filename; captions belong in the paper, not the figure.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(
        0.5, 0.005,
        "*/**/*** = p_corrected < .05/.01/.001 (Bonferroni); ns = not significant; "
        "filled marker = significant, hollow = not",
        ha="center", va="bottom", fontsize=8.5, style="italic", color="#666666",
    )
    return fig


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    """Generate the beta-trajectory plots for every error marker x model family."""
    print("=" * 80)
    print("ERROR MARKERS - MPH / MENTAL-STATE BETA TRAJECTORY ACROSS WINDOWS")
    print("=" * 80)

    os.makedirs(FIGURES_DIR, exist_ok=True)
    all_coefs = []

    for measure in ERROR_MARKERS:
        for model in ("glmm", "gaussian"):
            print(f"\n{measure} [{model}]:")
            coefs = load_window_coefficients(measure, model)
            coefs["measure"] = measure
            coefs["model"] = model
            all_coefs.append(coefs)

            fig = plot_beta_trajectory(coefs, model)
            save_path = os.path.join(FIGURES_DIR, f"beta_trajectory_{measure}_{model}")
            save_figure(fig, save_path)
            plt.close(fig)
            print(f"  Saved -> {save_path}.png / .svg")

    combined = pd.concat(all_coefs, ignore_index=True)
    csv_path = os.path.join(BASE_DIR, "beta_trajectory_by_window.csv")
    combined.to_csv(csv_path, index=False)
    print(f"\nSaved combined table -> {csv_path}")

    print("\n" + "=" * 80)
    print("✓ DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
