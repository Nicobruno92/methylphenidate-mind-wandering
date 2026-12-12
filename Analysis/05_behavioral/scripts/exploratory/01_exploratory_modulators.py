#!/usr/bin/env python3
"""
exploratory_modulators.py
=========================
Unified exploratory pipeline for all individual-difference modulators of
the methylphenidate treatment effect on mental states.

ALL FINDINGS ARE EXPLORATORY — not confirmatory.

Pipeline
--------
  Step 1 (auto)  : Export merged probe data with all modulator columns
                   → data/processed/all_modulators_probe_data.csv
  Step 2 (auto)  : Descriptive sample figures from participants.tsv
                   → outputs/exploratory/figures/demographics_overview.png/.svg
                   → outputs/exploratory/figures/scales_overview.png/.svg
  Step 3 (manual): Run R models
                   Rscript scripts/exploratory/exploratory_modulators.R
  Step 4 (auto)  : Stepped forest plots per modulator (reads R CSVs)
                   → outputs/exploratory/{modulator}/figures/forest_stepped.png
  Step 5 (auto)  : Cross-modulator LRT heatmap
                   → outputs/exploratory/figures/lrt_heatmap.png/.svg
  Step 6 (auto)  : Modulator main-effects β heatmap (M1_additive)
                   → outputs/exploratory/figures/main_effects_heatmap.png/.svg
  Step 7 (auto)  : Treatment × modulator interaction β heatmap (M2_interaction)
                   → outputs/exploratory/figures/interaction_heatmap.png/.svg

Usage:
  cd Analysis/05_behavioral
  conda activate plots
  python scripts/exploratory/exploratory_modulators.py
"""

# ===== Imports =====
import os
import sys
from pathlib import Path
from typing import Dict, List

import git
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

_repo_root = git.Repo(".", search_parent_directories=True).working_tree_dir
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from utils import (
    REPO_ROOT, COLORS, METADATA_FILE,
    EXPLORATORY_BASE_DIR, EXPLORATORY_FIGURES_DIR,
    MODULATORS_MERGED_DATA, MODULATORS_CONFIG, MODULATOR_GROUPS,
    LABEL_EFFECT_TYPE_COLORS,
    load_pharmacokinetic_columns,
    create_stepped_forest_plot,
)
from utils.plotting import save_figure


# ===== Configuration =====

PARTICIPANTS_FILE = os.path.join(REPO_ROOT, "results", "participants.tsv")
PHARMA_DATA       = os.path.join(
    REPO_ROOT, "data", "processed", "pharmacokinetic_probe_data.csv"
)

# Include only participants who completed both sessions
INCLUDE_COMPLETE_ONLY: bool = True

ALPHA = 0.05

# Frequency scale labels from the study intake questionnaire
CAFFEINE_FREQ_LABELS = {
    0: "Never", 1: "<1/yr", 2: "Sev./yr", 3: "Monthly",
    4: "Biweekly", 5: "Weekly", 6: "Daily", 7: "Multi/day",
}
ALCOHOL_FREQ_LABELS = {
    0: "Never", 1: "≤Monthly", 2: "2-4×/mo",
    3: "2-3×/wk", 4: "4+×/wk", 5: "Daily",
}
CANNABIS_FREQ_LABELS = {
    0: "Never", 1: "<Monthly", 2: "Monthly",
    3: "Weekly", 4: "Daily", 5: "Multi/day",
}
EDUCATION_LABELS = {
    1: "Primary", 2: "High school",
    3: "Univ. (incomp.)", 4: "Univ. (comp.)",
    5: "Postgrad. (incomp.)", 6: "Postgrad. (comp.)",
}

DRUG_COLS = [
    ("substance_cocaine", "Cocaine"), ("substance_ecstasy", "MDMA"),
    ("substance_lsd", "LSD"), ("substance_mushrooms", "Psilocybin"),
    ("substance_amphetamines", "Amphetamines"), ("substance_heroin", "Heroin"),
    ("substance_ketamine", "Ketamine"),
]
CE_TREATMENT_COLS = [
    ("ce_ritalin", "Ritalin"), ("ce_modafinil", "Modafinil"),
    ("ce_adderall", "Adderall"),
    ("treatment_psychological", "Psychotherapy"),
    ("treatment_psychiatric", "Psychiatry"),
]
SCALE_COLS = [
    ("BDI_total", "BDI\n(Depression)"), ("STAI_R", "STAI-R\n(Anxiety)"),
    ("ADHD_total", "ADHD\nTotal"), ("MWQ_mean", "MWQ\n(Mind-wand.)"),
    ("TAS_total", "TAS\n(Alexithymia)"), ("SSS_total", "SSS\n(Sluggish)"),
    ("RCTQ_total", "RCTQ\n(Racing)"),
]

BASE_COLOR = COLORS.get("lblue", "#42B9B2")
ALT_COLOR  = COLORS.get("pink",  "#DE237B")
PALETTE    = [
    BASE_COLOR, COLORS.get("green", "#9AC529"),
    COLORS.get("orange", "#F38A31"), ALT_COLOR,
    "#2E86AB", "#E8B86D", "#8B5CF6",
]

GROUP_COLORS = {
    "Pharmacokinetic Timing": "#4C72B0",
    "Anthropometric":         "#55A868",
    "Substance Consumption":  "#C44E52",
    "Sociodemographic":       "#8172B2",
}

COMPARISON_ORDER  = ["M1_vs_M0", "M2_vs_M1"]
COMPARISON_LABELS = {
    "M1_vs_M0": "M1 vs M0\n(main effect)",
    "M2_vs_M1": "M2 vs M1\n(interaction)",
}

# Fixed mental state display order (on-task is reference, excluded)
STATE_ORDER   = ["about-task", "distracted", "deliberate", "spontaneous", "blank"]
STATE_DISPLAY = ["About-task", "Distracted", "Deliberate", "Spontaneous", "Blank"]


# ===== Step 1: Data export =====

def export_all_modulator_data() -> None:
    """
    Build all_modulators_probe_data.csv from the existing pharmacokinetic
    probe data (which already has all probe-level + pharma columns) by
    adding demographic variables from participants.tsv.

    Demographics added (subject-level):
      age, gender_binary (Female=1, Male=0; NaN for non-binary),
      caffeine_freq, alcohol_freq, cannabis_freq, education_level

    Two drug-use composites (other_drugs_use, stimulant_use — derived from
    participants.tsv ``substance_*``/``ce_*`` columns) were tried as
    modulators and DROPPED: both fail to converge in the M2 (treatment x
    modulator) GEE ("Robust covariance matrix is not positive definite"),
    even with multgee::nomLORgee()'s add=0.5 sparse-table correction. See
    01_exploratory_modulators.R's MODULATORS comment for the full record.
    """
    assert os.path.exists(PHARMA_DATA), (
        f"Pharmacokinetic probe data not found: {PHARMA_DATA}\n"
        "This file is generated upstream by the pharma prep pipeline."
    )

    df = pd.read_csv(PHARMA_DATA)

    participants = pd.read_csv(PARTICIPANTS_FILE, sep="\t")
    participants["subject_id"] = pd.to_numeric(
        participants["subject_id"], errors="coerce"
    )
    demo_cols = participants[[
        "subject_id", "age", "gender",
        "caffeine_freq", "alcohol_freq", "cannabis_freq", "education_level",
    ]].copy().rename(columns={"subject_id": "ID"})

    # Non-binary participants → NaN (excluded per modulator automatically)
    demo_cols["gender_binary"] = demo_cols["gender"].map(
        {"Femenino": 1.0, "Masculino": 0.0}
    )

    df["ID"] = pd.to_numeric(df["ID"], errors="coerce")
    df_out = df.merge(demo_cols, on="ID", how="left")

    # Sleep quality (GSQS-15 sum, 15-90, higher = WORSE sleep; scored per
    # session before the SART) and ADHD_total (baseline, subject-level) come
    # from results/metadata.csv, the config's single source for scales.
    # sleep_hours is already carried by the pharmacokinetic probe data.
    metadata = pd.read_csv(METADATA_FILE)
    scale_cols = metadata[["subject_id", "session", "GSQS_15", "ADHD_total"]].rename(
        columns={"subject_id": "ID", "GSQS_15": "sleep_quality"}
    )
    scale_cols["session"] = scale_cols["session"].str.lower()
    adhd = scale_cols.groupby("ID")["ADHD_total"].first().reset_index()
    df_out = df_out.merge(
        scale_cols[["ID", "session", "sleep_quality"]], on=["ID", "session"], how="left"
    ).merge(adhd, on="ID", how="left")

    os.makedirs(os.path.dirname(MODULATORS_MERGED_DATA), exist_ok=True)
    df_out.to_csv(MODULATORS_MERGED_DATA, index=False)
    print(
        f"  Exported: {len(df_out)} rows, "
        f"{df_out['ID'].nunique()} participants → {MODULATORS_MERGED_DATA}"
    )


# ===== Step 2: Descriptive figures =====

def _load_participants() -> pd.DataFrame:
    """Load participants.tsv filtered to those with complete session data."""
    df = pd.read_csv(PARTICIPANTS_FILE, sep="\t")
    n_total = len(df)
    bool_map = {True: True, False: False, "True": True, "False": False}
    for col in ["both_sessions_complete", "session_A_complete"]:
        if col in df.columns:
            df[col] = df[col].map(bool_map).fillna(False)
    if INCLUDE_COMPLETE_ONLY:
        df = df[df["both_sessions_complete"]].copy()
    else:
        df = df[df["session_A_complete"]].copy()
    print(f"  Participants: {len(df)} / {n_total} (both sessions complete)")
    return df.reset_index(drop=True)


def _add_mean_sd(ax: plt.Axes, vals: pd.Series) -> None:
    """Annotate axis with M ± SD box."""
    ax.text(
        0.97, 0.95, f"M = {vals.mean():.1f}\nSD = {vals.std():.1f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )


def _freq_bar(
    ax: plt.Axes, df: pd.DataFrame, col: str,
    labels_map: dict, title: str, panel: str, color: str,
) -> None:
    """Percentage bar chart for an ordinal frequency scale."""
    vals = df[col].dropna().astype(int)
    all_vals = sorted(labels_map.keys())
    y = [100 * (vals == v).sum() / len(vals) for v in all_vals]
    bars = ax.bar([labels_map[v] for v in all_vals], y,
                  color=color, edgecolor="white", alpha=0.85)
    for bar, pct in zip(bars, y):
        if pct > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{pct:.0f}%", ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("% participants")
    ax.set_ylim(0, max(y) * 1.35 if max(y) > 0 else 10)
    ax.tick_params(axis="x", labelsize=7, rotation=30)
    ax.set_title(f"{panel}.  {title}", fontweight="bold", loc="left")


def create_descriptive_figures(df: pd.DataFrame) -> None:
    """
    Generate and save demographics_overview and scales_overview figures.

    Parameters
    ----------
    df : pd.DataFrame
        Filtered participant-level data from participants.tsv.
    """
    n = len(df)

    # ── demographics overview (3×3 panels) ───────────────────────────────────
    fig = plt.figure(figsize=(14, 12))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.38)
    axes = [fig.add_subplot(gs[r, c]) for r in range(3) for c in range(3)]

    # A. Age
    vals = df["age"].dropna()
    axes[0].hist(vals, bins=10, color=BASE_COLOR, edgecolor="white", alpha=0.85)
    axes[0].axvline(vals.mean(), color=ALT_COLOR, linewidth=2, linestyle="--")
    _add_mean_sd(axes[0], vals)
    axes[0].set(xlabel="Age (years)", ylabel="Count",
                title="A.  Age Distribution")

    # B. Gender
    counts = df["gender"].value_counts()
    bars = axes[1].bar(counts.index, counts.values,
                       color=PALETTE[:len(counts)], edgecolor="white", alpha=0.85)
    for bar, cnt in zip(bars, counts.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                     f"{cnt}\n({100*cnt/n:.0f}%)", ha="center", va="bottom", fontsize=9)
    axes[1].set(ylabel="Count", title="B.  Gender")
    axes[1].set_ylim(0, counts.max() * 1.3)

    # C. Education
    edu    = df["education_level"].dropna().astype(int)
    cnts   = edu.value_counts().sort_index()
    labels = [EDUCATION_LABELS.get(lvl, str(lvl)) for lvl in cnts.index]
    bars = axes[2].barh(labels, cnts.values,
                        color=BASE_COLOR, edgecolor="white", alpha=0.85)
    for bar, cnt in zip(bars, cnts.values):
        axes[2].text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                     f"{cnt} ({100*cnt/n:.0f}%)", va="center", fontsize=8)
    axes[2].set(xlabel="Count", title="C.  Education Level")
    axes[2].set_xlim(0, cnts.max() * 1.4)

    # D. BMI
    bmi_vals = df["bmi"].dropna()
    axes[3].hist(bmi_vals, bins=10, color=PALETTE[1], edgecolor="white", alpha=0.85)
    for cutoff, lbl, clr in [(18.5, "Under", "#2E86AB"),
                              (25.0, "Over",  PALETTE[2]),
                              (30.0, "Obese", ALT_COLOR)]:
        axes[3].axvline(cutoff, color=clr, linewidth=1.5, linestyle=":", alpha=0.8)
        axes[3].text(cutoff + 0.2, axes[3].get_ylim()[1] * 0.95 or 0.95,
                     lbl, fontsize=7, color=clr, va="top")
    _add_mean_sd(axes[3], bmi_vals)
    axes[3].set(xlabel="BMI (kg/m²)", ylabel="Count", title="D.  BMI Distribution")

    # E–G. Substance frequencies
    _freq_bar(axes[4], df, "caffeine_freq", CAFFEINE_FREQ_LABELS,
              "Caffeine Frequency", "E.", BASE_COLOR)
    _freq_bar(axes[5], df, "alcohol_freq",  ALCOHOL_FREQ_LABELS,
              "Alcohol Frequency",  "F.", PALETTE[1])
    _freq_bar(axes[6], df, "cannabis_freq", CANNABIS_FREQ_LABELS,
              "Cannabis Frequency", "G.", PALETTE[2])

    # H. Recreational drugs
    drug_labels = [lb for _, lb in DRUG_COLS]
    drug_pcts   = [
        100 * (df[col].dropna() == 1).sum() / len(df[col].dropna())
        for col, _ in DRUG_COLS
    ]
    colors_d = [BASE_COLOR if p > 0 else "#CCCCCC" for p in drug_pcts]
    bars = axes[7].barh(drug_labels, drug_pcts,
                        color=colors_d, edgecolor="white", alpha=0.85)
    for bar, pct in zip(bars, drug_pcts):
        axes[7].text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                     f"{pct:.0f}%", va="center", fontsize=8)
    axes[7].set(xlabel="% ever used", title="H.  Recreational Drugs (lifetime)")
    axes[7].set_xlim(0, max(drug_pcts) * 1.4 if max(drug_pcts) > 0 else 20)

    # I. Cognitive enhancers & treatment
    ce_labels = [lb for _, lb in CE_TREATMENT_COLS]
    ce_pcts   = [
        100 * (df[col].dropna() == 1).sum() / len(df[col].dropna())
        for col, _ in CE_TREATMENT_COLS
    ]
    ce_names = {"Ritalin", "Modafinil", "Adderall"}
    colors_ce = [PALETTE[2] if lb in ce_names else PALETTE[1] for lb in ce_labels]
    bars = axes[8].barh(ce_labels, ce_pcts,
                        color=colors_ce, edgecolor="white", alpha=0.85)
    for bar, pct in zip(bars, ce_pcts):
        axes[8].text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                     f"{pct:.0f}%", va="center", fontsize=8)
    axes[8].set(xlabel="% participants", title="I.  Enhancers & Treatment")
    axes[8].set_xlim(0, max(ce_pcts) * 1.4 if max(ce_pcts) > 0 else 60)
    axes[8].legend(
        handles=[
            Patch(facecolor=PALETTE[2], label="Cognitive enhancers"),
            Patch(facecolor=PALETTE[1], label="Psychological treatment"),
        ],
        fontsize=7, loc="lower right",
    )

    for ax in axes:
        ax.set_title(ax.get_title(), fontweight="bold", loc="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"[EXPLORATORY] Demographics & Substance Use Summary\nN = {n}",
        fontsize=14, fontweight="bold", y=1.01,
    )
    save_figure(fig, os.path.join(EXPLORATORY_FIGURES_DIR, "demographics_overview"))
    plt.close(fig)
    print("  ✓ demographics_overview.png/.svg")

    # ── scales overview (box plots) ───────────────────────────────────────────
    n_sc = len(SCALE_COLS)
    fig_s, axes_s = plt.subplots(1, n_sc, figsize=(2 * n_sc, 3))
    for ax, (col, label) in zip(axes_s, SCALE_COLS):
        vals = df[col].dropna()
        ax.boxplot(
            vals, patch_artist=True, widths=0.5,
            boxprops=dict(facecolor=BASE_COLOR, alpha=0.7, linewidth=1.5),
            medianprops=dict(color=ALT_COLOR, linewidth=2.5),
            whiskerprops=dict(linewidth=1.5), capprops=dict(linewidth=1.5),
            flierprops=dict(marker="o", markersize=4, alpha=0.5,
                            markerfacecolor=ALT_COLOR),
        )
        ax.set_xticks([])
        ax.set_title(label, fontsize=9, fontweight="bold")
        ax.set_xlabel(f"M={vals.mean():.1f}\nSD={vals.std():.1f}", fontsize=7.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig_s.suptitle(
        f"[EXPLORATORY] Psychological Scale Distributions\nN = {n}",
        fontsize=12, fontweight="bold",
    )
    fig_s.subplots_adjust(top=0.82, wspace=0.45, bottom=0.15)
    save_figure(fig_s, os.path.join(EXPLORATORY_FIGURES_DIR, "scales_overview"))
    plt.close(fig_s)
    print("  ✓ scales_overview.png/.svg")


# ===== Step 4: Per-modulator forest plots =====

def create_forest_plots() -> None:
    """
    Generate stepped forest plots for each modulator from R GEE output CSVs.
    Reads: {EXPLORATORY_BASE_DIR}/{modulator}/all_coefficients.csv
           {EXPLORATORY_BASE_DIR}/{modulator}/model_comparison.csv
    """
    n_plotted = 0
    for mod in MODULATORS_CONFIG:
        mod_name  = mod["name"]
        mod_label = mod["label"]
        mod_dir   = os.path.join(EXPLORATORY_BASE_DIR, mod_name)
        fig_dir   = os.path.join(mod_dir, "figures")
        coef_path = os.path.join(mod_dir, "all_coefficients.csv")
        comp_path = os.path.join(mod_dir, "model_comparison.csv")

        if not os.path.exists(coef_path):
            print(f"  [skip] R output not found for {mod_name}")
            continue

        os.makedirs(fig_dir, exist_ok=True)

        results = pd.read_csv(coef_path)
        lrt     = pd.read_csv(comp_path) if os.path.exists(comp_path) else None

        formula_strings = {
            "M0_treatment":   "mental_state ~ treatment",
            "M1_additive":    f"mental_state ~ treatment + {mod_name}",
            "M2_interaction": f"mental_state ~ treatment × {mod_name}",
        }

        fig = create_stepped_forest_plot(
            results=results,
            title=f"[EXPLORATORY] Treatment × {mod_label}",
            lrt_results=lrt,
            formula_strings=formula_strings,
            effect_type_colors=LABEL_EFFECT_TYPE_COLORS,
        )
        if fig is not None:
            save_figure(fig, os.path.join(fig_dir, f"forest_{mod_name}_stepped"))
            plt.close(fig)
            print(f"  ✓ Forest plot: {mod_label}")
            n_plotted += 1
        else:
            print(f"  [skip] No plottable effects for {mod_label}")

    if n_plotted == 0:
        print("  No forest plots generated — run exploratory_modulators.R first.")


# ===== Step 5: Cross-modulator LRT heatmap =====

def _build_label_map() -> dict[str, str]:
    return {m["name"]: m["label"] for m in MODULATORS_CONFIG}


def _ordered_modulators(label_map: dict[str, str]) -> list[tuple[str, str, str]]:
    result = []
    for group_cfg in MODULATOR_GROUPS:
        for mod_name in group_cfg["modulators"]:
            result.append((mod_name, label_map.get(mod_name, mod_name),
                           group_cfg["group"]))
    return result


def plot_lrt_heatmap(out_dir: str) -> None:
    """
    Heatmap: rows = all modulators (grouped), columns = M1_vs_M0 / M2_vs_M1.
    Color = -log10(p); cells annotated with χ² and p; bold border = p < 0.05.
    """
    label_map = _build_label_map()
    mod_order = _ordered_modulators(label_map)

    # Load model_comparison.csv for each modulator
    records = []
    for mod_name, mod_label, group in mod_order:
        path = os.path.join(EXPLORATORY_BASE_DIR, mod_name, "model_comparison.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        df["modulator"] = mod_name
        df["group"]     = group
        records.append(df)

    if not records:
        print("  [skip] No model_comparison.csv found — run R first.")
        return

    df_comp = pd.concat(records, ignore_index=True)

    n_rows  = len(mod_order)
    n_cols  = len(COMPARISON_ORDER)
    neg_lp  = np.zeros((n_rows, n_cols))
    chi2_m  = np.zeros((n_rows, n_cols))
    p_m     = np.ones((n_rows, n_cols))

    for i, (mod_name, _, _) in enumerate(mod_order):
        for j, cmp in enumerate(COMPARISON_ORDER):
            row = df_comp[
                (df_comp["modulator"] == mod_name) &
                (df_comp["comparison"] == cmp)
            ]
            if not row.empty:
                p          = float(row["pvalue"].values[0])
                p_m[i, j]  = p
                chi2_m[i, j] = float(row["chi2"].values[0])
                neg_lp[i, j] = -np.log10(np.clip(p, 1e-10, 1.0))

    thresh = -np.log10(ALPHA)
    vmax   = max(float(neg_lp.max()), thresh + 0.5)
    norm   = Normalize(vmin=0, vmax=vmax)

    # Group divider positions
    dividers, prev_group = [], None
    for i, (_, _, group) in enumerate(mod_order):
        if prev_group is not None and group != prev_group:
            dividers.append(i - 0.5)
        prev_group = group

    row_labels = [lab for _, lab, _ in mod_order]
    col_labels = [COMPARISON_LABELS[c] for c in COMPARISON_ORDER]

    fig_h = max(5.0, 0.52 * n_rows + 2.5)
    fig, ax = plt.subplots(figsize=(3.5, fig_h * 0.75))
    im = ax.imshow(neg_lp, aspect="auto", cmap="YlOrRd", norm=norm)

    for i in range(n_rows):
        for j in range(n_cols):
            brightness = neg_lp[i, j] / vmax
            fc = "white" if brightness > 0.55 else "black"
            ax.text(j, i, f"χ²={chi2_m[i,j]:.1f}\np={p_m[i,j]:.3f}",
                    ha="center", va="center", fontsize=7.5, color=fc,
                    linespacing=1.4)
            if p_m[i, j] < ALPHA:
                ax.add_patch(plt.Rectangle(
                    (j - 0.49, i - 0.49), 0.98, 0.98,
                    linewidth=2.2, edgecolor="#222222",
                    facecolor="none", zorder=3,
                ))

    for div_y in dividers:
        ax.axhline(div_y, color="white", linewidth=3, zorder=2)

    trans = blended_transform_factory(ax.transAxes, ax.transData)
    groups_seen: dict[str, list[int]] = {}
    for i, (_, _, group) in enumerate(mod_order):
        groups_seen.setdefault(group, []).append(i)
    for group, indices in groups_seen.items():
        ax.text(1.02, (min(indices) + max(indices)) / 2, group,
                transform=trans, va="center", ha="left", fontsize=8.5,
                color=GROUP_COLORS.get(group, "grey"), fontweight="bold",
                rotation=90)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=9)

    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label(r"$-\log_{10}(p)$", fontsize=9)
    cbar.ax.axhline(thresh, color="black", linestyle="--", linewidth=1.2)
    cbar.ax.text(2.8, thresh, f" p={ALPHA}", va="center", fontsize=7.5,
                 transform=cbar.ax.transData)

    ax.set_title("Modulator model fit — Wald tests\n(bold border = p < 0.05)",
                 fontsize=10.5, pad=10)

    fig.subplots_adjust(right=0.72)
    save_figure(fig, os.path.join(out_dir, "lrt_heatmap"))
    plt.close(fig)
    print("  ✓ lrt_heatmap.png/.svg")


# ===== Steps 6–7: β-effect heatmaps =====

def _build_beta_matrix(model_name: str, effect_type_filter: str) -> tuple:
    """
    Load β estimates (and significance flags) for all modulators × mental states.

    Parameters
    ----------
    model_name : str
        One of ``M1_additive`` or ``M2_interaction``.
    effect_type_filter : str
        ``"moderator"`` for main effects, ``"interaction"`` for interaction effects.

    Returns
    -------
    beta_mat : np.ndarray, shape (n_mods, n_states)
    sig_mat  : np.ndarray[bool], shape (n_mods, n_states)
    mod_order : list of (mod_name, mod_label, group)
    """
    label_map = _build_label_map()
    mod_order = _ordered_modulators(label_map)

    n_mods   = len(mod_order)
    n_states = len(STATE_ORDER)
    beta_mat = np.zeros((n_mods, n_states))
    sig_mat  = np.zeros((n_mods, n_states), dtype=bool)

    for i, (mod_name, _, _) in enumerate(mod_order):
        path = os.path.join(EXPLORATORY_BASE_DIR, mod_name, "all_coefficients.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        df_filt = df[(df["model"] == model_name) & (df["effect_type"] == effect_type_filter)]
        for _, row in df_filt.iterrows():
            state = str(row.get("mental_state", "")).strip()
            if state not in STATE_ORDER:
                continue
            j = STATE_ORDER.index(state)
            beta_mat[i, j] = float(row["estimate"])
            sig_mat[i, j]  = bool(row.get("significant_corrected", False))

    return beta_mat, sig_mat, mod_order


def _plot_beta_heatmap(
    beta_mat: np.ndarray,
    sig_mat: np.ndarray,
    mod_order: list,
    title: str,
    filename: str,
    out_dir: str,
) -> None:
    """
    Plot a β-coefficient heatmap (modulators × mental states) with TwoSlopeNorm.

    Significant cells (FDR-corrected) are marked with ``*``.
    Modulator groups are delimited by white divider lines and labelled on the right.
    """
    n_rows  = len(mod_order)
    n_cols  = len(STATE_ORDER)

    abs_max = np.abs(beta_mat).max()
    if abs_max == 0:
        abs_max = 1.0
    norm = TwoSlopeNorm(vmin=-abs_max, vcenter=0, vmax=abs_max)

    # Group divider positions
    dividers, prev_group = [], None
    for i, (_, _, group) in enumerate(mod_order):
        if prev_group is not None and group != prev_group:
            dividers.append(i - 0.5)
        prev_group = group

    row_labels = [lab for _, lab, _ in mod_order]

    fig_h = max(5.0, 0.52 * n_rows + 2.5)
    fig, ax = plt.subplots(figsize=(4.5, fig_h * 0.75))
    im = ax.imshow(beta_mat, aspect="auto", cmap="RdBu_r", norm=norm)

    for i in range(n_rows):
        for j in range(n_cols):
            txt = "*" if sig_mat[i, j] else ""
            brightness = (beta_mat[i, j] + abs_max) / (2 * abs_max)
            fc = "white" if (brightness > 0.75 or brightness < 0.25) else "black"
            ax.text(j, i, f"{beta_mat[i, j]:+.2f}{txt}",
                    ha="center", va="center", fontsize=7.5, color=fc)

    for div_y in dividers:
        ax.axhline(div_y, color="white", linewidth=3, zorder=2)

    trans = blended_transform_factory(ax.transAxes, ax.transData)
    groups_seen: dict = {}
    for i, (_, _, group) in enumerate(mod_order):
        groups_seen.setdefault(group, []).append(i)
    for group, indices in groups_seen.items():
        ax.text(1.02, (min(indices) + max(indices)) / 2, group,
                transform=trans, va="center", ha="left", fontsize=8.5,
                color=GROUP_COLORS.get(group, "grey"), fontweight="bold",
                rotation=90)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(STATE_DISPLAY, fontsize=9)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=9)

    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("β estimate", fontsize=9)
    cbar.ax.axhline(0, color="black", linestyle="--", linewidth=1.0)

    ax.set_title(f"{title}\n(* = FDR-significant)", fontsize=10.5, pad=10)
    fig.subplots_adjust(right=0.72)
    save_figure(fig, os.path.join(out_dir, filename))
    plt.close(fig)
    print(f"  ✓ {filename}.png/.svg")


def plot_main_effects_heatmap(out_dir: str) -> None:
    """
    β-heatmap for modulator main effects (M1_additive, effect_type='moderator').
    Rows = modulators, columns = mental states.
    """
    beta_mat, sig_mat, mod_order = _build_beta_matrix("M1_additive", "moderator")
    if beta_mat.sum() == 0:
        print("  [skip] No M1 moderator coefficients found — run R first.")
        return
    _plot_beta_heatmap(
        beta_mat, sig_mat, mod_order,
        title="[EXPLORATORY] Modulator main effects on mental states\n(M1: mental_state ~ treatment + moderator)",
        filename="main_effects_heatmap",
        out_dir=out_dir,
    )


def plot_interaction_heatmap(out_dir: str) -> None:
    """
    β-heatmap for treatment × modulator interactions (M2_interaction, effect_type='interaction').
    Rows = modulators, columns = mental states.
    """
    beta_mat, sig_mat, mod_order = _build_beta_matrix("M2_interaction", "interaction")
    if beta_mat.sum() == 0:
        print("  [skip] No M2 interaction coefficients found — run R first.")
        return
    _plot_beta_heatmap(
        beta_mat, sig_mat, mod_order,
        title="[EXPLORATORY] Treatment × Modulator interactions on mental states\n(M2: mental_state ~ treatment × moderator)",
        filename="interaction_heatmap",
        out_dir=out_dir,
    )


# ===== Main =====

def main() -> None:
    os.makedirs(EXPLORATORY_BASE_DIR, exist_ok=True)
    os.makedirs(EXPLORATORY_FIGURES_DIR, exist_ok=True)

    print("=" * 70)
    print("[EXPLORATORY] MODULATOR PIPELINE")
    print("[NOTE] All findings are EXPLORATORY.\n")

    print("── Step 1: Export merged data ──────────────────────────────────────")
    export_all_modulator_data()

    print("\n── Step 2: Descriptive figures ─────────────────────────────────────")
    df_participants = _load_participants()
    create_descriptive_figures(df_participants)

    print(
        "\n── Step 3: Run R models (manual) ───────────────────────────────────\n"
        "   Rscript Analysis/05_behavioral/scripts/exploratory/"
        "exploratory_modulators.R"
    )

    print("\n── Step 4: Forest plots (from R output) ────────────────────────────")
    create_forest_plots()

    print("\n── Step 5: LRT heatmap ─────────────────────────────────────────────")
    plot_lrt_heatmap(EXPLORATORY_FIGURES_DIR)

    print("\n── Step 6: Main effects heatmap ────────────────────────────────────")
    plot_main_effects_heatmap(EXPLORATORY_FIGURES_DIR)

    print("\n── Step 7: Interaction effects heatmap ─────────────────────────────")
    plot_interaction_heatmap(EXPLORATORY_FIGURES_DIR)

    print(f"\n{'='*70}")
    print(f"Done → {EXPLORATORY_BASE_DIR}")


if __name__ == "__main__":
    main()
