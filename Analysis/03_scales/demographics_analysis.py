"""
Demographics Analysis — Wandering Mind Project
===============================================
Loads per-participant metadata from results/participants.tsv, filters to the
included sample (both sessions complete + EEG quality OK), computes descriptive
statistics, and produces publication-ready figures for the participants section
of the paper.

Outputs go to data/stats/demographics/:
  - demographics_table.csv         : descriptive stats per variable
  - questionnaires_table.csv       : M ± SD for all scales
  - demographics_report.txt        : printable summary for the Methods section
  - fig_age_gender.png             : age distribution by gender
  - fig_education.png              : education level distribution
  - fig_questionnaires.png         : multi-panel questionnaire score distributions
  - fig_substance_use.png          : substance use prevalence and frequency figure

Usage:
    conda run -n plots python Analysis/10_power_analysis/demographics_analysis.py
"""

# === Imports ===
from __future__ import annotations

import os
from pathlib import Path

import git
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# === Configuration ===
# All modifiable parameters live here
FIGURE_DPI = 300
FIGURE_FORMAT = "png"

# Questionnaire definitions for the multi-panel figure
QUESTIONNAIRES: list[dict] = [
    {"col": "BDI_total",           "label": "BDI-II",           "range": (0, 63)},
    {"col": "STAI_R",              "label": "STAI-T",           "range": (20, 80)},
    {"col": "TAS_total",           "label": "TAS-20",           "range": (20, 100)},
    {"col": "MWQ_mean",            "label": "MWQ",              "range": (1, 6)},
    {"col": "ADHD_total",          "label": "ADHD-RS",          "range": (0, 54)},
    {"col": "SRIS_reflection",     "label": "SRIS Reflection",  "range": (1, 6)},
    {"col": "SRIS_insight",        "label": "SRIS Insight",     "range": (1, 6)},
    {"col": "SSS_total",           "label": "SSS",              "range": None},
    {"col": "RCTQ_total",          "label": "RCTQ",             "range": None},
]

# Education level labels (ordinal → readable)
EDUCATION_LABELS: dict[int, str] = {
    1: "Primary",
    2: "Secondary",
    3: "University\n(incomplete)",
    4: "University\n(complete)",
    5: "Postgrad\n(incomplete)",
    6: "Postgrad\n(complete)",
}

GENDER_MAP: dict[str, str] = {
    "Masculino":   "Male",
    "Femenino":    "Female",
    "No binarie":  "Non-binary",
}

# Visual style
PALETTE_GENDER = {"Male": "#4C72B0", "Female": "#DD8452", "Non-binary": "#55A868"}
STYLE = "whitegrid"
FONT_SIZE = 11

# === Setup ===
project_root = git.Repo(".", search_parent_directories=True).working_tree_dir
data_path = Path(project_root) / "results" / "participants.tsv"
out_dir = Path(project_root) / "data" / "stats" / "demographics"
out_dir.mkdir(parents=True, exist_ok=True)

sns.set_style(STYLE)
plt.rcParams.update({"font.size": FONT_SIZE, "axes.titlesize": FONT_SIZE + 1})


# === Helper Functions ===

def load_included_participants(path: Path) -> pd.DataFrame:
    """
    Load participants.tsv and filter to the final included sample.

    Inclusion criteria:
      - both_sessions_complete == True
      - eeg_power_ok == True

    Parameters
    ----------
    path : Path
        Path to participants.tsv (tab-separated, BIDS-like).

    Returns
    -------
    pd.DataFrame
        One row per included participant with all metadata columns.
    """
    df = pd.read_csv(path, sep="\t")

    # Columns may arrive as native bool or as strings; normalise to bool
    for col in ("both_sessions_complete", "eeg_power_ok", "session_A_complete", "session_B_complete"):
        if df[col].dtype == object:
            df[col] = df[col].map({"True": True, "False": False})
        df[col] = df[col].astype(bool)

    included = df[df["both_sessions_complete"] & df["eeg_power_ok"]].copy()
    included["gender_en"] = included["gender"].map(GENDER_MAP)
    return included


def describe_continuous(series: pd.Series, decimals: int = 2) -> dict:
    """Return M, SD, median, min, max for a continuous variable."""
    return {
        "n":      int(series.notna().sum()),
        "mean":   round(float(series.mean()), decimals),
        "sd":     round(float(series.std()), decimals),
        "median": round(float(series.median()), decimals),
        "min":    round(float(series.min()), decimals),
        "max":    round(float(series.max()), decimals),
    }


def build_demographics_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compile a descriptive statistics table for age, BMI, inter-session days,
    gender, education, and dominant hand.

    Parameters
    ----------
    df : pd.DataFrame
        Included participants dataframe.

    Returns
    -------
    pd.DataFrame
        Table with variable, statistic, and value columns.
    """
    rows = []

    # Continuous variables
    for col, label in [("age", "Age (years)"), ("bmi", "BMI (kg/m²)"),
                       ("inter_session_days", "Inter-session interval (days)")]:
        stats = describe_continuous(df[col])
        rows.append({
            "variable": label,
            "n": stats["n"],
            "M (SD)": f"{stats['mean']} ({stats['sd']})",
            "Mdn": stats["median"],
            "range": f"{stats['min']}–{stats['max']}",
            "n (%)": "",
        })

    # Categorical: gender
    for val, label in GENDER_MAP.items():
        n = int((df["gender"] == val).sum())
        pct = 100 * n / len(df)
        rows.append({
            "variable": f"Gender — {label}",
            "n": "",
            "M (SD)": "",
            "range": "",
            "n (%)": f"{n} ({pct:.1f}%)",
        })

    # Categorical: education level
    for level in sorted(EDUCATION_LABELS):
        n = int((df["education_level"] == level).sum())
        pct = 100 * n / len(df)
        rows.append({
            "variable": f"Education — {EDUCATION_LABELS[level].replace(chr(10), ' ')}",
            "n": "",
            "M (SD)": "",
            "range": "",
            "n (%)": f"{n} ({pct:.1f}%)",
        })

    # Categorical: dominant hand
    for hand in ("right", "left"):
        n = int((df["dominant_hand"] == hand).sum())
        pct = 100 * n / len(df)
        rows.append({
            "variable": f"Dominant hand — {hand.capitalize()}",
            "n": "",
            "M (SD)": "",
            "range": "",
            "n (%)": f"{n} ({pct:.1f}%)",
        })

    return pd.DataFrame(rows)


def build_questionnaires_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute M ± SD and range for all psychometric scales.

    Parameters
    ----------
    df : pd.DataFrame
        Included participants dataframe.

    Returns
    -------
    pd.DataFrame
        One row per questionnaire subscale.
    """
    rows = []
    for q in QUESTIONNAIRES:
        col = q["col"]
        series = df[col].dropna()
        rows.append({
            "scale": q["label"],
            "n": len(series),
            "M": round(float(series.mean()), 2),
            "SD": round(float(series.std()), 2),
            "min": round(float(series.min()), 2),
            "max": round(float(series.max()), 2),
            "M (SD)": f"{series.mean():.2f} ({series.std():.2f})",
            "range": f"{series.min():.1f}–{series.max():.1f}",
        })
    return pd.DataFrame(rows)


def build_text_report(df: pd.DataFrame, dem_table: pd.DataFrame,
                      q_table: pd.DataFrame) -> str:
    """
    Build a formatted plain-text report suitable for the Methods section.

    Parameters
    ----------
    df : pd.DataFrame
        Included participants dataframe.
    dem_table : pd.DataFrame
        Output of build_demographics_table.
    q_table : pd.DataFrame
        Output of build_questionnaires_table.

    Returns
    -------
    str
        Multi-line report string.
    """
    n = len(df)
    age = describe_continuous(df["age"])
    bmi = describe_continuous(df["bmi"])
    isd = describe_continuous(df["inter_session_days"])

    gender_counts = df["gender_en"].value_counts()
    hand_counts = df["dominant_hand"].value_counts()

    edu_mode = int(df["education_level"].mode()[0])
    edu_label = EDUCATION_LABELS[edu_mode].replace("\n", " ")

    lines = [
        "=" * 70,
        "DEMOGRAPHICS REPORT — Wandering Mind Project",
        "=" * 70,
        "",
        f"Final included sample: N = {n}",
        "",
        "--- Demographic characteristics ---",
        f"  Age:             M = {age['mean']} yr, SD = {age['sd']}, "
        f"Mdn = {age['median']}, range {age['min']}–{age['max']}",
        f"  BMI:             M = {bmi['mean']} kg/m², SD = {bmi['sd']}, "
        f"Mdn = {bmi['median']}, range {bmi['min']}–{bmi['max']}",
        f"  Inter-session:   M = {isd['mean']} days, SD = {isd['sd']}, "
        f"Mdn = {isd['median']}, range {isd['min']}–{isd['max']}",
        "",
        "  Gender:",
    ]
    for g, count in gender_counts.items():
        lines.append(f"    {g}: {count} ({100*count/n:.1f}%)")

    lines += [
        "",
        "  Education (most common):",
        f"    Mode: {edu_label}",
    ]
    for level in sorted(EDUCATION_LABELS):
        count = int((df["education_level"] == level).sum())
        if count > 0:
            lines.append(
                f"    [{level}] {EDUCATION_LABELS[level].replace(chr(10), ' ')}: "
                f"{count} ({100*count/n:.1f}%)"
            )

    lines += [
        "",
        "  Dominant hand:",
    ]
    for hand, count in hand_counts.items():
        lines.append(f"    {hand.capitalize()}: {count} ({100*count/n:.1f}%)")

    lines += [
        "",
        "--- Psychometric scales ---",
        f"  {'Scale':<20} {'M':>7} {'SD':>7} {'Range'}",
        "  " + "-" * 46,
    ]
    for _, row in q_table.iterrows():
        lines.append(
            f"  {row['scale']:<20} {row['M']:>7.2f} {row['SD']:>7.2f} "
            f"  {row['range']}"
        )

    lines += ["", "=" * 70]
    return "\n".join(lines)


# === Figure Functions ===

def plot_age_gender(df: pd.DataFrame, out_path: Path) -> None:
    """
    Histogram of age distribution colored by gender, with a KDE overlay per group.

    Parameters
    ----------
    df : pd.DataFrame
        Included participants.
    out_path : Path
        Output file path.
    """
    fig, ax = plt.subplots(figsize=(6, 4))

    genders = [g for g in PALETTE_GENDER if g in df["gender_en"].unique()]
    bin_edges = np.arange(df["age"].min() - 0.5, df["age"].max() + 1.5, 1)

    for gender in genders:
        subset = df[df["gender_en"] == gender]["age"].dropna()
        color = PALETTE_GENDER[gender]
        ax.hist(subset, bins=bin_edges, color=color, alpha=0.55,
                label=f"{gender} (n={len(subset)})", edgecolor="white", linewidth=0.4)
        # KDE overlay
        kde_x = np.linspace(df["age"].min() - 2, df["age"].max() + 2, 200)
        from scipy.stats import gaussian_kde  # local import — in base env
        kde = gaussian_kde(subset, bw_method="silverman")
        # Scale KDE to histogram counts
        scale = len(subset) * (bin_edges[1] - bin_edges[0])
        ax.plot(kde_x, kde(kde_x) * scale, color=color, linewidth=2)

    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Count")
    ax.set_title("Age Distribution by Gender")
    ax.legend(frameon=False)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, format=FIGURE_FORMAT)
    plt.close(fig)


def plot_education(df: pd.DataFrame, out_path: Path) -> None:
    """
    Horizontal bar chart of education level distribution.

    Parameters
    ----------
    df : pd.DataFrame
        Included participants.
    out_path : Path
        Output file path.
    """
    counts = df["education_level"].value_counts().sort_index()
    labels = [EDUCATION_LABELS.get(int(k), str(k)) for k in counts.index]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.barh(labels, counts.values, color=sns.color_palette("muted", len(counts)),
                   edgecolor="white")

    # Annotate counts
    for bar, count in zip(bars, counts.values):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                str(count), va="center", ha="left", fontsize=FONT_SIZE - 1)

    ax.set_xlabel("Number of participants")
    ax.set_title("Education Level Distribution")
    ax.set_xlim(0, counts.max() + 2)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, format=FIGURE_FORMAT)
    plt.close(fig)


def plot_questionnaires(df: pd.DataFrame, out_path: Path) -> None:
    """
    3×3 grid of violin + strip plots for each psychometric scale.

    Parameters
    ----------
    df : pd.DataFrame
        Included participants.
    out_path : Path
        Output file path.
    """
    n_cols = 3
    n_rows = int(np.ceil(len(QUESTIONNAIRES) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, n_rows * 2.8))
    axes = axes.flatten()

    for i, q in enumerate(QUESTIONNAIRES):
        ax = axes[i]
        data = df[q["col"]].dropna()

        # Violin
        parts = ax.violinplot(data, positions=[0], showmedians=True, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor("#4C72B0")
            pc.set_alpha(0.45)
        parts["cmedians"].set_color("#4C72B0")
        parts["cmedians"].set_linewidth(2)

        # Strip
        jitter = np.random.default_rng(42).uniform(-0.08, 0.08, size=len(data))
        ax.scatter(jitter, data, color="#4C72B0", alpha=0.6, s=18, zorder=3)

        # Reference range ticks
        if q["range"] is not None:
            ax.axhline(q["range"][0], color="gray", linestyle="--", linewidth=0.6, alpha=0.5)
            ax.axhline(q["range"][1], color="gray", linestyle="--", linewidth=0.6, alpha=0.5)

        ax.set_title(q["label"], fontsize=FONT_SIZE)
        ax.set_xticks([])
        ax.set_ylabel("Score", fontsize=FONT_SIZE - 2)

        # Annotate M ± SD
        ax.text(0.97, 0.04, f"M={data.mean():.1f}\nSD={data.std():.1f}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FONT_SIZE - 3, color="#333333")

        sns.despine(ax=ax, bottom=True)

    # Hide unused panels
    for ax in axes[len(QUESTIONNAIRES):]:
        ax.set_visible(False)

    fig.suptitle("Psychometric Scale Score Distributions", y=1.01, fontsize=FONT_SIZE + 2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, format=FIGURE_FORMAT, bbox_inches="tight")
    plt.close(fig)


# === Substance use configuration ===

# Ordinal frequency scale shared by alcohol and cannabis (0=Never … 7=>Daily)
FREQ_LABELS_AC: dict[int, str] = {
    0: "Never",
    1: "1×/month",
    2: "2×/month",
    3: "1–2×/week",
    4: "3–4×/week",
    5: "5–6×/week",
    6: "Daily",
    7: ">Daily",
}
# Caffeine starts at 1 (everyone uses it)
FREQ_LABELS_CAF: dict[int, str] = {k: v for k, v in FREQ_LABELS_AC.items() if k >= 1}

# Illicit substances: column → display label
ILLICIT_SUBSTANCES: dict[str, str] = {
    "substance_ecstasy":     "Ecstasy/MDMA",
    "substance_lsd":         "LSD",
    "substance_mushrooms":   "Psilocybin",
    "substance_ketamine":    "Ketamine",
    "substance_cocaine":     "Cocaine",
    "substance_amphetamines":"Amphetamines",
    "substance_heroin":      "Heroin",
}

COGNITIVE_ENHANCERS: dict[str, str] = {
    "ce_ritalin":   "Methylphenidate\n(non-Rx)",
    "ce_modafinil": "Modafinil\n(non-Rx)",
    "ce_adderall":  "Adderall\n(non-Rx)",
}

FREQ_COLOR_CAF = "#6B4226"   # coffee brown
FREQ_COLOR_ALC = "#C0392B"   # wine red
FREQ_COLOR_CAN = "#27AE60"   # cannabis green
ILLICIT_COLOR  = "#8E44AD"   # purple
CE_COLOR       = "#2980B9"   # blue


def plot_substance_use(df: pd.DataFrame, out_path: Path) -> None:
    """
    Five-panel figure summarising substance use in the included sample:

      A — Caffeine consumption frequency (ordinal bar, detailed)
      B — Alcohol consumption frequency (ordinal bar)
      C — Cannabis consumption frequency (ordinal bar)
      D — Lifetime prevalence of illicit substances (lollipop)
      E — Stimulant/cognitive enhancer exposure detail (annotated table panel)

    Parameters
    ----------
    df : pd.DataFrame
        Included participants dataframe.
    out_path : Path
        Output file path.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch

    n_total = len(df)
    # Use only participants with questionnaire data
    n_q = df["caffeine_freq"].notna().sum()

    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[1, 1.15],
        hspace=0.52, wspace=0.40,
    )
    ax_caf = fig.add_subplot(gs[0, 0])
    ax_alc = fig.add_subplot(gs[0, 1])
    ax_can = fig.add_subplot(gs[0, 2])
    ax_ill = fig.add_subplot(gs[1, :2])   # left 2/3 of bottom row
    ax_stim = fig.add_subplot(gs[1, 2])   # right 1/3: stimulant detail

    # ── helper: frequency bar ────────────────────────────────────────────────

    def _freq_bar(ax: plt.Axes, col: str, labels: dict, color: str,
                  title: str) -> None:
        counts = df[col].value_counts().reindex(labels.keys(), fill_value=0)
        vals    = [int(counts.get(k, 0)) for k in labels]
        ylabels = list(labels.values())

        nonzero = [i for i, v in enumerate(vals) if v > 0]
        if nonzero:
            lo, hi = nonzero[0], nonzero[-1] + 1
            vals    = vals[lo:hi]
            ylabels = ylabels[lo:hi]

        bars = ax.barh(ylabels, vals, color=color, alpha=0.75, edgecolor="white")
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
                        f"{v}  ({100*v/n_q:.0f}%)",
                        va="center", ha="left", fontsize=8, color="#333333")
        ax.set_xlabel("N participants", fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
        ax.set_xlim(0, max(vals) + 9)
        sns.despine(ax=ax)

    # ── Panels A–C ──────────────────────────────────────────────────────────
    _freq_bar(ax_caf, "caffeine_freq", FREQ_LABELS_CAF, FREQ_COLOR_CAF,
              "A  Caffeine")
    _freq_bar(ax_alc, "alcohol_freq",  FREQ_LABELS_AC,  FREQ_COLOR_ALC,
              "B  Alcohol")
    _freq_bar(ax_can, "cannabis_freq", FREQ_LABELS_AC,  FREQ_COLOR_CAN,
              "C  Cannabis")

    # ── Panel D: illicit substances lollipop ────────────────────────────────
    labels_d, ns_d, pcts_d = [], [], []
    for col, label in ILLICIT_SUBSTANCES.items():
        n = int(df[col].fillna(0).sum())
        labels_d.append(label)
        ns_d.append(n)
        pcts_d.append(100 * n / n_total)

    # Sort descending
    order = sorted(range(len(pcts_d)), key=lambda i: pcts_d[i], reverse=True)
    labels_d = [labels_d[i] for i in order]
    ns_d     = [ns_d[i]     for i in order]
    pcts_d   = [pcts_d[i]   for i in order]

    y_pos = np.arange(len(labels_d))
    ax_ill.hlines(y_pos, 0, pcts_d, colors=ILLICIT_COLOR, linewidth=2, alpha=0.55)
    ax_ill.scatter(pcts_d, y_pos, color=ILLICIT_COLOR, s=80, zorder=4)

    for y, pct, n in zip(y_pos, pcts_d, ns_d):
        ax_ill.text(pct + 0.5, y, f"n = {n}  ({pct:.1f}%)",
                    va="center", ha="left", fontsize=9)

    ax_ill.set_yticks(y_pos)
    ax_ill.set_yticklabels(labels_d, fontsize=9)
    ax_ill.set_xlabel("Lifetime prevalence (%)", fontsize=9)
    ax_ill.set_xlim(0, max(pcts_d) + 14)
    ax_ill.set_title("D  Lifetime illicit substance use", fontsize=10,
                     fontweight="bold", pad=6)
    ax_ill.axvline(0, color="gray", linewidth=0.5)

    # Footnote about stimulants in the illicit panel
    ax_ill.text(0.01, -0.18,
                "* Cocaine and amphetamines both reported by the same participant (n = 1).",
                transform=ax_ill.transAxes, fontsize=8, color="#555555",
                style="italic", va="top")
    sns.despine(ax=ax_ill)

    # ── Panel E: stimulant / CE detail ──────────────────────────────────────
    ax_stim.set_axis_off()

    title_y = 0.97
    ax_stim.text(0.05, title_y, "E  Stimulant & nootropic exposure",
                 transform=ax_stim.transAxes, fontsize=10, fontweight="bold",
                 va="top")

    # Build the detail text block
    daily_caf   = int((df["caffeine_freq"] >= 6).sum())
    supradaily  = int((df["caffeine_freq"] == 7).sum())
    any_caf     = int((df["caffeine_freq"] >= 1).sum())

    # CE
    ce_cols = ["ce_ritalin", "ce_modafinil", "ce_adderall"]
    ce_users = df[(df[ce_cols].fillna(0) == 1).any(axis=1)]
    n_ce     = len(ce_users)

    # Stimulants (illicit)
    n_stim = int(((df["substance_cocaine"].fillna(0) == 1) |
                  (df["substance_amphetamines"].fillna(0) == 1)).sum())

    ce_freq_labels = {
        1: "1×/year", 2: "1×/6 months", 3: "1×/2 months",
        4: "1×/month", 5: "1×/2 weeks", 6: "1×/week",
        7: ">1×/week", 8: "Daily",
    }

    lines = [
        ("CAFFEINE (stimulant)", True),
        (f"  100%  consume caffeine  (n = {any_caf})", False),
        (f"  {100*daily_caf/n_q:.0f}%  daily or more  (n = {daily_caf})", False),
        (f"  {100*supradaily/n_q:.0f}%  >daily (mate/coffee)  (n = {supradaily})", False),
        ("", False),
        ("NON-Rx COGNITIVE ENHANCERS", True),
    ]

    if n_ce == 0:
        lines.append(("  None reported", False))
    else:
        for _, row in ce_users.iterrows():
            freq_val = row["ce_freq"]
            freq_str = ce_freq_labels.get(int(freq_val), "unknown") if pd.notna(freq_val) else "unknown"
            used = []
            if row["ce_ritalin"] == 1:  used.append("Methylphenidate")
            if row["ce_modafinil"] == 1: used.append("Modafinil")
            if row["ce_adderall"] == 1:  used.append("Adderall")
            lines.append((f"  {row['participant_id']}: {', '.join(used)}", False))
            lines.append((f"    Frequency: {freq_str}", False))

    lines += [
        ("", False),
        ("ILLICIT STIMULANTS", True),
    ]

    if n_stim == 0:
        lines.append(("  None reported", False))
    else:
        stim_users = df[(df["substance_cocaine"].fillna(0) == 1) |
                        (df["substance_amphetamines"].fillna(0) == 1)]
        for _, row in stim_users.iterrows():
            used = []
            if row["substance_cocaine"] == 1:      used.append("Cocaine")
            if row["substance_amphetamines"] == 1: used.append("Amphetamines")
            lines.append((f"  {row['participant_id']}: {', '.join(used)}", False))
            lines.append(("    Frequency: not assessed", False))

    lines += [
        ("", False),
        ("⚠  DATA FLAG", True),
        ("  substance_other_freq: 9 participants", False),
        ("  have a frequency value but", False),
        ("  substance_other = NaN. Verify.", False),
    ]

    y_text = title_y - 0.09
    for text, bold in lines:
        weight = "bold" if bold else "normal"
        color  = "#1a1a2e" if bold else "#333333"
        ax_stim.text(0.05, y_text, text,
                     transform=ax_stim.transAxes,
                     fontsize=8.5, fontweight=weight, color=color,
                     va="top", fontfamily="monospace")
        y_text -= 0.072

    # Light box around the panel
    rect = FancyBboxPatch((0.01, 0.01), 0.97, 0.92,
                          boxstyle="round,pad=0.01",
                          linewidth=0.8, edgecolor="#aaaaaa",
                          facecolor="#f9f9f9",
                          transform=ax_stim.transAxes, zorder=0)
    ax_stim.add_patch(rect)

    fig.suptitle(
        f"Substance Use — Final Sample (N = {n_total}; questionnaire n = {n_q})",
        fontsize=12, fontweight="bold", y=1.01,
    )
    fig.savefig(out_path, dpi=FIGURE_DPI, format=FIGURE_FORMAT, bbox_inches="tight")
    plt.close(fig)


def build_substance_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a summary table of substance use variables for the paper.

    Parameters
    ----------
    df : pd.DataFrame
        Included participants dataframe.

    Returns
    -------
    pd.DataFrame
        Rows: caffeine/alcohol/cannabis frequency medians, illicit/CE prevalences.
    """
    n = len(df)
    rows = []

    caf_labels_rev = {v: k for k, v in FREQ_LABELS_CAF.items()}
    ac_labels_rev  = {v: k for k, v in FREQ_LABELS_AC.items()}

    # Frequency substances — report median category
    for col, label, label_map in [
        ("caffeine_freq", "Caffeine", FREQ_LABELS_CAF),
        ("alcohol_freq",  "Alcohol",  FREQ_LABELS_AC),
        ("cannabis_freq", "Cannabis", FREQ_LABELS_AC),
    ]:
        mdn = df[col].median()
        mdn_label = label_map.get(int(mdn), str(mdn))
        pct_never = 100 * (df[col] == 0).sum() / n
        rows.append({
            "variable": label,
            "type": "frequency",
            "median_category": mdn_label,
            "n_never (%)": f"{int((df[col]==0).sum())} ({pct_never:.1f}%)",
            "n_any (%)": f"{int((df[col]>0).sum())} ({100*(df[col]>0).sum()/n:.1f}%)",
        })

    # Illicit substances
    for col, label in ILLICIT_SUBSTANCES.items():
        n_yes = int(df[col].fillna(0).sum())
        rows.append({
            "variable": label,
            "type": "lifetime prevalence",
            "median_category": "—",
            "n_never (%)": f"{n - n_yes} ({100*(n-n_yes)/n:.1f}%)",
            "n_any (%)": f"{n_yes} ({100*n_yes/n:.1f}%)",
        })

    # Cognitive enhancers
    for col, label in COGNITIVE_ENHANCERS.items():
        n_yes = int(df[col].fillna(0).sum())
        rows.append({
            "variable": label.replace("\n", " "),
            "type": "lifetime prevalence (non-Rx)",
            "median_category": "—",
            "n_never (%)": f"{n - n_yes} ({100*(n-n_yes)/n:.1f}%)",
            "n_any (%)": f"{n_yes} ({100*n_yes/n:.1f}%)",
        })

    return pd.DataFrame(rows)


# === Main ===

def main() -> None:
    """Run full demographics analysis pipeline."""
    print("Loading participant data...")
    df = load_included_participants(data_path)
    print(f"  Included sample: N = {len(df)}")

    print("Building descriptive tables...")
    dem_table = build_demographics_table(df)
    q_table = build_questionnaires_table(df)

    dem_table.to_csv(out_dir / "demographics_table.csv", index=False)
    q_table.to_csv(out_dir / "questionnaires_table.csv", index=False)

    report = build_text_report(df, dem_table, q_table)
    (out_dir / "demographics_report.txt").write_text(report)
    print(report)

    print("\nGenerating figures...")
    plot_age_gender(df, out_dir / f"fig_age_gender.{FIGURE_FORMAT}")
    print(f"  Saved fig_age_gender.{FIGURE_FORMAT}")

    plot_education(df, out_dir / f"fig_education.{FIGURE_FORMAT}")
    print(f"  Saved fig_education.{FIGURE_FORMAT}")

    plot_questionnaires(df, out_dir / f"fig_questionnaires.{FIGURE_FORMAT}")
    print(f"  Saved fig_questionnaires.{FIGURE_FORMAT}")

    plot_substance_use(df, out_dir / f"fig_substance_use.{FIGURE_FORMAT}")
    print(f"  Saved fig_substance_use.{FIGURE_FORMAT}")

    sub_table = build_substance_table(df)
    sub_table.to_csv(out_dir / "substance_use_table.csv", index=False)
    print("  Saved substance_use_table.csv")

    print(f"\nAll outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
