#!/usr/bin/env python3
"""
02 — Peripheral Signal-Level Illustrative Plots
===============================================

Generates pre-probe trajectory plots (last 12 s before each thought probe)
for the continuous physiological channels (ECG, EDA, RSP), broken down by
treatment, by mental state, and by their interaction.

Mirrors the aesthetic guidelines used by the pupil and EEG markers
pipelines (white background, NPG mental-state palette, project treatment
palette, hidden top/right spines, mean ± SEM bands, optional display-only
Gaussian smoothing).

Performance
-----------
``features_timeseries.csv`` has all probes on the *same* time grid (3000
samples spanning [-12, 0] s).  We exploit that to reshape the raw
columns into ``(n_epochs, n_samples)`` matrices once and then average by
group via pure NumPy — avoiding any per-epoch ``groupby`` iteration.

Usage
-----
    conda activate peripherals    # or 'plots'
    python Analysis/07_peripheral/stats/02_peripheral_signal_plots.py
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import gaussian_filter1d

# Aesthetic defaults — match the pupil signal-plot styling.
plt.rcParams.update({
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.2,
    "font.size":         11,
    "axes.labelsize":    12,
    "axes.titlesize":    13,
    "legend.fontsize":   9,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "lines.linewidth":   2.0,
})

# === PROJECT ROOT ============================================================
_STATS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT: Path = _STATS_DIR.parents[2]

# === CONFIGURATION ===========================================================
_CFG_PATH = _STATS_DIR / "config.yaml"
with open(_CFG_PATH) as _f:
    _CFG = yaml.safe_load(_f)

TS_CSV:         Path = PROJECT_ROOT / _CFG["project"]["timeseries_csv"]
TREATMENT_FILE: Path = PROJECT_ROOT / _CFG["project"]["treatment_file"]
VALIDATION_LOG: Path = PROJECT_ROOT / _CFG["project"]["validation_log"]
OUT_DIR:        Path = PROJECT_ROOT / _CFG["output"]["signal_plots"]["figures"]

KEY_MENTAL_STATES:    List[str] = _CFG["key_mental_states"]
PROBE_RESPONSE_ORDER: List[str] = _CFG["probe_response_order"]

SP_CFG = _CFG["signal_plots"]
TMIN_S:        float = SP_CFG["preprobe"]["tmin_s"]
TMAX_S:        float = SP_CFG["preprobe"]["tmax_s"]
N_POINTS:      int   = SP_CFG["preprobe"]["n_points"]
COVERAGE_MIN:  float = SP_CFG["preprobe"]["coverage_min"]
SMOOTH_SIGMA:  float = SP_CFG["preprobe"]["display_smooth_sigma_s"]

CHANNELS:        Dict[str, Dict[str, str]] = SP_CFG["channels"]
STATE_PALETTE:   Dict[str, str] = SP_CFG["mental_state_colors"]
TREAT_PALETTE:   Dict[str, str] = SP_CFG["treatment_palette"]

VIS_CFG = _CFG["visualization"]
DPI: int = VIS_CFG["dpi"]
FIGURE_FORMATS: List[str] = VIS_CFG["figure_format"]

# Modality membership per channel (used for QA filtering).
ALL_CHANNELS: List[Tuple[str, str, str]] = [
    (ch, label, modality)
    for modality, channels in CHANNELS.items()
    for ch, label in channels.items()
]


# === HELPERS =================================================================

def load_treatment(path: Path) -> pd.DataFrame:
    """Long-format (ID, session, treatment) loaded from blinding.csv."""
    raw = pd.read_csv(path)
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


def load_qa_table(path: Path) -> pd.DataFrame:
    """Per-(subject, session, task, modality) QA verdicts from validation_log.json."""
    if not path.exists():
        return pd.DataFrame(columns=["ID", "session", "task", "modality", "category"])
    with open(path, "r", encoding="utf-8") as fh:
        log = json.load(fh)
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


def smooth_for_display(curve: np.ndarray, dt: float) -> np.ndarray:
    """Apply a Gaussian filter (sigma in seconds) for display only."""
    if SMOOTH_SIGMA is None or SMOOTH_SIGMA <= 0:
        return curve
    sigma_samples = SMOOTH_SIGMA / dt
    if sigma_samples <= 0:
        return curve
    out = curve.copy()
    finite = np.isfinite(out)
    if finite.sum() < 3:
        return out
    out[finite] = gaussian_filter1d(out[finite], sigma=sigma_samples, mode="nearest")
    return out


def save_fig(fig, path_no_ext: str) -> None:
    """Save a figure in every configured format."""
    os.makedirs(os.path.dirname(path_no_ext), exist_ok=True)
    for ext in FIGURE_FORMATS:
        fig.savefig(f"{path_no_ext}.{ext}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# === EPOCH MATRIX BUILD (vectorised) =========================================

def build_epoch_arrays(
    df: pd.DataFrame,
    channels: List[str],
    n_samples_per_epoch: int,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Reshape long-format timeseries into per-channel matrices.

    Assumes (and asserts) that every epoch has exactly the same number of
    samples on the same time grid — true for ``features_timeseries.csv``
    in this project.

    Returns
    -------
    meta : pd.DataFrame
        One row per epoch with columns ``ID``, ``session``, ``task``,
        ``probe_id``, ``probe_response``, ``treatment`` (NaN-tolerant).
    arrays : dict[str, np.ndarray]
        ``arrays[ch]`` is a ``(n_epochs, n_samples_per_epoch)`` array.
    """
    df = df.sort_values(
        ["ID", "session", "task", "probe_id", "time_rel"],
        kind="stable",
    ).reset_index(drop=True)

    n_total = len(df)
    n_epochs = n_total // n_samples_per_epoch
    assert n_total == n_epochs * n_samples_per_epoch, (
        f"Sample count {n_total} not a multiple of {n_samples_per_epoch}."
    )

    # First row per epoch -> metadata
    first_idx = np.arange(n_epochs) * n_samples_per_epoch
    meta_cols = ["ID", "session", "task", "probe_id",
                 "probe_response", "treatment"]
    meta = df.loc[first_idx, meta_cols].reset_index(drop=True)

    arrays = {
        ch: df[ch].to_numpy(dtype=float).reshape(n_epochs, n_samples_per_epoch)
        for ch in channels if ch in df.columns
    }
    return meta, arrays


def downsample_matrix(mat: np.ndarray, n_points: int) -> np.ndarray:
    """Down-sample a (n_epochs, n_samples) matrix to ``n_points`` along axis 1."""
    n_samples = mat.shape[1]
    if n_points >= n_samples:
        return mat
    idx = np.linspace(0, n_samples - 1, n_points).round().astype(int)
    return mat[:, idx]


def per_subject_zscore(mat: np.ndarray, subject_codes: np.ndarray) -> np.ndarray:
    """Z-score each row using stats from all rows belonging to the same subject."""
    out = mat.astype(float, copy=True)
    for sid in np.unique(subject_codes):
        m = subject_codes == sid
        block = out[m]
        finite = np.isfinite(block)
        if finite.sum() < 10:
            out[m] = np.nan
            continue
        mu = np.nanmean(block)
        sd = np.nanstd(block)
        if sd <= 0 or not np.isfinite(sd):
            out[m] = np.nan
            continue
        out[m] = (block - mu) / sd
    return out


def coverage_mask(mat: np.ndarray, min_frac: float) -> np.ndarray:
    """Boolean mask of epochs whose finite-sample fraction reaches ``min_frac``."""
    frac = np.mean(np.isfinite(mat), axis=1)
    return frac >= min_frac


# === PLOTTING ================================================================

def plot_grouped_traces(
    grid: np.ndarray,
    mat: np.ndarray,
    group_codes: np.ndarray,
    group_levels: List[str],
    palette: Dict[str, str],
    label: str,
    title: str,
    save_path: str,
) -> None:
    """Plot grand-average ± SEM per ``group_levels`` level."""
    if mat.size == 0:
        print(f"   [SKIP] {title} — no epochs.")
        return

    dt = (grid[-1] - grid[0]) / (len(grid) - 1) if len(grid) > 1 else 1.0
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    plotted_any = False

    for level in group_levels:
        mask = group_codes == level
        if mask.sum() < 2:
            continue
        block = mat[mask]
        mean = np.nanmean(block, axis=0)
        n_finite = np.sum(np.isfinite(block), axis=0)
        sd = np.nanstd(block, axis=0, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            se = np.where(n_finite > 1, sd / np.sqrt(n_finite), np.nan)

        col = palette.get(level, "#888888")
        n = int(mask.sum())
        mean_disp = smooth_for_display(mean, dt)
        ax.plot(grid, mean_disp, color=col, label=f"{level} (n={n})",
                linewidth=2.0, zorder=3)
        ax.fill_between(grid, mean - se, mean + se, color=col,
                        alpha=0.18, zorder=2)
        plotted_any = True

    if not plotted_any:
        plt.close(fig)
        print(f"   [SKIP] {title} — every group has <2 epochs.")
        return

    ax.axvline(0.0, color="k", lw=0.8, linestyle="--", alpha=0.6)
    ax.set_xlim(grid[0], grid[-1])
    ax.set_xlabel("Time relative to probe (s)")
    ax.set_ylabel(f"{label}  (z-scored per subject)")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    save_fig(fig, save_path)
    print(f"   ✓ {save_path}")


def plot_interaction(
    grid: np.ndarray,
    mat: np.ndarray,
    treatments: np.ndarray,
    states: np.ndarray,
    label: str,
    title: str,
    save_path: str,
) -> None:
    """Treatment × mental_state interaction: one panel per treatment."""
    if mat.size == 0:
        print(f"   [SKIP] {title} — no epochs.")
        return

    dt = (grid[-1] - grid[0]) / (len(grid) - 1) if len(grid) > 1 else 1.0
    treat_levels = ["Placebo", "Methylphenidate"]

    fig, axes = plt.subplots(
        1, len(treat_levels),
        figsize=(7.0 * len(treat_levels), 4.0), sharey=True,
    )
    plotted_any = False

    for ax, treat in zip(axes, treat_levels):
        treat_mask = treatments == treat
        if treat_mask.sum() < 2:
            ax.set_visible(False)
            continue
        sub = mat[treat_mask]
        sub_states = states[treat_mask]
        any_state = False
        for level in PROBE_RESPONSE_ORDER:
            m = sub_states == level
            if m.sum() < 2:
                continue
            block = sub[m]
            mean = np.nanmean(block, axis=0)
            n_finite = np.sum(np.isfinite(block), axis=0)
            sd = np.nanstd(block, axis=0, ddof=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                se = np.where(n_finite > 1, sd / np.sqrt(n_finite), np.nan)
            col = STATE_PALETTE.get(level, "#888888")
            n = int(m.sum())
            mean_disp = smooth_for_display(mean, dt)
            ax.plot(grid, mean_disp, color=col, label=f"{level} (n={n})",
                    linewidth=2.0, zorder=3)
            ax.fill_between(grid, mean - se, mean + se, color=col,
                            alpha=0.18, zorder=2)
            any_state = True
        if not any_state:
            ax.set_visible(False)
            continue
        ax.axvline(0.0, color="k", lw=0.8, linestyle="--", alpha=0.6)
        ax.set_xlim(grid[0], grid[-1])
        ax.set_xlabel("Time relative to probe (s)")
        ax.set_title(treat, fontweight="bold")
        ax.legend(loc="best", frameon=False, fontsize=8)
        plotted_any = True

    if not plotted_any:
        plt.close(fig)
        print(f"   [SKIP] {title} — no valid epochs.")
        return

    axes[0].set_ylabel(f"{label}  (z-scored per subject)")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, save_path)
    print(f"   ✓ {save_path}")


# === MAIN ====================================================================

def main() -> None:
    print("=" * 80)
    print("02 — PERIPHERAL SIGNAL-LEVEL PLOTS")
    print("=" * 80)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading {TS_CSV.relative_to(PROJECT_ROOT)} ...")
    df = pd.read_csv(TS_CSV)
    print(f"   {len(df):,} samples × {df.shape[1]} columns.")

    # Standardise keys
    df["ID"] = df["subject"].astype(int)
    df["session"] = df["session"].astype(str).str.lower()
    df = df.rename(columns={"content": "probe_response"})
    df = df[df["probe_response"].isin(KEY_MENTAL_STATES)].copy()

    # Treatment merge
    treat = load_treatment(TREATMENT_FILE)
    df = df.merge(treat, on=["ID", "session"], how="left")
    n_no_treat = df["treatment"].isna().sum()
    if n_no_treat:
        print(f"   {n_no_treat:,} samples without treatment -> dropped.")
    df = df.dropna(subset=["treatment"]).copy()

    # QA filter — mask channel values whose modality was flagged as bad.
    qa = load_qa_table(VALIDATION_LOG)
    if not qa.empty:
        bad = qa[qa["category"] == "bad"][["ID", "session", "task", "modality"]]
        bad_keys: Dict[str, set] = {}
        for _, r in bad.iterrows():
            bad_keys.setdefault(r["modality"], set()).add(
                (int(r["ID"]), r["session"], r["task"])
            )
        for ch, _, modality in ALL_CHANNELS:
            if ch not in df.columns or modality not in bad_keys:
                continue
            keys_set = bad_keys[modality]
            mask = pd.MultiIndex.from_arrays(
                [df["ID"].astype(int), df["session"], df["task"]]
            ).isin(list(keys_set))
            n_mask = int(mask.sum())
            if n_mask:
                df.loc[mask, ch] = np.nan
                print(f"   [qa_filter] channel={ch} modality={modality}: "
                      f"masked {n_mask:,} samples.")

    # Detect epoch length (assumed uniform across the file)
    samples_per_epoch = (
        df.groupby(["ID", "session", "task", "probe_id"]).size().iloc[0]
    )
    n_total_epochs = (
        df.groupby(["ID", "session", "task", "probe_id"]).ngroups
    )
    print(f"\n   {df['ID'].nunique()} subjects, {n_total_epochs} epochs "
          f"({samples_per_epoch} samples each).")

    # ── Reshape into (n_epochs, n_samples) matrices ─────────────────────
    channels_present = [ch for ch, _, _ in ALL_CHANNELS if ch in df.columns]
    meta, arrays = build_epoch_arrays(df, channels_present, samples_per_epoch)

    # Common time grid (downsample for plotting)
    sample_grid = np.linspace(TMIN_S, TMAX_S, samples_per_epoch)
    if N_POINTS < samples_per_epoch:
        idx = np.linspace(0, samples_per_epoch - 1, N_POINTS).round().astype(int)
        plot_grid = sample_grid[idx]
    else:
        idx = np.arange(samples_per_epoch)
        plot_grid = sample_grid

    subj_codes = meta["ID"].astype(int).to_numpy()
    treat_codes = meta["treatment"].to_numpy()
    state_codes = meta["probe_response"].to_numpy()

    # ── Per-channel plots ───────────────────────────────────────────────
    print("\nGenerating signal plots...")
    treatments = ["Placebo", "Methylphenidate"]
    for ch, label, _modality in ALL_CHANNELS:
        if ch not in arrays:
            print(f"   [SKIP] {ch} — column not in timeseries CSV.")
            continue
        mat_full = arrays[ch]                         # (n_epochs, samples_per_epoch)
        mat_full = per_subject_zscore(mat_full, subj_codes)
        ok = coverage_mask(mat_full, COVERAGE_MIN)    # (n_epochs,)
        if ok.sum() < 5:
            print(f"   [SKIP] {ch} — only {int(ok.sum())} epochs pass coverage.")
            continue
        mat_plot = mat_full[ok][:, idx]               # (n_kept, n_points)
        treat_kept = treat_codes[ok]
        state_kept = state_codes[ok]

        # 1) Treatment effect
        plot_grouped_traces(
            plot_grid, mat_plot, treat_kept, treatments,
            palette=TREAT_PALETTE, label=label,
            title=f"{label} — Treatment effect",
            save_path=str(OUT_DIR / f"{ch}_treatment"),
        )

        # 2) Mental-state effect
        plot_grouped_traces(
            plot_grid, mat_plot, state_kept, PROBE_RESPONSE_ORDER,
            palette=STATE_PALETTE, label=label,
            title=f"{label} — Mental state effect",
            save_path=str(OUT_DIR / f"{ch}_mental_state"),
        )

        # 3) Treatment × Mental state interaction
        plot_interaction(
            plot_grid, mat_plot, treat_kept, state_kept,
            label=label,
            title=f"{label} — Treatment × Mental state",
            save_path=str(OUT_DIR / f"{ch}_interaction"),
        )

    print("\n" + "=" * 80)
    print("✓ STAGE 02 COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
