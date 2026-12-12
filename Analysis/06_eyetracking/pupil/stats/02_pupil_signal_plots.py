#!/usr/bin/env python3
"""
02 — Pupil Signal-Level Illustrative Plots
==========================================

Generates four signal-level visualisations that accompany the LMM analyses,
showing the actual pupillometric dynamics rather than summary statistics.

Plots produced
--------------
Interaction (mental state × treatment):
1.  Grand-average ERPD by mental state × treatment
2.  Pre-probe tonic trajectory by mental state × treatment
3.  Phasic EPD coefficient vs. distance to probe by mental state × treatment
4.  Blink raster aligned to probe onset
5.  Blink metrics (rate, duration) vs. distance to probe by mental state × treatment
6.  Treatment comparison overlay (ERPD + pre-probe, collapsed over states)

Treatment main effect (Placebo vs. Methylphenidate, collapsed over states):
7.  ERPD — treatment main effect
8.  Pre-probe tonic trajectory — treatment main effect
9.  EPD distance profile — treatment main effect
10. Blink metrics distance profile — treatment main effect

Mental state main effect (collapsed over treatment):
11. ERPD — mental state main effect
12. Pre-probe tonic trajectory — mental state main effect
13. EPD distance profile — mental state main effect
14. Blink metrics distance profile — mental state main effect

Data sources
------------
- Plots 1–2 : epoch matrices (.npz) saved by Stage 2 + feature TSVs
- Plot 3    : evoked feature TSVs only
- Plot 4    : PupilData pickles (Stage 1) + preprocessed events TSV

Usage
-----
    conda activate eyetracking
    python Analysis/06_eyetracking/pupil/stats/02_pupil_signal_plots.py
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import pypillometry as pp
import pypillometry.intervals as _pp_intervals
from scipy.ndimage import gaussian_filter1d
import yaml

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "lines.linewidth": 2.0,
})

# Compatibility shim: pkl files saved with an older pypillometry that had an
# `Intervals` class.  The current 2.0a2 version removed it; injecting a plain
# stub allows unpickling to succeed.  Attributes are accessed explicitly below.
if not hasattr(_pp_intervals, "Intervals"):
    class _IntervalsCompat:  # noqa: N801
        pass
    _pp_intervals.Intervals = _IntervalsCompat

# === PROJECT ROOT ============================================================
# Navigate 4 levels up: stats/ → pupil/ → eyetracking/ → Analysis/ → root

_STATS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT: str = str(_STATS_DIR.parents[3])

# === CONFIGURATION ===========================================================

_CFG_PATH = _STATS_DIR / "config.yaml"
with open(_CFG_PATH) as _f:
    _CFG = yaml.safe_load(_f)

FEATURES_ROOT: str = os.path.join(
    PROJECT_ROOT, _CFG["project"]["features_root"]
)
DERIVATIVES_ROOT: str = os.path.join(PROJECT_ROOT, "data", "derivatives")
TREATMENT_FILE: str = os.path.join(
    PROJECT_ROOT, _CFG["project"]["treatment_file"]
)

FIGURES_DIR: str = os.path.join(
    PROJECT_ROOT, _CFG["output"]["signal_plots"]["figures"]
)

# Active variant name — set by main() before each iteration.  When None the
# script falls back to legacy non-variant filenames.  Helper functions below
# reference this variable to resolve variant-tagged input/output paths.
_VARIANT_NAME: str | None = None


def _epoch_npz_glob(epoch_type: str) -> str:
    """Glob for {probe,evoked}-epochs QA npz files of the active variant."""
    if _VARIANT_NAME:
        return f"**/qa/*_variant-{_VARIANT_NAME}_desc-{epoch_type}-epochs_qa.npz"
    return f"**/qa/*_desc-{epoch_type}-epochs_qa.npz"


def _evoked_tsv_glob() -> str:
    """Glob for evoked features TSVs of the active variant."""
    if _VARIANT_NAME:
        return f"**/*_desc-evoked-{_VARIANT_NAME}_features.tsv"
    return "**/*_desc-evoked_features.tsv"


def _preprocessed_pkl_base(sub: str, ses: str, task: str) -> str:
    """Stage-1 preprocessed pickle base name for the active variant."""
    variant = _VARIANT_NAME or "preprocessed"
    return f"sub-{sub}_ses-{ses}_task-{task}_desc-{variant}"


def _resolved_figures_dir() -> str:
    """FIGURES_DIR with the active variant suffix applied at the directory root."""
    if not _VARIANT_NAME:
        return FIGURES_DIR
    base = _CFG["output"]["signal_plots"]["dir"]  # …/03_signal_plots
    return FIGURES_DIR.replace(base, f"{base}_{_VARIANT_NAME}", 1)

SUBJECTS: List[str] = [f"{i:02d}" for i in range(*_CFG["subjects_range"])]
SESSIONS: List[str] = _CFG["sessions"]
TASKS: List[str] = _CFG["tasks"]
KEY_MENTAL_STATES: List[str] = _CFG["key_mental_states"]
PROBE_RESPONSE_ORDER: List[str] = _CFG["probe_response_order"]

_SP = _CFG["signal_plots"]
MENTAL_STATE_COLORS: Dict[str, str] = _SP["mental_state_colors"]

DPI: int = _CFG["visualization"]["dpi"]

# Visual encoding for treatment conditions — NPG palette, solid=MPH, dashed=Placebo
TREATMENT_COLORS: Dict[str, str] = {
    "Placebo": "#3C5488",          # NPG navy blue
    "Methylphenidate": "#4DBBD5",  # NPG turquoise
}
TREATMENT_LINESTYLES: Dict[str, str] = {
    "Placebo": "--",       # dashed
    "Methylphenidate": "-" # solid
}


# === TREATMENT LOADING =======================================================

def load_treatment_map() -> Dict[Tuple[int, str], str]:
    """
    Load treatment assignment as a dict keyed by (subject_id_int, session).

    Returns
    -------
    Dict[Tuple[int, str], str]
        Maps (subject_int, session) → "Methylphenidate" | "Placebo".
    """
    df = pd.read_csv(TREATMENT_FILE)
    df["ID"] = df["Sujeto"].str.extract(r"(\d+)").astype(int)
    df = df[["ID", "Sobre A", "Sobre B"]].rename(
        columns={"Sobre A": "a", "Sobre B": "b"}
    )
    df = df.replace("Dosis", "Methylphenidate").replace("Control", "Placebo")
    df_long = df.melt(
        id_vars=["ID"], var_name="session", value_name="treatment"
    )
    return {
        (int(row["ID"]), str(row["session"])): row["treatment"]
        for _, row in df_long.iterrows()
    }


TREATMENT_MAP: Dict[Tuple[int, str], str] = load_treatment_map()


# === FILE DISCOVERY ==========================================================

def find_epoch_files(
    epoch_type: str,
) -> List[Tuple[str, str, str, Path, Path]]:
    """
    Discover paired (epoch .npz, feature .tsv) files for all subjects.

    Parameters
    ----------
    epoch_type : str
        ``"probe"`` or ``"evoked"``.

    Returns
    -------
    List[Tuple[str, str, str, Path, Path]]
        Each element is ``(subject, session, task, npz_path, tsv_path)``.
    """
    pairs = []
    npz_glob = _epoch_npz_glob(epoch_type)
    for npz_path in sorted(Path(FEATURES_ROOT).glob(npz_glob)):
        # Reconstruct feature TSV path from npz name
        parts = npz_path.name.split("_")
        sub = parts[0].replace("sub-", "")
        ses = parts[1].replace("ses-", "")
        task = parts[2].replace("task-", "")

        # Reconstruct the matching feature TSV path for the active variant.
        # Variant-tagged: sub-XX_ses-Y_task-Z_desc-probe-{variant}_features.tsv
        # Legacy:         sub-XX_ses-Y_task-Z_desc-probe_features.tsv
        if _VARIANT_NAME:
            tsv_name = (f"sub-{sub}_ses-{ses}_task-{task}"
                        f"_desc-{epoch_type}-{_VARIANT_NAME}_features.tsv")
        else:
            tsv_name = (f"sub-{sub}_ses-{ses}_task-{task}"
                        f"_desc-{epoch_type}_features.tsv")
        tsv_path = npz_path.parent.parent / tsv_name

        if sub not in SUBJECTS or ses not in SESSIONS or task not in TASKS:
            continue
        if not tsv_path.exists():
            continue

        pairs.append((sub, ses, task, npz_path, tsv_path))

    return pairs


# === EPOCH LOADING + LABELLING ===============================================

def load_probe_epochs_with_state(
    sub: str,
    ses: str,
    npz_path: Path,
    tsv_path: Path,
) -> Optional[Dict]:
    """
    Load pre-probe epoch matrix and attach full mental state labels.

    Parameters
    ----------
    sub, ses : str
        Subject and session identifiers.
    npz_path : Path
        Probe-epochs .npz saved by Stage 2.
    tsv_path : Path
        Probe feature TSV from Stage 2.

    Returns
    -------
    dict with keys: epochs, t_rel, mental_state, treatment, subject, session.
    None if data is missing or treatment unknown.
    """
    npz = np.load(str(npz_path), allow_pickle=True)
    tsv = pd.read_csv(tsv_path, sep="\t")

    assert npz["epochs"].shape[0] == len(tsv), (
        f"Row mismatch: {npz_path.name} has {npz['epochs'].shape[0]} epochs "
        f"but {tsv_path.name} has {len(tsv)} rows."
    )

    # Full mental state is field[3] of probe trial_type
    mental_state = tsv["trial_type"].str.split("/").str[3].values

    treatment = TREATMENT_MAP.get((int(sub), ses))
    if treatment is None:
        return None

    return {
        "epochs": npz["epochs"],
        "t_rel": npz["t_rel"],
        "mental_state": mental_state,
        "treatment": treatment,
        "subject": sub,
        "session": ses,
    }


def load_evoked_epochs_with_state(
    sub: str,
    ses: str,
    npz_path: Path,
    tsv_path: Path,
) -> Optional[Dict]:
    """
    Load trial-locked epoch matrix with full mental state and condition labels.

    Filters to correct Go trials only (pre-registration).

    Parameters
    ----------
    sub, ses : str
        Subject and session identifiers.
    npz_path : Path
        Evoked-epochs .npz saved by Stage 2.
    tsv_path : Path
        Evoked feature TSV from Stage 2.

    Returns
    -------
    dict with keys: epochs, t_rel, mental_state, condition, treatment,
    subject, session.  Rows filtered to go/correct trials.
    None if data is missing or treatment unknown.
    """
    npz = np.load(str(npz_path), allow_pickle=True)
    tsv = pd.read_csv(tsv_path, sep="\t")

    assert npz["epochs"].shape[0] == len(tsv), (
        f"Row mismatch: {npz_path.name} / {tsv_path.name}"
    )

    treatment = TREATMENT_MAP.get((int(sub), ses))
    if treatment is None:
        return None

    # Full mental state is field[6] of evoked trial_type
    tsv["mental_state"] = tsv["trial_type"].str.split("/").str[6]
    tsv["condition_full"] = tsv["trial_type"].str.split("/").str[0]
    tsv["correctness"] = tsv["trial_type"].str.split("/").str[1]

    # Pre-registration: correct Go trials only
    go_correct_mask = (
        (tsv["condition_full"] == "go") & (tsv["correctness"] == "correct")
    ).values

    return {
        "epochs": npz["epochs"][go_correct_mask],
        "t_rel": npz["t_rel"],
        "mental_state": tsv["mental_state"].values[go_correct_mask],
        "treatment": treatment,
        "subject": sub,
        "session": ses,
    }


# === GRAND-AVERAGE COMPUTATION ===============================================

def compute_subject_averages(
    all_data: List[Dict],
    condition_key: str = "mental_state",
    normalize_subjects: bool = False,
) -> Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, int, int]]:
    """
    Compute per-subject averages, then pool into a grand-average dict.

    Parameters
    ----------
    all_data : List[Dict]
        List of epoch dicts from load_probe/evoked_epochs_with_state.
    condition_key : str
        Which label to condition on (``"mental_state"`` or ``"treatment"``).
    normalize_subjects : bool
        If True, z-score each subject's entire epoch matrix (divide by the
        overall std across ALL trials and time points for that recording)
        before computing per-condition averages.  The std is computed once
        per recording across all conditions so that between-condition
        differences are preserved while between-subject amplitude differences
        are removed.  Produces z-score units (a.u.) comparable to the LMM.

    Returns
    -------
    Dict[Tuple[condition, treatment], (grand_mean, grand_sem, n_subjects, n_epochs)]
        Keys are (condition_value, treatment) tuples.
        Values are (mean_array, sem_array, n_unique_subjects, n_total_epochs).
        SEM is computed across subjects (not sessions or epochs).
    """
    ref_t = all_data[0]["t_rel"]

    sub_avgs: Dict[Tuple, List[Tuple[np.ndarray, np.ndarray]]] = {}
    sub_ids: Dict[Tuple, set] = {}
    epoch_counts: Dict[Tuple, int] = {}

    for data in all_data:
        treatment = data["treatment"]
        labels = data[condition_key]
        t_rel = data["t_rel"]

        # Compute subject-level std once across ALL epochs so that between-
        # condition differences are preserved while between-subject amplitude
        # differences are removed (matches LMM z-score normalization).
        if normalize_subjects:
            subject_std = float(np.nanstd(data["epochs"]))
            if subject_std <= 0.0:
                subject_std = 1.0
        else:
            subject_std = 1.0

        for cond_val in np.unique(labels):
            if (cond_val not in KEY_MENTAL_STATES
                    and condition_key == "mental_state"):
                continue
            key = (str(cond_val), treatment)
            mask = labels == cond_val
            if mask.sum() == 0:
                continue
            sub_epochs = data["epochs"][mask] / subject_std
            sub_mean = np.nanmean(sub_epochs, axis=0)
            sub_avgs.setdefault(key, []).append((t_rel, sub_mean))
            sub_ids.setdefault(key, set()).add(data["subject"])
            epoch_counts[key] = epoch_counts.get(key, 0) + int(mask.sum())

    # Grand average: average of per-session means; SEM across unique subjects
    grand: Dict[Tuple, Tuple[np.ndarray, np.ndarray, int, int]] = {}
    for key, pairs in sub_avgs.items():
        aligned = [
            m if len(t) == len(ref_t) else np.interp(ref_t, t, m)
            for t, m in pairs
        ]
        arr = np.array(aligned)
        n_subs = len(sub_ids[key])
        grand[key] = (
            np.nanmean(arr, axis=0),
            np.nanstd(arr, axis=0) / np.sqrt(n_subs),
            n_subs,
            epoch_counts[key],
        )
    return grand


# === HELPERS =================================================================

def _global_normalize_probe_data(
    all_data: List[Dict],
) -> List[Dict]:
    """
    Return new dicts with epochs globally z-scored across all recordings.

    Mirrors the LMM ``normalize: "global"`` approach: mean and std are
    computed across every probe epoch in every session, then applied
    uniformly.  This preserves between-session (treatment) differences in
    mean level — exactly what the LMM's fixed effect of treatment captures.
    Per-epoch or per-session baseline correction would remove this chronic
    treatment elevation and must NOT be applied on top of global normalization.

    Parameters
    ----------
    all_data : List[Dict]
        Probe epoch dicts from load_probe_epochs_with_state.

    Returns
    -------
    List[Dict]
        New list of dicts with ``epochs`` key replaced by globally z-scored
        copies.  The original dicts are not modified.
    """
    all_vals: List[np.ndarray] = []
    for data in all_data:
        valid = np.array([s in KEY_MENTAL_STATES for s in data["mental_state"]])
        if valid.sum() > 0:
            all_vals.append(data["epochs"][valid].ravel())

    if not all_vals:
        return [{**d} for d in all_data]

    concat = np.concatenate(all_vals)
    g_mean = float(np.nanmean(concat))
    g_std = float(np.nanstd(concat))
    if g_std <= 0.0:
        g_std = 1.0

    return [
        {**data, "epochs": (data["epochs"] - g_mean) / g_std}
        for data in all_data
    ]


def _smooth_display(
    arr: np.ndarray,
    t_sec: np.ndarray,
    sigma_s: float,
) -> np.ndarray:
    """
    Gaussian-smooth a 1D array for display purposes only.

    Applied to grand-average curves to suppress SART-stimulus-locked phasic
    oscillations (~1.5 Hz) that survive averaging because probes are semi-
    phase-locked to the SART trial sequence.  Statistics are always computed
    on the unsmoothed data; only the plotted curve is filtered.

    Parameters
    ----------
    arr : np.ndarray
        1D signal to smooth (length must match t_sec).
    t_sec : np.ndarray
        Time axis in seconds used to infer the display sampling rate.
    sigma_s : float
        Smoothing kernel sigma in seconds.  If 0, arr is returned unchanged.

    Returns
    -------
    np.ndarray
        Smoothed array of the same shape.
    """
    if sigma_s <= 0.0 or len(t_sec) < 2:
        return arr
    sr = 1.0 / float(np.mean(np.diff(t_sec)))
    return gaussian_filter1d(arr, sigma=sigma_s * sr)


def _apply_baseline(
    epochs: np.ndarray, t_rel: np.ndarray, win: List[float]
) -> np.ndarray:
    """Subtract per-epoch mean within the baseline window."""
    bc_mask = (t_rel >= win[0]) & (t_rel <= win[1])
    out = epochs.copy()
    for i in range(len(out)):
        bc_val = np.nanmean(out[i, bc_mask])
        if np.isfinite(bc_val):
            out[i] -= bc_val
    return out


def _save_fig(fig: plt.Figure, name: str) -> None:
    """Save figure as PNG and SVG into the active variant's figures dir."""
    figures_dir = _resolved_figures_dir()
    for ext in ("png", "svg"):
        path = os.path.join(figures_dir, f"{name}.{ext}")
        fig.savefig(
            path, dpi=DPI if ext == "png" else None, bbox_inches="tight"
        )
    print(f"   ✓ {name}")


# === HELPER — LOAD EVOKED TRIAL DATAFRAME ====================================

def _load_evoked_trial_df() -> Optional[pd.DataFrame]:
    """
    Load and concatenate all evoked feature TSVs, filtered to correct Go trials
    and key mental states, with ``treatment`` and ``subject`` columns added.

    Returns
    -------
    pd.DataFrame or None if no files are found.
    """
    rows = []
    for fpath in sorted(
        Path(FEATURES_ROOT).glob(_evoked_tsv_glob())
    ):
        parts = fpath.name.split("_")
        sub = parts[0].replace("sub-", "")
        ses = parts[1].replace("ses-", "")
        task = parts[2].replace("task-", "")

        if sub not in SUBJECTS or ses not in SESSIONS or task not in TASKS:
            continue

        treatment = TREATMENT_MAP.get((int(sub), ses))
        if treatment is None:
            continue

        df = pd.read_csv(fpath, sep="\t")
        df["mental_state"] = df["trial_type"].str.split("/").str[6]
        df["treatment"] = treatment
        df["subject"] = sub

        go_correct = df["trial_type"].str.startswith("go/correct/")
        rows.append(df[go_correct])

    if not rows:
        return None

    all_trials = pd.concat(rows, ignore_index=True)
    return all_trials[
        all_trials["mental_state"].isin(KEY_MENTAL_STATES)
    ].copy()


# === PLOT 1 — GRAND-AVERAGE ERPD ============================================

def plot_erpd_by_mental_state(all_evoked: List[Dict]) -> None:
    """
    Grand-average stimulus-locked pupil response: one panel per mental state,
    MPH (solid) and Placebo (dashed) overlaid within each panel.

    Per-subject z-normalization is applied before grand-averaging so that the
    between-treatment amplitude difference (visible in LMM: MPH > Placebo,
    p~1e-11 for bpd_trial_mean) is not obscured by between-subject scale.
    Y-axis is in z-score units (a.u.).

    Parameters
    ----------
    all_evoked : List[Dict]
        Evoked epoch dicts from load_evoked_epochs_with_state.
    """
    erpd_cfg = _SP["erpd"]
    bc_win = erpd_cfg["baseline_win"]

    # Work on copies — do NOT modify all_evoked in place (later plots need raw data).
    evoked_bc = [
        {**data, "epochs": _apply_baseline(data["epochs"], data["t_rel"], bc_win)}
        for data in all_evoked
    ]

    # normalize_subjects=True: removes between-subject amplitude differences so
    # the MPH > Placebo effect (expressed as z in the LMM) is visible.
    grand = compute_subject_averages(
        evoked_bc, "mental_state", normalize_subjects=True
    )
    if not grand:
        print("   [SKIP] ERPD: no data")
        return

    states_present = [s for s in KEY_MENTAL_STATES if any(k[0] == s for k in grand)]
    n_panels = len(states_present)
    t_sec = all_evoked[0]["t_rel"] / 1000.0

    fig, axes = plt.subplots(
        1, n_panels, figsize=(5 * n_panels, 4.5),
        sharey=True, squeeze=False,
    )

    for col, state in enumerate(states_present):
        ax = axes[0][col]
        for treatment in sorted(TREATMENT_COLORS):
            key = (state, treatment)
            if key not in grand:
                continue
            mean, sem, n_subs, n_trials = grand[key]
            color = TREATMENT_COLORS[treatment]
            ls = TREATMENT_LINESTYLES[treatment]
            ax.plot(t_sec, mean, color=color, linewidth=2.0, linestyle=ls,
                    label=f"{treatment} (n={n_subs})")
            ax.fill_between(t_sec, mean - sem, mean + sem,
                            color=color, alpha=0.12)

        ax.axvline(0, color="black", linewidth=1.0, linestyle="--",
                   alpha=0.7, label="Stimulus onset")
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
        ax.set_xlabel("Time relative to trial onset (s)")
        ax.set_title(state)
        ax.grid(axis="x", alpha=0.2)
        if col == 0:
            ax.legend(fontsize=8, loc="upper right")

    axes[0][0].set_ylabel("Δ Pupil (z, a.u.)")
    fig.suptitle(
        "Grand-average Evoked Pupil Response (ERPD) — Mental State × Treatment\n"
        "MPH = solid (#4DBBD5), Placebo = dashed (#3C5488); ±SEM shaded; per-subject z-normalized",
        fontsize=10, fontweight="bold",
    )
    plt.tight_layout()
    _save_fig(fig, "erpd_by_mental_state")
    plt.close(fig)


# === PLOT 2 — PRE-PROBE TONIC TRAJECTORY ====================================

def plot_preprobe_trajectory(all_probe: List[Dict]) -> None:
    """
    Pre-probe tonic pupil trajectory: one panel per mental state,
    MPH (solid) and Placebo (dashed) overlaid within each panel.

    Per-subject z-normalization is applied before grand-averaging so that the
    between-treatment tonic pupil difference (MPH > Placebo, p~1e-11 for
    bpd_trial_mean in LMM) is visible against within-panel variability.
    Y-axis is in z-score units (a.u.).

    Parameters
    ----------
    all_probe : List[Dict]
        Probe epoch dicts from load_probe_epochs_with_state.
    """
    pp_cfg = _SP["preprobe"]
    bc_win = pp_cfg["baseline_win"]

    # Work on copies — do NOT modify all_probe in place (later plots need raw data).
    probe_bc = [
        {**data, "epochs": _apply_baseline(data["epochs"], data["t_rel"], bc_win)}
        for data in all_probe
    ]

    # normalize_subjects=True: removes between-subject amplitude differences so
    # the dynamics within the 12 s window are comparable across subjects.
    grand = compute_subject_averages(
        probe_bc, "mental_state", normalize_subjects=True
    )
    if not grand:
        print("   [SKIP] Pre-probe trajectory: no data")
        return

    states_present = [s for s in KEY_MENTAL_STATES if any(k[0] == s for k in grand)]
    n_panels = len(states_present)
    t_sec = all_probe[0]["t_rel"] / 1000.0
    disp = t_sec >= pp_cfg["tmin_ms"] / 1000.0
    t_disp = t_sec[disp]
    sigma_s = float(pp_cfg.get("display_smooth_sigma_s", 0.0))

    fig, axes = plt.subplots(
        1, n_panels, figsize=(5 * n_panels, 4.5),
        sharey=True, squeeze=False,
    )

    for col, state in enumerate(states_present):
        ax = axes[0][col]
        for treatment in sorted(TREATMENT_COLORS):
            key = (state, treatment)
            if key not in grand:
                continue
            mean, sem, n_subs, n_probes = grand[key]
            color = TREATMENT_COLORS[treatment]
            ls = TREATMENT_LINESTYLES[treatment]
            mean_d = _smooth_display(mean[disp], t_disp, sigma_s)
            sem_d = _smooth_display(sem[disp], t_disp, sigma_s)
            ax.plot(t_disp, mean_d, color=color, linewidth=2.0, linestyle=ls,
                    label=f"{treatment} (n={n_subs})")
            ax.fill_between(t_disp, mean_d - sem_d, mean_d + sem_d,
                            color=color, alpha=0.12)

        ax.axvline(0, color="black", linewidth=1.2, alpha=0.8,
                   label="Probe onset")
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
        ax.set_xlabel("Time relative to probe onset (s)")
        ax.set_title(state)
        ax.grid(axis="x", alpha=0.2)
        if col == 0:
            ax.legend(fontsize=8, loc="lower left")

    smooth_note = f", Gaussian smoothed σ={sigma_s}s" if sigma_s > 0 else ""
    axes[0][0].set_ylabel(f"Δ Tonic pupil (z, a.u.{smooth_note})")
    fig.suptitle(
        "Pre-probe Tonic Pupil Trajectory — Mental State × Treatment\n"
        "MPH = solid (#4DBBD5), Placebo = dashed (#3C5488); ±SEM shaded; per-subject z-normalized",
        fontsize=10, fontweight="bold",
    )
    plt.tight_layout()
    _save_fig(fig, "preprobe_trajectory_by_mental_state")
    plt.close(fig)


# === PLOT 3 — EPD DISTANCE PROFILE ==========================================

def plot_epd_distance_profile() -> None:
    """
    Phasic EPD coefficient as a function of distance to probe, by mental state.

    Loads evoked feature TSVs directly (no epoch matrices needed).
    Shows how the phasic pupil response evolves across the trials preceding
    a thought probe — analogous to a temporal decoding curve in EEG.
    """
    max_dist = _SP["distance_profile"]["max_distance"]
    rows = []

    glob = _evoked_tsv_glob()
    for fpath in sorted(Path(FEATURES_ROOT).glob(glob)):
        parts = fpath.name.split("_")
        sub = parts[0].replace("sub-", "")
        ses = parts[1].replace("ses-", "")
        task = parts[2].replace("task-", "")

        if sub not in SUBJECTS or ses not in SESSIONS or task not in TASKS:
            continue

        treatment = TREATMENT_MAP.get((int(sub), ses))
        if treatment is None:
            continue

        df = pd.read_csv(fpath, sep="\t")
        df["mental_state"] = df["trial_type"].str.split("/").str[6]
        df["treatment"] = treatment
        df["subject"] = sub

        # Pre-registration: correct Go trials only
        go_correct = df["trial_type"].str.startswith("go/correct/")
        rows.append(df[go_correct])

    if not rows:
        print("   [SKIP] EPD distance profile: no evoked feature files found")
        return

    all_trials = pd.concat(rows, ignore_index=True)
    all_trials = all_trials[
        all_trials["mental_state"].isin(KEY_MENTAL_STATES)
        & all_trials["distance"].between(1, max_dist)
    ]

    treatments = sorted(all_trials["treatment"].unique())
    n_panels = len(treatments)

    fig, axes = plt.subplots(
        1, n_panels, figsize=(7 * n_panels, 4.5),
        sharey=True, squeeze=False,
    )

    for col, treatment in enumerate(treatments):
        ax = axes[0][col]
        treat_df = all_trials[all_trials["treatment"] == treatment]

        for state in PROBE_RESPONSE_ORDER:
            state_df = treat_df[treat_df["mental_state"] == state]
            if len(state_df) == 0:
                continue

            # Per-subject average per distance bin (prevent subject imbalance)
            sub_means = (
                state_df.groupby(["subject", "distance"])["epd_glm_coef"]
                .mean()
                .reset_index()
            )
            dist_stats = (
                sub_means.groupby("distance")["epd_glm_coef"]
                .agg(mean="mean", sem=lambda x: x.std() / np.sqrt(len(x)))
                .reset_index()
                .sort_values("distance")
            )

            color = MENTAL_STATE_COLORS.get(state, "#555555")
            ax.plot(dist_stats["distance"], dist_stats["mean"],
                    color=color, linewidth=1.6, marker="o", markersize=3,
                    label=state)
            ax.fill_between(
                dist_stats["distance"],
                dist_stats["mean"] - dist_stats["sem"],
                dist_stats["mean"] + dist_stats["sem"],
                color=color, alpha=0.15,
            )

        # Probe is at distance 0 — draw a reference line
        ax.axvline(0, color="black", linewidth=1.0, linestyle="--",
                   alpha=0.5, label="Probe")
        ax.set_xlabel("Trials before probe (distance)")
        ax.set_title(treatment)
        # Reverse x-axis so probe (distance=1) is on the right
        ax.invert_xaxis()
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(axis="both", alpha=0.2)

    axes[0][0].set_ylabel("EPD coefficient (phasic amplitude)")
    fig.suptitle(
        "Phasic Pupil Response Profile vs. Distance to Probe",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    _save_fig(fig, "epd_distance_profile")
    plt.close(fig)


# === PLOT 4 — BLINK RASTER ==================================================

def _load_blink_data_for_file(
    sub: str,
    ses: str,
    task: str,
) -> Optional[Dict]:
    """
    Load blink intervals and probe onsets from Stage 1 derivative files.

    Returns
    -------
    dict with keys: blink_intervals_s (n×2 array), probe_events (DataFrame),
    treatment, subject, session.
    None if files are missing.
    """
    deriv_dir = (
        Path(DERIVATIVES_ROOT) / f"sub-{sub}" / f"ses-{ses}" / "pupil"
    )
    base = _preprocessed_pkl_base(sub, ses, task)
    pkl_path = deriv_dir / f"{base}_pupil.pkl"
    json_path = deriv_dir / f"{base}_pupil.json"
    events_path = deriv_dir / f"{base}_events.tsv"

    if not pkl_path.exists():
        return None

    treatment = TREATMENT_MAP.get((int(sub), ses))
    if treatment is None:
        return None

    pd_obj = pp.PupilData.from_file(str(pkl_path))

    with open(json_path) as f:
        meta = json.load(f)

    selected_eye = meta["SelectedEye"]

    # Extract blink intervals from the internal _blinks store.  The pkl was
    # saved with an older pypillometry whose Intervals object stores raw sample
    # indices in `.intervals` and the sampling rate in `.sampling_rate`.
    blink_key = f"{selected_eye}_pupil"
    blink_obj = pd_obj._blinks.get(blink_key) if hasattr(pd_obj._blinks, "get") else None
    if blink_obj is None or not hasattr(blink_obj, "intervals") or not blink_obj.intervals:
        return None

    sr = getattr(blink_obj, "sampling_rate", pd_obj.fs)
    time_offset = getattr(blink_obj, "time_offset", 0.0) or 0.0
    raw = np.array(blink_obj.intervals, dtype=np.float64)  # shape (n, 2) in samples
    blink_s = raw / sr + time_offset  # convert to seconds

    # Probe events from the preprocessed events TSV
    events = pd.read_csv(events_path, sep="\t")
    probe_events = events[
        events["trial_type"].str.startswith("THOUGHT_PROBE", na=False)
    ].copy()
    probe_events["mental_state"] = (
        probe_events["trial_type"].str.split("/").str[3]
    )
    probe_events = probe_events[
        probe_events["mental_state"].isin(KEY_MENTAL_STATES)
    ].reset_index(drop=True)

    return {
        "blink_s": blink_s,           # (n_blinks, 2) in seconds
        "probe_events": probe_events,  # onset in seconds
        "treatment": treatment,
        "subject": sub,
        "session": ses,
        "task": task,
    }


def plot_blink_raster() -> None:
    """
    Blink raster aligned to probe onset for each mental state.

    Each horizontal bar represents a detected blink in the pre-probe
    window. Rows are sorted by mental state. Coloured by mental state.
    Includes a blink density curve (kernel-smoothed) per condition.
    """
    raster_cfg = _SP["blink_raster"]
    tmin_s = raster_cfg["tmin_s"]
    tmax_s = raster_cfg["tmax_s"]

    # Collect all (blink_intervals_relative, mental_state, treatment)
    raster_rows: List[Dict] = []

    for sub in SUBJECTS:
        for ses in SESSIONS:
            for task in TASKS:
                data = _load_blink_data_for_file(sub, ses, task)
                if data is None:
                    continue

                blink_s = data["blink_s"]
                probe_events = data["probe_events"]
                treatment = data["treatment"]

                for _, probe_row in probe_events.iterrows():
                    probe_onset_s = float(probe_row["onset"])
                    state = probe_row["mental_state"]

                    # Blinks in the pre-probe window
                    probe_blink_mask = (
                        (blink_s[:, 0] >= probe_onset_s + tmin_s)
                        & (blink_s[:, 0] <= probe_onset_s + tmax_s)
                    )
                    blinks_rel = blink_s[probe_blink_mask] - probe_onset_s

                    raster_rows.append({
                        "mental_state": state,
                        "treatment": treatment,
                        "subject": sub,
                        "blinks_rel": blinks_rel,  # (k, 2) relative to probe
                    })

    if not raster_rows:
        print("   [SKIP] Blink raster: no PupilData pickles found")
        return

    # Build figure: one panel per treatment
    treatments = sorted({r["treatment"] for r in raster_rows})
    n_panels = len(treatments)

    # Cap height: matplotlib rejects images > 2^16 px in any dimension.
    # At high DPI the uncapped formula can easily exceed this limit.
    max_fig_height_in = int(65000 / DPI)
    fig_height = min(max(5, len(raster_rows) * 0.15 + 2), max_fig_height_in)
    fig, axes = plt.subplots(
        1, n_panels,
        figsize=(10 * n_panels, fig_height),
        sharey=True, squeeze=False,
    )

    for col, treatment in enumerate(treatments):
        ax = axes[0][col]
        treat_rows = [r for r in raster_rows if r["treatment"] == treatment]

        # Sort by mental state order
        state_order = {s: i for i, s in enumerate(PROBE_RESPONSE_ORDER)}
        treat_rows.sort(key=lambda r: state_order.get(r["mental_state"], 99))

        y_pos = 0
        legend_patches = {}

        for row in treat_rows:
            state = row["mental_state"]
            color = MENTAL_STATE_COLORS.get(state, "#555555")

            for blink in row["blinks_rel"]:
                ax.barh(
                    y_pos,
                    width=blink[1] - blink[0],  # duration in seconds
                    left=blink[0],
                    height=0.7,
                    color=color,
                    alpha=0.75,
                )

            legend_patches[state] = mpatches.Patch(
                color=color, label=state
            )
            y_pos += 1

        # State group separators
        y_cursor = 0
        for state in PROBE_RESPONSE_ORDER:
            n_in_state = sum(
                1 for r in treat_rows if r["mental_state"] == state
            )
            if n_in_state > 0:
                ax.axhline(
                    y_cursor - 0.5, color="#cccccc", linewidth=0.6,
                    linestyle="--",
                )
                ax.text(
                    tmin_s * 0.95, y_cursor + n_in_state / 2 - 0.5,
                    state, fontsize=7,
                    color=MENTAL_STATE_COLORS.get(state, "#555555"),
                    va="center", ha="right",
                )
            y_cursor += n_in_state

        ax.axvline(0, color="black", linewidth=1.2, label="Probe onset")
        ax.set_xlim(tmin_s * 1.05, tmax_s + 0.5)
        ax.set_xlabel("Time relative to probe onset (s)")
        ax.set_ylabel("Probe (sorted by mental state)")
        ax.set_title(treatment)
        ax.set_yticks([])
        ax.legend(
            handles=list(legend_patches.values()),
            fontsize=7.5, loc="upper left",
        )

    fig.suptitle(
        "Blink Raster Aligned to Probe Onset",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    _save_fig(fig, "blink_raster_pre_probe")
    plt.close(fig)


# === PLOT 5 — BLINK METRICS DISTANCE PROFILE ================================


def plot_blink_metrics_distance_profile() -> None:
    """
    Blink rate and blink duration as a function of distance to probe,
    by mental state × treatment.

    Uses per-trial blink metrics from the evoked feature TSVs, following the
    same distance-to-probe framework as the EPD distance profile (Plot 3).
    Shows how blink patterns evolve across the trials approaching a thought
    probe — signal-level view of the two confirmatory blink markers.
    """
    max_dist = _SP["distance_profile"]["max_distance"]
    rows = []

    glob = _evoked_tsv_glob()
    for fpath in sorted(Path(FEATURES_ROOT).glob(glob)):
        parts = fpath.name.split("_")
        sub = parts[0].replace("sub-", "")
        ses = parts[1].replace("ses-", "")
        task = parts[2].replace("task-", "")

        if sub not in SUBJECTS or ses not in SESSIONS or task not in TASKS:
            continue

        treatment = TREATMENT_MAP.get((int(sub), ses))
        if treatment is None:
            continue

        df = pd.read_csv(fpath, sep="\t")
        df["mental_state"] = df["trial_type"].str.split("/").str[6]
        df["treatment"] = treatment
        df["subject"] = sub

        # Pre-registration: correct Go trials only
        go_correct = df["trial_type"].str.startswith("go/correct/")
        rows.append(df[go_correct])

    if not rows:
        print(
            "   [SKIP] Blink metrics distance profile: "
            "no evoked feature files found"
        )
        return

    all_trials = pd.concat(rows, ignore_index=True)
    all_trials = all_trials[
        all_trials["mental_state"].isin(KEY_MENTAL_STATES)
        & all_trials["distance"].between(1, max_dist)
    ]

    metrics = [
        ("blink_rate_per_min", "Blink Rate (/min)"),
        ("blink_duration_ms",  "Blink Duration (ms)"),
    ]

    treatments = sorted(all_trials["treatment"].unique())
    n_cols = len(treatments)
    n_rows = len(metrics)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(7 * n_cols, 4 * n_rows),
        sharey="row", squeeze=False,
    )

    for row_idx, (metric, metric_label) in enumerate(metrics):
        for col_idx, treatment in enumerate(treatments):
            ax = axes[row_idx][col_idx]
            treat_df = all_trials[all_trials["treatment"] == treatment]

            for state in PROBE_RESPONSE_ORDER:
                state_df = treat_df[treat_df["mental_state"] == state]
                if len(state_df) == 0:
                    continue

                # Per-subject avg per distance bin (prevents imbalance)
                sub_means = (
                    state_df.groupby(["subject", "distance"])[metric]
                    .mean()
                    .reset_index()
                )
                dist_stats = (
                    sub_means.groupby("distance")[metric]
                    .agg(mean="mean", sem=lambda x: x.std() / np.sqrt(len(x)))
                    .reset_index()
                    .sort_values("distance")
                )

                color = MENTAL_STATE_COLORS.get(state, "#555555")
                ax.plot(dist_stats["distance"], dist_stats["mean"],
                        color=color, linewidth=1.6, marker="o", markersize=3,
                        label=state)
                ax.fill_between(
                    dist_stats["distance"],
                    dist_stats["mean"] - dist_stats["sem"],
                    dist_stats["mean"] + dist_stats["sem"],
                    color=color, alpha=0.15,
                )

            # Probe is at distance 0 — reversed x shows approach over time
            ax.axvline(0, color="black", linewidth=1.0,
                       linestyle="--", alpha=0.5)
            ax.invert_xaxis()
            ax.set_xlabel("Trials before probe (distance)")
            ax.grid(axis="both", alpha=0.2)

            if col_idx == 0:
                ax.set_ylabel(metric_label)
            if row_idx == 0:
                ax.set_title(treatment)
                if col_idx == n_cols - 1:
                    ax.legend(fontsize=7.5, loc="upper left")

    fig.suptitle(
        "Blink Metrics Profile vs. Distance to Probe",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    _save_fig(fig, "blink_metrics_distance_profile")
    plt.close(fig)


# === PLOT 6 — TREATMENT COMPARISON (OVERLAY) =================================


def _compute_treatment_averages(
    all_data: List[Dict],
    bc_win: Optional[List[float]] = None,
    normalize_subjects: bool = False,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, int, int]]:
    """
    Grand-average signal per treatment collapsed across mental states.

    Each subject contributes one average per treatment (prevents trial-count
    imbalance across subjects). Grand average = mean of subject averages.

    Parameters
    ----------
    all_data : List[Dict]
        Epoch dicts with keys: epochs, t_rel, mental_state, treatment.
    bc_win : Optional[List[float]]
        Baseline correction window [tmin_ms, tmax_ms] in milliseconds.
    normalize_subjects : bool
        If True, divide each recording's epochs by their within-recording std
        before averaging.  Applied before bc_win so the denominator reflects
        the full amplitude range.  Appropriate for evoked (ERPD) plots where
        baseline correction already removes session-level offsets.

    Returns
    -------
    Dict[treatment, (grand_mean, grand_sem, n_subjects, n_epochs)]
    """
    ref_t = all_data[0]["t_rel"]
    sub_avgs: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    sub_ids: Dict[str, set] = {}
    epoch_counts: Dict[str, int] = {}

    for data in all_data:
        epochs = data["epochs"].copy()
        t_rel = data["t_rel"]
        treatment = data["treatment"]

        valid_mask = np.array(
            [s in KEY_MENTAL_STATES for s in data["mental_state"]]
        )
        epochs = epochs[valid_mask]
        if len(epochs) == 0:
            continue

        if normalize_subjects:
            # Std-only (do NOT subtract session mean for ERPD): subtracting the
            # mean creates a systematic artifact when bc_win is also applied,
            # because MPH sessions have higher mean → their epochs are shifted
            # more negative after mean-subtraction → PCB appears artificially
            # higher in the pre-stimulus baseline window after bc.
            subject_std = float(np.nanstd(epochs))
            if subject_std <= 0.0:
                subject_std = 1.0
            epochs = epochs / subject_std

        if bc_win is not None:
            epochs = _apply_baseline(epochs, t_rel, bc_win)

        sub_avgs.setdefault(treatment, []).append(
            (t_rel, np.nanmean(epochs, axis=0))
        )
        sub_ids.setdefault(treatment, set()).add(data["subject"])
        epoch_counts[treatment] = (
            epoch_counts.get(treatment, 0) + int(valid_mask.sum())
        )

    grand: Dict[str, Tuple[np.ndarray, np.ndarray, int, int]] = {}
    for treatment, pairs in sub_avgs.items():
        aligned = [
            m if len(t) == len(ref_t) else np.interp(ref_t, t, m)
            for t, m in pairs
        ]
        arr = np.array(aligned)
        n_subs = len(sub_ids[treatment])
        grand[treatment] = (
            np.nanmean(arr, axis=0),
            np.nanstd(arr, axis=0) / np.sqrt(n_subs),
            n_subs,
            epoch_counts[treatment],
        )
    return grand


def _compute_state_only_averages(
    all_data: List[Dict],
    bc_win: Optional[List[float]] = None,
    normalize_subjects: bool = False,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, int, int]]:
    """
    Grand-average signal per mental state, collapsed across treatments.

    Each session contributes one average per state. Grand average is the
    mean of those per-session averages.

    Parameters
    ----------
    all_data : List[Dict]
        Epoch dicts with keys: epochs, t_rel, mental_state, treatment.
    bc_win : Optional[List[float]]
        Baseline correction window in milliseconds.
    normalize_subjects : bool
        If True, divide each recording's epochs by their within-recording std
        before computing per-state averages.  The std is computed across ALL
        epochs in the recording (all states), preserving between-state level
        differences while removing between-subject amplitude confounds.
        Mirrors the LMM random-intercept control for between-subject variance.

    Returns
    -------
    Dict[state, (grand_mean, grand_sem, n_subjects, n_epochs)]
    """
    ref_t = all_data[0]["t_rel"]
    sub_avgs: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    sub_ids: Dict[str, set] = {}
    epoch_counts: Dict[str, int] = {}

    for data in all_data:
        epochs = data["epochs"].copy()
        t_rel = data["t_rel"]

        if normalize_subjects:
            # Std-only normalization: same fix as _compute_treatment_averages.
            subject_std = float(np.nanstd(epochs))
            if subject_std <= 0.0:
                subject_std = 1.0
            epochs = epochs / subject_std

        if bc_win is not None:
            epochs = _apply_baseline(epochs, t_rel, bc_win)

        labels = data["mental_state"]
        for state in np.unique(labels):
            if state not in KEY_MENTAL_STATES:
                continue
            mask = labels == state
            if mask.sum() == 0:
                continue
            sub_avgs.setdefault(state, []).append(
                (t_rel, np.nanmean(epochs[mask], axis=0))
            )
            sub_ids.setdefault(state, set()).add(data["subject"])
            epoch_counts[state] = (
                epoch_counts.get(state, 0) + int(mask.sum())
            )

    grand: Dict[str, Tuple[np.ndarray, np.ndarray, int, int]] = {}
    for state, pairs in sub_avgs.items():
        aligned = [
            m if len(t) == len(ref_t) else np.interp(ref_t, t, m)
            for t, m in pairs
        ]
        arr = np.array(aligned)
        n_subs = len(sub_ids[state])
        grand[state] = (
            np.nanmean(arr, axis=0),
            np.nanstd(arr, axis=0) / np.sqrt(n_subs),
            n_subs,
            epoch_counts[state],
        )
    return grand


def _compute_state_contrast_averages(
    all_data: List[Dict],
    reference_state: str = "on-task",
) -> Dict[str, Tuple[np.ndarray, np.ndarray, int, int]]:
    """
    Within-session contrast of each mental state vs. a reference state.

    For every recording that contains both the reference state and the target
    state, computes ``(state_mean - reference_mean) / session_std``.  Averaging
    these contrasts across sessions mirrors the LMM fixed-effect coefficients
    for ``mental_state`` (reference = on-task) with the random intercept
    absorbed: between-session and between-subject offsets cancel in the
    subtraction.

    Parameters
    ----------
    all_data : List[Dict]
        Probe epoch dicts from load_probe_epochs_with_state.
    reference_state : str
        Mental state used as the reference (default: "on-task").

    Returns
    -------
    Dict[state, (grand_mean, grand_sem, n_sessions, n_epochs)]
        The reference state itself is included with values all ~0.
    """
    ref_t = all_data[0]["t_rel"]
    contrasts: Dict[str, List[np.ndarray]] = {}
    sub_ids: Dict[str, set] = {}
    epoch_counts: Dict[str, int] = {}

    for data in all_data:
        epochs = data["epochs"].copy()
        t_rel = data["t_rel"]
        labels = data["mental_state"]

        ref_mask = labels == reference_state
        if ref_mask.sum() == 0:
            continue  # no reference state in this recording → skip

        session_std = float(np.nanstd(epochs))
        if session_std <= 0.0:
            session_std = 1.0
        epochs_z = epochs / session_std

        ref_mean = np.nanmean(epochs_z[ref_mask], axis=0)
        if len(t_rel) != len(ref_t):
            ref_mean = np.interp(ref_t, t_rel, ref_mean)

        for state in np.unique(labels):
            if state not in KEY_MENTAL_STATES:
                continue
            mask = labels == state
            if mask.sum() == 0:
                continue
            state_mean = np.nanmean(epochs_z[mask], axis=0)
            if len(t_rel) != len(ref_t):
                state_mean = np.interp(ref_t, t_rel, state_mean)
            contrasts.setdefault(state, []).append(state_mean - ref_mean)
            sub_ids.setdefault(state, set()).add(data["subject"])
            epoch_counts[state] = epoch_counts.get(state, 0) + int(mask.sum())

    grand: Dict[str, Tuple[np.ndarray, np.ndarray, int, int]] = {}
    for state, clist in contrasts.items():
        arr = np.array(clist)
        n = len(sub_ids[state])
        grand[state] = (
            np.nanmean(arr, axis=0),
            np.nanstd(arr, axis=0) / np.sqrt(n),
            n,
            epoch_counts[state],
        )
    return grand


def plot_treatment_comparison_signals(
    all_evoked: List[Dict],
    all_probe: List[Dict],
) -> None:
    """
    Overlay Placebo vs. Methylphenidate on the same axes for ERPD and the
    pre-probe tonic trajectory, collapsed across mental states.

    Shows the main treatment effect on signal shape directly — complementing
    the side-by-side mental-state panels in Plots 1–2. Methylphenidate = solid
    line, Placebo = dashed line, ± SEM shaded.
    """
    erpd_cfg = _SP["erpd"]
    pp_cfg = _SP["preprobe"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # --- Left panel: ERPD treatment overlay ---
    if all_evoked:
        grand = _compute_treatment_averages(
            all_evoked, bc_win=erpd_cfg["baseline_win"]
        )
        t_sec = all_evoked[0]["t_rel"] / 1000.0
        ax = axes[0]
        for treatment in sorted(grand):
            mean, sem, n_subs, n_epochs = grand[treatment]
            color = TREATMENT_COLORS.get(treatment, "#555555")
            ls = TREATMENT_LINESTYLES.get(treatment, "-")
            ax.plot(t_sec, mean, color=color, linewidth=2.0,
                    linestyle=ls, label=f"{treatment} (n={n_subs} sub)")
            ax.fill_between(
                t_sec, mean - sem, mean + sem, color=color, alpha=0.12
            )
        ax.axvline(0, color="black", linewidth=1.0, linestyle=":", alpha=0.7,
                   label="Stimulus onset")
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
        ax.set_xlabel("Time relative to trial onset (s)")
        ax.set_ylabel("Δ Pupil diameter (px)")
        ax.set_title("Evoked Pupil Response — Treatment Comparison")
        ax.legend(fontsize=9)
        ax.grid(axis="x", alpha=0.2)
    else:
        axes[0].set_visible(False)

    # --- Right panel: Pre-probe tonic trajectory treatment overlay ---
    if all_probe:
        # Global z-score (mirrors LMM normalize:"global") to preserve
        # between-session (treatment) differences in mean tonic level.
        probe_z = _global_normalize_probe_data(all_probe)
        grand = _compute_treatment_averages(probe_z, bc_win=None)
        t_sec = all_probe[0]["t_rel"] / 1000.0
        disp = t_sec >= pp_cfg["tmin_ms"] / 1000.0
        t_disp = t_sec[disp]
        sigma_s = float(pp_cfg.get("display_smooth_sigma_s", 0.0))
        ax = axes[1]
        for treatment in sorted(grand):
            mean, sem, n_subs, n_epochs = grand[treatment]
            color = TREATMENT_COLORS.get(treatment, "#555555")
            ls = TREATMENT_LINESTYLES.get(treatment, "-")
            mean_d = _smooth_display(mean[disp], t_disp, sigma_s)
            sem_d = _smooth_display(sem[disp], t_disp, sigma_s)
            ax.plot(t_disp, mean_d, color=color, linewidth=2.0,
                    linestyle=ls, label=f"{treatment} (n={n_subs} sub)")
            ax.fill_between(t_disp, mean_d - sem_d, mean_d + sem_d,
                            color=color, alpha=0.15)
        ax.axvline(0, color="black", linewidth=1.2, alpha=0.8, linestyle=":",
                   label="Probe onset")
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
        ax.set_xlabel("Time relative to probe onset (s)")
        smooth_note = f", smoothed σ={sigma_s}s" if sigma_s > 0 else ""
        ax.set_ylabel(f"Tonic pupil (global z{smooth_note})")
        ax.set_title("Pre-probe Tonic Trajectory — Treatment Comparison")
        ax.legend(fontsize=9)
        ax.grid(axis="x", alpha=0.2)
    else:
        axes[1].set_visible(False)

    fig.suptitle(
        "Treatment Effect on Pupil Signals (Placebo vs. Methylphenidate)",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    _save_fig(fig, "treatment_comparison_signals")
    plt.close(fig)


# === PLOT 7 — ERPD TREATMENT MAIN EFFECT =====================================

def plot_erpd_treatment_only(all_evoked: List[Dict]) -> None:
    """
    Grand-average ERPD comparing Placebo vs. Methylphenidate, collapsed over
    mental states.

    Parameters
    ----------
    all_evoked : List[Dict]
        Evoked epoch dicts from load_evoked_epochs_with_state.
    """
    erpd_cfg = _SP["erpd"]
    grand = _compute_treatment_averages(
        all_evoked,
        bc_win=erpd_cfg["baseline_win"],
        normalize_subjects=True,
    )
    if not grand:
        print("   [SKIP] ERPD treatment-only: no data")
        return

    t_sec = all_evoked[0]["t_rel"] / 1000.0
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for treatment in sorted(grand):
        mean, sem, n_subs, n_epochs = grand[treatment]
        color = TREATMENT_COLORS.get(treatment, "#555555")
        ls = TREATMENT_LINESTYLES.get(treatment, "-")
        ax.plot(t_sec, mean, color=color, linewidth=2.0, linestyle=ls,
                label=f"{treatment} (n={n_subs} sub)")
        ax.fill_between(t_sec, mean - sem, mean + sem, color=color, alpha=0.15)

    ax.axvline(0, color="black", linewidth=1.0, linestyle=":", alpha=0.7,
               label="Stimulus onset")
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
    ax.set_xlabel("Time relative to trial onset (s)")
    ax.set_ylabel("Δ Pupil (z, a.u.)")
    ax.set_title(
        "Grand-average ERPD — Treatment Main Effect",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    _save_fig(fig, "erpd_treatment_only")
    plt.close(fig)


# === PLOT 8 — ERPD MENTAL STATE MAIN EFFECT ==================================

def plot_erpd_mental_state_only(all_evoked: List[Dict]) -> None:
    """
    Grand-average ERPD for each mental state, collapsed over treatment.

    Parameters
    ----------
    all_evoked : List[Dict]
        Evoked epoch dicts from load_evoked_epochs_with_state.
    """
    erpd_cfg = _SP["erpd"]
    grand = _compute_state_only_averages(
        all_evoked,
        bc_win=erpd_cfg["baseline_win"],
        normalize_subjects=True,
    )
    if not grand:
        print("   [SKIP] ERPD mental-state-only: no data")
        return

    t_sec = all_evoked[0]["t_rel"] / 1000.0
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for state in PROBE_RESPONSE_ORDER:
        if state not in grand:
            continue
        mean, sem, n_subs, n_trials = grand[state]
        color = MENTAL_STATE_COLORS.get(state, "#555555")
        ax.plot(t_sec, mean, color=color, linewidth=1.8,
                label=f"{state} (n={n_subs} sub, {n_trials} trials)")
        ax.fill_between(t_sec, mean - sem, mean + sem, color=color, alpha=0.18)

    ax.axvline(0, color="black", linewidth=1.0, linestyle="--", alpha=0.7,
               label="Stimulus onset")
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
    ax.set_xlabel("Time relative to trial onset (s)")
    ax.set_ylabel("Δ Pupil (z, a.u.)")
    ax.set_title(
        "Grand-average ERPD — Mental State Main Effect",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    _save_fig(fig, "erpd_mental_state_only")
    plt.close(fig)


# === PLOT 9 — PRE-PROBE TREATMENT MAIN EFFECT ================================

def plot_preprobe_treatment_only(all_probe: List[Dict]) -> None:
    """
    Pre-probe tonic trajectory comparing Placebo vs. Methylphenidate,
    collapsed over mental states.

    Parameters
    ----------
    all_probe : List[Dict]
        Probe epoch dicts from load_probe_epochs_with_state.
    """
    pp_cfg = _SP["preprobe"]

    # Global z-score normalization (mirrors LMM normalize:"global") so that
    # between-session (treatment) differences in mean tonic level are preserved.
    # Per-epoch baseline correction would remove the chronic MPH elevation and
    # must NOT be applied here.
    probe_z = _global_normalize_probe_data(all_probe)
    grand = _compute_treatment_averages(probe_z, bc_win=None)
    if not grand:
        print("   [SKIP] Pre-probe treatment-only: no data")
        return

    t_sec = all_probe[0]["t_rel"] / 1000.0
    disp = t_sec >= pp_cfg["tmin_ms"] / 1000.0
    t_disp = t_sec[disp]
    sigma_s = float(pp_cfg.get("display_smooth_sigma_s", 0.0))
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for treatment in sorted(grand):
        mean, sem, n_subs, n_epochs = grand[treatment]
        color = TREATMENT_COLORS.get(treatment, "#555555")
        ls = TREATMENT_LINESTYLES.get(treatment, "-")
        mean_d = _smooth_display(mean[disp], t_disp, sigma_s)
        sem_d = _smooth_display(sem[disp], t_disp, sigma_s)
        ax.plot(t_disp, mean_d, color=color, linewidth=2.0, linestyle=ls,
                label=f"{treatment} (n={n_subs} sub)")
        ax.fill_between(t_disp, mean_d - sem_d, mean_d + sem_d,
                        color=color, alpha=0.15)

    ax.axvline(0, color="black", linewidth=1.2, alpha=0.8, linestyle=":",
               label="Probe onset")
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
    ax.set_xlabel("Time relative to probe onset (s)")
    smooth_note = f", smoothed σ={sigma_s}s" if sigma_s > 0 else ""
    ax.set_ylabel(f"Tonic pupil (global z{smooth_note})")
    ax.set_title(
        "Pre-probe Tonic Trajectory — Treatment Main Effect",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    _save_fig(fig, "preprobe_treatment_only")
    plt.close(fig)


# === PLOT 10 — PRE-PROBE MENTAL STATE MAIN EFFECT ============================

def plot_preprobe_mental_state_only(all_probe: List[Dict]) -> None:
    """
    Pre-probe tonic trajectory for each mental state, collapsed over treatment.

    Parameters
    ----------
    all_probe : List[Dict]
        Probe epoch dicts from load_probe_epochs_with_state.
    """
    pp_cfg = _SP["preprobe"]

    # Within-session contrast vs. on-task (reference category of the LMM).
    # For every recording that has both on-task and the target state, computes
    # (state_mean - on_task_mean) / session_std.  This mirrors the LMM fixed
    # effect of mental_state with the subject random intercept absorbed:
    # between-session / temporal confounds cancel in the subtraction so blank
    # only appears above zero if it genuinely has higher tonic pupil than
    # on-task within the same session.
    grand = _compute_state_contrast_averages(all_probe, reference_state="on-task")
    if not grand:
        print("   [SKIP] Pre-probe mental-state-only: no data")
        return

    t_sec = all_probe[0]["t_rel"] / 1000.0
    disp = t_sec >= pp_cfg["tmin_ms"] / 1000.0
    t_disp = t_sec[disp]
    sigma_s = float(pp_cfg.get("display_smooth_sigma_s", 0.0))
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for state in PROBE_RESPONSE_ORDER:
        if state not in grand:
            continue
        mean, sem, n_subs, n_probes = grand[state]
        color = MENTAL_STATE_COLORS.get(state, "#555555")
        lw = 2.0 if state == "on-task" else 1.8
        ls = "--" if state == "on-task" else "-"
        mean_d = _smooth_display(mean[disp], t_disp, sigma_s)
        sem_d = _smooth_display(sem[disp], t_disp, sigma_s)
        ax.plot(t_disp, mean_d, color=color, linewidth=lw, linestyle=ls,
                label=f"{state} (n={n_subs} sub, {n_probes} probes)")
        ax.fill_between(t_disp, mean_d - sem_d, mean_d + sem_d,
                        color=color, alpha=0.18)

    ax.axvline(0, color="black", linewidth=1.2, alpha=0.8, label="Probe onset")
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.5, linestyle="--")
    ax.set_xlabel("Time relative to probe onset (s)")
    smooth_note = f", smoothed σ={sigma_s}s" if sigma_s > 0 else ""
    ax.set_ylabel(f"Tonic pupil contrast vs. on-task (z{smooth_note})")
    ax.set_title(
        "Pre-probe Tonic Trajectory — Mental State (contrast vs. on-task)",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    _save_fig(fig, "preprobe_mental_state_only")
    plt.close(fig)


# === PLOT 11 — EPD DISTANCE TREATMENT MAIN EFFECT ============================

def plot_epd_distance_treatment_only() -> None:
    """
    Phasic EPD coefficient vs. distance to probe — treatment main effect.

    Shows Placebo vs. Methylphenidate collapsed across mental states.
    Uses the same trial set as plot_epd_distance_profile (correct Go trials,
    key mental states).
    """
    max_dist = _SP["distance_profile"]["max_distance"]
    all_trials = _load_evoked_trial_df()
    if all_trials is None:
        print("   [SKIP] EPD distance treatment-only: no evoked feature files")
        return

    all_trials = all_trials[all_trials["distance"].between(1, max_dist)]
    treatments = sorted(all_trials["treatment"].unique())

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for treatment in treatments:
        treat_df = all_trials[all_trials["treatment"] == treatment]
        sub_means = (
            treat_df.groupby(["subject", "distance"])["epd_glm_coef"]
            .mean()
            .reset_index()
        )
        dist_stats = (
            sub_means.groupby("distance")["epd_glm_coef"]
            .agg(mean="mean", sem=lambda x: x.std() / np.sqrt(len(x)))
            .reset_index()
            .sort_values("distance")
        )
        color = TREATMENT_COLORS.get(treatment, "#555555")
        ls = TREATMENT_LINESTYLES.get(treatment, "-")
        ax.plot(dist_stats["distance"], dist_stats["mean"],
                color=color, linewidth=1.8, linestyle=ls,
                marker="o", markersize=3, label=treatment)
        ax.fill_between(
            dist_stats["distance"],
            dist_stats["mean"] - dist_stats["sem"],
            dist_stats["mean"] + dist_stats["sem"],
            color=color, alpha=0.15,
        )

    ax.axvline(0, color="black", linewidth=1.0, linestyle="--",
               alpha=0.5, label="Probe")
    ax.set_xlabel("Trials before probe (distance)")
    ax.set_ylabel("EPD coefficient (phasic amplitude)")
    ax.invert_xaxis()
    ax.legend(fontsize=9)
    ax.grid(axis="both", alpha=0.2)
    ax.set_title(
        "Phasic Pupil Response vs. Distance to Probe — Treatment Main Effect",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    _save_fig(fig, "epd_distance_treatment_only")
    plt.close(fig)


# === PLOT 12 — EPD DISTANCE MENTAL STATE MAIN EFFECT =========================

def plot_epd_distance_mental_state_only() -> None:
    """
    Phasic EPD coefficient vs. distance to probe — mental state main effect.

    Shows all key mental states collapsed across treatments.
    """
    max_dist = _SP["distance_profile"]["max_distance"]
    all_trials = _load_evoked_trial_df()
    if all_trials is None:
        print(
            "   [SKIP] EPD distance mental-state-only: no evoked feature files"
        )
        return

    all_trials = all_trials[all_trials["distance"].between(1, max_dist)]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for state in PROBE_RESPONSE_ORDER:
        state_df = all_trials[all_trials["mental_state"] == state]
        if len(state_df) == 0:
            continue

        sub_means = (
            state_df.groupby(["subject", "distance"])["epd_glm_coef"]
            .mean()
            .reset_index()
        )
        dist_stats = (
            sub_means.groupby("distance")["epd_glm_coef"]
            .agg(mean="mean", sem=lambda x: x.std() / np.sqrt(len(x)))
            .reset_index()
            .sort_values("distance")
        )
        color = MENTAL_STATE_COLORS.get(state, "#555555")
        ax.plot(dist_stats["distance"], dist_stats["mean"],
                color=color, linewidth=1.6, marker="o", markersize=3,
                label=state)
        ax.fill_between(
            dist_stats["distance"],
            dist_stats["mean"] - dist_stats["sem"],
            dist_stats["mean"] + dist_stats["sem"],
            color=color, alpha=0.15,
        )

    ax.axvline(0, color="black", linewidth=1.0, linestyle="--",
               alpha=0.5, label="Probe")
    ax.set_xlabel("Trials before probe (distance)")
    ax.set_ylabel("EPD coefficient (phasic amplitude)")
    ax.invert_xaxis()
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(axis="both", alpha=0.2)
    ax.set_title(
        "Phasic Pupil Response vs. Distance to Probe — Mental State Main Effect",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    _save_fig(fig, "epd_distance_mental_state_only")
    plt.close(fig)


# === PLOT 13 — BLINK METRICS TREATMENT MAIN EFFECT ===========================

def plot_blink_metrics_treatment_only() -> None:
    """
    Blink rate and blink duration vs. distance to probe — treatment main effect.

    Shows Placebo vs. Methylphenidate collapsed across mental states.
    """
    max_dist = _SP["distance_profile"]["max_distance"]
    all_trials = _load_evoked_trial_df()
    if all_trials is None:
        print(
            "   [SKIP] Blink metrics treatment-only: no evoked feature files"
        )
        return

    all_trials = all_trials[all_trials["distance"].between(1, max_dist)]
    treatments = sorted(all_trials["treatment"].unique())

    metrics = [
        ("blink_rate_per_min", "Blink Rate (/min)"),
        ("blink_duration_ms",  "Blink Duration (ms)"),
    ]

    fig, axes = plt.subplots(
        len(metrics), 1, figsize=(7, 4 * len(metrics)), squeeze=False
    )

    for row_idx, (metric, metric_label) in enumerate(metrics):
        ax = axes[row_idx][0]
        for treatment in treatments:
            treat_df = all_trials[all_trials["treatment"] == treatment]
            sub_means = (
                treat_df.groupby(["subject", "distance"])[metric]
                .mean()
                .reset_index()
            )
            dist_stats = (
                sub_means.groupby("distance")[metric]
                .agg(mean="mean", sem=lambda x: x.std() / np.sqrt(len(x)))
                .reset_index()
                .sort_values("distance")
            )
            color = TREATMENT_COLORS.get(treatment, "#555555")
            ls = TREATMENT_LINESTYLES.get(treatment, "-")
            ax.plot(dist_stats["distance"], dist_stats["mean"],
                    color=color, linewidth=1.8, linestyle=ls,
                    marker="o", markersize=3, label=treatment)
            ax.fill_between(
                dist_stats["distance"],
                dist_stats["mean"] - dist_stats["sem"],
                dist_stats["mean"] + dist_stats["sem"],
                color=color, alpha=0.15,
            )
        ax.axvline(0, color="black", linewidth=1.0, linestyle="--", alpha=0.5)
        ax.invert_xaxis()
        ax.set_xlabel("Trials before probe (distance)")
        ax.set_ylabel(metric_label)
        ax.grid(axis="both", alpha=0.2)
        if row_idx == 0:
            ax.legend(fontsize=9)

    fig.suptitle(
        "Blink Metrics vs. Distance to Probe — Treatment Main Effect",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    _save_fig(fig, "blink_metrics_treatment_only")
    plt.close(fig)


# === PLOT 14 — BLINK METRICS MENTAL STATE MAIN EFFECT ========================

def plot_blink_metrics_mental_state_only() -> None:
    """
    Blink rate and blink duration vs. distance to probe — mental state main
    effect.

    Shows all key mental states collapsed across treatments.
    """
    max_dist = _SP["distance_profile"]["max_distance"]
    all_trials = _load_evoked_trial_df()
    if all_trials is None:
        print(
            "   [SKIP] Blink metrics mental-state-only: no evoked feature files"
        )
        return

    all_trials = all_trials[all_trials["distance"].between(1, max_dist)]

    metrics = [
        ("blink_rate_per_min", "Blink Rate (/min)"),
        ("blink_duration_ms",  "Blink Duration (ms)"),
    ]

    fig, axes = plt.subplots(
        len(metrics), 1, figsize=(7, 4 * len(metrics)), squeeze=False
    )

    for row_idx, (metric, metric_label) in enumerate(metrics):
        ax = axes[row_idx][0]
        for state in PROBE_RESPONSE_ORDER:
            state_df = all_trials[all_trials["mental_state"] == state]
            if len(state_df) == 0:
                continue

            sub_means = (
                state_df.groupby(["subject", "distance"])[metric]
                .mean()
                .reset_index()
            )
            dist_stats = (
                sub_means.groupby("distance")[metric]
                .agg(mean="mean", sem=lambda x: x.std() / np.sqrt(len(x)))
                .reset_index()
                .sort_values("distance")
            )
            color = MENTAL_STATE_COLORS.get(state, "#555555")
            ax.plot(dist_stats["distance"], dist_stats["mean"],
                    color=color, linewidth=1.6, marker="o", markersize=3,
                    label=state)
            ax.fill_between(
                dist_stats["distance"],
                dist_stats["mean"] - dist_stats["sem"],
                dist_stats["mean"] + dist_stats["sem"],
                color=color, alpha=0.15,
            )
        ax.axvline(0, color="black", linewidth=1.0, linestyle="--", alpha=0.5)
        ax.invert_xaxis()
        ax.set_xlabel("Trials before probe (distance)")
        ax.set_ylabel(metric_label)
        ax.grid(axis="both", alpha=0.2)
        if row_idx == 0:
            ax.legend(fontsize=7.5, loc="upper left")

    fig.suptitle(
        "Blink Metrics vs. Distance to Probe — Mental State Main Effect",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    _save_fig(fig, "blink_metrics_mental_state_only")
    plt.close(fig)


# === MAIN ====================================================================

def _run_variant_plots() -> None:
    """Generate all signal-level plots for the active variant (set on _VARIANT_NAME)."""
    figures_dir = _resolved_figures_dir()
    os.makedirs(figures_dir, exist_ok=True)

    # ── Load epoch data ──────────────────────────────────────────────────────
    print("\nDiscovering epoch files...")
    probe_pairs = find_epoch_files("probe")
    evoked_pairs = find_epoch_files("evoked")
    print(f"   {len(probe_pairs)} probe epoch files, "
          f"{len(evoked_pairs)} evoked epoch files")

    all_probe = [
        load_probe_epochs_with_state(sub, ses, npz, tsv)
        for sub, ses, task, npz, tsv in probe_pairs
    ]
    all_probe = [d for d in all_probe if d is not None]

    all_evoked = [
        load_evoked_epochs_with_state(sub, ses, npz, tsv)
        for sub, ses, task, npz, tsv in evoked_pairs
    ]
    all_evoked = [d for d in all_evoked if d is not None]

    # ── Plot 1 — Grand-average ERPD ─────────────────────────────────────────
    print("\nPlot 1 — Grand-average ERPD by mental state...")
    if all_evoked:
        plot_erpd_by_mental_state(all_evoked)
    else:
        print("   [SKIP] No evoked epoch data found")

    # ── Plot 2 — Pre-probe tonic trajectory ──────────────────────────────────
    print("\nPlot 2 — Pre-probe tonic trajectory by mental state...")
    if all_probe:
        plot_preprobe_trajectory(all_probe)
    else:
        print("   [SKIP] No probe epoch data found")

    # ── Plot 3 — EPD distance profile ────────────────────────────────────────
    print("\nPlot 3 — Phasic EPD profile vs. distance to probe...")
    plot_epd_distance_profile()

    # ── Plot 4 — Blink raster ────────────────────────────────────────────────
    print("\nPlot 4 — Blink raster aligned to probe onset...")
    plot_blink_raster()

    # ── Plot 5 — Blink metrics distance profile ──────────────────────────────
    print("\nPlot 5 — Blink rate + blink duration vs. distance to probe...")
    plot_blink_metrics_distance_profile()

    # ── Plot 6 — Treatment comparison overlay ────────────────────────────────
    print("\nPlot 6 — Treatment comparison overlay (Placebo vs. MPH)...")
    if all_evoked or all_probe:
        plot_treatment_comparison_signals(all_evoked, all_probe)
    else:
        print("   [SKIP] No epoch data for treatment comparison")

    # ── Plots 7–8: ERPD main effects ─────────────────────────────────────────
    print("\nPlot 7 — ERPD treatment main effect...")
    if all_evoked:
        plot_erpd_treatment_only(all_evoked)
    else:
        print("   [SKIP] No evoked epoch data found")

    print("\nPlot 8 — ERPD mental state main effect...")
    if all_evoked:
        plot_erpd_mental_state_only(all_evoked)
    else:
        print("   [SKIP] No evoked epoch data found")

    # ── Plots 9–10: Pre-probe main effects ───────────────────────────────────
    print("\nPlot 9 — Pre-probe tonic treatment main effect...")
    if all_probe:
        plot_preprobe_treatment_only(all_probe)
    else:
        print("   [SKIP] No probe epoch data found")

    print("\nPlot 10 — Pre-probe tonic mental state main effect...")
    if all_probe:
        plot_preprobe_mental_state_only(all_probe)
    else:
        print("   [SKIP] No probe epoch data found")

    # ── Plots 11–12: EPD distance main effects ───────────────────────────────
    print("\nPlot 11 — EPD distance treatment main effect...")
    plot_epd_distance_treatment_only()

    print("\nPlot 12 — EPD distance mental state main effect...")
    plot_epd_distance_mental_state_only()

    # ── Plots 13–14: Blink metrics main effects ──────────────────────────────
    print("\nPlot 13 — Blink metrics treatment main effect...")
    plot_blink_metrics_treatment_only()

    print("\nPlot 14 — Blink metrics mental state main effect...")
    plot_blink_metrics_mental_state_only()

    print(f"\n  ✓ Variant complete  →  {figures_dir}")


def main() -> None:
    """Generate signal-level plots for every preprocessing variant."""
    global _VARIANT_NAME

    print("=" * 80)
    print("02 — PUPIL SIGNAL-LEVEL PLOTS")
    print("=" * 80)

    variants = _CFG.get("variants") or [{"name": None}]
    for variant in variants:
        _VARIANT_NAME = variant.get("name")
        label = _VARIANT_NAME or "(legacy / no variant)"
        print("\n" + "=" * 80)
        print(f"  VARIANT: {label}")
        print("=" * 80)
        _run_variant_plots()

    print("\n" + "=" * 80)
    print("✓ SIGNAL PLOTS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
