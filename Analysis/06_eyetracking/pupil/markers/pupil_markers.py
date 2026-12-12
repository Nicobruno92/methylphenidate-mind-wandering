"""
Pupil Markers / Feature Extraction Pipeline — Wandering Mind Study
===================================================================

Stage 2 of the pupillometry pipeline.

Loads the preprocessed `PupilData` pickle and events metadata from Stage 1.
Computes and exports aggregated pupillometry markers:
- Plotting separated Event-Related Pupil Dilations (ERPDs) for distinct conditions.
- Base Pupil Diameter (BPD, tonic) just before probes.
- Evoked Pupil Diameter (EPD, phasic) during standard task trials.

Outputs
-------
data/derivatives/sub-XX/ses-Y/pupil/
  - *_desc-probe_features.tsv        (Per-probe tonic features)
  - *_desc-evoked_features.tsv       (Per-trial phasic features)
  - *_desc-erpds_qa.pdf              (Condition-separated ERPD plots)
"""

from __future__ import annotations
import argparse
import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
import pypillometry as pp

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR.parent / "preprocessing"))
from utils.qa_report import PupilQAReporter, STATUS_SUCCESS, STATUS_ERROR, STATUS_SKIPPED
from utils.mne_to_pypillometry import select_eye_for_window

# We do not use PupilDataFinder for Stage 2. We just scan derivatives.

def load_config(config_path: str | Path | None = None) -> dict:
    """
    Load YAML configuration file.

    Parameters
    ----------
    config_path : str | Path | None
        Path to the `config.yaml` file. If None, it defaults to the `config.yaml`
        located in the same directory as this script.

    Returns
    -------
    dict
        Parsed configuration dictionary with resolved absolute paths for
        `data_root` and `derivatives_root`.
    """
    if config_path is None:
        config_path = _SCRIPT_DIR / "config.yaml"
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    def _abs(p): return (_SCRIPT_DIR / p).resolve()
    if "data_root" in cfg["project"]:
        cfg["project"]["data_root"] = _abs(cfg["project"]["data_root"])
    if "derivatives_root" in cfg["project"]:
        cfg["project"]["derivatives_root"] = _abs(cfg["project"]["derivatives_root"])
    if "features_root" in cfg["project"]:
        cfg["project"]["features_root"] = _abs(cfg["project"]["features_root"])
    return cfg


def get_window(signal: np.ndarray, times_ms: np.ndarray, onset_ms: float, tmin_ms: float, tmax_ms: float) -> np.ndarray:
    """
    Slice the signal array given a temporal interval relative to an event onset.

    Parameters
    ----------
    signal : np.ndarray
        The continuous physiological signal (e.g., pupil diameter).
    times_ms : np.ndarray
        Array of timestamps in milliseconds corresponding to the signal samples.
    onset_ms : float
        The reference event timestamp in milliseconds.
    tmin_ms : float
        The start of the window relative to `onset_ms` (e.g., -500 for 500 ms before).
    tmax_ms : float
        The end of the window relative to `onset_ms` (e.g., 1500 for 1.5 s after).

    Returns
    -------
    np.ndarray
        The sliced segment spanning the requested timeframe. Returns `[np.nan]` if empty.
    """
    idx = (times_ms >= onset_ms + tmin_ms) & (times_ms <= onset_ms + tmax_ms)
    window = signal[idx]
    if len(window) == 0:
        return np.array([np.nan])
    return window


# ---------------------------------------------------------------------------
# Timeseries QA helpers
# ---------------------------------------------------------------------------

def _make_epochs(
    signal: np.ndarray,
    times_ms: np.ndarray,
    onsets_ms: np.ndarray,
    tmin_ms: float,
    tmax_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract time-locked signal epochs around a list of event onsets.

    Parameters
    ----------
    signal : np.ndarray
        Continuous 1-D signal.
    times_ms : np.ndarray
        Corresponding timestamps in milliseconds.
    onsets_ms : np.ndarray
        Event onset times in milliseconds.
    tmin_ms, tmax_ms : float
        Window boundaries relative to each onset (ms).

    Returns
    -------
    epochs : np.ndarray, shape (n_events, n_samples)
        Each row is one baseline-uncorrected epoch, NaN-padded at edges.
    t_rel : np.ndarray, shape (n_samples,)
        Time axis in milliseconds relative to onset.
    """
    dt = float(np.median(np.diff(times_ms)))
    n_samp = int(round((tmax_ms - tmin_ms) / dt)) + 1
    t_rel = np.linspace(tmin_ms, tmax_ms, n_samp)
    epochs = []
    for onset in onsets_ms:
        t_abs = onset + t_rel
        epoch = np.interp(t_abs, times_ms, signal, left=np.nan, right=np.nan)
        epoch[t_abs < times_ms[0]] = np.nan
        epoch[t_abs > times_ms[-1]] = np.nan
        epochs.append(epoch)
    return np.array(epochs), t_rel


def _epoch_mean_sem(epochs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Column-wise mean and SEM of an epoch matrix, ignoring NaN.

    Parameters
    ----------
    epochs : np.ndarray, shape (n, t)

    Returns
    -------
    mean, sem : np.ndarray, shape (t,)
    """
    n_valid = np.sum(~np.isnan(epochs), axis=0).clip(min=1)
    mean = np.nanmean(epochs, axis=0)
    sem = np.nanstd(epochs, axis=0) / np.sqrt(n_valid)
    return mean, sem


def _assign_trial_ontask(
    events_df: pd.DataFrame,
    probe_label: str,
    trial_prefixes: tuple,
) -> pd.Series:
    """
    Assign to each event the ontask category parsed from the trial_type string.

    For probe events the ontask category is embedded in the trial_type itself:
    ``"THOUGHT_PROBE/probe-N/ONTASK/on-task/..."`` — field [2] is the binary
    category (e.g., ``"ONTASK"`` or ``"OFFTASK"``).

    For trial events the category is propagated from the most recent preceding
    probe.  Events with no preceding probe receive NaN.

    Parameters
    ----------
    events_df : pd.DataFrame
        Full events table (columns: onset, duration, trial_type).
        No ``ontask`` column is expected or required.
    probe_label : str
        Substring identifying probe trial_type (e.g. ``'THOUGHT_PROBE'``).
    trial_prefixes : tuple of str
        Prefixes identifying trial events (e.g. ``('go/', 'nogo/')``).

    Returns
    -------
    pd.Series
        Binary ontask category (``'ONTASK'`` / ``'OFFTASK'``) for each row,
        NaN where not determinable.
    """
    out = pd.Series(np.nan, index=events_df.index, dtype=object)

    probe_mask = events_df["trial_type"].str.contains(probe_label, na=False)
    probe_df = events_df[probe_mask].copy()

    # For probe events: field [2] holds the binary category
    # "THOUGHT_PROBE/probe-N/ONTASK/on-task/..." → field [2] = "ONTASK" or "OFFTASK"
    for idx in probe_df.index:
        fields = str(events_df.at[idx, "trial_type"]).split("/")
        out[idx] = fields[2] if len(fields) > 2 else "UNKNOWN"

    # For trial events: field [5] holds the binary category, embedded by the experiment
    # software from the *following* probe at the end of the trial block.
    # "go/correct/probe-N/trial-M/distance-D/ONTASK/on-task/..." → field [5] = "ONTASK"
    # This is the correct pre-registered label — do NOT propagate from preceding probe.
    for idx, row in events_df.iterrows():
        if str(row.get("trial_type", "")).startswith(trial_prefixes):
            fields = str(row["trial_type"]).split("/")
            out[idx] = fields[5] if len(fields) > 5 else "UNKNOWN"

    return out


def _assign_trial_probe_response(
    events_df: pd.DataFrame,
    probe_label: str,
    trial_prefixes: tuple,
) -> pd.Series:
    """
    Assign to each event the 7-level probe_response label parsed from trial_type.

    The 7 mental-state categories (pre-registered, see CLAUDE.md §3):
    ``on-task | about-task | distracted | deliberate | spontaneous | blank | asleep``.

    For probe events the label is field [3] of the trial_type string:
    ``"THOUGHT_PROBE/probe-N/ONTASK/on-task/…"``.
    For trial events the label is field [6]:
    ``"go/correct/probe-N/trial-M/distance-D/ONTASK/on-task/…"``.
    """
    out = pd.Series(np.nan, index=events_df.index, dtype=object)

    probe_mask = events_df["trial_type"].str.contains(probe_label, na=False)
    for idx in events_df[probe_mask].index:
        fields = str(events_df.at[idx, "trial_type"]).split("/")
        out[idx] = fields[3] if len(fields) > 3 else "UNKNOWN"

    for idx, row in events_df.iterrows():
        if str(row.get("trial_type", "")).startswith(trial_prefixes):
            fields = str(row["trial_type"]).split("/")
            out[idx] = fields[6] if len(fields) > 6 else "UNKNOWN"

    return out


def _plot_probe_timeseries_qa(
    eye_signals: dict[str, np.ndarray],
    times_ms: np.ndarray,
    eye_baselines: dict[str, np.ndarray],
    probe_events_df: pd.DataFrame,
    probe_cfg: dict,
    base_name: str,
    qa_dir: Path,
    selected_eye: str,
) -> None:
    """
    Generate pre-probe timeseries QA figure.

    One panel per ontask group (ONTASK / OFFTASK).  Each panel overlays
    both eyes: left (blue) and right (orange).  Selected eye is drawn
    solid with individual traces; the other eye is dashed, mean ± SEM
    only.  BPD tonic baseline is shown per eye as a dotted line.
    Epochs are baseline-corrected using the mean of the [-500, 0] ms
    window before probe onset.

    Epoch matrices for the selected eye are also saved as compressed
    NumPy arrays for the cross-session comparison step.

    Parameters
    ----------
    eye_signals : dict[str, np.ndarray]
        Preprocessed pupil signal keyed by eye name ('left', 'right').
    times_ms : np.ndarray
        Signal timestamps in milliseconds.
    eye_baselines : dict[str, np.ndarray]
        Tonic BPD baseline at original sampling rate, keyed by eye name.
    probe_events_df : pd.DataFrame
        Rows from events_df corresponding to probe events.
    probe_cfg : dict
        'probes' section from config.
    base_name : str
        BIDS base filename prefix.
    qa_dir : Path
        Directory to save outputs.
    """
    if probe_events_df.empty:
        return

    tmin_ms = float(probe_cfg.get("tmin_ms", -12000.0))
    tmax_ms = float(probe_cfg.get("tmax_ms", 0.0))
    onsets_ms = probe_events_df["onset"].values * 1000.0

    EYE_COLORS = {"left": "#1565C0", "right": "#E65100"}

    # Build per-eye epoch arrays and baseline-correct each
    eye_epochs: dict[str, np.ndarray] = {}
    eye_bl_epochs: dict[str, np.ndarray] = {}
    t_rel = None
    for eye_name, sig in eye_signals.items():
        ep, t_rel = _make_epochs(sig, times_ms, onsets_ms, tmin_ms, tmax_ms)
        eye_epochs[eye_name] = ep
    for eye_name, bl in eye_baselines.items():
        ep_bl, _ = _make_epochs(bl, times_ms, onsets_ms, tmin_ms, tmax_ms)
        eye_bl_epochs[eye_name] = ep_bl

    if t_rel is None:
        return

    bc_mask = (t_rel >= -500) & (t_rel <= 0)
    for eye_name, ep in eye_epochs.items():
        for i in range(len(ep)):
            bc_val = np.nanmean(ep[i, bc_mask])
            if np.isfinite(bc_val):
                ep[i] -= bc_val

    if "ontask" in probe_events_df.columns:
        ontask_labels = probe_events_df["ontask"].fillna("UNKNOWN").values.astype(str)
    else:
        ontask_labels = np.array(["ALL"] * len(onsets_ms))

    groups = sorted(set(ontask_labels), key=lambda x: (x != "ONTASK", x))
    t_sec = t_rel / 1000.0

    fig, axes = plt.subplots(len(groups), 1, figsize=(13, 4 * len(groups)),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes.ravel()

    for ax, grp in zip(axes, groups):
        mask = ontask_labels == grp

        for eye_name, ep in eye_epochs.items():
            color = EYE_COLORS.get(eye_name, "#546E7A")
            ls = "-" if eye_name == selected_eye else "--"
            lw = 2.0 if eye_name == selected_eye else 1.5
            star = " ★" if eye_name == selected_eye else ""
            ep_grp = ep[mask]

            # Individual traces for selected eye only
            if eye_name == selected_eye:
                for row in ep_grp:
                    ax.plot(t_sec, row, color=color, alpha=0.12, linewidth=0.6)

            if len(ep_grp) > 0:
                m, s = _epoch_mean_sem(ep_grp)
                ax.plot(t_sec, m, color=color, linewidth=lw, linestyle=ls,
                        label=f"{eye_name}{star} (n={mask.sum()})")
                ax.fill_between(t_sec, m - s, m + s, color=color, alpha=0.18)

            # BPD baseline for this eye (dotted, same color)
            if eye_name in eye_bl_epochs:
                bl_grp = eye_bl_epochs[eye_name][mask]
                if len(bl_grp) > 0:
                    bm, _ = _epoch_mean_sem(bl_grp)
                    ax.plot(t_sec, bm, color=color, linewidth=1.0, linestyle=":",
                            alpha=0.65, label=f"BPD ({eye_name})")

        ax.axvline(0, color="black", linewidth=1.5, label="Probe onset")
        ax.set_ylabel("\u0394 Pupil diameter (px)")
        ax.set_title(f"{grp}  —  n={mask.sum()} probes")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(axis="x", alpha=0.25)

    axes[-1].set_xlabel("Time relative to probe onset (s)")
    fig.suptitle(f"Pre-probe pupil timeseries — {base_name}", fontsize=11, fontweight="bold")
    plt.tight_layout()

    out_pdf = qa_dir / f"{base_name}_desc-probe-timeseries_qa.pdf"
    fig.savefig(str(out_pdf), dpi=120)
    plt.close(fig)
    print(f"  Saved probe timeseries QA : {out_pdf.name}")

    # Save epoch matrices for the selected eye only (cross-session comparison)
    np.savez_compressed(
        str(qa_dir / f"{base_name}_desc-probe-epochs_qa.npz"),
        epochs=eye_epochs[selected_eye],
        t_rel=t_rel,
        ontask=ontask_labels,
    )


def _plot_evoked_timeseries_qa(
    eye_signals: dict[str, np.ndarray],
    times_ms: np.ndarray,
    trial_events_df: pd.DataFrame,
    evoked_cfg: dict,
    base_name: str,
    qa_dir: Path,
    selected_eye: str,
) -> None:
    """
    Generate stimulus-locked evoked timeseries QA figure.

    Grid layout: rows = ontask groups, columns = trial conditions (go / nogo).
    Each cell overlays both eyes: left (blue) and right (orange).
    Selected eye is drawn solid with individual traces; the other eye is
    dashed, mean ± SEM only.
    Epochs are baseline-corrected using the [-200, 0] ms pre-stimulus window.

    Epoch matrices for the selected eye are also saved as compressed
    NumPy arrays for the cross-session comparison step.

    Parameters
    ----------
    eye_signals : dict[str, np.ndarray]
        Preprocessed pupil signal keyed by eye name ('left', 'right').
    times_ms : np.ndarray
        Signal timestamps in milliseconds.
    trial_events_df : pd.DataFrame
        Rows from events_df for trial events, must include 'ontask' column.
    evoked_cfg : dict
        'evoked' section from config.
    base_name : str
        BIDS base filename prefix.
    qa_dir : Path
        Directory to save outputs.
    selected_eye : str
        Eye name used for analysis ('left' or 'right').
    """
    if trial_events_df.empty:
        return

    tmin_ms = -500.0
    tmax_ms = float(evoked_cfg.get("response_win", [0, 1500])[1])
    onsets_ms = trial_events_df["onset"].values * 1000.0

    EYE_COLORS = {"left": "#1565C0", "right": "#E65100"}

    # Build per-eye epoch arrays and baseline-correct
    eye_epochs: dict[str, np.ndarray] = {}
    t_rel = None
    for eye_name, sig in eye_signals.items():
        ep, t_rel = _make_epochs(sig, times_ms, onsets_ms, tmin_ms, tmax_ms)
        eye_epochs[eye_name] = ep

    if t_rel is None:
        return

    bc_mask = (t_rel >= -200) & (t_rel <= 0)
    for eye_name, ep in eye_epochs.items():
        for i in range(len(ep)):
            bc_val = np.nanmean(ep[i, bc_mask])
            if np.isfinite(bc_val):
                ep[i] -= bc_val

    conditions = trial_events_df["trial_type"].str.split("/").str[0].values.astype(str)
    if "ontask" in trial_events_df.columns:
        ontask_labels = trial_events_df["ontask"].fillna("UNKNOWN").values.astype(str)
    else:
        ontask_labels = np.array(["ALL"] * len(onsets_ms))

    unique_ontask = sorted(set(ontask_labels), key=lambda x: (x != "ONTASK", x))
    unique_conds = sorted(set(conditions))
    n_rows = len(unique_ontask)
    n_cols = len(unique_conds)
    t_sec = t_rel / 1000.0

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 4 * n_rows),
                             sharex=True, sharey=True, squeeze=False)

    for r_i, ot in enumerate(unique_ontask):
        for c_i, cond in enumerate(unique_conds):
            ax = axes[r_i][c_i]
            cond_ot_mask = (conditions == cond) & (ontask_labels == ot)

            for eye_name, ep in eye_epochs.items():
                color = EYE_COLORS.get(eye_name, "#546E7A")
                ls = "-" if eye_name == selected_eye else "--"
                lw = 2.0 if eye_name == selected_eye else 1.5
                star = " ★" if eye_name == selected_eye else ""
                ep_sel = ep[cond_ot_mask]

                # Individual traces for selected eye only
                if eye_name == selected_eye:
                    for row in ep_sel:
                        ax.plot(t_sec, row, color=color, alpha=0.10, linewidth=0.5)

                if len(ep_sel) > 0:
                    m, s = _epoch_mean_sem(ep_sel)
                    ax.plot(t_sec, m, color=color, linewidth=lw, linestyle=ls,
                            label=f"{eye_name}{star} (n={cond_ot_mask.sum()})")
                    ax.fill_between(t_sec, m - s, m + s, color=color, alpha=0.15)

            ax.axvline(0, color="black", linewidth=1.2, linestyle="--", alpha=0.7)
            ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
            ax.set_title(f"{cond.upper()} — {ot}  (n={cond_ot_mask.sum()})")
            ax.legend(fontsize=8, loc="upper right")
            ax.grid(axis="x", alpha=0.25)

        axes[r_i][0].set_ylabel("\u0394 Pupil diameter (px)")

    for c_i in range(n_cols):
        axes[-1][c_i].set_xlabel("Time relative to stimulus onset (s)")

    fig.suptitle(f"Evoked pupil timeseries — {base_name}", fontsize=11, fontweight="bold")
    plt.tight_layout()

    out_pdf = qa_dir / f"{base_name}_desc-evoked-timeseries_qa.pdf"
    fig.savefig(str(out_pdf), dpi=120)
    plt.close(fig)
    print(f"  Saved evoked timeseries QA : {out_pdf.name}")

    # Save epoch matrices for the selected eye only (cross-session comparison)
    np.savez_compressed(
        str(qa_dir / f"{base_name}_desc-evoked-epochs_qa.npz"),
        epochs=eye_epochs[selected_eye],
        t_rel=t_rel,
        conditions=conditions,
        ontask=ontask_labels,
    )


def _plot_session_comparison_qa(
    subject: str,
    task: str,
    features_root: Path,
    variant_name: str = "preprocessed",
) -> None:
    """
    Generate cross-session QA comparison figure for one subject and task.

    Loads the pre-probe and evoked epoch .npz files saved per session and
    overlays session-A (solid) vs session-B (dashed) traces for each
    ontask group.  Saved to features_root/sub-XX/qa/.

    Parameters
    ----------
    subject : str
        Subject identifier (e.g. '06').
    task : str
        Task identifier (e.g. 'sartvisual').
    features_root : Path
        Root of the features output tree (same root used by process_subject_session_task).
    """
    # Discover all sessions that have .npz QA files for this subject/task
    sub_dir = features_root / f"sub-{subject}"
    session_data: dict[str, dict] = {}  # session -> {probe: npz, evoked: npz}

    for ses_dir in sorted(sub_dir.glob("ses-*")):
        session = ses_dir.name.replace("ses-", "")
        qa_dir = ses_dir / "pupil" / "qa"
        base = f"sub-{subject}_ses-{session}_task-{task}_variant-{variant_name}"
        probe_npz = qa_dir / f"{base}_desc-probe-epochs_qa.npz"
        evoked_npz = qa_dir / f"{base}_desc-evoked-epochs_qa.npz"
        if probe_npz.exists() or evoked_npz.exists():
            session_data[session] = {"probe": probe_npz, "evoked": evoked_npz}

    if len(session_data) < 2:
        return  # need at least 2 sessions to compare

    sessions = sorted(session_data.keys())
    ses_styles = [("-", 1.8), ("--", 1.8), (":", 1.5), ("-.", 1.5)]
    ses_colors = ["#1565C0", "#2E7D32", "#E65100", "#6A1B9A"]
    group_order = ["ONTASK", "OFFTASK", "ALL", "UNKNOWN"]
    grp_colors = {"ONTASK": "#1565C0", "OFFTASK": "#C62828", "ALL": "#2E7D32", "UNKNOWN": "#757575"}

    # --- Pre-probe comparison ---
    probe_arrays = {}
    for ses in sessions:
        path = session_data[ses]["probe"]
        if path.exists():
            probe_arrays[ses] = dict(np.load(str(path), allow_pickle=True))

    if len(probe_arrays) >= 2:
        all_groups = sorted(
            set(g for d in probe_arrays.values() for g in d["ontask"]),
            key=lambda x: group_order.index(x) if x in group_order else 99,
        )
        fig, axes = plt.subplots(len(all_groups), 1,
                                 figsize=(13, 4 * len(all_groups)),
                                 sharex=True, sharey=True, squeeze=False)
        axes = axes.ravel()

        for ax, grp in zip(axes, all_groups):
            for ses, (ls, lw) in zip(sessions, ses_styles):
                if ses not in probe_arrays:
                    continue
                d = probe_arrays[ses]
                mask = d["ontask"] == grp
                ep = d["epochs"][mask]
                t_sec = d["t_rel"] / 1000.0
                color = ses_colors[sessions.index(ses)]
                if len(ep) == 0:
                    continue
                m, s = _epoch_mean_sem(ep)
                ax.plot(t_sec, m, color=color, linewidth=lw, linestyle=ls,
                        label=f"ses-{ses} (n={mask.sum()})")
                ax.fill_between(t_sec, m - s, m + s, color=color, alpha=0.15)

            ax.axvline(0, color="black", linewidth=1.2)
            ax.set_ylabel("\u0394 Pupil diameter (px)")
            ax.set_title(f"{grp}")
            ax.legend(fontsize=9)
            ax.grid(axis="x", alpha=0.25)

        axes[-1].set_xlabel("Time relative to probe onset (s)")
        fig.suptitle(f"Pre-probe timeseries — Session comparison\nsub-{subject}  task-{task}",
                     fontsize=11, fontweight="bold")
        plt.tight_layout()
        out_dir = sub_dir / "qa"
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out_dir / f"sub-{subject}_task-{task}_variant-{variant_name}_desc-probe-session-comparison_qa.pdf"), dpi=120)
        plt.close(fig)
        print(f"  Saved session comparison (probe) for sub-{subject} task-{task}")

    # --- Evoked comparison ---
    evoked_arrays = {}
    for ses in sessions:
        path = session_data[ses]["evoked"]
        if path.exists():
            evoked_arrays[ses] = dict(np.load(str(path), allow_pickle=True))

    if len(evoked_arrays) >= 2:
        all_conds = sorted(set(c for d in evoked_arrays.values() for c in d["conditions"]))
        all_groups = sorted(
            set(g for d in evoked_arrays.values() for g in d["ontask"]),
            key=lambda x: group_order.index(x) if x in group_order else 99,
        )
        n_rows = len(all_groups)
        n_cols = len(all_conds)
        cond_colors = {"go": "#1565C0", "nogo": "#C62828"}

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 4 * n_rows),
                                 sharex=True, sharey=True, squeeze=False)

        for r_i, grp in enumerate(all_groups):
            for c_i, cond in enumerate(all_conds):
                ax = axes[r_i][c_i]
                for ses, (ls, lw) in zip(sessions, ses_styles):
                    if ses not in evoked_arrays:
                        continue
                    d = evoked_arrays[ses]
                    mask = (d["conditions"] == cond) & (d["ontask"] == grp)
                    ep = d["epochs"][mask]
                    t_sec = d["t_rel"] / 1000.0
                    color = ses_colors[sessions.index(ses)]
                    if len(ep) == 0:
                        continue
                    m, s = _epoch_mean_sem(ep)
                    ax.plot(t_sec, m, color=color, linewidth=lw, linestyle=ls,
                            label=f"ses-{ses} (n={mask.sum()})")
                    ax.fill_between(t_sec, m - s, m + s, color=color, alpha=0.15)

                ax.axvline(0, color="black", linewidth=1.2, linestyle="--", alpha=0.7)
                ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
                ax.set_title(f"{cond.upper()} — {grp}")
                ax.legend(fontsize=8)
                ax.grid(axis="x", alpha=0.25)

            axes[r_i][0].set_ylabel("\u0394 Pupil diameter (px)")

        for c_i in range(n_cols):
            axes[-1][c_i].set_xlabel("Time relative to stimulus onset (s)")

        fig.suptitle(f"Evoked timeseries — Session comparison\nsub-{subject}  task-{task}",
                     fontsize=11, fontweight="bold")
        plt.tight_layout()
        out_dir = sub_dir / "qa"
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out_dir / f"sub-{subject}_task-{task}_variant-{variant_name}_desc-evoked-session-comparison_qa.pdf"), dpi=120)
        plt.close(fig)
        print(f"  Saved session comparison (evoked) for sub-{subject} task-{task}")


def process_subject_session_task(subject: str, session: str, task: str, cfg: dict, reporter: PupilQAReporter) -> None:
    """
    Extract pupillometry markers (BPD and EPD) for a specific recording session.

    This function performs the mathematically rigorous stage 2 preprocessing:
    1. Base Pupil Diameter (BPD, tonic) inference using Stan Erlang B-splines
       on a safely downsampled tracking copy.
    2. Evoked Pupil Diameter (EPD, phasic) derivation using Erlang Gamma
       General Linear Models (GLM) optimized tightly on dynamic trial arrays.
    3. Blink feature translation matched against strict temporal windows.
    4. Generation of standard BIDS-like `.tsv` outputs with isolated metrics.

    Parameters
    ----------
    subject : str
        The subject identifier (e.g., '03').
    session : str
        The session identifier (e.g., 'b').
    task : str
        The task identifier (e.g., 'sartauditiva').
    cfg : dict
        The configuration dictionary loaded from `config.yaml`.
    reporter : PupilQAReporter
        The QA tracking system object.
    """
    reporter.start_subject(subject, session, task)
    t0 = time.time()
    print(f"\n{'='*60}", flush=True)
    print(f"  sub-{subject}  ses-{session}  task-{task} (MARKERS)", flush=True)
    print(f"{'='*60}", flush=True)
    
    derivatives = Path(cfg["project"]["derivatives_root"])
    out_dir = derivatives / f"sub-{subject}" / f"ses-{session}" / "pupil"
    
    # Target features directory (where .tsv and .pdf QA plots will go)
    if "features_root" in cfg["project"]:
        features_root = Path(cfg["project"]["features_root"])
    elif "data_root" in cfg["project"]:
        features_root = Path(cfg["project"]["data_root"]) / "features"
    else:
        features_root = derivatives # fallback
        
    features_dir = features_root / f"sub-{subject}" / f"ses-{session}" / "pupil"

    if not out_dir.exists():
        msg = f"  Input not found: {out_dir}"
        print(msg)
        reporter.log_message(msg)
        reporter.finish_subject(STATUS_SKIPPED, msg)
        return

    # QA outputs are co-located with features so everything is in one place
    features_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = features_dir / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Preprocessed signal and events
    base_name = f"sub-{subject}_ses-{session}_task-{task}"
    variant_name = cfg.get("variant_name", "preprocessed")
    # All QA file names are tagged with the variant so plots / npz from one
    # variant cannot overwrite the other when both run sequentially.
    qa_base_name = f"{base_name}_variant-{variant_name}"
    pkl_path = out_dir / f"{base_name}_desc-{variant_name}_pupil.pkl"
    json_path = out_dir / f"{base_name}_desc-{variant_name}_pupil.json"
    events_path = out_dir / f"{base_name}_desc-{variant_name}_events.tsv"

    if not pkl_path.exists() or not events_path.exists():
        msg = "  Missing required Stage 1 outputs. Skipping."
        print(msg)
        reporter.log_message(msg)
        reporter.finish_subject(STATUS_SKIPPED, msg)
        return

    d = pp.PupilData.from_file(str(pkl_path))
    events_df = pd.read_csv(events_path, sep="\t")
    
    with open(json_path) as f:
        meta = json.load(f)
    selected_eye = meta["SelectedEye"]
    other_eye = "right" if selected_eye == "left" else "left"

    # Load event labels from config
    events_cfg = cfg.get("events", {})
    probe_label = events_cfg.get("probe_label", "THOUGHT_PROBE")
    trial_prefixes = tuple(events_cfg.get("trial_prefixes", ["go/", "nogo/"]))

    # Parse ontask + probe_response labels before the feature loop so they can
    # be embedded in rows.  Both helpers read trial_type strings only — no
    # external column needed.  probe_response is the pre-registered 7-level
    # mental state (on-task | about-task | distracted | deliberate | spontaneous
    # | blank | asleep) and is the primary categorical variable for LMMs;
    # ontask is the derived binary collapse (viz / secondary models only).
    trial_ontask = _assign_trial_ontask(events_df, probe_label, trial_prefixes)
    trial_probe_response = _assign_trial_probe_response(
        events_df, probe_label, trial_prefixes
    )
    # Per-recording effective sampling rate (METHODS §2.0 deviation): the GP3
    # HD runs at nominal 150 Hz but effective rate is ~61 Hz with subject-level
    # variability.  Persist it in every marker row for downstream covariate /
    # sensitivity use.
    recording_fs_hz = float(getattr(d, "sampling_rate", float("nan")))

    # ------------------------------------------------------------------
    # Retrieve blinks per-eye BEFORE any downstream mutation of d.data.
    # Both eyes are kept through BPD/EPD estimation so per-probe/per-trial
    # eye selection (CRIT-3) can pick the cleaner eye for each window.
    # ------------------------------------------------------------------
    available_eyes = list(d.data.eyes) if hasattr(d, "data") else [selected_eye]
    times_ms = d.tx.astype(np.float64)

    blinks_ms_by_eye: dict[str, list[tuple[float, float]]] = {}
    for eye_name in available_eyes:
        b_idxs = d.get_blinks(eye_name, "pupil")
        if b_idxs is not None and len(b_idxs) > 0:
            blinks_ms_by_eye[eye_name] = [
                (d.tx[int(b[0])], d.tx[min(int(b[1]), len(d.tx) - 1)])
                for b in b_idxs
            ]
        else:
            blinks_ms_by_eye[eye_name] = []

    other_eye = "right" if selected_eye == "left" else "left"

    eye_signals: dict[str, np.ndarray] = {}
    for eye_name in available_eyes:
        eye_signals[eye_name] = np.asarray(d.data[eye_name, "pupil"], dtype=np.float64)

    # ------------------------------------------------------------------
    # 2. ERPD Visualizations (Separated Conditions — both eyes overlaid)
    # Blue = left eye, orange = right eye.
    # Selected eye: solid, thicker; other eye: dashed.
    # Individual traces shown for the selected eye only (to reduce clutter).
    # ------------------------------------------------------------------
    erpd_cfg = cfg.get("erpds", {})
    tmin_bl, tmax_bl = erpd_cfg.get("baseline_win", [-200, 0])
    ival = erpd_cfg.get("interval", [-500, 1500])

    pdf_path = qa_dir / f"{qa_base_name}_desc-erpds_qa.pdf"
    n_conds = len(trial_prefixes)
    _EYE_COLORS = {"left": "#1565C0", "right": "#E65100"}

    fig, axes = plt.subplots(1, n_conds, figsize=(7.5 * n_conds, 6), squeeze=False)

    for i, prefix in enumerate(trial_prefixes):
        cond_name = prefix.strip("/")
        ax = axes[0][i]

        cond_mask = events_df["trial_type"].str.startswith(prefix)
        cond_onsets_ms = events_df.loc[cond_mask, "onset"].values * 1000.0

        if len(cond_onsets_ms) == 0:
            ax.set_title(f"Evoked Pupil Response: {cond_name.capitalize()} (No Events)")
            continue

        for eye_name, eye_sig in eye_signals.items():
            epochs, t_rel = _make_epochs(eye_sig, times_ms, cond_onsets_ms,
                                         float(ival[0]), float(ival[1]))

            bc_mask = (t_rel >= tmin_bl) & (t_rel <= tmax_bl)
            for j in range(len(epochs)):
                bc_val = np.nanmean(epochs[j, bc_mask])
                if np.isfinite(bc_val):
                    epochs[j] -= bc_val

            m, s = _epoch_mean_sem(epochs)
            t_sec = t_rel / 1000.0
            color = _EYE_COLORS.get(eye_name, "#546E7A")
            ls = "-" if eye_name == selected_eye else "--"
            lw = 2.0 if eye_name == selected_eye else 1.5
            star = " ★" if eye_name == selected_eye else ""
            lbl = f"{eye_name}{star} (n={len(epochs)})"

            # Individual traces for selected eye only
            if eye_name == selected_eye:
                for row in epochs:
                    ax.plot(t_sec, row, color=color, alpha=0.07, linewidth=0.5)

            ax.plot(t_sec, m, color=color, linewidth=lw, linestyle=ls, label=lbl)
            ax.fill_between(t_sec, m - s, m + s, color=color, alpha=0.15)

        ax.axvline(0, color="black", linewidth=1.5, label="Stimulus onset")
        ax.axvline(tmin_bl / 1000.0, color="grey", linewidth=1.0,
                   linestyle="--", alpha=0.6, label="Baseline window")
        ax.axvline(tmax_bl / 1000.0, color="grey", linewidth=1.0,
                   linestyle="--", alpha=0.6)
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
        ax.set_xlabel("Time relative to stimulus onset (s)")
        ax.set_ylabel("\u0394 Pupil diameter (px)")
        ax.set_title(
            f"Evoked Pupil Response: {cond_name.capitalize()}\n"
            f"n={len(cond_onsets_ms)} | selected={selected_eye}"
        )
        ax.legend(fontsize=8)
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle(f"ERPD — {qa_base_name}", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(str(pdf_path))
    plt.close("all")
    print(f"  Saved ERPD Visualizations : {pdf_path.name}")

    # ------------------------------------------------------------------
    # 3. Compute Per-Trial Features
    # ------------------------------------------------------------------
    probe_cfg = cfg.get("probes", {})
    evoked_cfg = cfg.get("evoked", {})

    probe_rows: list[dict] = []
    evoked_rows: list[dict] = []
    probe_count = 0
    trial_count = 0

    import logging
    logging.getLogger("pypillometry").setLevel(logging.ERROR)

    bpd_cfg = probe_cfg.get("bpd_calculation", {})
    bpd_method = bpd_cfg.get("method", "envelope_iter_bspline_2")
    bpd_fs_down = bpd_cfg.get("downsample_hz", 10.0)

    print(f"  Estimating BPD Tonic baseline via {bpd_method} (at {bpd_fs_down}Hz)...", flush=True)

    d_down = d.copy().downsample(bpd_fs_down)
    d_down = d_down.pupil_estimate_baseline(method=bpd_method)

    # Per-eye upsampled baselines at original sampling rate.
    # Both eyes are estimated so per-probe selection (CRIT-3) can pick the
    # cleaner eye's baseline for each probe window.
    eye_baselines: dict[str, np.ndarray] = {}
    for eye_name in available_eyes:
        if eye_name in d_down.data.eyes:
            eye_baselines[eye_name] = np.interp(
                d.tx, d_down.tx,
                np.asarray(d_down.data[eye_name, "baseline"], dtype=np.float64),
            )

    # Backward-compat alias: the globally selected eye's baseline is used by
    # the dual-eye QA plots below.
    baseline_hd = eye_baselines[selected_eye]
    baseline_arr = baseline_hd.copy()

    # 3C. Phasic EPD Estimation (GLM Erlang Gamma)
    trial_mask = events_df["trial_type"].str.startswith(trial_prefixes)
    trial_events = events_df[trial_mask].reset_index()
    # After reset_index(): trial_events.index is 0-based and aligns with epd_coefs
    # positions.  The original events_df indices are preserved in the "index" column.

    epd_cfg = evoked_cfg.get("epd_calculation", {})
    epd_fs_down = epd_cfg.get("downsample_hz", 50.0)
    glm_npar = epd_cfg.get("glm_npar", 10.1)
    glm_tmax = epd_cfg.get("glm_tmax_ms", 930)

    epd_coefs_by_eye: dict[str, np.ndarray] = {}
    if len(trial_events) > 0:
        print(
            f"  Estimating Phasic EPD via GLM (npar={glm_npar}, tmax={glm_tmax})"
            f" at {epd_fs_down}Hz — both eyes...",
            flush=True,
        )
        # Downsample the original clean signal, not a baseline-injected copy —
        # injected baseline arrays cause ZeroDivisionError in pypillometry's downsample.
        d_evoked_down = d.copy().downsample(epd_fs_down)

        # Inject the per-eye baseline at target Fs so the GLM can regress out
        # the tonic level correctly for *each* eye (CRIT-3: we need both
        # eyes' coefficients so per-trial selection can pick the cleaner one).
        for eye_name in available_eyes:
            if eye_name in d_evoked_down.data.eyes and eye_name in eye_baselines:
                baseline_down = np.interp(
                    d_evoked_down.tx, d.tx, eye_baselines[eye_name]
                )
                d_evoked_down.data[eye_name, "baseline"] = baseline_down

        d_evoked_down.set_event_onsets(
            trial_events["onset"].values * 1000.0,
            trial_events["trial_type"].values,
        )
        d_evoked_down = d_evoked_down.pupil_estimate_response(npar=glm_npar, tmax=glm_tmax)

        for eye_name in available_eyes:
            if eye_name in d_evoked_down.params.get("response", {}):
                epd_coefs_by_eye[eye_name] = np.asarray(
                    d_evoked_down.params["response"][eye_name]["coef"],
                    dtype=np.float64,
                )

    # Backward-compat alias for downstream code paths that still key by
    # the global Stage-1 selected eye (QA plots).
    epd_coefs = epd_coefs_by_eye.get(selected_eye, np.array([]))

    # ------------------------------------------------------------------
    # Session-anchored P80 for PCPS normalization (Aygun 2024, adapted).
    #
    # PCPS = (value - session_anchor) / session_anchor * 100.  The anchor
    # is the 80th percentile of the preprocessed pupil signal computed on
    # the probe-free segment (i.e., samples OUTSIDE every pre-probe
    # [tmin_ms, tmax_ms] window).  Excluding the probe windows from the
    # anchor estimate prevents circular reasoning when the same signal
    # is later normalized against it, and also avoids contamination from
    # task-induced dilations that cluster around probes.
    #
    # Computed per eye so that per-probe / per-trial eye selection can
    # pick the correct anchor for each window.  Stored in
    # ``session_p80_by_eye[eye]``; downstream code emits ``bpd_pcps`` and
    # ``epd_pcps`` alongside the raw-px columns.  This normalization is
    # especially important for the MPH vs placebo arm where absolute
    # baseline pupil size differs systematically.
    # ------------------------------------------------------------------
    probe_tmin_for_p80 = float(probe_cfg.get("tmin_ms", -12000.0))
    probe_tmax_for_p80 = float(probe_cfg.get("tmax_ms", 0.0))
    probe_onsets_ms = (
        events_df.loc[
            events_df["trial_type"].str.contains(probe_label, na=False),
            "onset",
        ].values * 1000.0
    )
    probe_window_mask = np.zeros_like(times_ms, dtype=bool)
    for onset_p in probe_onsets_ms:
        probe_window_mask |= (
            (times_ms >= onset_p + probe_tmin_for_p80)
            & (times_ms <= onset_p + probe_tmax_for_p80)
        )
    probe_free_mask = ~probe_window_mask

    session_p80_by_eye: dict[str, float] = {}
    for eye_name, sig in eye_signals.items():
        valid_pool = sig[probe_free_mask & (sig > 0) & np.isfinite(sig)]
        if len(valid_pool) >= 100:
            session_p80_by_eye[eye_name] = float(np.percentile(valid_pool, 80))
        else:
            session_p80_by_eye[eye_name] = float("nan")

    def _pcps(value: float, anchor: float) -> float:
        """Return (value - anchor) / anchor * 100, or NaN if anchor is invalid."""
        if not np.isfinite(value) or not np.isfinite(anchor) or anchor <= 0:
            return float("nan")
        return float((value - anchor) / anchor * 100.0)

    print(
        f"  Session P80 (probe-free):  "
        f"{ {k: (round(v, 2) if np.isfinite(v) else None) for k, v in session_p80_by_eye.items()} }"
    )

    for idx, row in events_df.iterrows():
        onset_ms = row["onset"] * 1000.0
        ttype = str(row["trial_type"])
        ontask_val = trial_ontask.at[idx] if pd.notna(trial_ontask.at[idx]) else "UNKNOWN"
        pr_val = (
            trial_probe_response.at[idx]
            if pd.notna(trial_probe_response.at[idx]) else "UNKNOWN"
        )

        # 3A. Probes (Tonic BPD)
        if probe_label in ttype:
            probe_count += 1
            tmin_p = float(probe_cfg.get("tmin_ms", -12000.0))
            tmax_p = float(probe_cfg.get("tmax_ms", 0.0))

            win_min = onset_ms + tmin_p
            win_max = onset_ms + tmax_p
            window_s = (win_max - win_min) / 1000.0

            # Pre-registered: use the per-subject `selected_eye` (the eye
            # with the least missing data, set in Stage 1).  Per-probe eye
            # selection was a non-preregistered addition that produced
            # spuriously zero blink rates because the unprocessed eye
            # always had blink_frac=0 (no blinks stored), so it always
            # "won" the per-window comparison.
            probe_eye = selected_eye
            # Diagnostic: blink fraction per eye in this window (still
            # computed and stored for QA, but not used for selection).
            _, probe_eye_info = select_eye_for_window(
                d, times_ms, win_min, win_max, fallback_eye=selected_eye,
            )
            probe_eye_info["selected_eye"] = probe_eye

            # CRIT-5 FIX: use side="right"-1 to get the last sample AT or BEFORE onset_ms.
            idx_onset = int(np.searchsorted(times_ms, onset_ms, side="right")) - 1
            idx_onset = max(0, min(idx_onset, len(times_ms) - 1))
            baseline_probe = eye_baselines.get(probe_eye, baseline_arr)
            bpd_baseline = float(baseline_probe[idx_onset])

            # Blink features use the probe-selected eye's blink list.
            probe_blinks = blinks_ms_by_eye.get(probe_eye, [])
            win_blinks = [
                (s, e) for s, e in probe_blinks if (s <= win_max) and (e >= win_min)
            ]
            blink_rate = len(win_blinks)
            blink_rate_per_min = (
                round(blink_rate / (window_s / 60.0), 3) if window_s > 0 else np.nan
            )
            blink_dur = (
                float(np.mean([min(e, win_max) - max(s, win_min) for s, e in win_blinks]))
                if win_blinks else 0.0
            )

            probe_anchor = session_p80_by_eye.get(probe_eye, float("nan"))

            # Exploratory: SD of the raw pupil trace inside the pre-probe
            # window (audit P2.15).  Captures mind-wandering-related tonic
            # variability that BPD's smoothed baseline cannot express.
            probe_sig = eye_signals.get(probe_eye, np.array([]))
            win_mask = (times_ms >= win_min) & (times_ms <= win_max)
            pd_win = probe_sig[win_mask] if probe_sig.size else np.array([])
            pd_win = pd_win[np.isfinite(pd_win) & (pd_win > 0)]
            pd_sd_px = float(np.std(pd_win, ddof=1)) if len(pd_win) >= 2 else float("nan")

            probe_rows.append({
                "probe_id": f"probe_{probe_count}",
                "onset": row["onset"],
                "trial_type": ttype,
                "probe_response": pr_val,
                "ontask": ontask_val,
                "selected_eye": probe_eye,
                "left_blink_frac_window": probe_eye_info["left_blink_frac"],
                "right_blink_frac_window": probe_eye_info["right_blink_frac"],
                "recording_fs_hz": recording_fs_hz,
                "session_p80_px": probe_anchor,
                "bpd_baseline_px": bpd_baseline,
                "bpd_pcps": _pcps(bpd_baseline, probe_anchor),
                "pd_sd_px": pd_sd_px,
                "pd_sd_pcps": _pcps(pd_sd_px, probe_anchor),
                "blink_rate": blink_rate,
                "blink_rate_per_min": blink_rate_per_min,
                "blink_duration_ms": blink_dur,
            })

        # 3B. Evoked / Trials (Phasic EPD)
        elif ttype.startswith(trial_prefixes):
            trial_count += 1

            # Parse distance-from-last-probe from trial_type:
            # "go/correct/probe-N/trial-M/distance-D/ONTASK/..."
            distance_val: float = np.nan
            for field in ttype.split("/"):
                if field.startswith("distance-"):
                    distance_val = int(field.replace("distance-", ""))

            r_min, r_max = evoked_cfg.get("response_win", [0, 1500])
            win_min = onset_ms + r_min
            win_max = onset_ms + r_max
            window_s = (win_max - win_min) / 1000.0

            # Pre-registered: use the per-subject `selected_eye` (same as
            # for probes).  See the comment in the probe branch above for
            # why per-window eye selection was removed.
            trial_eye = selected_eye
            _, trial_eye_info = select_eye_for_window(
                d, times_ms, win_min, win_max, fallback_eye=selected_eye,
            )
            trial_eye_info["selected_eye"] = trial_eye

            # Positional match into per-eye epd_coefs: trial_events is a
            # filtered subset of events_df in the same order, so the
            # (trial_count-1)-th trial row here corresponds to
            # trial_events.iloc[trial_count-1] and to epd_coefs[trial_count-1]
            # for the chosen eye.
            tr_pos = trial_count - 1
            coefs = epd_coefs_by_eye.get(trial_eye, np.array([]))
            epd_val = (
                float(coefs[tr_pos])
                if 0 <= tr_pos < len(coefs) else np.nan
            )

            idx_trial_onset = int(np.searchsorted(times_ms, onset_ms, side="right")) - 1
            idx_trial_onset = max(0, min(idx_trial_onset, len(times_ms) - 1))
            baseline_trial = eye_baselines.get(trial_eye, baseline_arr)
            bpd_at_trial = float(baseline_trial[idx_trial_onset])

            trial_blinks = blinks_ms_by_eye.get(trial_eye, [])
            win_blinks = [
                (s, e) for s, e in trial_blinks if (s <= win_max) and (e >= win_min)
            ]
            blink_rate = len(win_blinks)
            blink_rate_per_min = (
                round(blink_rate / (window_s / 60.0), 3) if window_s > 0 else np.nan
            )
            blink_dur = (
                float(np.mean([min(e, win_max) - max(s, win_min) for s, e in win_blinks]))
                if win_blinks else 0.0
            )

            trial_anchor = session_p80_by_eye.get(trial_eye, float("nan"))

            # Exploratory (audit P2.15):
            #   pd_sd_px       : trial-level variability of raw pupil
            #   peak_dilation_px : max(pupil) − baseline_at_onset inside the
            #                      evoked response window (EPD-style backup
            #                      independent of the GLM fit).
            trial_sig = eye_signals.get(trial_eye, np.array([]))
            win_mask = (times_ms >= win_min) & (times_ms <= win_max)
            pd_win = trial_sig[win_mask] if trial_sig.size else np.array([])
            pd_valid = pd_win[np.isfinite(pd_win) & (pd_win > 0)]
            pd_sd_px = float(np.std(pd_valid, ddof=1)) if len(pd_valid) >= 2 else float("nan")
            peak_dil_px = (
                float(np.max(pd_valid) - bpd_at_trial)
                if len(pd_valid) >= 1 and np.isfinite(bpd_at_trial) else float("nan")
            )

            evoked_rows.append({
                "trial_id": f"trial_{trial_count}",
                "onset": row["onset"],
                "trial_type": ttype,
                "probe_response": pr_val,
                "ontask": ontask_val,
                "distance": distance_val,
                "selected_eye": trial_eye,
                "left_blink_frac_window": trial_eye_info["left_blink_frac"],
                "right_blink_frac_window": trial_eye_info["right_blink_frac"],
                "recording_fs_hz": recording_fs_hz,
                "session_p80_px": trial_anchor,
                "epd_glm_coef": epd_val,
                "epd_pcps": _pcps(epd_val, trial_anchor),
                "bpd_baseline_px": bpd_at_trial,
                "bpd_pcps": _pcps(bpd_at_trial, trial_anchor),
                "pd_sd_px": pd_sd_px,
                "pd_sd_pcps": _pcps(pd_sd_px, trial_anchor),
                "peak_dilation_px": peak_dil_px,
                "peak_dilation_pcps": _pcps(peak_dil_px, trial_anchor),
                "blink_rate": blink_rate,
                "blink_rate_per_min": blink_rate_per_min,
                "blink_duration_ms": blink_dur,
            })

    # CRIT-1: warn explicitly when no probe events matched — affects sessions
    # (e.g., sub-02) that only have 'content_probe_response' instead of 'THOUGHT_PROBE'.
    if probe_count == 0:
        alt_events = events_df[
            events_df["trial_type"].str.contains("probe", case=False, na=False)
        ]
        msg = (
            f"  WARNING: No events matched probe_label='{probe_label}'. "
            f"Found {len(alt_events)} probe-like events with other labels: "
            f"{alt_events['trial_type'].unique().tolist()[:5]}. "
            "Probe BPD/blink features will be empty for this session."
        )
        print(msg)
        reporter.log_message(msg)

    # 4. Save Extracted Features
    if len(probe_rows) > 0:
        pdf_df = pd.DataFrame(probe_rows)
        p_tsv = features_dir / f"{base_name}_desc-probe-{variant_name}_features.tsv"
        pdf_df.to_csv(p_tsv, sep="\t", index=False)
        print(f"  Extracted Probes (BPD)  : {len(probe_rows)}")
        reporter.record_metric("extracted_probes", len(probe_rows))

    if len(evoked_rows) > 0:
        edf_df = pd.DataFrame(evoked_rows)
        e_tsv = features_dir / f"{base_name}_desc-evoked-{variant_name}_features.tsv"
        edf_df.to_csv(e_tsv, sep="\t", index=False)
        print(f"  Extracted Evoked (EPD)  : {len(evoked_rows)}")
        reporter.record_metric("extracted_trials", len(evoked_rows))

    # ------------------------------------------------------------------
    # 5. Timeseries QA plots (pre-probe + evoked, split by on/off-task)
    # ------------------------------------------------------------------
    print("  Generating timeseries QA plots...", flush=True)

    # Pre-probe timeseries QA — ontask already computed above
    probe_events_df = events_df[
        events_df["trial_type"].str.contains(probe_label, na=False)
    ].copy()
    probe_events_df["ontask"] = trial_ontask.reindex(probe_events_df.index).values
    _plot_probe_timeseries_qa(
        eye_signals, times_ms, eye_baselines, probe_events_df,
        probe_cfg, qa_base_name, qa_dir, selected_eye,
    )

    # Evoked timeseries QA: trial_events used reset_index() so its index is 0-based;
    # look up trial_ontask via the original index preserved in the "index" column.
    trial_events_qa = trial_events.copy()
    trial_events_qa["ontask"] = trial_ontask.loc[trial_events["index"]].values
    _plot_evoked_timeseries_qa(
        eye_signals, times_ms, trial_events_qa, evoked_cfg,
        qa_base_name, qa_dir, selected_eye,
    )

    elapsed = time.time() - t0
    reporter.record_metric("elapsed_s", round(elapsed, 2))
    reporter.finish_subject(STATUS_SUCCESS)
    print(f"  Done in {elapsed:.1f} s", flush=True)


def process_all(cfg: dict, reporter: PupilQAReporter) -> None:  # noqa: C901
    """
    Auto-discover and process all subjects, sessions, and tasks found in derivatives.

    Parameters
    ----------
    cfg : dict
        The configuration dictionary loaded from `config.yaml`.
    """
    derivatives = Path(cfg["project"]["derivatives_root"])

    if "features_root" in cfg["project"]:
        features_root = Path(cfg["project"]["features_root"])
    elif "data_root" in cfg["project"]:
        features_root = Path(cfg["project"]["data_root"]) / "features"
    else:
        features_root = derivatives

    tasks_include = set(cfg.get("tasks", []))
    tasks_skip    = set(cfg.get("skip_tasks", []))
    
    # Simple explicit scanner of derivatives instead of PupilDataFinder
    subjects = cfg.get("subjects")
    if not subjects:
        subjects = [p.name.replace("sub-", "") for p in derivatives.glob("sub-*") if p.is_dir()]
        
    for subject in subjects:
        sub_dir = derivatives / f"sub-{subject}"
        sessions = cfg.get("sessions")
        if not sessions:
            if not sub_dir.exists(): continue
            sessions = [p.name.replace("ses-", "") for p in sub_dir.glob("ses-*") if p.is_dir()]
            
        tasks_this_subject: set[str] = set()

        for session in sessions:
            pupil_dir = sub_dir / f"ses-{session}" / "pupil"
            if not pupil_dir.exists(): continue
            
            # Find tasks from pkl files for the active variant
            v_name = cfg.get("variant_name", "preprocessed")
            pkl_files = list(pupil_dir.glob(f"*_desc-{v_name}_pupil.pkl"))
            tasks = []
            for pkl in pkl_files:
                parts = pkl.name.split("_")
                for p in parts:
                    if p.startswith("task-"):
                        tasks.append(p.replace("task-", ""))
            
            for task in set(tasks):
                if tasks_include and task not in tasks_include: continue
                if task in tasks_skip: continue
                process_subject_session_task(subject, session, task, cfg, reporter)
                tasks_this_subject.add(task)

        # Cross-session comparison (_plot_session_comparison_qa returns early
        # if fewer than 2 sessions have QA .npz files)
        v_name = cfg.get("variant_name", "preprocessed")
        for task in tasks_this_subject:
            _plot_session_comparison_qa(subject, task, features_root, v_name)


def _build_parser() -> argparse.ArgumentParser:
    """
    Construct the argument parser for the command-line interface.

    Returns
    -------
    argparse.ArgumentParser
        The configured parser for CLI arguments.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--config", "-c", default=None)
    p.add_argument("--subject", "-s", default=None)
    p.add_argument("--session", "-e", default=None)
    p.add_argument("--task", "-t", default=None)
    return p


def _apply_variant(cfg: dict, variant: dict) -> dict:
    """Deep-merge a variant dict into cfg, return a new dict tagged with variant_name."""
    import copy
    cfg_v = copy.deepcopy(cfg)
    cfg_v["variant_name"] = variant["name"]
    cfg_v.pop("variants", None)
    for key, override in variant.items():
        if key == "name":
            continue
        if isinstance(override, dict) and isinstance(cfg_v.get(key), dict):
            cfg_v[key].update(override)
        else:
            cfg_v[key] = override
    return cfg_v


def main() -> None:
    """
    Primary execution entry point for Stage 2.

    Iterates over all `variants` defined in the config (or runs once with
    the base config if no variants are defined).  Each variant reads its
    matching `desc-{variant_name}_pupil.pkl` from Stage 1 and writes feature
    TSVs tagged with the same variant name.
    """
    args = _build_parser().parse_args()
    cfg = load_config(args.config)

    variants = cfg.get("variants") or [{"name": "preprocessed"}]

    for variant in variants:
        v_name = variant.get("name", "preprocessed")
        print(f"\n{'#'*70}")
        print(f"#  VARIANT: {v_name}")
        print(f"{'#'*70}")
        cfg_v = _apply_variant(cfg, variant)
        reporter = PupilQAReporter(prefix=f"pupil_markers_{v_name}")

        if args.subject and args.session and args.task:
            process_subject_session_task(args.subject, args.session, args.task, cfg_v, reporter)
        else:
            if args.subject: cfg_v["subjects"] = [args.subject]
            if args.session: cfg_v["sessions"] = [args.session]
            process_all(cfg_v, reporter)

        reporter.print_summary()

        # Save QA report to features_root
        if "features_root" in cfg_v["project"]:
            features_root = Path(cfg_v["project"]["features_root"])
        elif "data_root" in cfg_v["project"]:
            features_root = Path(cfg_v["project"]["data_root"]) / "features"
        else:
            features_root = Path(cfg_v["project"]["derivatives_root"])

        features_root.mkdir(parents=True, exist_ok=True)
        reporter.save(features_root)

if __name__ == "__main__":
    main()
