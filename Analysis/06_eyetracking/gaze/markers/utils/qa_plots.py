"""
QA Visualizations for the Gaze Markers Pipeline.

Saved to: data/features/sub-XX/ses-Y/gaze/qa/markers/

Session-level plots
-------------------
{stem}_desc-feature_distributions_mindstate.png
{stem}_desc-feature_distributions_condition.png
{stem}_desc-feature_trajectory_distance.png

Probe-level plots (per probe)
------------------------------
probe_{id}/
    {stem}_{id}_desc-heatmap.png          — fixation density (pupeyes/scipy)
    {stem}_{id}_desc-scanpath.png         — scanpath + fixation circles (pupeyes)
    {stem}_{id}_desc-fixation_timeline.png — fixations/saccades over time
    {stem}_{id}_desc-trajectory.png       — X/Y gaze over time
    {stem}_{id}_desc-animation.html       — animated gaze replay

All visualizations use 01_experiment/Figs/visual_stim.png as the background
(the Kanizsa figure at 1920×1080, showing the digit stimulus context).

Public API
----------
run_markers_qa  – called from gaze_markers.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*tight_layout.*")
warnings.filterwarnings("ignore", message=".*Tight layout.*")

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

try:
    import pupeyes
    _HAS_PUPEYES = True
except ImportError:
    _HAS_PUPEYES = False

# polars + pyxations.Visualization were used by the legacy animation path
# (_save_probe_animation).  The new implementation uses matplotlib.animation
# directly on the pandas DataFrame, so neither dependency is needed any more.
# Both imports were also implicated in cluster-side failures:
#   - polars.from_pandas spawns a multiprocessing.dummy.Pool, which exhausted
#     POSIX semaphores on shared cluster nodes (Errno 28 No space left on device).
#   - pyxations.Visualization.plot_animation hit Errno 116 (stale file handle)
#     on the NFS-backed derivatives folder during pillow GIF save.

# Path to the Kanizsa / stimulus background image (1920×1080 RGBA)
_STIM_PNG = Path(__file__).resolve().parents[5] / "01_experiment" / "Figs" / "visual_stim.png"

_PALETTE = {"ONTASK": "#4C72B0", "OFFTASK": "#DD8452"}

_FEATURE_GROUPS = {
    "Fixation": [
        "fixation_n", "fixation_duration_mean",
        "fixation_duration_std", "fixation_location_rate",
        "fixation_aoi_n", "fixation_outside_aoi_n",
    ],
    "Saccade": [
        "saccade_n", "saccade_amplitude_mean",
        "saccade_velocity_mean", "saccade_angle_mean",
    ],
    "Blink": ["blink_n", "blink_duration_mean", "blink_rate"],
    "Gaze":  ["gaze_x_mean", "gaze_y_mean",
              "gaze_x_std",  "gaze_path_length_px"],
}


# ---------------------------------------------------------------------------
# Background image helpers
# ---------------------------------------------------------------------------

_stim_img_cache = None

def _load_stim_img() -> np.ndarray | None:
    """Load stimulus PNG once, return float32 RGBA array in [0, 1] or None."""
    global _stim_img_cache
    if _stim_img_cache is not None:
        return _stim_img_cache
    if not _STIM_PNG.exists():
        return None
    from PIL import Image
    arr = np.array(Image.open(_STIM_PNG).convert("RGBA"))
    # imshow expects floats in [0, 1]; uint8 [0, 255] triggers the
    # "Clipping input data" warning printed for every frame.
    _stim_img_cache = arr.astype(np.float32) / 255.0
    return _stim_img_cache


def _add_stim_background(ax, screen_width: int, screen_height: int,
                          alpha: float = 0.35) -> None:
    """Overlay the Kanizsa stimulus image onto ax with given transparency."""
    img = _load_stim_img()
    if img is None:
        return
    ax.imshow(
        img,
        extent=[0, screen_width, screen_height, 0],
        aspect="auto",
        alpha=alpha,
        zorder=0,
    )


# ---------------------------------------------------------------------------
# Session-level: feature distributions
# ---------------------------------------------------------------------------

def _plot_feature_distributions(
    trial_features: pd.DataFrame,
    group_col: str,
    group_order: list[str],
    palette: dict,
    title_suffix: str,
    save_path: Path,
) -> None:
    available_groups = {
        gname: [f for f in flist
                if f in trial_features.columns
                and trial_features[f].notna().any()]
        for gname, flist in _FEATURE_GROUPS.items()
    }
    available_groups = {k: v for k, v in available_groups.items() if v}
    if not available_groups or group_col not in trial_features.columns:
        return

    n_rows = len(available_groups)
    n_cols = max(len(v) for v in available_groups.values())
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.5 * n_cols, 3.5 * n_rows),
                             squeeze=False)
    for row_i, (gname, feat_list) in enumerate(available_groups.items()):
        for col_i in range(n_cols):
            ax = axes[row_i, col_i]
            if col_i >= len(feat_list):
                ax.set_visible(False)
                continue
            feat = feat_list[col_i]
            plot_df = trial_features[[group_col, feat]].dropna()
            present = [g for g in group_order
                       if g in plot_df[group_col].unique()]
            if not present:
                ax.set_visible(False)
                continue
            sns.violinplot(
                data=plot_df, x=group_col, y=feat,
                order=present, hue=group_col,
                palette=palette, legend=False,
                inner="box", cut=0, ax=ax,
            )
            ax.set_title(feat.replace("_", " "), fontsize=8, pad=3)
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.tick_params(labelsize=7)
        axes[row_i, 0].set_ylabel(gname, fontsize=9, fontweight="bold",
                                   rotation=90, labelpad=35)
    fig.suptitle(f"Gaze feature distributions — {title_suffix}",
                 fontsize=11, y=1.01, fontweight="bold")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Session-level: distance-to-probe trajectory
# ---------------------------------------------------------------------------

def _plot_distance_trajectory(
    trial_features: pd.DataFrame,
    save_path: Path,
) -> None:
    required = {"distance", "ontask"}
    if not required.issubset(trial_features.columns):
        return
    feat_cols = [
        f for grp in _FEATURE_GROUPS.values() for f in grp
        if f in trial_features.columns
        and trial_features[f].notna().sum() > 5
    ]
    if not feat_cols:
        return
    df = trial_features[trial_features["distance"] <= 4].copy()
    n_cols = 4
    n_rows = -(-len(feat_cols) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4 * n_cols, 3 * n_rows), squeeze=False)
    for idx, feat in enumerate(feat_cols):
        ax = axes[idx // n_cols, idx % n_cols]
        plot_df = df[["distance", "ontask", feat]].dropna()
        if plot_df.empty:
            ax.set_visible(False)
            continue
        sns.lineplot(
            data=plot_df, x="distance", y=feat,
            hue="ontask", hue_order=["ONTASK", "OFFTASK"],
            palette=_PALETTE, estimator="mean", errorbar="se",
            markers=True, dashes=False, ax=ax,
        )
        ax.invert_xaxis()
        ax.set_title(feat.replace("_", " "), fontsize=8)
        ax.set_xlabel("Distance from probe", fontsize=7)
        ax.set_ylabel("")
        ax.tick_params(labelsize=7)
        ax.get_legend().remove()
    for idx in range(len(feat_cols), n_rows * n_cols):
        axes[idx // n_cols, idx % n_cols].set_visible(False)
    handles = [
        plt.Line2D([0], [0], color=_PALETTE["ONTASK"],  label="ONTASK"),
        plt.Line2D([0], [0], color=_PALETTE["OFFTASK"], label="OFFTASK"),
    ]
    fig.legend(handles=handles, loc="lower right", ncol=2,
               fontsize=9, frameon=True)
    fig.suptitle(
        "Gaze feature trajectories approaching thought probe (mean ± SE)",
        fontsize=10, y=1.01, fontweight="bold",
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Probe-level: sample / fixation collectors
# ---------------------------------------------------------------------------

def _probe_samples(session_data, probe_trial_nums: list[int]) -> pd.DataFrame:
    """Return valid on-screen gaze samples for the given trials, sorted by tSample.

    Applies three sequential filters:
    1. Trials: keep only samples belonging to the requested trial numbers.
    2. bad flag: remove samples marked bad by pyxations.
    3. Screen bounds: remove samples outside [0, screen_width] × [0, screen_height].
       Gazepoint can output values outside [0,1] during tracking loss; the
       scaling to pixels therefore produces X/Y far outside screen bounds.
       pyxations' plot_animation rejects these samples silently, resulting in
       a blank animation — the screen filter prevents that.
    """
    if not probe_trial_nums or session_data.samples.empty:
        return pd.DataFrame()
    sw = getattr(session_data, "screen_width",  1920)
    sh = getattr(session_data, "screen_height", 1080)
    mask = session_data.samples["trial_number"].isin(probe_trial_nums)
    samps = session_data.samples[mask].copy()
    if "bad" in samps.columns:
        samps = samps[~samps["bad"]]
    if "X" in samps.columns and "Y" in samps.columns:
        on_screen = (
            samps["X"].between(0, sw, inclusive="both") &
            samps["Y"].between(0, sh, inclusive="both")
        )
        samps = samps[on_screen]
    return samps.sort_values("tSample").reset_index(drop=True)


def _probe_time_window(session_data, probe_trial_nums: list[int]) -> tuple[float, float] | None:
    """
    Return (tSample_min, tSample_max) of the samples assigned to the requested
    trials.  Used to drive temporal-overlap selection for fixations / saccades,
    which can each span multiple SART trials in long-fixation participants
    (very common in this study — participants stare at the central Kanizsa
    figure, producing single fixations that cover dozens of 2-second trials).
    """
    if session_data.samples.empty or not probe_trial_nums:
        return None
    mask = session_data.samples["trial_number"].isin(probe_trial_nums)
    if not mask.any():
        return None
    sub = session_data.samples.loc[mask, "tSample"]
    return float(sub.min()), float(sub.max())


def _probe_fixations(
    session_data,
    probe_trial_nums: list[int],
    y_max_norm: float = 1.0,
) -> pd.DataFrame:
    """
    Return fixations that *overlap* the time window of the requested trials.

    Selecting by ``trial_number.isin(...)`` undercounts long fixations:
    REMoDNaV's trial_number is the midpoint trial only, so a 30-second
    fixation spanning trials 10–40 is assigned to trial 25 and is invisible
    to a "last 5 before probe" query — even though it is visually active
    throughout those last 5 trials.  Temporal-overlap selection includes
    every fixation whose [tStart, tEnd] intersects the window.
    """
    if session_data.fixations.empty or not probe_trial_nums:
        return pd.DataFrame()
    window = _probe_time_window(session_data, probe_trial_nums)
    if window is None:
        return pd.DataFrame()
    t_lo, t_hi = window
    fixs = session_data.fixations
    overlaps = (fixs["tStart"] <= t_hi) & (fixs["tEnd"] >= t_lo)
    fixs = fixs[overlaps].copy()
    if y_max_norm < 1.0 and "yAvg" in fixs.columns:
        sh = getattr(session_data, "screen_height", 1080)
        fixs = fixs[fixs["yAvg"] / sh <= y_max_norm]
    return fixs.reset_index(drop=True)


def _probe_saccades(session_data, probe_trial_nums: list[int]) -> pd.DataFrame:
    """
    Return saccades that *overlap* the time window of the requested trials.
    Same rationale as _probe_fixations — REMoDNaV's trial_number assignment
    is by midpoint, which under-counts events spanning multiple short trials.
    """
    if session_data.saccades.empty or not probe_trial_nums:
        return pd.DataFrame()
    window = _probe_time_window(session_data, probe_trial_nums)
    if window is None:
        return pd.DataFrame()
    t_lo, t_hi = window
    sacs = session_data.saccades
    overlaps = (sacs["tStart"] <= t_hi) & (sacs["tEnd"] >= t_lo)
    return sacs[overlaps].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Probe-level: no-data placeholder
# ---------------------------------------------------------------------------

def _save_no_data_fig(save_path: Path, title: str) -> None:
    """Save a placeholder figure when there is insufficient data to plot."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.text(0.5, 0.5, "No data available", ha="center", va="center",
            fontsize=14, color="grey", transform=ax.transAxes)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Probe-level: 2-D fixation density heatmap (pupeyes or scipy fallback)
# ---------------------------------------------------------------------------

def _plot_probe_heatmap(
    fixations: pd.DataFrame,
    samps: pd.DataFrame,
    screen_width: int,
    screen_height: int,
    probe_id: str,
    ontask: str,
    save_path: Path,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Prefer fixation-based density (duration-weighted). Fall back to raw gaze
    # samples when fixations are absent OR when on-screen filtering leaves fewer
    # than 3 fixation points (e.g. tracking loss within a probe window).
    # The fallback is intentional: a sample-based density still reveals whether
    # gaze stayed on-screen even when REMoDNaV detected no fixations.
    x = y = durations = source = None

    if not fixations.empty and "xAvg" in fixations.columns:
        x_f = fixations["xAvg"].values.astype(float)
        y_f = fixations["yAvg"].values.astype(float)
        dur_f = (fixations["duration"].values.astype(float)
                 if "duration" in fixations.columns else None)
        on_screen = (x_f >= 0) & (x_f <= screen_width) & (y_f >= 0) & (y_f <= screen_height)
        x_f, y_f = x_f[on_screen], y_f[on_screen]
        if dur_f is not None:
            dur_f = dur_f[on_screen]
        if len(x_f) >= 3:
            x, y, durations, source = x_f, y_f, dur_f, "fixations"

    # Fallback: raw gaze samples (no durations weighting)
    if source is None and not samps.empty and "X" in samps.columns:
        step = max(1, len(samps) // 2000)
        x = samps["X"].values[::step].astype(float)
        y = samps["Y"].values[::step].astype(float)
        source = "raw samples"

    if x is None or len(x) < 3:
        _save_no_data_fig(
            save_path,
            f"Gaze density \u2014 {probe_id}  [{ontask}]  (no data)",
        )
        return

    n_pts = len(x)

    if _HAS_PUPEYES:
        bg_img = str(_STIM_PNG) if _STIM_PNG.exists() else None
        fig, ax = pupeyes.draw_heatmap(
            x=x, y=y,
            screen_dims=(screen_width, screen_height),
            durations=durations,
            colormap="hot",
            alpha=0.75,
            background_img=bg_img,
        )
    else:
        from scipy.ndimage import gaussian_filter as _gf
        hm, _, _ = np.histogram2d(
            y, x,
            bins=(screen_height // 8, screen_width // 8),
            range=[[0, screen_height], [0, screen_width]],
            weights=durations,
        )
        hm = _gf(hm, sigma=3.0)
        hm = hm / hm.max() if hm.max() > 0 else hm
        fig, ax = plt.subplots(figsize=(9, 5))
        _add_stim_background(ax, screen_width, screen_height, alpha=0.4)
        im = ax.imshow(hm, origin="upper",
                       extent=[0, screen_width, screen_height, 0],
                       cmap="hot", alpha=0.75, aspect="auto", zorder=1)
        plt.colorbar(im, ax=ax, label="Density")

    ax.set_title(
        f"Gaze density — {probe_id}  [{ontask}]  ({n_pts} {source})",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Probe-level: scanpath with fixation circles (pupeyes)
# ---------------------------------------------------------------------------

def _plot_probe_scanpath(
    fixations: pd.DataFrame,
    samps: pd.DataFrame,
    screen_width: int,
    screen_height: int,
    probe_id: str,
    ontask: str,
    save_path: Path,
) -> None:
    """Scanpath using pupeyes.draw_scanpath (fixation circles + path)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if fixations.empty or "xAvg" not in fixations.columns:
        _save_no_data_fig(
            save_path,
            f"Scanpath \u2014 {probe_id}  [{ontask}]  (no fixations)",
        )
        return

    x = fixations["xAvg"].values.astype(float)
    y = fixations["yAvg"].values.astype(float)
    durations = (fixations["duration"].values.astype(float)
                 if "duration" in fixations.columns else None)

    on_screen = (x >= 0) & (x <= screen_width) & (y >= 0) & (y <= screen_height)
    if on_screen.sum() < 1:
        _save_no_data_fig(
            save_path,
            f"Scanpath \u2014 {probe_id}  [{ontask}]  (no on-screen fixations)",
        )
        return

    x, y = x[on_screen], y[on_screen]
    if durations is not None:
        durations = durations[on_screen]

    if _HAS_PUPEYES:
        bg_img = str(_STIM_PNG) if _STIM_PNG.exists() else None
        fig, ax = pupeyes.draw_scanpath(
            x=x, y=y,
            screen_dims=(screen_width, screen_height),
            durations=durations,
            background_img=bg_img,
        )
    else:
        fig, ax = plt.subplots(figsize=(9, 5))
        _add_stim_background(ax, screen_width, screen_height, alpha=0.4)
        ax.set_xlim(0, screen_width)
        ax.set_ylim(screen_height, 0)
        ax.plot(x, y, "-o", lw=0.8, ms=3, color="#4C72B0", zorder=2)

    ax.set_title(
        f"Scanpath — {probe_id}  [{ontask}]  "
        f"({len(x)} fixations)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Probe-level: fixation / saccade timeline over probe window
# ---------------------------------------------------------------------------

def _plot_fixation_timeline(
    fixations: pd.DataFrame,
    saccades: pd.DataFrame,
    samps: pd.DataFrame,
    screen_width: int,
    screen_height: int,
    probe_id: str,
    ontask: str,
    save_path: Path,
) -> None:
    """
    Three-panel figure showing, over the probe time window:
      Top    : X gaze position (normalised)
      Middle : Y gaze position (normalised)
      Bottom : fixation spans (blue) and saccade spans (orange)

    Stimulus background drawn on top/middle panels.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if samps.empty or "tSample" not in samps.columns:
        _save_no_data_fig(
            save_path,
            f"Fixation / saccade timeline \u2014 {probe_id}  [{ontask}]  (no data)",
        )
        return

    t_ms = samps["tSample"].values
    t0   = t_ms[0]
    t_rel = (t_ms - t0) / 1000.0          # relative seconds
    x_n  = samps["X"].values / screen_width
    y_n  = samps["Y"].values / screen_height

    fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharex=True,
                             gridspec_kw={"hspace": 0.1, "height_ratios": [3, 3, 2]})

    # X trace
    axes[0].plot(t_rel, x_n, lw=0.5, color="#4C72B0", rasterized=True)
    axes[0].axhspan(0.3, 0.7, color="grey", alpha=0.08)  # central ROI
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("X (norm)", fontsize=8)

    # Y trace
    axes[1].plot(t_rel, y_n, lw=0.5, color="#DD8452", rasterized=True)
    axes[1].axhspan(0.25, 0.75, color="grey", alpha=0.08)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_ylabel("Y (norm)", fontsize=8)

    # Event timeline
    ax_ev = axes[2]
    if not fixations.empty and "tStart" in fixations.columns:
        for _, fix in fixations.iterrows():
            t_s = (fix["tStart"] - t0) / 1000.0
            t_e = (fix["tEnd"]   - t0) / 1000.0
            ax_ev.barh(0.6, t_e - t_s, left=t_s, height=0.3,
                       color="#4C72B0", alpha=0.7)
    if not saccades.empty and "tStart" in saccades.columns:
        for _, sacc in saccades.iterrows():
            t_s = (sacc["tStart"] - t0) / 1000.0
            t_e = (sacc["tEnd"]   - t0) / 1000.0
            ax_ev.barh(0.2, t_e - t_s, left=t_s, height=0.3,
                       color="#DD8452", alpha=0.8)
    ax_ev.set_ylim(0, 1)
    ax_ev.set_yticks([0.2, 0.6])
    ax_ev.set_yticklabels(["saccade", "fixation"], fontsize=7)
    ax_ev.set_ylabel("")
    ax_ev.set_xlabel("Time in probe window (s)", fontsize=8)

    # Trial boundaries
    if "trial_number" in samps.columns:
        for tn in samps["trial_number"].unique():
            t_trial = samps.loc[samps["trial_number"] == tn, "tSample"].min()
            t_r = (t_trial - t0) / 1000.0
            for ax in axes:
                ax.axvline(t_r, lw=0.5, color="grey", ls="--", alpha=0.5)

    fix_patch  = mpatches.Patch(color="#4C72B0", alpha=0.7, label="fixation")
    sacc_patch = mpatches.Patch(color="#DD8452", alpha=0.8, label="saccade")
    axes[0].legend(handles=[fix_patch, sacc_patch],
                   loc="upper right", fontsize=7)
    axes[0].set_title(
        f"Fixation / saccade timeline — {probe_id}  [{ontask}]",
        fontsize=9,
    )
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Probe-level: X/Y gaze trajectory over time
# ---------------------------------------------------------------------------

def _plot_probe_trajectory(
    samps: pd.DataFrame,
    screen_width: int,
    screen_height: int,
    probe_id: str,
    ontask: str,
    save_path: Path,
) -> None:
    if samps.empty or "tSample" not in samps.columns:
        _save_no_data_fig(
            save_path,
            f"Gaze trajectory \u2014 {probe_id}  [{ontask}]  (no data)",
        )
        return

    t_s = (samps["tSample"].values - samps["tSample"].values[0]) / 1000.0
    x_n = samps["X"].values / screen_width
    y_n = samps["Y"].values / screen_height

    fig, (ax_x, ax_y) = plt.subplots(
        2, 1, figsize=(12, 5), sharex=True,
        gridspec_kw={"hspace": 0.05},
    )
    if "trial_number" in samps.columns:
        trials = samps["trial_number"].values
        unique_trials = np.unique(trials)
        cmap = plt.cm.get_cmap("tab10", len(unique_trials))
        for i, tn in enumerate(unique_trials):
            mask = trials == tn
            c = cmap(i)
            ax_x.plot(t_s[mask], x_n[mask], lw=0.8, color=c, label=f"t{tn}")
            ax_y.plot(t_s[mask], y_n[mask], lw=0.8, color=c)
    else:
        ax_x.plot(t_s, x_n, lw=0.8, color="#4C72B0")
        ax_y.plot(t_s, y_n, lw=0.8, color="#4C72B0")

    for ax, lo, hi in [(ax_x, 0.3, 0.7), (ax_y, 0.25, 0.75)]:
        ax.axhspan(lo, hi, color="grey", alpha=0.08)
        ax.set_ylim(-0.05, 1.05)

    ax_x.set_ylabel("X (norm)", fontsize=9)
    ax_y.set_ylabel("Y (norm)", fontsize=9)
    ax_y.set_xlabel("Time in probe window (s)", fontsize=9)
    ax_x.set_title(f"Gaze trajectory — {probe_id}  [{ontask}]", fontsize=9)
    if "trial_number" in samps.columns:
        ax_x.legend(loc="upper right", fontsize=6, ncol=4,
                    framealpha=0.6, title="trial")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Probe-level: HTML animation
# ---------------------------------------------------------------------------

def _save_probe_animation(
    samps: pd.DataFrame,
    screen_width: int,
    screen_height: int,
    probe_id: str,
    stem: str,
    save_dir: Path,
    fmt: str = "gif",
    fps: int = 30,
    seconds: float | None = None,
) -> None:
    """
    Save animated gaze replay for one probe window using matplotlib.animation.

    Output filename is BIDS-named:
      {stem}_{probe_id}_desc-animation.{gif|html|mp4}

    Supported formats:
      gif  — pillow writer; works everywhere, no browser needed.
      html — self-contained JS animation via matplotlib to_jshtml(); open in
             a real browser (Chrome/Firefox), NOT in macOS Preview.
      mp4  — ffmpeg writer; requires ffmpeg on PATH.

    Implementation notes
    --------------------
    Pure matplotlib path (no pyxations, no polars).  This avoids two cluster-
    side failure modes seen in prior SLURM runs:
      * polars.from_pandas spawns a multiprocessing.dummy.Pool, which exhausts
        POSIX semaphores under heavy parallelism (Errno 28).
      * pyxations.plot_animation saves to NFS via pillow without flushing,
        triggering Errno 116 (stale file handle) on shared cluster filesystems.
    Output is written atomically: render to a local tmp path under /tmp first,
    then move into place on NFS (rename is atomic per POSIX).
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"{stem}_{probe_id}_desc-animation"
    target   = save_dir / f"{out_name}.{fmt}"
    target.unlink(missing_ok=True)

    if samps.empty or "tSample" not in samps.columns:
        return
    if fmt not in {"gif", "html", "mp4"}:
        warnings.warn(f"unsupported animation format {fmt!r} — skipping",
                      UserWarning, stacklevel=2)
        return

    # ---- Sub-sample to fps timeline ----------------------------------------
    t_ms = samps["tSample"].to_numpy(dtype=float)
    x    = samps["X"].to_numpy(dtype=float)
    y    = samps["Y"].to_numpy(dtype=float)
    t0, t1 = float(t_ms[0]), float(t_ms[-1])
    if seconds is not None:
        t1 = min(t1, t0 + 1000.0 * float(seconds))
    span_s = max((t1 - t0) / 1000.0, 1.0 / fps)
    n_frames = max(int(round(span_s * fps)), 1)
    frame_t  = np.linspace(t0, t1, n_frames)

    # Linear interpolation onto the regular fps grid (NaN-safe via np.interp,
    # which clamps NaNs by ignoring them in the underlying arrays — but our
    # samples have already been blink-interpolated by Stage 1).
    finite = np.isfinite(x) & np.isfinite(y)
    if not finite.any():
        return
    x_a = np.interp(frame_t, t_ms[finite], x[finite])
    y_a = np.interp(frame_t, t_ms[finite], y[finite])

    # ---- Build figure -------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as _plt
    from matplotlib import animation as _mpl_animation

    fig, ax = _plt.subplots(figsize=(8, 4.5), dpi=120)
    ax.set_xlim(0, screen_width)
    ax.set_ylim(screen_height, 0)            # invert Y so origin is top-left
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{probe_id}  ({span_s:.1f} s)", fontsize=10)

    _add_stim_background(ax, screen_width, screen_height, alpha=0.35)

    # Tail trail (last ~0.5 s) + current gaze marker.
    tail_n = max(int(0.5 * fps), 2)
    (trail_line,) = ax.plot([], [], color="#FFA500", alpha=0.45, lw=1.5)
    (gaze_pt,)    = ax.plot([], [], "o", color="#FF7F0E", markersize=12,
                            markeredgecolor="white", markeredgewidth=1.5)
    elapsed_text = ax.text(0.02, 0.96, "", transform=ax.transAxes,
                           fontsize=10, color="black",
                           verticalalignment="top",
                           bbox=dict(boxstyle="round,pad=0.3",
                                     facecolor="white", alpha=0.7))

    def _update(i: int):
        s = max(0, i - tail_n + 1)
        trail_line.set_data(x_a[s:i + 1], y_a[s:i + 1])
        gaze_pt.set_data([x_a[i]], [y_a[i]])
        elapsed_text.set_text(f"{(frame_t[i] - t0)/1000.0:5.2f} s")
        return trail_line, gaze_pt, elapsed_text

    anim = _mpl_animation.FuncAnimation(
        fig, _update, frames=n_frames, interval=1000.0 / fps,
        blit=False, repeat=False,
    )

    # ---- Save atomically: render to local tmp, then move onto NFS ---------
    import tempfile, shutil
    with tempfile.TemporaryDirectory(prefix="gaze_anim_") as tmpd:
        tmp_path = Path(tmpd) / f"{out_name}.{fmt}"
        try:
            if fmt == "gif":
                writer = _mpl_animation.PillowWriter(fps=fps)
                anim.save(str(tmp_path), writer=writer, dpi=120)
            elif fmt == "mp4":
                writer = _mpl_animation.FFMpegWriter(fps=fps, bitrate=1800)
                anim.save(str(tmp_path), writer=writer, dpi=120)
            elif fmt == "html":
                html = anim.to_jshtml(fps=fps, default_mode="once")
                tmp_path.write_text(html, encoding="utf-8")
        finally:
            _plt.close(fig)
        # Atomic move into the NFS-backed save_dir.
        shutil.move(str(tmp_path), str(target))


# ---------------------------------------------------------------------------
# Probe-level: orchestrator
# ---------------------------------------------------------------------------

def _run_probe_qa(
    session_data,
    probe_id: str,
    ontask: str,
    probe_trial_nums: list[int],
    qa_cfg: dict,
    probe_dir: Path,
    stem: str,
    fixation_y_max_norm: float = 1.0,
    central_roi: tuple[float, float, float, float] = (0.4, 0.3, 0.6, 0.7),
) -> None:
    samps    = _probe_samples(session_data, probe_trial_nums)
    # All fixations overlapping the probe window (no y-filter) — needed for
    # off-screen and outside-AOI subsets.
    fixs_raw = _probe_fixations(session_data, probe_trial_nums, y_max_norm=1.0)
    # On-screen fixations (y-filtered) — used for the main heatmap.
    fixs     = (fixs_raw[fixs_raw["yAvg"] / session_data.screen_height <= fixation_y_max_norm].copy()
                if fixation_y_max_norm < 1.0 and "yAvg" in fixs_raw.columns else fixs_raw)
    saccs    = _probe_saccades(session_data, probe_trial_nums)
    sw, sh   = session_data.screen_width, session_data.screen_height

    if samps.empty and fixs_raw.empty:
        return

    if qa_cfg.get("heatmap", True):
        _plot_probe_heatmap(
            fixs, samps, sw, sh, probe_id, ontask,
            probe_dir / f"{stem}_{probe_id}_desc-heatmap.png",
        )
        # Outside-AOI fixation heatmap for this probe window
        fix_outside = _outside_aoi_fixations(fixs_raw, sw, sh, central_roi, fixation_y_max_norm)
        if not fix_outside.empty:
            _plot_probe_heatmap(
                fix_outside, pd.DataFrame(), sw, sh, probe_id, ontask,
                probe_dir / f"{stem}_{probe_id}_desc-heatmap_outside_aoi.png",
            )
        # Off-screen fixation heatmap — show where blink-edge fixations cluster
        fix_offscreen = _off_screen_fixations(fixs_raw, sw, sh, fixation_y_max_norm)
        if not fix_offscreen.empty:
            _plot_probe_heatmap(
                fix_offscreen, pd.DataFrame(), sw, sh, probe_id, ontask,
                probe_dir / f"{stem}_{probe_id}_desc-heatmap_off_screen.png",
            )

    if qa_cfg.get("scanpath", True):
        _plot_probe_scanpath(
            fixs, samps, sw, sh, probe_id, ontask,
            probe_dir / f"{stem}_{probe_id}_desc-scanpath.png",
        )

    if qa_cfg.get("fixation_timeline", True):
        _plot_fixation_timeline(
            fixs, saccs, samps, sw, sh, probe_id, ontask,
            probe_dir / f"{stem}_{probe_id}_desc-fixation_timeline.png",
        )

    if qa_cfg.get("trajectory", True):
        _plot_probe_trajectory(
            samps, sw, sh, probe_id, ontask,
            probe_dir / f"{stem}_{probe_id}_desc-trajectory.png",
        )

    if qa_cfg.get("animation", True):
        fmt  = qa_cfg.get("animation_format", "html")
        fps  = int(qa_cfg.get("animation_fps", 30))
        secs = qa_cfg.get("animation_seconds", None)
        _save_probe_animation(
            samps, sw, sh, probe_id, stem,
            save_dir = probe_dir,
            fmt      = fmt,
            fps      = fps,
            seconds  = secs,
        )


# ---------------------------------------------------------------------------
# Session-level: comparison heatmaps (condition × mindstate)
# ---------------------------------------------------------------------------

def _plot_comparison_heatmaps(
    session_data,
    trial_features: pd.DataFrame,
    qa_dir: Path,
    stem: str,
    fixation_y_max_norm: float = 1.0,
) -> None:
    """
    Side-by-side fixation density heatmaps comparing two split conditions.

    Saves two figures:
      {stem}_desc-heatmap_compare_mindstate.png   — ONTASK vs OFFTASK
      {stem}_desc-heatmap_compare_condition.png   — go vs nogo

    Uses pupeyes.draw_heatmap when available; falls back to gaussian KDE.
    Kanizsa stimulus background overlaid on every panel.
    """
    if session_data.fixations.empty or "xAvg" not in session_data.fixations.columns:
        return

    sw, sh = session_data.screen_width, session_data.screen_height
    fix_all = session_data.fixations.copy()

    # Remove blink-edge artefact fixations before plotting
    if fixation_y_max_norm < 1.0 and "yAvg" in fix_all.columns:
        fix_all = fix_all[fix_all["yAvg"] / sh <= fixation_y_max_norm]

    # Join mindstate + condition from trial_features
    if "trial_number" in fix_all.columns and "trial_number" in trial_features.columns:
        meta = trial_features[["trial_number", "ontask", "condition"]].drop_duplicates()
        fix_all = fix_all.merge(meta, on="trial_number", how="left")

    def _heatmap_ax(ax, x, y, title, durations=None):
        """Draw a single heatmap panel on ax."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        on_screen = (x >= 0) & (x <= sw) & (y >= 0) & (y <= sh)
        x, y = x[on_screen], y[on_screen]
        if durations is not None:
            durations = np.asarray(durations, dtype=float)[on_screen]
            # Drop NaN weights — histogram2d raises RuntimeWarning otherwise
            finite_mask = np.isfinite(durations)
            x, y, durations = x[finite_mask], y[finite_mask], durations[finite_mask]
        if len(x) < 3:
            ax.set_title(f"{title}\n(no data)", fontsize=8)
            return

        if _HAS_PUPEYES:
            bg_img = str(_STIM_PNG) if _STIM_PNG.exists() else None
            fig2, ax2 = pupeyes.draw_heatmap(
                x=x, y=y,
                screen_dims=(sw, sh),
                durations=durations,
                colormap="hot",
                alpha=0.75,
                background_img=bg_img,
            )
            # Copy the rendered figure into the target axis
            fig2.canvas.draw()
            cw, ch = fig2.canvas.get_width_height()
            if cw > 0 and ch > 0:
                buf = np.frombuffer(fig2.canvas.tostring_rgb(), dtype=np.uint8)
                buf = buf.reshape((ch, cw, 3))
                plt.close(fig2)
                ax.imshow(buf, aspect="auto")
            else:
                plt.close(fig2)
            ax.axis("off")
        else:
            from scipy.ndimage import gaussian_filter as _gf
            hm, _, _ = np.histogram2d(
                y, x,
                bins=(sh // 8, sw // 8),
                range=[[0, sh], [0, sw]],
                weights=durations,
            )
            hm = _gf(hm, sigma=3.0)
            if hm.max() > 0:
                hm /= hm.max()
            _add_stim_background(ax, sw, sh, alpha=0.35)
            ax.imshow(hm, origin="upper",
                      extent=[0, sw, sh, 0],
                      cmap="hot", alpha=0.7, aspect="auto", zorder=1)
            ax.set_xlim(0, sw)
            ax.set_ylim(sh, 0)

        ax.set_title(f"{title}  (n={len(x)})", fontsize=8)

    def _make_compare_fig(split_col, labels, palette, fname):
        groups = {}
        for lbl in labels:
            if split_col not in fix_all.columns:
                break
            sub = fix_all[fix_all[split_col] == lbl]
            if sub.empty:
                continue
            groups[lbl] = sub

        if len(groups) < 1:
            return

        n_panels = len(groups)
        fig, axes = plt.subplots(1, n_panels, figsize=(9 * n_panels, 6),
                                  squeeze=False)
        for i, (lbl, sub) in enumerate(groups.items()):
            x = sub["xAvg"].values
            y = sub["yAvg"].values
            dur = sub["duration"].values if "duration" in sub.columns else None
            _heatmap_ax(axes[0, i], x, y,
                        title=f"{split_col} = {lbl}",
                        durations=dur)
            axes[0, i].set_facecolor(palette.get(lbl, "#333333"))

        fig.suptitle(f"Fixation density — {stem}  [{split_col}]",
                     fontsize=10, fontweight="bold")
        fig.tight_layout()
        qa_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(qa_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)

    _make_compare_fig(
        "ontask", ["ONTASK", "OFFTASK"], _PALETTE,
        f"{stem}_desc-heatmap_compare_mindstate.png",
    )
    _make_compare_fig(
        "condition", ["go", "nogo"],
        {"go": "#2ca02c", "nogo": "#d62728"},
        f"{stem}_desc-heatmap_compare_condition.png",
    )


# ---------------------------------------------------------------------------
# Session-level fixation-subset heatmaps
# ---------------------------------------------------------------------------

def _heatmap_panel(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    title: str,
    sw: int,
    sh: int,
    durations: np.ndarray | None = None,
) -> None:
    """Draw one heatmap panel on *ax* (gaussian-KDE or pupeyes fallback)."""
    on_screen = (x >= 0) & (x <= sw) & (y >= 0) & (y <= sh)
    xs, ys = x[on_screen], y[on_screen]
    durs = durations[on_screen] if durations is not None else None
    if durs is not None:
        finite = np.isfinite(durs)
        xs, ys, durs = xs[finite], ys[finite], durs[finite]
    if len(xs) < 3:
        ax.set_title(f"{title}\n(no data)", fontsize=8)
        return
    if _HAS_PUPEYES:
        bg_img = str(_STIM_PNG) if _STIM_PNG.exists() else None
        fig2, _ = pupeyes.draw_heatmap(
            x=xs, y=ys,
            screen_dims=(sw, sh),
            durations=durs,
            colormap="hot",
            alpha=0.75,
            background_img=bg_img,
        )
        fig2.canvas.draw()
        cw, ch = fig2.canvas.get_width_height()
        if cw > 0 and ch > 0:
            buf = np.frombuffer(fig2.canvas.tostring_rgb(), dtype=np.uint8)
            buf = buf.reshape((ch, cw, 3))
            ax.imshow(buf, aspect="auto")
        plt.close(fig2)
        ax.axis("off")
    else:
        from scipy.ndimage import gaussian_filter as _gf
        hm, _, _ = np.histogram2d(
            ys, xs,
            bins=(sh // 8, sw // 8),
            range=[[0, sh], [0, sw]],
            weights=durs,
        )
        hm = _gf(hm, sigma=3.0)
        if hm.max() > 0:
            hm /= hm.max()
        _add_stim_background(ax, sw, sh, alpha=0.35)
        ax.imshow(hm, origin="upper", extent=[0, sw, sh, 0],
                  cmap="hot", alpha=0.7, aspect="auto", zorder=1)
        ax.set_xlim(0, sw)
        ax.set_ylim(sh, 0)
    ax.set_title(f"{title}  (n={len(xs)})", fontsize=8)


def _plot_fixation_subset_heatmaps(
    fix_subset: pd.DataFrame,
    trial_features: pd.DataFrame,
    sw: int,
    sh: int,
    qa_dir: Path,
    stem: str,
    subset_label: str,
) -> None:
    """
    Save side-by-side fixation density heatmaps for a fixation subset,
    split by mindstate (ONTASK vs OFFTASK) and condition (go vs nogo).

    Parameters
    ----------
    fix_subset : pd.DataFrame
        Pre-filtered fixations table (e.g. outside-AOI or off-screen).
        Must have xAvg, yAvg, duration and trial_number columns.
    subset_label : str
        Short label used in filenames and figure titles, e.g. "outside_aoi"
        or "off_screen".
    """
    if fix_subset.empty or "xAvg" not in fix_subset.columns:
        return

    # Join mindstate + condition labels from per-trial features.
    fix = fix_subset.copy()
    if "trial_number" in fix.columns and "trial_number" in trial_features.columns:
        meta = trial_features[["trial_number", "ontask", "condition"]].drop_duplicates()
        fix = fix.merge(meta, on="trial_number", how="left")

    def _make_split_fig(split_col: str, labels: list[str],
                        palette: dict, fname: str) -> None:
        if split_col not in fix.columns:
            return
        groups = {lbl: fix[fix[split_col] == lbl]
                  for lbl in labels if lbl in fix[split_col].values}
        if not groups:
            return
        fig, axes = plt.subplots(1, len(groups),
                                  figsize=(9 * len(groups), 6), squeeze=False)
        for i, (lbl, sub) in enumerate(groups.items()):
            x = sub["xAvg"].values.astype(float)
            y = sub["yAvg"].values.astype(float)
            durs = sub["duration"].values.astype(float) if "duration" in sub.columns else None
            _heatmap_panel(
                axes[0, i], x, y,
                title=f"{split_col} = {lbl}",
                sw=sw, sh=sh, durations=durs,
            )
            axes[0, i].set_facecolor(palette.get(lbl, "#333333"))
        title_label = subset_label.replace("_", " ")
        fig.suptitle(
            f"Fixation density [{title_label}] — {stem}  [{split_col}]",
            fontsize=10, fontweight="bold",
        )
        fig.tight_layout()
        qa_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(qa_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)

    _make_split_fig(
        "ontask", ["ONTASK", "OFFTASK"], _PALETTE,
        f"{stem}_desc-heatmap_{subset_label}_mindstate.png",
    )
    _make_split_fig(
        "condition", ["go", "nogo"],
        {"go": "#2ca02c", "nogo": "#d62728"},
        f"{stem}_desc-heatmap_{subset_label}_condition.png",
    )


def _outside_aoi_fixations(
    fix_all: pd.DataFrame,
    sw: int,
    sh: int,
    central_roi: tuple[float, float, float, float],
    fixation_y_max_norm: float,
) -> pd.DataFrame:
    """Return on-screen fixations whose centroid is OUTSIDE the AOI rectangle."""
    if fix_all.empty or not all(c in fix_all.columns for c in ("xAvg", "yAvg")):
        return pd.DataFrame()
    # First remove blink-edge artefacts (same filter as the main pipeline)
    fix = fix_all.copy()
    if fixation_y_max_norm < 1.0 and "yAvg" in fix.columns:
        fix = fix[fix["yAvg"] / sh <= fixation_y_max_norm]
    if fix.empty:
        return pd.DataFrame()
    x_n = fix["xAvg"] / sw
    y_n = fix["yAvg"] / sh
    in_roi = (
        (x_n >= central_roi[0]) & (x_n <= central_roi[2]) &
        (y_n >= central_roi[1]) & (y_n <= central_roi[3])
    )
    return fix[~in_roi].copy()


def _off_screen_fixations(
    fix_all: pd.DataFrame,
    sw: int,
    sh: int,
    fixation_y_max_norm: float,
) -> pd.DataFrame:
    """Return fixations whose centroid falls in the off-screen / blink-edge zone."""
    if fix_all.empty or not all(c in fix_all.columns for c in ("xAvg", "yAvg")):
        return pd.DataFrame()
    x_n = fix_all["xAvg"] / sw
    y_n = fix_all["yAvg"] / sh
    off_mask = (x_n < 0) | (x_n > 1) | (y_n < 0) | (y_n > 1)
    if fixation_y_max_norm < 1.0:
        off_mask = off_mask | (y_n > fixation_y_max_norm)
    return fix_all[off_mask].copy()


# ---------------------------------------------------------------------------
# Recording-level diagnostic profile  (P1.11 — one PNG per sub/ses/task)
# ---------------------------------------------------------------------------

def _plot_recording_profile(
    session_data,
    trial_features: pd.DataFrame,
    save_path: Path,
    stem: str,
) -> None:
    """
    Six-panel diagnostic plot summarising recording-level data quality.

    Panels (2×3):
        (0,0) fixations per trial — histogram across trials
        (0,1) saccade amplitude (deg)
        (0,2) saccade peak velocity (deg/s)
        (1,0) tracking_ratio per trial  (+ median line)
        (1,1) inter-sample interval (ms) — reveals fs drift vs. nominal rate
        (1,2) bad-sample fraction per trial

    Runs per recording; saved under markers QA dir.  Required for audit
    item P1.11 (reviewers need a single glance at whether the recording is
    usable before trusting its features).
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    nominal_fs = float(session_data.sfreq) if session_data is not None else float("nan")

    # (0,0) fixations per trial
    ax = axes[0, 0]
    if "fixation_n" in trial_features.columns:
        vals = trial_features["fixation_n"].dropna().values
        ax.hist(vals, bins=30, color="#4C72B0", edgecolor="k", alpha=0.85)
        if len(vals):
            ax.axvline(np.median(vals), color="k", linestyle="--",
                       linewidth=1, label=f"median={np.median(vals):.1f}")
            ax.legend(fontsize=8)
    ax.set_title("Fixations per trial", fontsize=10)
    ax.set_xlabel("n fixations"); ax.set_ylabel("trials")

    # (0,1) saccade amplitude
    ax = axes[0, 1]
    sacc = session_data.saccades if session_data is not None else pd.DataFrame()
    if not sacc.empty and "ampDeg" in sacc.columns:
        vals = sacc["ampDeg"].dropna().values
        ax.hist(vals, bins=50, color="#55A868", edgecolor="k", alpha=0.85)
        if len(vals):
            ax.axvline(np.median(vals), color="k", linestyle="--",
                       linewidth=1, label=f"median={np.median(vals):.2f}°")
            ax.legend(fontsize=8)
    ax.set_title("Saccade amplitude", fontsize=10)
    ax.set_xlabel("amplitude (deg)"); ax.set_ylabel("count")

    # (0,2) saccade peak velocity
    ax = axes[0, 2]
    if not sacc.empty and "vPeak" in sacc.columns:
        vals = sacc["vPeak"].dropna().values
        ax.hist(vals, bins=50, color="#C44E52", edgecolor="k", alpha=0.85)
        if len(vals):
            ax.axvline(np.median(vals), color="k", linestyle="--",
                       linewidth=1, label=f"median={np.median(vals):.0f}°/s")
            ax.legend(fontsize=8)
    ax.set_title("Saccade peak velocity", fontsize=10)
    ax.set_xlabel("peak velocity (deg/s)"); ax.set_ylabel("count")

    # (1,0) tracking_ratio per trial
    ax = axes[1, 0]
    if "tracking_ratio" in trial_features.columns:
        vals = trial_features["tracking_ratio"].dropna().values
        ax.hist(vals, bins=30, range=(0, 1), color="#8172B2",
                edgecolor="k", alpha=0.85)
        if len(vals):
            med = float(np.median(vals))
            ax.axvline(med, color="k", linestyle="--", linewidth=1,
                       label=f"median={med:.2f}")
            ax.axvline(0.50, color="red", linestyle=":", linewidth=1,
                       label="QA floor=0.50")
            ax.legend(fontsize=8)
    ax.set_title("Tracking ratio per trial", fontsize=10)
    ax.set_xlabel("fraction usable samples"); ax.set_ylabel("trials")

    # (1,1) inter-sample interval (fs drift)
    ax = axes[1, 1]
    samples = session_data.samples if session_data is not None else pd.DataFrame()
    if not samples.empty and "tSample" in samples.columns and len(samples) > 1:
        dt = np.diff(samples["tSample"].to_numpy().astype(float))
        dt = dt[(dt > 0) & (dt < 200)]   # clip pathological gaps to focus on drift
        if len(dt):
            ax.hist(dt, bins=80, color="#CCB974", edgecolor="k", alpha=0.85)
            med = float(np.median(dt))
            eff = 1000.0 / med if med > 0 else float("nan")
            ax.axvline(med, color="k", linestyle="--", linewidth=1,
                       label=f"median={med:.2f} ms  (~{eff:.1f} Hz)")
            if np.isfinite(nominal_fs) and nominal_fs > 0:
                ax.axvline(1000.0 / nominal_fs, color="red", linestyle=":",
                           linewidth=1, label=f"metadata fs={nominal_fs:.1f} Hz")
            ax.legend(fontsize=8)
    ax.set_title("Inter-sample interval (fs drift)", fontsize=10)
    ax.set_xlabel("Δt between samples (ms)"); ax.set_ylabel("count")

    # (1,2) bad-sample fraction per trial
    ax = axes[1, 2]
    if "bad_sample_pct" in trial_features.columns:
        vals = trial_features["bad_sample_pct"].dropna().values
        ax.hist(vals, bins=30, range=(0, 100), color="#64B5CD",
                edgecolor="k", alpha=0.85)
        if len(vals):
            ax.axvline(np.median(vals), color="k", linestyle="--",
                       linewidth=1, label=f"median={np.median(vals):.1f}%")
            ax.legend(fontsize=8)
    ax.set_title("Bad samples per trial (union of loss + off-screen)", fontsize=10)
    ax.set_xlabel("% bad samples"); ax.set_ylabel("trials")

    fig.suptitle(f"Recording profile — {stem}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_markers_qa(
    session_data,
    trial_features: pd.DataFrame,
    probe_features: pd.DataFrame,
    cfg: dict,
    qa_dir: Path,
    stem: str = "",
    display: bool = False,
) -> None:
    """
    Generate all markers QA plots for one subject / session / task.

    Parameters
    ----------
    session_data    : SessionData
    trial_features  : per-trial DataFrame
    probe_features  : per-probe DataFrame (may be empty)
    cfg             : full markers config dict
    qa_dir          : root QA output dir (data/features/.../qa/)
    stem            : BIDS file stem, e.g. sub-06_ses-a_task-sartvisual
    display         : show interactive plots
    """
    if trial_features.empty:
        return

    qa_cfg = cfg.get("qa", {})
    if not qa_cfg.get("enabled", True):
        return

    markers_qa = qa_dir / "markers"
    markers_qa.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Recording-level diagnostic profile (data quality at a glance).
    # Always on when QA is enabled — one cheap PNG per recording.
    # ------------------------------------------------------------------
    _plot_recording_profile(
        session_data   = session_data,
        trial_features = trial_features,
        save_path      = markers_qa / f"{stem}_desc-recording_profile.png",
        stem           = stem,
    )

    # ------------------------------------------------------------------
    # Session-level plots
    # ------------------------------------------------------------------
    if "ontask" in trial_features.columns:
        _plot_feature_distributions(
            trial_features,
            group_col    = "ontask",
            group_order  = ["ONTASK", "OFFTASK"],
            palette      = _PALETTE,
            title_suffix = "ONTASK vs OFFTASK",
            save_path    = markers_qa / f"{stem}_desc-feature_distributions_mindstate.png",
        )
    if "condition" in trial_features.columns:
        _plot_feature_distributions(
            trial_features,
            group_col    = "condition",
            group_order  = ["go", "nogo"],
            palette      = {"go": "#2ca02c", "nogo": "#d62728"},
            title_suffix = "go vs nogo",
            save_path    = markers_qa / f"{stem}_desc-feature_distributions_condition.png",
        )
    if "distance" in trial_features.columns:
        _plot_distance_trajectory(
            trial_features,
            save_path = markers_qa / f"{stem}_desc-feature_trajectory_distance.png",
        )

    # Comparison heatmaps: ONTASK vs OFFTASK, go vs nogo
    fixation_y_max_norm = float(
        cfg.get("features", {}).get("fixation_y_max_norm", 1.0)
    )
    central_roi = tuple(cfg.get("features", {}).get("central_roi", [0.4, 0.3, 0.6, 0.7]))

    if qa_cfg.get("heatmap", True):
        _plot_comparison_heatmaps(
            session_data        = session_data,
            trial_features      = trial_features,
            qa_dir              = markers_qa,
            stem                = stem,
            fixation_y_max_norm = fixation_y_max_norm,
        )

        # Outside-AOI session-level heatmaps
        sw, sh = session_data.screen_width, session_data.screen_height
        fix_outside_aoi = _outside_aoi_fixations(
            session_data.fixations, sw, sh, central_roi, fixation_y_max_norm
        )
        if "trial_number" in session_data.fixations.columns:
            fix_outside_aoi = fix_outside_aoi  # already has trial_number from session
        _plot_fixation_subset_heatmaps(
            fix_subset     = fix_outside_aoi,
            trial_features = trial_features,
            sw=sw, sh=sh,
            qa_dir         = markers_qa,
            stem           = stem,
            subset_label   = "outside_aoi",
        )

        # Off-screen session-level heatmaps
        fix_off_screen = _off_screen_fixations(
            session_data.fixations, sw, sh, fixation_y_max_norm
        )
        _plot_fixation_subset_heatmaps(
            fix_subset     = fix_off_screen,
            trial_features = trial_features,
            sw=sw, sh=sh,
            qa_dir         = markers_qa,
            stem           = stem,
            subset_label   = "off_screen",
        )

    # ------------------------------------------------------------------
    # Probe-level plots
    # ------------------------------------------------------------------
    if not any([
        qa_cfg.get("heatmap", True),
        qa_cfg.get("scanpath", True),
        qa_cfg.get("fixation_timeline", True),
        qa_cfg.get("trajectory", True),
        qa_cfg.get("animation", True),
    ]):
        return

    if "probe_id" not in trial_features.columns:
        return

    # probe_window_n_trials: null → use all trials in that probe
    raw_window = qa_cfg.get("probe_window_n_trials", 5)
    n_window   = None if raw_window is None else int(raw_window)

    n_examples = qa_cfg.get("n_probe_examples", None)
    probe_ids  = trial_features["probe_id"].dropna().unique().tolist()
    if n_examples is not None:
        probe_ids = probe_ids[:int(n_examples)]

    for probe_id in probe_ids:
        probe_df = trial_features[trial_features["probe_id"] == probe_id].copy()

        # Apply distance filter only if n_window is set
        if n_window is not None:
            probe_df = probe_df[probe_df["distance"] < n_window]

        # Keep go trials only (consistent with aggregation)
        if "condition" in probe_df.columns:
            probe_df = probe_df[probe_df["condition"] == "go"]

        if probe_df.empty:
            continue

        ontask     = (probe_df["ontask"].mode().iloc[0]
                      if "ontask" in probe_df.columns else "unknown")
        trial_nums = probe_df["trial_number"].tolist()
        probe_dir  = markers_qa / f"probe_{probe_id}"

        _run_probe_qa(
            session_data        = session_data,
            probe_id            = probe_id,
            ontask              = ontask,
            probe_trial_nums    = trial_nums,
            qa_cfg              = qa_cfg,
            probe_dir           = probe_dir,
            stem                = stem,
            fixation_y_max_norm = fixation_y_max_norm,
            central_roi         = central_roi,
        )
