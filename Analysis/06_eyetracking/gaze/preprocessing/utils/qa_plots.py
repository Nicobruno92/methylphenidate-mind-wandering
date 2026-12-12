"""
QA Visualizations for the Gaze Preprocessing Pipeline.

Produces per-session diagnostic plots using the pyxations Visualization
class.  All plots are saved to:

    data/derivatives/sub-XX/ses-Y/gaze/qa/

and the REMoDNaV multipanel to:

    data/derivatives/sub-XX/ses-Y/gaze/remodnav_events/plots/

Plots generated
---------------
multipanel          : fix_duration + sacc_amplitude + sacc_direction +
                      sacc_main_sequence  (one PNG per phase label)
                      → saved by Visualization.plot_multipanel() to
                        remodnav_events/plots/multipanel_{phase}.png

scanpath            : gaze trace + fixation scatter for up to N_SCANPATH
                      example trials  (one PNG per trial × phase)
                      → saved to qa/scanpath_{trial}_{phase}.png

calibration         : per-point scatter of measured vs target position,
                      with error vectors and a summary table
                      → saved to qa/calibration_accuracy.png

Public API
----------
run_preprocessing_qa  – entry point called from gaze_preprocessing.py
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

try:
    import polars as pl
    _HAS_POLARS = True
except ImportError:
    _HAS_POLARS = False

# pyxations.Visualization is imported lazily inside the plotting functions
# (see _lazy_visualization) so that gaze_preprocessing module load does not
# pull in the entire pyxations + remodnav dependency stack — that import is
# now only paid by users who actually request QA plots.
_VIZ_CLS = None
_HAS_VIZ = None  # tri-state: None=unprobed, True=available, False=missing


def _lazy_visualization():
    """Import and cache pyxations.Visualization on first use."""
    global _VIZ_CLS, _HAS_VIZ
    if _HAS_VIZ is None:
        try:
            from pyxations.visualization.visualization import Visualization
            _VIZ_CLS = Visualization
            _HAS_VIZ = True
        except ImportError:
            _HAS_VIZ = False
    return _VIZ_CLS


# Number of representative trials to plot as scanpaths
_N_SCANPATH_TRIALS = 3


# ---------------------------------------------------------------------------
# Pandas → Polars conversion helper
# ---------------------------------------------------------------------------

def _to_polars(df: pd.DataFrame) -> "pl.DataFrame":
    """Convert pandas DataFrame to polars, coercing object columns to str."""
    if not _HAS_POLARS:
        raise ImportError("polars is required for pyxations Visualization")
    # polars can't handle pandas object dtype directly for mixed types
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).fillna("")
    return pl.from_pandas(df)


# ---------------------------------------------------------------------------
# Calibration plot (custom — pyxations has no calibration plot)
# ---------------------------------------------------------------------------

def _plot_calibration(calib_df: pd.DataFrame, summary: dict, save_path: Path) -> None:
    """
    Scatter plot of calibration accuracy.

    Left panel  : target positions with error vectors (measured − target),
                  scaled for visibility.
    Right panel : bar chart of per-point Euclidean error in pixels.
    """
    if calib_df.empty:
        return

    fig, (ax_map, ax_bar) = plt.subplots(1, 2, figsize=(12, 5))

    # ---- Left: spatial error map ----
    screen_w = summary.get("screen_width",  1920)
    screen_h = summary.get("screen_height", 1080)

    ax_map.set_xlim(0, 1)
    ax_map.set_ylim(1, 0)   # y-axis flipped (screen coords)
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("Normalized X")
    ax_map.set_ylabel("Normalized Y")
    ax_map.set_title("Calibration: error vectors (10× scaled)")

    scale = 10.0  # exaggerate errors for visibility

    for _, row in calib_df.iterrows():
        tx, ty = row["target_x_norm"], row["target_y_norm"]
        if pd.isna(tx) or pd.isna(ty):
            continue

        # Target position
        ax_map.scatter(tx, ty, s=80, marker="+", color="black", zorder=3)

        # Error vector
        if not pd.isna(row.get("error_x_px", float("nan"))):
            dx = row["error_x_px"] / screen_w * scale
            dy = row["error_y_px"] / screen_h * scale
            ax_map.annotate(
                "", xy=(tx + dx, ty + dy), xytext=(tx, ty),
                arrowprops=dict(arrowstyle="->", color="crimson", lw=1.5),
            )
            ax_map.text(
                tx + 0.01, ty - 0.04,
                f"{row['error_euclidean_px']:.1f}px",
                fontsize=7, color="crimson",
            )

    # ---- Right: per-point bar chart ----
    pts  = calib_df["point"].tolist()
    errs = calib_df["error_euclidean_px"].tolist()
    colors = ["#C00000" if (pd.notna(e) and e > 50) else "#4C72B0"
              for e in errs]

    ax_bar.bar([str(p) for p in pts], errs, color=colors)
    ax_bar.axhline(50, color="grey", linestyle="--", linewidth=0.8,
                   label="50 px threshold")
    ax_bar.set_xlabel("Calibration point")
    ax_bar.set_ylabel("Euclidean error (px)")
    ax_bar.set_title("Per-point calibration error")
    ax_bar.legend(fontsize=8)

    # Summary text
    ave = summary.get("mean_error_euclidean_px",
                      summary.get("ave_error_px", float("nan")))
    mx  = summary.get("max_error_euclidean_px",  float("nan"))
    vp  = summary.get("valid_points", "?")
    fig.suptitle(
        f"Calibration QA  —  mean error: {ave:.1f} px  "
        f"|  max: {mx:.1f} px  |  valid points: {vp}",
        fontsize=10, y=1.01,
    )

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Scanpath plots for representative trials
# ---------------------------------------------------------------------------

def _plot_representative_scanpaths(
    samples_df:   pd.DataFrame,
    fixations_df: pd.DataFrame,
    saccades_df:  pd.DataFrame,
    screen_width: int,
    screen_height: int,
    out_dir: Path,
    n_trials: int = _N_SCANPATH_TRIALS,
) -> None:
    """
    Save scanpath PNGs for the first `n_trials` SART trials using the
    pyxations Visualization.scanpath() method.

    Requires polars DataFrames internally.
    """
    Visualization = _lazy_visualization()
    if not (_HAS_POLARS and _HAS_VIZ):
        return

    if "trial_number" not in samples_df.columns:
        return

    trial_nums = sorted(
        int(v) for v in samples_df["trial_number"].dropna().unique()
        if int(v) >= 0
    )[:n_trials]

    if not trial_nums:
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    # Build Visualization pointing at the parent gaze folder
    # (it needs derivatives_folder_path for its internal path construction)
    gaze_dir = out_dir.parent
    viz = Visualization(
        derivatives_folder_path=gaze_dir,
        events_detection_algorithm="remodnav",
    )

    for tn in trial_nums:
        fix_t  = fixations_df[fixations_df["trial_number"] == tn]
        sacc_t = saccades_df[saccades_df["trial_number"] == tn]
        samp_t = samples_df[samples_df["trial_number"] == tn]

        if fix_t.empty or samp_t.empty:
            continue

        try:
            viz.scanpath(
                fixations     = _to_polars(fix_t),
                screen_height = screen_height,
                screen_width  = screen_width,
                saccades      = _to_polars(sacc_t) if not sacc_t.empty else None,
                samples       = _to_polars(samp_t),
                folder_path   = out_dir,
                display       = False,
            )
        except Exception as exc:
            warnings.warn(f"scanpath trial {tn}: {exc}", UserWarning, stacklevel=2)


# ---------------------------------------------------------------------------
# Multipanel (fix_duration, sacc_amplitude, sacc_direction, sacc_main_sequence)
# ---------------------------------------------------------------------------

def _plot_multipanel(
    fixations_df: pd.DataFrame,
    saccades_df:  pd.DataFrame,
    gaze_dir: Path,
) -> None:
    """
    Save 2×2 diagnostic multipanel PNGs (one per phase) using
    Visualization.plot_multipanel().  Files land in:
        gaze_dir/remodnav_events/plots/multipanel_{phase}.png
    """
    Visualization = _lazy_visualization()
    if not (_HAS_POLARS and _HAS_VIZ):
        return

    if fixations_df.empty or saccades_df.empty:
        return

    # Require the saccade direction columns (added by saccades_direction())
    if "deg" not in saccades_df.columns or "dir" not in saccades_df.columns:
        warnings.warn(
            "saccades_direction() columns ('deg', 'dir') missing — "
            "skipping multipanel plot",
            UserWarning,
            stacklevel=2,
        )
        return

    viz = Visualization(
        derivatives_folder_path=gaze_dir,
        events_detection_algorithm="remodnav",
    )
    try:
        viz.plot_multipanel(
            fixations = _to_polars(fixations_df),
            saccades  = _to_polars(saccades_df),
            display   = False,
        )
    except Exception as exc:
        warnings.warn(f"plot_multipanel failed: {exc}", UserWarning, stacklevel=2)


# ---------------------------------------------------------------------------
# Blink before/after PDF — shows raw gaze around each detected blink event
# ---------------------------------------------------------------------------

def _plot_blinks_qa_pdf(
    samples_df: pd.DataFrame,
    blinks_df:  pd.DataFrame,
    save_path:  Path,
    stem:       str = "",
    context_ms: float = 300.0,
    n_per_page: int = 6,
    screen_width: int = 1920,
    screen_height: int = 1080,
) -> None:
    """
    Multi-page PDF showing X/Y gaze around every detected blink event.

    Each panel shows `context_ms` ms before and after the blink window so
    you can see where the trace was before it went invalid (orange) and where
    it resumes afterward.  Red shading = blink window detected by
    coordinate-dropout logic.

    Output: stem_desc-blinks_qa.pdf
    """
    from matplotlib.backends.backend_pdf import PdfPages

    if blinks_df.empty or "tSample" not in samples_df.columns:
        return

    t_ms = samples_df["tSample"].values
    x_px = samples_df["X"].values
    y_px = samples_df["Y"].values
    bad  = (samples_df["bad"].values.astype(bool)
            if "bad" in samples_df.columns
            else np.zeros(len(t_ms), dtype=bool))

    xlo, xhi = -screen_width  * 0.1, screen_width  * 1.1
    ylo, yhi = -screen_height * 0.1, screen_height * 1.1

    n_blinks = len(blinks_df)
    n_pages  = max(1, int(np.ceil(n_blinks / n_per_page)))

    save_path.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(str(save_path)) as pdf:
        for page in range(n_pages):
            rows = min(n_per_page, n_blinks - page * n_per_page)
            fig, axes = plt.subplots(
                rows, 2, figsize=(16, 2.8 * rows),
                squeeze=False,
                gridspec_kw={"hspace": 0.6, "wspace": 0.25},
            )
            fig.suptitle(
                f"{stem} — blink events "
                f"(page {page + 1}/{n_pages}, "
                f"total blinks: {n_blinks})",
                fontsize=9, y=1.01,
            )

            for row in range(rows):
                bk_idx = page * n_per_page + row
                bk = blinks_df.iloc[bk_idx]
                t_start_ms = bk["tStart"] - context_ms
                t_end_ms   = bk["tEnd"]   + context_ms

                mask = (t_ms >= t_start_ms) & (t_ms <= t_end_ms)
                t_w  = t_ms[mask]
                bad_w = bad[mask]

                for col, (sig, label, ylim) in enumerate([
                    (x_px[mask], "X (px)", (xlo, xhi)),
                    (y_px[mask], "Y (px)", (ylo, yhi)),
                ]):
                    ax = axes[row, col]
                    # Valid gaze
                    ax.plot(t_w[~bad_w], sig[~bad_w],
                            lw=0.6, color="#4C72B0", zorder=2)
                    # Invalid (tracking loss / blink)
                    ax.plot(t_w[bad_w],  sig[bad_w],
                            ".", ms=1.5, color="orange", zorder=3)
                    # Blink window shading
                    ax.axvspan(bk["tStart"], bk["tEnd"],
                               color="red", alpha=0.2, linewidth=0, zorder=1)
                    ax.axvline(bk["tStart"], color="red",
                               lw=0.8, ls="--", zorder=4)
                    ax.axvline(bk["tEnd"],   color="red",
                               lw=0.8, ls="--", zorder=4)
                    ax.set_ylim(*ylim)
                    ax.set_xlim(t_start_ms, t_end_ms)
                    ax.set_ylabel(label, fontsize=7)
                    ax.set_xlabel("t (ms)", fontsize=7)
                    ax.tick_params(labelsize=6)
                    ax.set_title(
                        f"blink {bk_idx + 1}  "
                        f"dur={bk['duration']:.0f} ms  "
                        f"[{bk['tStart']:.0f}–{bk['tEnd']:.0f} ms]",
                        fontsize=7, pad=2,
                    )

            fig.savefig(pdf, format="pdf", bbox_inches="tight")
            plt.close(fig)


# ---------------------------------------------------------------------------
# Sample-quality overview (bad samples per trial)
# ---------------------------------------------------------------------------

def _plot_bad_samples(samples_df: pd.DataFrame, save_path: Path) -> None:
    """Bar chart of bad-sample percentage per trial."""
    if "bad" not in samples_df.columns or "trial_number" not in samples_df.columns:
        return

    trial_bad = (
        samples_df
        .groupby("trial_number")["bad"]
        .apply(lambda s: s.sum() / len(s) * 100 if len(s) else 0)
        .reset_index(name="bad_pct")
    )
    trial_bad = trial_bad[trial_bad["trial_number"] >= 0]

    if trial_bad.empty:
        return

    fig, ax = plt.subplots(figsize=(14, 3))
    colors = ["#C00000" if v > 30 else "#4C72B0"
              for v in trial_bad["bad_pct"]]
    ax.bar(trial_bad["trial_number"], trial_bad["bad_pct"], color=colors,
           width=0.8)
    ax.axhline(30, color="grey", linestyle="--", linewidth=0.8,
               label=">30% bad threshold")
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Bad samples (%)")
    ax.set_title("Data quality: bad samples per SART trial")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Gaze timeseries — multi-page PDF (scrollable, like pupil QA)
# ---------------------------------------------------------------------------

def _build_event_markers(events_df: pd.DataFrame | None) -> list[tuple]:
    """
    Convert events TSV to a list of (t_s, color, lw, label) tuples for plotting.

    Event colours
    -------------
    go/…         : green  (thin dashed, lw=0.4)
    nogo/…       : red    (thin dashed, lw=0.4)
    THOUGHT_PROBE: purple (solid, lw=1.0)
    other        : grey   (dotted, lw=0.3)
    """
    if events_df is None or events_df.empty or "onset" not in events_df.columns:
        return []

    markers = []
    for _, row in events_df.iterrows():
        t_s = float(row["onset"])
        tt  = str(row.get("trial_type", ""))
        if tt.startswith("go/"):
            markers.append((t_s, "#2ca02c", 0.4, "go"))
        elif tt.startswith("nogo/"):
            markers.append((t_s, "#d62728", 0.4, "nogo"))
        elif tt.startswith("THOUGHT_PROBE"):
            markers.append((t_s, "#9467bd", 1.0, "probe"))
        else:
            markers.append((t_s, "#aaaaaa", 0.3, "other"))
    return markers


def _plot_gaze_timeseries_pdf(
    samples_df:        pd.DataFrame,
    blinks_df:         pd.DataFrame,
    save_path:         Path,
    stem:              str = "",
    events_df:         pd.DataFrame | None = None,
    page_width_s:      float = 60.0,
    screen_width:      int = 1920,
    screen_height:     int = 1080,
    velocity_outliers: pd.DataFrame | None = None,
    tracking_loss:     pd.DataFrame | None = None,
) -> None:
    """
    Multi-page PDF showing the gaze signal in two separate passes.

    Layout per page — 4 rows, shared x-axis:
      Row 1  BEFORE Step 1 — X  (raw Gazepoint output, blinks shown as NaN gaps)
      Row 2  BEFORE Step 1 — Y
      Row 3  AFTER Steps 1+1.5 — X  (interpolated; green=blink, violet=vel outlier)
      Row 4  AFTER Steps 1+1.5 — Y

    The "before" rows show what came off the device: blink-window samples are
    replaced with NaN so the trace breaks cleanly rather than spiking.

    The "after" rows show the signal REMoDNaV actually receives:
      blue          = valid gaze
      green line    = blink-interpolated samples
      violet line   = velocity-outlier-interpolated samples  (Step 1.5)
      orange dots   = out-of-bounds samples flagged by bad_samples()
                      NOTE: bad Y values often exceed the plot range and appear
                      as a count annotation rather than visible dots.
      pink shading  = blink window
      lavender shading = velocity-outlier window

    Event markers: go (thin green dashed) | nogo (thin red dashed) | probe (purple).
    """
    from matplotlib.backends.backend_pdf import PdfPages

    if "tSample" not in samples_df.columns:
        return

    t_ms  = samples_df["tSample"].values
    t0_ms = t_ms[0]
    t_s   = (t_ms - t0_ms) / 1000.0

    # After-interpolation signal (what REMoDNaV sees)
    x_interp = samples_df["X"].values.astype(float)
    y_interp = samples_df["Y"].values.astype(float)

    # Before-interpolation signal — stored as X_raw / Y_raw by interpolate_over_blinks
    # Replace blink-window samples with NaN so they appear as clean gaps, not spikes
    has_raw = "X_raw" in samples_df.columns and "Y_raw" in samples_df.columns
    x_raw = samples_df["X_raw"].values.astype(float) if has_raw else x_interp.copy()
    y_raw = samples_df["Y_raw"].values.astype(float) if has_raw else y_interp.copy()

    blink = (samples_df["blink"].values.astype(bool)
             if "blink" in samples_df.columns
             else np.zeros(len(t_s), dtype=bool))
    bad   = (samples_df["bad"].values.astype(bool)
             if "bad" in samples_df.columns
             else np.zeros(len(t_s), dtype=bool))
    vel_outlier = (samples_df["velocity_outlier"].values.astype(bool)
                   if "velocity_outlier" in samples_df.columns
                   else np.zeros(len(t_s), dtype=bool))

    # In the "before" view: replace blink-window samples with NaN → clean gaps.
    # Velocity-outlier windows are shown as-is (they were within-bounds before
    # Step 1.5), so the researcher can see the erratic signal that was detected.
    x_raw_display = x_raw.copy()
    y_raw_display = y_raw.copy()
    x_raw_display[blink] = np.nan
    y_raw_display[blink] = np.nan

    # Y limits from valid (non-blink, non-bad, non-velocity-outlier) samples
    valid_mask = ~bad & ~blink & ~vel_outlier
    vx = x_interp[valid_mask]
    vy = y_interp[valid_mask]
    margin_x = screen_width  * 0.05
    margin_y = screen_height * 0.05
    xlo = -margin_x if len(vx) == 0 else min(-margin_x, vx.min())
    xhi = screen_width  + margin_x if len(vx) == 0 else max(screen_width  + margin_x, vx.max())
    ylo = -margin_y if len(vy) == 0 else min(-margin_y, vy.min())
    yhi = screen_height + margin_y if len(vy) == 0 else max(screen_height + margin_y, vy.max())

    # Blink intervals in relative seconds
    blink_ivs = []
    if not blinks_df.empty and "tStart" in blinks_df.columns:
        blink_ivs = [
            ((ts - t0_ms) / 1000.0, (te - t0_ms) / 1000.0)
            for ts, te in zip(blinks_df["tStart"].values, blinks_df["tEnd"].values)
        ]

    # Velocity-outlier intervals in relative seconds
    _vel_df = velocity_outliers if velocity_outliers is not None else pd.DataFrame()
    vel_ivs = []
    if not _vel_df.empty and "tStart" in _vel_df.columns:
        vel_ivs = [
            ((ts - t0_ms) / 1000.0, (te - t0_ms) / 1000.0)
            for ts, te in zip(_vel_df["tStart"].values, _vel_df["tEnd"].values)
        ]

    # Tracking-loss intervals in relative seconds — distinct from blinks:
    # X / Y are NaN here, the segmented REMoDNaV simply skips these regions.
    _loss_df = tracking_loss if tracking_loss is not None else pd.DataFrame()
    loss_ivs = []
    if not _loss_df.empty and "tStart" in _loss_df.columns:
        loss_ivs = [
            ((ts - t0_ms) / 1000.0, (te - t0_ms) / 1000.0)
            for ts, te in zip(_loss_df["tStart"].values, _loss_df["tEnd"].values)
        ]

    event_markers = _build_event_markers(events_df)

    n_bad      = int(bad.sum())
    n_blink    = int(blink.sum())
    n_vel      = int(vel_outlier.sum())
    pct_bad    = 100 * n_bad / max(len(t_s), 1)
    n_blinks   = len(blink_ivs)
    n_vel_evts = len(vel_ivs)

    def _shade_and_events(axes_list, t_lo, t_hi, is_overview):
        """Add blink / velocity-outlier shading and event lines to all axes."""
        for t0b, t1b in blink_ivs:
            if t1b < t_lo or t0b > t_hi:
                continue
            for ax in axes_list:
                ax.axvspan(max(t0b, t_lo), min(t1b, t_hi),
                           color="#ffcccc", alpha=0.45, linewidth=0, zorder=0)

        # Lavender shading for velocity-outlier windows (distinguishable from
        # blink pink so the two artefact types are immediately separable).
        for t0v, t1v in vel_ivs:
            if t1v < t_lo or t0v > t_hi:
                continue
            for ax in axes_list:
                ax.axvspan(max(t0v, t_lo), min(t1v, t_hi),
                           color="#ddc8f5", alpha=0.55, linewidth=0, zorder=0)

        # Grey shading for tracking-loss windows (>max_blink_ms): X / Y are
        # NaN here and the segmented REMoDNaV skips these regions entirely.
        for t0l, t1l in loss_ivs:
            if t1l < t_lo or t0l > t_hi:
                continue
            for ax in axes_list:
                ax.axvspan(max(t0l, t_lo), min(t1l, t_hi),
                           color="#888888", alpha=0.30, linewidth=0, zorder=0)

        for t_ev, color, lw_ev, label in event_markers:
            if t_ev < t_lo or t_ev > t_hi:
                continue
            if is_overview and label == "go":
                continue
            ls = "--" if label in ("go", "nogo") else "-"
            for ax in axes_list:
                ax.axvline(t_ev, color=color, lw=lw_ev, ls=ls,
                           alpha=0.65, zorder=3)

    def _draw_page(t_lo, t_hi, is_overview=False):
        lw  = 0.12 if is_overview else 0.4
        ms  = 0.4  if is_overview else 1.4
        win = (t_s >= t_lo) & (t_s < t_hi)

        fig, axes = plt.subplots(
            4, 1, figsize=(18, 9), sharex=True,
            gridspec_kw={"hspace": 0.08,
                         "height_ratios": [1, 1, 1, 1]},
        )
        ax_xr, ax_yr, ax_xi, ax_yi = axes

        # ---- BEFORE rows (raw, with NaN gaps during blinks) ----
        for ax, sig, ylim, ylabel in [
            (ax_xr, x_raw_display, (xlo, xhi), "X  before (px)"),
            (ax_yr, y_raw_display, (ylo, yhi), "Y  before (px)"),
        ]:
            t_w = t_s[win]
            s_w = sig[win]
            ax.plot(t_w, s_w, lw=lw, color="#4C72B0", rasterized=True)
            ax.set_ylim(*ylim)
            ax.set_xlim(t_lo, t_hi)
            ax.set_ylabel(ylabel, fontsize=7, color="#333333")
            ax.tick_params(labelsize=6)
            ax.grid(axis="y", lw=0.25, alpha=0.3)

        # ---- AFTER rows (blink + velocity-outlier interpolated) ----
        for ax, sig_i, sig_r, ylim, ylabel in [
            (ax_xi, x_interp, x_raw, (xlo, xhi), "X  after interp (px)"),
            (ax_yi, y_interp, y_raw, (ylo, yhi), "Y  after interp (px)"),
        ]:
            mask_ok        = win & ~bad & ~blink & ~vel_outlier
            mask_bad       = win & bad  & ~blink
            mask_blink_win = win & blink & ~bad
            mask_blink_bad = win & blink & bad
            mask_vel_win   = win & vel_outlier & ~bad & ~blink

            # Valid gaze — NaN at excluded positions so matplotlib does not
            # draw diagonal lines across interpolated gaps.
            sig_ok = np.where(mask_ok, sig_i, np.nan)
            ax.plot(t_s[win], sig_ok[win],
                    lw=lw, color="#4C72B0", rasterized=True)

            # Blink-interpolated signal (green line).
            if mask_blink_win.any():
                sig_blink = np.where(mask_blink_win, sig_i, np.nan)
                ax.plot(t_s[win], sig_blink[win],
                        lw=lw, color="#2ca02c", rasterized=True, zorder=3)

            # Velocity-outlier-interpolated signal (violet line).
            # Drawn as a continuous line so the researcher can see what the
            # signal was replaced with, mirroring how blinks are rendered.
            if mask_vel_win.any():
                sig_vel = np.where(mask_vel_win, sig_i, np.nan)
                ax.plot(t_s[win], sig_vel[win],
                        lw=lw, color="#9b30d4", rasterized=True, zorder=3)

            # Out-of-bounds bad samples outside interpolated windows (orange).
            if mask_bad.any():
                ax.plot(t_s[mask_bad], sig_i[mask_bad],
                        ".", ms=ms, color="orange", rasterized=True, zorder=4)
            if mask_blink_bad.any():
                ax.plot(t_s[mask_blink_bad], sig_r[mask_blink_bad],
                        ".", ms=ms, color="orange", rasterized=True, zorder=4)

            ax.set_ylim(*ylim)
            ax.set_xlim(t_lo, t_hi)
            ax.set_ylabel(ylabel, fontsize=7, color="#333333")
            ax.tick_params(labelsize=6)
            ax.grid(axis="y", lw=0.25, alpha=0.3)

            # Annotate bad Y samples that fall outside the visible axis range.
            # bad_samples() correctly flags them, but their Y coordinates are
            # often ±thousands of pixels — invisible at normal plot scale.
            # A count annotation makes the Y panel truthful without distorting
            # the axis to show unreachable values.
            if ylabel.startswith("Y") and mask_bad.any():
                y_bad_win = sig_i[mask_bad]
                n_offaxis = int(((y_bad_win < ylim[0]) | (y_bad_win > ylim[1])).sum())
                if n_offaxis > 0:
                    ax.text(
                        0.005, 0.97,
                        f"▲ {n_offaxis} bad Y off-axis (not shown)",
                        transform=ax.transAxes, fontsize=5.5,
                        color="orange", va="top", ha="left",
                        bbox=dict(facecolor="white", alpha=0.75,
                                  pad=1, edgecolor="none"),
                    )

        _shade_and_events(axes.tolist(), t_lo, t_hi, is_overview)

        # Divider between before / after sections
        for ax in (ax_xr, ax_yr):
            ax.set_facecolor("#f7f7f7")
        for ax in (ax_xi, ax_yi):
            ax.set_facecolor("#f0fff0")

        axes[-1].set_xlabel("Time (s)", fontsize=8)
        return fig

    save_path.parent.mkdir(parents=True, exist_ok=True)
    t_start  = t_s.min()
    t_end    = t_s.max()
    duration = t_end - t_start
    n_pages  = max(1, int(np.ceil(duration / page_width_s)))

    # Legend handles
    valid_h  = plt.Line2D([0], [0], color="#4C72B0", lw=1.0,
                          label="valid gaze")
    interp_h = plt.Line2D([0], [0], color="#2ca02c", lw=1.0,
                          label="blink-interpolated")
    vel_h    = plt.Line2D([0], [0], color="#9b30d4", lw=1.0,
                          label="vel-outlier-interpolated (Step 1.5)")
    bad_h    = mpatches.Patch(color="orange",  alpha=0.8,
                              label="bad (out-of-bounds)")
    blink_h  = mpatches.Patch(color="#ffcccc", alpha=0.9,
                              label="blink window")
    vel_sh   = mpatches.Patch(color="#ddc8f5", alpha=0.9,
                              label="velocity-outlier window")
    go_h     = plt.Line2D([0], [0], color="#2ca02c", lw=0.8, ls="--",
                          label="go trial")
    nogo_h   = plt.Line2D([0], [0], color="#d62728", lw=0.8, ls="--",
                          label="nogo trial")
    probe_h  = plt.Line2D([0], [0], color="#9467bd", lw=1.2, ls="-",
                          label="probe")
    all_handles = [valid_h, interp_h, vel_h, bad_h, blink_h, vel_sh,
                   go_h, nogo_h, probe_h]

    with PdfPages(str(save_path)) as pdf:
        # ---- Page 0: full session overview ----
        fig = _draw_page(t_start, t_end, is_overview=True)
        axes = fig.get_axes()
        axes[0].set_title(
            f"{stem} — gaze timeseries  |  "
            f"blinks: {n_blinks} ({n_blink} samp)  |  "
            f"vel-outlier windows: {n_vel_evts} ({n_vel} samp)  |  "
            f"bad: {n_bad} ({pct_bad:.1f}%)  |  duration: {duration:.0f} s\n"
            f"Top grey = BEFORE blink interpolation  |  "
            f"Bottom = AFTER all interpolation  "
            f"(pink=blink, lavender=vel-outlier, orange=out-of-bounds bad)",
            fontsize=7, pad=4,
        )
        axes[0].legend(handles=all_handles, loc="upper right",
                       fontsize=6, ncol=5)
        fig.savefig(pdf, format="pdf", bbox_inches="tight")
        plt.close(fig)

        # ---- Pages 1…N: 60-second windows ----
        for page in range(n_pages):
            t_lo = t_start + page * page_width_s
            t_hi = min(t_lo + page_width_s, t_end)
            fig = _draw_page(t_lo, t_hi, is_overview=False)
            axes = fig.get_axes()
            axes[0].set_title(
                f"{stem}  [{t_lo:.0f}–{t_hi:.0f} s]  "
                f"(page {page + 1}/{n_pages})",
                fontsize=8,
            )
            axes[0].legend(handles=all_handles,
                           loc="upper right", fontsize=5, ncol=5,
                           framealpha=0.7)
            fig.savefig(pdf, format="pdf", bbox_inches="tight")
            plt.close(fig)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_preprocessing_qa(
    pp,
    calib_df: pd.DataFrame,
    calib_summary: dict,
    gaze_dir: Path,
    qa_dir: Path,
    screen_width: int = 1920,
    screen_height: int = 1080,
    stem: str = "",
    events_df: pd.DataFrame | None = None,
    display: bool = False,
    pypillo_blinks: pd.DataFrame | None = None,
    velocity_outliers: pd.DataFrame | None = None,
    tracking_loss: pd.DataFrame | None = None,
) -> None:
    """
    Generate all preprocessing QA plots for one subject / session / task.

    Parameters
    ----------
    pp : pyxations.PreProcessing
    calib_df : pd.DataFrame
    calib_summary : dict
    gaze_dir : Path   — session derivatives dir (contains remodnav_events/)
    qa_dir : Path     — output dir for QA files
    screen_width, screen_height : int
    stem : str        — BIDS file stem (sub-XX_ses-Y_task-Z)
    events_df : pd.DataFrame | None
        BIDS events TSV (onset, trial_type …).  When provided, trial and probe
        onsets are drawn as coloured vertical lines in the timeseries PDF.
    display : bool
    pypillo_blinks : pd.DataFrame | None
        Blink windows from detect_gaze_blinks_from_validity (tStart, tEnd,
        duration in ms).  Parameter name kept for backward compatibility
        with existing callers; the source is no longer pypillometry.
    velocity_outliers : pd.DataFrame | None
        Velocity-outlier windows from flag_velocity_outliers (tStart, tEnd).
    """
    qa_dir.mkdir(parents=True, exist_ok=True)

    samples_df   = pp.samples
    fixations_df = pp.fixations
    saccades_df  = pp.saccades

    # Use validity-based blinks (tStart/tEnd in ms) for the timeseries PDF.
    # pp.blinks contains REMoDNaV-detected blinks which are always empty
    # because we interpolated the gaze signal before REMoDNaV runs.
    timeseries_blinks = (
        pypillo_blinks
        if pypillo_blinks is not None and not pypillo_blinks.empty
        else pd.DataFrame(columns=["tStart", "tEnd", "duration"])
    )

    vel_outliers_df = (
        velocity_outliers
        if velocity_outliers is not None and not velocity_outliers.empty
        else pd.DataFrame(columns=["tStart", "tEnd", "duration"])
    )

    tracking_loss_df = (
        tracking_loss
        if tracking_loss is not None and not tracking_loss.empty
        else pd.DataFrame(columns=["tStart", "tEnd", "duration"])
    )

    # 1. REMoDNaV multipanel
    _plot_multipanel(fixations_df, saccades_df, gaze_dir)

    # 2a. Multi-page PDF gaze timeseries (scrollable, like pupil QA)
    _plot_gaze_timeseries_pdf(
        samples_df, timeseries_blinks,
        save_path         = qa_dir / f"{stem}_desc-gaze_timeseries.pdf",
        stem              = stem,
        events_df         = events_df,
        screen_width      = screen_width,
        screen_height     = screen_height,
        velocity_outliers = vel_outliers_df,
        tracking_loss     = tracking_loss_df,
    )

    # 2b. Blink before/after PDF
    if not timeseries_blinks.empty:
        _plot_blinks_qa_pdf(
            samples_df, timeseries_blinks,
            save_path     = qa_dir / f"{stem}_desc-blinks_qa.pdf",
            stem          = stem,
            screen_width  = screen_width,
            screen_height = screen_height,
        )

    # 3. Scanpaths for first N_SCANPATH_TRIALS trials
    _plot_representative_scanpaths(
        samples_df, fixations_df, saccades_df,
        screen_width, screen_height, qa_dir,
    )

    # 4. Calibration accuracy
    if not calib_df.empty:
        _plot_calibration(
            calib_df, calib_summary,
            qa_dir / f"{stem}_desc-calibration_accuracy.png",
        )

    # 5. Bad-sample quality overview per trial
    _plot_bad_samples(
        samples_df,
        qa_dir / f"{stem}_desc-bad_samples_per_trial.png",
    )
