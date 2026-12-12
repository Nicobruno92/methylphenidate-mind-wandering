"""
QA Visualizations for the Pupil Preprocessing Pipeline.

Produces per-session diagnostic plots using matplotlib.  All plots are
saved to:

    data/derivatives/sub-XX/ses-Y/pupil/qa/

Plots generated
---------------
timeseries  : multi-page PDF comparing the pupil signal BEFORE and AFTER
              blink interpolation in 60-second windows plus a full-session
              overview page (mirrors gaze _desc-gaze_timeseries.pdf).
blinks      : multi-page PDF showing individual blink events with ±300 ms
              context (raw trace left, preprocessed right).
preprocessed: pypillometry built-in pupil_plot_segments for the final signal.

Public API
----------
run_pupil_qa — entry point called from pupil_preprocessing.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*tight_layout.*")
warnings.filterwarnings("ignore", message=".*Tight layout.*")

import matplotlib
matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypillometry as pp


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_event_markers(events_df: pd.DataFrame | None) -> list[tuple]:
    """
    Convert events TSV to (t_s, color, lw, label) tuples for plotting.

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


def _get_blink_intervals_df(pd_obj: pp.PupilData, eye: str) -> pd.DataFrame:
    """
    Extract blink intervals from a PupilData object as a DataFrame in ms.

    pypillometry v2 stores blink intervals as **sample indices** (confirmed by
    how set_blinks uses bstart:bend as array slices).  This function converts
    them to milliseconds using ``pd_obj.fs`` so the rest of the QA plotting
    code can work in time units.

    Parameters
    ----------
    pd_obj : pp.PupilData
        PupilData after blink detection (and merge).
    eye : str
        ``"left"`` or ``"right"``.

    Returns
    -------
    pd.DataFrame
        Columns: tStart, tEnd, duration (all in ms).  Empty if no blinks.
    """
    intervals = pd_obj.get_blinks(eye, "pupil")
    if intervals is None or len(intervals) == 0:
        return pd.DataFrame(columns=["tStart", "tEnd", "duration"])

    # Convert sample indices to ms: t_ms = sample_idx * 1000 / fs
    sfreq   = float(pd_obj.fs)
    arr     = np.atleast_2d(np.asarray(intervals.intervals, dtype=np.float64))
    t_start = arr[:, 0] * 1000.0 / sfreq
    t_end   = arr[:, 1] * 1000.0 / sfreq
    return pd.DataFrame({
        "tStart":   t_start,
        "tEnd":     t_end,
        "duration": t_end - t_start,
    })


def _build_blink_mask(times_ms: np.ndarray, blinks_df: pd.DataFrame) -> np.ndarray:
    """
    Build a boolean blink mask from a blink interval DataFrame.

    Parameters
    ----------
    times_ms : np.ndarray
        Time vector in ms (must be sorted).
    blinks_df : pd.DataFrame
        DataFrame with tStart, tEnd columns (ms).

    Returns
    -------
    np.ndarray of bool, shape (n_samples,)
        True for samples inside any blink window.
    """
    mask = np.zeros(len(times_ms), dtype=bool)
    for _, row in blinks_df.iterrows():
        idx_s = int(np.searchsorted(times_ms, row["tStart"]))
        idx_e = int(np.searchsorted(times_ms, row["tEnd"], side="right"))
        mask[idx_s:idx_e] = True
    return mask


# ---------------------------------------------------------------------------
# Pupil timeseries PDF — before / after comparison
# ---------------------------------------------------------------------------

def _plot_pupil_timeseries_pdf(
    times_ms:            np.ndarray,
    raw_signal:          np.ndarray,
    preprocessed_signal: np.ndarray,
    blinks_df:           pd.DataFrame,
    save_path:           Path,
    stem:                str = "",
    events_df:           pd.DataFrame | None = None,
    page_width_s:        float = 60.0,
) -> None:
    """
    Multi-page PDF comparing raw and preprocessed pupil signal.

    Layout per page — 2 rows with shared x-axis:
      Row 1  BEFORE — raw pupil (zeros at blink positions replaced with NaN
                      so blinks appear as clean signal gaps rather than
                      confusing zero-value drops).
      Row 2  AFTER  — interpolated + low-pass filtered signal (green segments
                      mark the blink windows that were filled by pypillometry).

    Page 0 is a full-session overview at reduced line width.
    Pages 1…N are 60-second detail windows.

    Parameters
    ----------
    times_ms : np.ndarray
        Time vector in ms.
    raw_signal : np.ndarray
        Raw pupil diameter (zeros at blink positions, from d_raw).
    preprocessed_signal : np.ndarray
        Final preprocessed pupil (interpolated + filtered, from pd_obj).
    blinks_df : pd.DataFrame
        Blink intervals with tStart, tEnd (ms), from d_blinks after merge.
    save_path : Path
    stem : str
        BIDS stem for plot titles.
    events_df : pd.DataFrame | None
        BIDS events TSV for event marker overlay.
    page_width_s : float
        Duration shown per detail page (default 60 s).
    """
    from matplotlib.backends.backend_pdf import PdfPages

    t0_ms = times_ms[0]
    t_s   = (times_ms - t0_ms) / 1000.0

    blink_mask = _build_blink_mask(times_ms, blinks_df)

    # Replace zeros at blink positions with NaN → clean gaps in BEFORE row
    raw_display          = raw_signal.copy().astype(float)
    raw_display[blink_mask] = np.nan

    # Y limits from the preprocessed signal; add half a std as margin
    pre_std = float(np.nanstd(preprocessed_signal)) or 1.0
    ylo = float(np.nanmin(preprocessed_signal)) - 0.5 * pre_std
    yhi = float(np.nanmax(preprocessed_signal)) + 0.5 * pre_std

    # Blink intervals in relative seconds (for axvspan shading)
    blink_ivs: list[tuple[float, float]] = []
    if not blinks_df.empty:
        blink_ivs = [
            ((row["tStart"] - t0_ms) / 1000.0, (row["tEnd"] - t0_ms) / 1000.0)
            for _, row in blinks_df.iterrows()
        ]

    event_markers = _build_event_markers(events_df)
    n_blinks      = len(blinks_df)
    n_blink_samps = int(blink_mask.sum())
    pct_blink     = 100 * n_blink_samps / max(len(times_ms), 1)

    def _shade_and_events(
        axes_list:   list,
        t_lo:        float,
        t_hi:        float,
        is_overview: bool,
    ) -> None:
        """Add blink-window shading and event vertical lines to all axes."""
        for t0b, t1b in blink_ivs:
            if t1b < t_lo or t0b > t_hi:
                continue
            for ax in axes_list:
                ax.axvspan(
                    max(t0b, t_lo), min(t1b, t_hi),
                    color="#ffcccc", alpha=0.45, linewidth=0, zorder=0,
                )
        for t_ev, color, lw_ev, label in event_markers:
            if t_ev < t_lo or t_ev > t_hi:
                continue
            # Skip dense go-trial lines in the overview to avoid clutter
            if is_overview and label == "go":
                continue
            ls = "--" if label in ("go", "nogo") else "-"
            for ax in axes_list:
                ax.axvline(t_ev, color=color, lw=lw_ev, ls=ls, alpha=0.65, zorder=3)

    def _draw_page(t_lo: float, t_hi: float, is_overview: bool = False) -> plt.Figure:
        lw  = 0.15 if is_overview else 0.5
        win = (t_s >= t_lo) & (t_s < t_hi)

        fig, (ax_raw, ax_pre) = plt.subplots(
            2, 1, figsize=(18, 6), sharex=True,
            gridspec_kw={"hspace": 0.12},
        )

        # BEFORE row — raw signal, NaN at blinks → gaps
        ax_raw.plot(
            t_s[win], raw_display[win],
            lw=lw, color="#4C72B0", rasterized=True,
        )
        ax_raw.set_ylim(ylo, yhi)
        ax_raw.set_xlim(t_lo, t_hi)
        ax_raw.set_ylabel("Pupil (px)\nbefore interp", fontsize=7, color="#333333")
        ax_raw.tick_params(labelsize=6)
        ax_raw.grid(axis="y", lw=0.25, alpha=0.3)
        ax_raw.set_facecolor("#f7f7f7")

        # AFTER row — valid samples in blue, interpolated windows in green
        sig_ok = np.where(win & ~blink_mask, preprocessed_signal, np.nan)
        ax_pre.plot(t_s[win], sig_ok[win], lw=lw, color="#4C72B0", rasterized=True)

        blink_in_win = win & blink_mask
        if blink_in_win.any():
            sig_blink = np.where(blink_in_win, preprocessed_signal, np.nan)
            ax_pre.plot(
                t_s[win], sig_blink[win],
                lw=lw, color="#2ca02c", rasterized=True, zorder=3,
            )

        ax_pre.set_ylim(ylo, yhi)
        ax_pre.set_xlim(t_lo, t_hi)
        ax_pre.set_ylabel(
            "Pupil (px)\nafter interp + filter", fontsize=7, color="#333333"
        )
        ax_pre.set_xlabel("Time (s)", fontsize=8)
        ax_pre.tick_params(labelsize=6)
        ax_pre.grid(axis="y", lw=0.25, alpha=0.3)
        ax_pre.set_facecolor("#f0fff0")

        _shade_and_events([ax_raw, ax_pre], t_lo, t_hi, is_overview)
        return fig

    # Legend handles — same colour code as gaze qa_plots
    valid_h  = plt.Line2D([0], [0], color="#4C72B0", lw=1.0, label="valid pupil")
    interp_h = plt.Line2D([0], [0], color="#2ca02c", lw=1.0, label="interpolated blink window")
    blink_h  = mpatches.Patch(color="#ffcccc", alpha=0.9, label="blink window")
    go_h     = plt.Line2D([0], [0], color="#2ca02c", lw=0.8, ls="--", label="go trial")
    nogo_h   = plt.Line2D([0], [0], color="#d62728", lw=0.8, ls="--", label="nogo trial")
    probe_h  = plt.Line2D([0], [0], color="#9467bd", lw=1.2, ls="-",  label="probe")

    t_start  = float(t_s.min())
    t_end    = float(t_s.max())
    duration = t_end - t_start
    n_pages  = max(1, int(np.ceil(duration / page_width_s)))

    save_path.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(str(save_path)) as pdf:
        # Page 0: full-session overview
        fig  = _draw_page(t_start, t_end, is_overview=True)
        axes = fig.get_axes()
        axes[0].set_title(
            f"{stem} — pupil timeseries  |  "
            f"blinks: {n_blinks}  |  blink samples: {n_blink_samps} ({pct_blink:.1f}%)  |  "
            f"duration: {duration:.0f} s\n"
            f"Grey rows = BEFORE interpolation (gaps = tracking lost)  |  "
            f"Green rows = AFTER interpolation (green = blink window filled)",
            fontsize=7, pad=4,
        )
        axes[0].legend(
            handles=[valid_h, interp_h, blink_h, go_h, nogo_h, probe_h],
            loc="upper right", fontsize=6, ncol=3,
        )
        fig.savefig(pdf, format="pdf", bbox_inches="tight")
        plt.close(fig)

        # Pages 1…N: 60-second detail windows
        for page in range(n_pages):
            t_lo = t_start + page * page_width_s
            t_hi = min(t_lo + page_width_s, t_end)
            fig  = _draw_page(t_lo, t_hi, is_overview=False)
            axes = fig.get_axes()
            axes[0].set_title(
                f"{stem}  [{t_lo:.0f}–{t_hi:.0f} s]  (page {page + 1}/{n_pages})",
                fontsize=8,
            )
            axes[0].legend(
                handles=[valid_h, interp_h, blink_h, go_h, nogo_h, probe_h],
                loc="upper right", fontsize=5, ncol=3, framealpha=0.7,
            )
            fig.savefig(pdf, format="pdf", bbox_inches="tight")
            plt.close(fig)


# ---------------------------------------------------------------------------
# Blink events PDF — per-blink context
# ---------------------------------------------------------------------------

def _plot_blink_events_pdf(
    times_ms:            np.ndarray,
    raw_signal:          np.ndarray,
    preprocessed_signal: np.ndarray,
    blinks_df:           pd.DataFrame,
    save_path:           Path,
    stem:                str = "",
    context_ms:          float = 300.0,
    n_per_page:          int = 6,
) -> None:
    """
    Multi-page PDF showing context around each detected blink event.

    Two columns per blink row: raw pupil (left) and preprocessed (right).
    The red-shaded region marks the detected blink window.  In the
    preprocessed column, the interpolated segment is drawn in green.

    Parameters
    ----------
    times_ms : np.ndarray
    raw_signal : np.ndarray
        Raw pupil diameter (zeros at blink positions).
    preprocessed_signal : np.ndarray
    blinks_df : pd.DataFrame
        Must have tStart, tEnd columns (ms).
    save_path : Path
    stem : str
    context_ms : float
        Context shown before and after each blink window (default 300 ms).
    n_per_page : int
        Blink events per page (default 6).
    """
    from matplotlib.backends.backend_pdf import PdfPages

    if blinks_df.empty:
        return

    blink_mask = _build_blink_mask(times_ms, blinks_df)

    # Replace zeros at blinks with NaN for clean raw display
    raw_display          = raw_signal.copy().astype(float)
    raw_display[blink_mask] = np.nan

    # Y limits from preprocessed signal
    pre_std = float(np.nanstd(preprocessed_signal)) or 1.0
    ylo = float(np.nanmin(preprocessed_signal)) - 0.5 * pre_std
    yhi = float(np.nanmax(preprocessed_signal)) + 0.5 * pre_std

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
                f"{stem} — blink events  "
                f"(page {page + 1}/{n_pages}, total: {n_blinks})",
                fontsize=9, y=1.01,
            )

            for row in range(rows):
                bk_idx   = page * n_per_page + row
                bk       = blinks_df.iloc[bk_idx]
                t_win_lo = bk["tStart"] - context_ms
                t_win_hi = bk["tEnd"]   + context_ms

                win  = (times_ms >= t_win_lo) & (times_ms <= t_win_hi)
                t_w  = times_ms[win]
                bk_w = blink_mask[win]

                for col, (sig, is_preprocessed) in enumerate([
                    (raw_display[win],          False),
                    (preprocessed_signal[win],  True),
                ]):
                    ax = axes[row, col]

                    if is_preprocessed:
                        # Valid gaze in blue
                        ax.plot(t_w[~bk_w], sig[~bk_w],
                                lw=0.6, color="#4C72B0", zorder=2)
                        # Interpolated window in green
                        if bk_w.any():
                            ax.plot(t_w[bk_w], sig[bk_w],
                                    lw=0.6, color="#2ca02c", zorder=3)
                    else:
                        # Raw trace (NaN at blinks → gap)
                        ax.plot(t_w, sig, lw=0.6, color="#4C72B0", zorder=2)

                    # Blink window shading and boundary lines
                    ax.axvspan(bk["tStart"], bk["tEnd"],
                               color="red", alpha=0.2, linewidth=0, zorder=1)
                    ax.axvline(bk["tStart"], color="red", lw=0.8, ls="--", zorder=4)
                    ax.axvline(bk["tEnd"],   color="red", lw=0.8, ls="--", zorder=4)
                    ax.set_ylim(ylo, yhi)
                    ax.set_xlim(t_win_lo, t_win_hi)
                    ax.set_ylabel(
                        "raw (px)" if not is_preprocessed else "preprocessed (px)",
                        fontsize=7,
                    )
                    ax.set_xlabel("t (ms)", fontsize=7)
                    ax.tick_params(labelsize=6)
                    ax.set_title(
                        f"blink {bk_idx + 1}  dur={bk['duration']:.0f} ms  "
                        f"[{bk['tStart']:.0f}–{bk['tEnd']:.0f} ms]",
                        fontsize=7, pad=2,
                    )

            fig.savefig(pdf, format="pdf", bbox_inches="tight")
            plt.close(fig)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_pupil_qa(
    d_raw:        pp.PupilData,
    d_blinks:     pp.PupilData,
    pd_obj:       pp.PupilData,
    selected_eye: str,
    qa_dir:       Path,
    stem:         str = "",
    events_df:    pd.DataFrame | None = None,
) -> None:
    """
    Generate all preprocessing QA plots for one pupil recording.

    Parameters
    ----------
    d_raw : pp.PupilData
        Copy taken before any preprocessing (raw signal, zeros at blinks).
    d_blinks : pp.PupilData
        Copy taken after blink detection and merge, before interpolation.
        Provides blink intervals via ``get_blinks()``.
    pd_obj : pp.PupilData
        Final preprocessed PupilData (blink-interpolated + low-pass filtered).
    selected_eye : str
        ``"left"`` or ``"right"``.
    qa_dir : Path
        Output directory for QA files.
    stem : str
        BIDS file stem, e.g. ``"sub-09_ses-b_task-sartvisual"``.
    events_df : pd.DataFrame | None
        BIDS events TSV (onset, trial_type …) for event marker overlay.
    """
    qa_dir.mkdir(parents=True, exist_ok=True)

    times_ms            = np.asarray(pd_obj.tx, dtype=np.float64)
    raw_signal          = np.asarray(d_raw.data[selected_eye, "pupil"], dtype=np.float64)
    preprocessed_signal = np.asarray(pd_obj.data[selected_eye, "pupil"], dtype=np.float64)
    blinks_df           = _get_blink_intervals_df(d_blinks, selected_eye)

    # 1. Multi-page before/after timeseries (mirrors gaze _desc-gaze_timeseries.pdf)
    _plot_pupil_timeseries_pdf(
        times_ms, raw_signal, preprocessed_signal, blinks_df,
        save_path = qa_dir / f"{stem}_desc-pupil_timeseries.pdf",
        stem      = stem,
        events_df = events_df,
    )

    # 2. Individual blink events with ±300 ms context
    if not blinks_df.empty:
        _plot_blink_events_pdf(
            times_ms, raw_signal, preprocessed_signal, blinks_df,
            save_path = qa_dir / f"{stem}_desc-blinks_qa.pdf",
            stem      = stem,
        )

    # 3. pypillometry built-in segment overview for the final preprocessed signal
    pd_obj.plot.pupil_plot_segments(
        pdf_file=str(qa_dir / f"{stem}_desc-preprocessed_pupil.pdf")
    )
