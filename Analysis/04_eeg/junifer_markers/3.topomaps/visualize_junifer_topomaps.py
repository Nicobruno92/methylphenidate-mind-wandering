#!/usr/bin/env python3
"""
Visualize topographic maps of Junifer EEG markers by condition.

For each marker extracted by the Junifer pipeline, generates publication-quality
topomap figures showing the spatial scalp distribution grouped by:

  1. Treatment (top section):
       Methylphenidate mean | Placebo mean | MPH − Placebo difference

  2. Mental states (bottom sections):
       Row A — condition means: on-task | about-task | distracted | deliberate | spontaneous | blank
       Row B — differences vs on-task: (ref) | diff | diff | diff | diff | diff

Three figures are generated per marker × epoch_type:
  - combined  (sartvisual + sartauditiva pooled)
  - sartvisual only
  - sartauditiva only

Pipeline
--------
1. Glob all per-probe CSV files from data/features sub-*/ses-*/eeg/junifer_aggregated/
2. Merge treatment assignment from data/processed/valid_probe_data.csv
3. Two-level averaging: probes → subject mean → group mean per channel
4. Plot three-row topomap figures and save PNG + SVG

Usage
-----
    conda activate eeg
    python visualize_junifer_topomaps.py
    python visualize_junifer_topomaps.py --config config.yaml
    python visualize_junifer_topomaps.py --epoch-type evoked --marker power_alpha
"""

# =============================================================================
# IMPORTS
# =============================================================================

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import yaml
from mpl_toolkits.axes_grid1 import make_axes_locatable


# =============================================================================
# CONFIGURATION
# =============================================================================

DEFAULT_CONFIG = Path(__file__).parent / "config.yaml"

# Metadata columns present in every per-probe CSV (not markers)
METADATA_COLS = {
    "subject", "session", "task", "probe_number", "label", "n_epochs",
    "channel", "ontask_label", "content", "confidence_level", "depth_level",
}


# =============================================================================
# HELPERS
# =============================================================================

def get_project_root() -> Path:
    """Resolve project root via git CLI (does not require the gitpython package)."""
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True, text=True, check=True,
    )
    return Path(result.stdout.strip())


def load_config(config_path: Path) -> Dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# =============================================================================
# DATA LOADING
# =============================================================================

def load_treatment_map(project_root: Path, cfg: Dict) -> Dict[Tuple[str, str], str]:
    """
    Build treatment assignment lookup from Unblinding.csv.

    The file has one row per subject with columns (ID, A, B), where A and B are
    the session labels and values are "Metilfenidato" or "Placebo" (Spanish).
    This function reshapes to long format and translates to English labels.

    Parameters
    ----------
    project_root : Path
    cfg : Dict

    Returns
    -------
    Dict[Tuple[str, str], str]
        Maps (subject_str, session_str) → "Methylphenidate" | "Placebo"
        subject_str is zero-padded to two digits, e.g. "03".
    """
    _SPANISH_TO_ENGLISH = {"Metilfenidato": "Methylphenidate", "Placebo": "Placebo"}

    path = project_root / cfg["project"]["unblinding_file"]
    df = pd.read_csv(path)

    # Reshape: ID, A, B → ID, session, treatment
    long = df.melt(id_vars="ID", var_name="session", value_name="treatment")
    long = long.dropna(subset=["treatment"])
    long["session"] = long["session"].str.lower()  # "A" → "a", "B" → "b"

    result = {}
    for _, row in long.iterrows():
        subj = f"{int(row['ID']):02d}"
        treatment_en = _SPANISH_TO_ENGLISH.get(str(row["treatment"]).strip())
        if treatment_en is not None:
            result[(subj, str(row["session"]))] = treatment_en

    return result


def load_all_probe_data(
    project_root: Path,
    cfg: Dict,
    epoch_type: str,
    tasks: Optional[List[str]],
) -> pd.DataFrame:
    """
    Load and concatenate all per-probe CSV files for one epoch type.

    Each CSV has one row per channel per probe. Metadata columns + marker
    columns (named {marker}_{agg_method}) are preserved as-is.

    Parameters
    ----------
    project_root : Path
    cfg : Dict
    epoch_type : str
        "evoked", "state", or "sleep"
    tasks : Optional[List[str]]
        Task filter (None = all tasks).

    Returns
    -------
    pd.DataFrame
        Concatenated probe data; empty DataFrame if no files found.
    """
    features_root = project_root / cfg["project"]["features_root"]
    pattern = f"sub-*/ses-*/eeg/junifer_aggregated/*_{epoch_type}.csv"

    csv_files = sorted(features_root.glob(pattern))
    assert csv_files, (
        f"No CSV files found for epoch_type='{epoch_type}' under {features_root}. "
        f"Run the 2.aggregate_probes pipeline first."
    )

    dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        if tasks is not None and "task" in df.columns:
            if df["task"].iloc[0] not in tasks:
                continue
        dfs.append(df)

    if not dfs:
        return pd.DataFrame()

    return pd.concat(dfs, ignore_index=True)


def detect_marker_columns(df: pd.DataFrame, agg_method: str) -> List[str]:
    """
    Detect marker columns by their aggregation method suffix.

    Excludes all known metadata columns; returns only columns ending with
    _{agg_method} (e.g., _trimmean).

    Parameters
    ----------
    df : pd.DataFrame
    agg_method : str
        Suffix string, e.g. "trimmean"

    Returns
    -------
    List[str]
    """
    suffix = f"_{agg_method}"
    return [
        c for c in df.columns
        if c not in METADATA_COLS and c.endswith(suffix)
    ]


def strip_agg_suffix(col: str, agg_method: str) -> str:
    """Remove the aggregation method suffix from a column name."""
    suffix = f"_{agg_method}"
    return col[: -len(suffix)] if col.endswith(suffix) else col


# =============================================================================
# CONDITION AVERAGING
# =============================================================================

def compute_group_means(
    df: pd.DataFrame,
    group_col: str,
    marker_col: str,
    conditions: List[str],
    channels: List[str],
    min_probes: int,
) -> Dict[str, np.ndarray]:
    """
    Compute group-level mean per channel via two-level averaging.

    Level 1: average across probes within each (subject, session, condition, channel).
    Level 2: average the subject-level means across subjects.

    Using two levels removes the confound of subjects with many probes
    dominating the group average.

    Parameters
    ----------
    df : pd.DataFrame
    group_col : str
        Column to stratify by ("treatment" or "label").
    marker_col : str
        Marker column to average.
    conditions : List[str]
        Condition labels to compute (e.g., ["Methylphenidate", "Placebo"]).
    channels : List[str]
        Ordered list of channel names for the output arrays.
    min_probes : int
        Minimum probes per (subject, session, condition, channel) to include.

    Returns
    -------
    Dict[str, np.ndarray]
        condition → 1-D array of length len(channels), NaN where no data.
    """
    if marker_col not in df.columns:
        return {}

    result = {}

    for cond in conditions:
        subset = df[df[group_col] == cond][["subject", "session", "channel", marker_col]]
        if subset.empty:
            continue

        # Level 1: per-subject mean across probes
        subj_means = (
            subset.groupby(["subject", "session", "channel"])[marker_col]
            .agg(n="count", mean="mean")
            .reset_index()
        )
        # Keep only subject-sessions with enough probes for this condition
        subj_means = subj_means[subj_means["n"] >= min_probes]

        if subj_means.empty:
            continue

        # Level 2: grand mean per channel
        grand = subj_means.groupby("channel")["mean"].mean()

        # Align to ordered channel list (NaN for missing channels)
        result[cond] = grand.reindex(channels).values

    return result


# =============================================================================
# MNE SETUP
# =============================================================================

def create_mne_info(channels: List[str], montage_path: Path) -> mne.Info:
    """
    Create MNE Info with BC-32 custom montage.

    Parameters
    ----------
    channels : List[str]
        EEG channel names present in the data.
    montage_path : Path
        Path to BC-32.bvef file.

    Returns
    -------
    mne.Info
    """
    montage = mne.channels.read_custom_montage(str(montage_path), coord_frame="head")
    info = mne.create_info(ch_names=list(channels), sfreq=256.0, ch_types="eeg")
    info.set_montage(montage, on_missing="ignore", verbose=False)
    return info


# =============================================================================
# TOPOMAP UTILITIES
# =============================================================================

def plot_single_topomap(
    ax: plt.Axes,
    values: Optional[np.ndarray],
    info: mne.Info,
    channels: List[str],
    title: str,
    vlim: Tuple[float, float],
    cmap: str,
    contours: int,
    sensors: bool = True,
) -> Optional[plt.cm.ScalarMappable]:
    """
    Plot one topomap onto an existing axes.

    Parameters
    ----------
    ax : plt.Axes
    values : Optional[np.ndarray]
        Per-channel values aligned to `channels`. None → blank panel.
    info : mne.Info
    channels : List[str]
        Channel names corresponding to `values`.
    title : str
    vlim : Tuple[float, float]
    cmap : str
    contours : int
    sensors : bool
        Whether MNE draws its own dot at every EEG channel position. Set
        False when the caller overlays its own ROI-only markers on top
        (e.g. signal-combined plots), so non-ROI channels stay unmarked.

    Returns
    -------
    Optional[ScalarMappable]
        The image from plot_topomap (for colorbar), or None if skipped.
    """
    ax.set_title(title, fontsize=8.5, pad=3)

    if values is None or not np.any(np.isfinite(values)):
        ax.axis("off")
        return None

    # Keep only channels that exist in both info and data, with finite values
    valid_ch = [
        ch for ch, val in zip(channels, values)
        if ch in info.ch_names and np.isfinite(val)
    ]

    if len(valid_ch) < 4:
        ax.axis("off")
        return None

    # Build arrays aligned to the info channels that are valid
    picks = mne.pick_channels(info.ch_names, include=valid_ch)
    info_sub = mne.pick_info(info, picks, copy=True)

    ch_to_val = dict(zip(channels, values))
    plot_vals = np.array([ch_to_val[ch] for ch in info_sub.ch_names])

    im, _ = mne.viz.plot_topomap(
        plot_vals,
        info_sub,
        axes=ax,
        show=False,
        cmap=cmap,
        vlim=vlim,
        contours=contours,
        sensors=sensors,
        extrapolate="head",
        image_interp="cubic",
        res=128,
        sphere="auto",
        outlines="head",
        border="mean",
        ch_type="eeg",
    )
    return im


def compute_vlim(
    arrays: List[Optional[np.ndarray]],
    symmetric: bool = False,
    percentile: float = 5.0,
) -> Tuple[float, float]:
    """
    Compute robust color limits across multiple value arrays.

    Parameters
    ----------
    arrays : List[Optional[np.ndarray]]
    symmetric : bool
        Force vmin = -vmax.
    percentile : float
        Tail percentile to clip (e.g., 5 → 5th–95th percentile range).

    Returns
    -------
    Tuple[float, float]
    """
    all_vals = np.concatenate([
        a[np.isfinite(a)] for a in arrays
        if a is not None and np.any(np.isfinite(a))
    ])

    if len(all_vals) == 0:
        return (-1.0, 1.0)

    vmin = float(np.percentile(all_vals, percentile))
    vmax = float(np.percentile(all_vals, 100.0 - percentile))

    if symmetric or vmin * vmax > 0:
        # Also symmetrise when both limits have the same sign
        # (happens with diff maps that are uniformly positive/negative)
        pass

    if symmetric:
        abs_max = max(abs(vmin), abs(vmax))
        vmin, vmax = -abs_max, abs_max

    # Avoid degenerate colorscale
    if vmin == vmax:
        vmin, vmax = vmin - 1.0, vmax + 1.0

    return vmin, vmax


def add_colorbar(
    fig: plt.Figure,
    ax: plt.Axes,
    im: plt.cm.ScalarMappable,
    label: str = "",
) -> None:
    """Append a thin colorbar to the right of a given axes."""
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = fig.colorbar(im, cax=cax)
    if label:
        cbar.set_label(label, fontsize=7)
    cbar.ax.tick_params(labelsize=6)


# =============================================================================
# FIGURE CONSTRUCTION
# =============================================================================

def create_topomap_figure(
    treatment_means: Dict[str, np.ndarray],
    state_means: Dict[str, np.ndarray],
    channels: List[str],
    info: mne.Info,
    marker_name: str,
    epoch_type: str,
    task_label: str,
    cfg: Dict,
) -> plt.Figure:
    """
    Build the three-row topomap figure for one marker × task combination.

    Layout
    ------
    Row 0 — Treatment:
        [Methylphenidate] [Placebo] [MPH − Placebo]  (+ 3 empty panels)

    Row 1 — Mental state means:
        [on-task] [about-task] [distracted] [deliberate] [spontaneous] [blank]

    Row 2 — Mental state differences vs on-task:
        [on-task (ref)] [diff] [diff] [diff] [diff] [diff]

    Parameters
    ----------
    treatment_means : Dict[str, np.ndarray]
        "Methylphenidate" and "Placebo" → per-channel arrays.
    state_means : Dict[str, np.ndarray]
        mental_state → per-channel arrays.
    channels : List[str]
    info : mne.Info
    marker_name : str
    epoch_type : str
    task_label : str
    cfg : Dict

    Returns
    -------
    plt.Figure
    """
    mental_states = cfg["mental_states"]
    ref_state = cfg["reference_state"]
    n_states = len(mental_states)
    topomap_size = cfg["figure"]["topomap_size"]
    contours = cfg["figure"]["contours"]
    cmap_abs = cfg["figure"]["colormap"]
    cmap_diff = cfg["figure"]["colormap_diff"]

    # ── Derived condition arrays ──────────────────────────────────────────────
    mph = treatment_means.get("Methylphenidate")
    pla = treatment_means.get("Placebo")
    treat_diff = (mph - pla) if (mph is not None and pla is not None) else None

    ref_vals = state_means.get(ref_state)
    state_diffs = {
        s: (state_means[s] - ref_vals)
        for s in mental_states
        if s != ref_state
        and state_means.get(s) is not None
        and ref_vals is not None
    }

    # ── Color limits ─────────────────────────────────────────────────────────
    treat_abs_vlim = compute_vlim([mph, pla])
    treat_diff_vlim = compute_vlim([treat_diff], symmetric=True)
    state_abs_vlim = compute_vlim([state_means.get(s) for s in mental_states])
    state_diff_vlim = compute_vlim(list(state_diffs.values()), symmetric=True)

    # ── Figure layout ─────────────────────────────────────────────────────────
    # Row heights: treatment row slightly taller for visual separation
    n_rows = 3
    n_cols = n_states  # 6 columns (one per mental state)

    fig_w = topomap_size * n_cols + 1.0
    fig_h = topomap_size * n_rows + 2.0

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(fig_w, fig_h),
        gridspec_kw={"hspace": 0.7, "wspace": 0.05},
    )

    fig.suptitle(
        f"{marker_name}   |   {epoch_type}   |   {task_label}",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )

    # Section labels on the left margin (using fig.text in axes-fraction coords)
    fig.text(0.01, 0.82, "Treatment", va="center", ha="left",
             fontsize=9, fontweight="bold", rotation=90, color="#444444")
    fig.text(0.01, 0.49, "Mental\nstate\nmean", va="center", ha="left",
             fontsize=9, fontweight="bold", rotation=90, color="#444444")
    fig.text(0.01, 0.17, "vs on-task\n(diff)", va="center", ha="left",
             fontsize=9, fontweight="bold", rotation=90, color="#444444")

    # ── Row 0: Treatment ─────────────────────────────────────────────────────
    treat_panels = [
        ("Methylphenidate", mph, treat_abs_vlim, cmap_abs),
        ("Placebo", pla, treat_abs_vlim, cmap_abs),
        ("MPH − Placebo", treat_diff, treat_diff_vlim, cmap_diff),
    ]

    last_im_treat_abs = None
    last_im_treat_diff = None

    for col_i in range(n_cols):
        ax = axes[0, col_i]
        if col_i < len(treat_panels):
            title, vals, vlim, cmap = treat_panels[col_i]
            im = plot_single_topomap(ax, vals, info, channels, title, vlim, cmap, contours)
            if col_i < 2 and im is not None:
                last_im_treat_abs = im
            elif col_i == 2 and im is not None:
                last_im_treat_diff = im
        else:
            ax.axis("off")

    # Colorbars for treatment row (attached to col 1 and col 2)
    if last_im_treat_abs is not None:
        add_colorbar(fig, axes[0, 1], last_im_treat_abs)
    if last_im_treat_diff is not None:
        add_colorbar(fig, axes[0, 2], last_im_treat_diff, label="Δ")

    # ── Row 1: State means ────────────────────────────────────────────────────
    last_im_state = None

    for col_i, state in enumerate(mental_states):
        ax = axes[1, col_i]
        vals = state_means.get(state)
        title = state.replace("-", "\n")
        im = plot_single_topomap(ax, vals, info, channels, title,
                                 state_abs_vlim, cmap_abs, contours)
        if im is not None:
            last_im_state = im

        # Colour the title of the reference state to visually identify it
        color = "#2ca02c" if state == ref_state else "black"
        ax.set_title(title, fontsize=8.5, pad=3, color=color)

    if last_im_state is not None:
        add_colorbar(fig, axes[1, -1], last_im_state)

    # ── Row 2: State diffs vs reference ──────────────────────────────────────
    last_im_diff = None

    for col_i, state in enumerate(mental_states):
        ax = axes[2, col_i]

        if state == ref_state:
            # Show reference mean again so the row is self-explanatory
            vals = state_means.get(ref_state)
            title = f"{ref_state}\n(ref)"
            im = plot_single_topomap(ax, vals, info, channels, title,
                                     state_abs_vlim, cmap_abs, contours)
            ax.set_title(title, fontsize=8.5, pad=3, color="#2ca02c")
        else:
            diff_vals = state_diffs.get(state)
            title = f"{state}\n− {ref_state}"
            im = plot_single_topomap(ax, diff_vals, info, channels, title,
                                     state_diff_vlim, cmap_diff, contours)
            if im is not None:
                last_im_diff = im

    if last_im_diff is not None:
        add_colorbar(fig, axes[2, -1], last_im_diff, label="Δ")

    return fig


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def run_pipeline(cfg: Dict, project_root: Path, args: argparse.Namespace) -> None:
    """
    Main pipeline: load data → compute means → generate and save figures.

    Parameters
    ----------
    cfg : Dict
    project_root : Path
    args : argparse.Namespace
        CLI arguments (may override epoch_type and marker filters).
    """
    results_root = project_root / cfg["project"]["results_root"]
    montage_path = project_root / cfg["project"]["montage_file"]
    agg_method = cfg["aggregation_method"]
    min_probes = cfg["min_probes_per_condition"]
    mental_states = cfg["mental_states"]
    output_formats = cfg["figure"]["formats"]

    assert montage_path.exists(), f"Montage file not found: {montage_path}"

    # Treatment lookup: (subject_str, session_str) → "Methylphenidate" | "Placebo"
    treatment_map = load_treatment_map(project_root, cfg)

    # Determine epoch types to process
    epoch_types = [args.epoch_type] if args.epoch_type else cfg["epoch_types"]

    # Task combinations
    task_combinations: Dict[str, Optional[List[str]]] = cfg["task_combinations"]

    for epoch_type in epoch_types:
        print(f"\n{'='*70}")
        print(f"Epoch type: {epoch_type}")
        print(f"{'='*70}")

        # Load all data for this epoch type
        all_data = load_all_probe_data(project_root, cfg, epoch_type, tasks=None)

        if all_data.empty:
            print(f"  [SKIP] No data found for epoch_type={epoch_type}")
            continue

        # Add treatment column
        # subject is stored as int in CSVs (e.g. 3); treatment map keys use
        # zero-padded strings (e.g. "03") — format accordingly.
        all_data["treatment"] = all_data.apply(
            lambda row: treatment_map.get(
                (f"{int(row['subject']):02d}", str(row["session"]))
            ),
            axis=1,
        )

        # Detect available markers
        all_marker_cols = detect_marker_columns(all_data, agg_method)
        if not all_marker_cols:
            print(f"  [SKIP] No marker columns found (agg_method='{agg_method}')")
            continue

        # Optional marker filter from CLI
        if args.marker:
            all_marker_cols = [c for c in all_marker_cols if args.marker in c]
            assert all_marker_cols, (
                f"No marker columns matching --marker '{args.marker}' found. "
                f"Available: {detect_marker_columns(all_data, agg_method)}"
            )

        channels = sorted(all_data["channel"].dropna().unique())
        info = create_mne_info(channels, montage_path)

        print(f"  Markers: {len(all_marker_cols)}")
        print(f"  Channels: {len(channels)}")
        print(f"  Probes (total rows/nchans): {len(all_data)}")

        # ── Loop over task combinations ───────────────────────────────────────
        for task_label, task_filter in task_combinations.items():
            print(f"\n  Task: {task_label}")

            if task_filter is None:
                df = all_data
            else:
                df = all_data[all_data["task"].isin(task_filter)]

            if df.empty:
                print(f"    [SKIP] No data after task filter")
                continue

            out_dir = results_root / task_label / epoch_type
            out_dir.mkdir(parents=True, exist_ok=True)

            # ── Loop over markers ─────────────────────────────────────────────
            for marker_col in all_marker_cols:
                marker_name = strip_agg_suffix(marker_col, agg_method)

                print(f"    Marker: {marker_name}", end="  ", flush=True)

                # Treatment means
                treatment_means = compute_group_means(
                    df=df,
                    group_col="treatment",
                    marker_col=marker_col,
                    conditions=["Methylphenidate", "Placebo"],
                    channels=channels,
                    min_probes=min_probes,
                )

                # Mental state means
                # "label" is binary (onTask/offTask); full mental state is in "content"
                state_means = compute_group_means(
                    df=df,
                    group_col="content",
                    marker_col=marker_col,
                    conditions=mental_states,
                    channels=channels,
                    min_probes=min_probes,
                )

                # Skip if insufficient data across conditions
                n_treat = sum(v is not None for v in treatment_means.values())
                n_state = sum(v is not None for v in state_means.values())

                if n_treat + n_state == 0:
                    print("→ no data, skip")
                    continue

                # Build and save figure
                fig = create_topomap_figure(
                    treatment_means=treatment_means,
                    state_means=state_means,
                    channels=channels,
                    info=info,
                    marker_name=marker_name,
                    epoch_type=epoch_type,
                    task_label=task_label,
                    cfg=cfg,
                )

                for fmt in output_formats:
                    out_path = out_dir / f"{marker_name}.{fmt}"
                    fig.savefig(out_path, dpi=cfg["figure"]["dpi"],
                                bbox_inches="tight", facecolor="white")

                plt.close(fig)
                print(f"→ saved ({n_treat} treatment, {n_state} state conditions)")

    print(f"\nDone. Figures saved to: {results_root}")


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    """Parse CLI arguments and run the pipeline."""
    parser = argparse.ArgumentParser(
        description="Visualize Junifer EEG marker topomaps by condition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  All markers, all epoch types:
    python visualize_junifer_topomaps.py

  Only evoked epochs:
    python visualize_junifer_topomaps.py --epoch-type evoked

  Single marker (partial match):
    python visualize_junifer_topomaps.py --marker power_alpha
        """,
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--epoch-type", dest="epoch_type", default=None,
        choices=["evoked", "state", "sleep"],
        help="Process only this epoch type",
    )
    parser.add_argument(
        "--marker", default=None,
        help="Process only markers whose name contains this substring",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = get_project_root()

    run_pipeline(cfg, project_root, args)


if __name__ == "__main__":
    main()
