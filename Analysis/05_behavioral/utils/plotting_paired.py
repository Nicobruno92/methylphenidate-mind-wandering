"""
Paired combined-plot compositing for the behavioral pipeline.

Produces ONE figure pairing two dependent variables (e.g. RTCV | Commission
Rate) side by side, in the same "Frontal / Posterior" style used by
``Analysis/04_eeg/markers_analysis/make_signal_combined_plot.py``:

- a single shared y-axis (category labels drawn once, on the left panel only)
- ONE unified legend at the bottom (not duplicated per panel)
- a short title band per panel ("RTCV" / "Commission Rate")

Both panels are drawn as REAL vector axes directly onto ONE shared figure,
via ``create_combined_horizontal_lmm_plot``'s embedded-draw mode
(``fig``/``rect`` params) — never rendered to a raster image and pasted
back in.
"""

import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd

from .config import (
    KEY_MENTAL_STATES, COLORS, DPI, PAIRED_PLOT_PANEL_WIDTH_SCALE,
    PAIRED_PLOT_TEXT_SCALE, PAIRED_PLOT_TITLE_H_IN, PAIRED_PLOT_LEGEND_H_IN,
    PAIRED_PLOT_FOREST_POINT_SIZE, PAIRED_PLOT_FOREST_LINE_WIDTH,
)
from .plotting import (
    create_combined_horizontal_lmm_plot, combined_lmm_panel_size,
    draw_shared_pair_legend, ABOUT_TASK_COLOR,
)

# Treatment colors — CLAUDE.md global rule (NPG palette)
_TREATMENT_COLORS: Dict[str, str] = {
    "Methylphenidate": "#4DBBD5",
    "Placebo":         "#3C5488",
}

_TITLE_FONTSIZE = 15


def create_paired_behavioral_plot(
    measure_a: str,
    label_a: str,
    data_a: pd.DataFrame,
    lmm_a: pd.DataFrame,
    measure_b: str,
    label_b: str,
    data_b: pd.DataFrame,
    lmm_b: pd.DataFrame,
    title_a: str,
    title_b: str,
    state_order: Optional[List[str]] = None,
    reference_state: str = "on-task",
    save_path: Optional[str] = None,
    forest_xlabel_a: str = "LMM coefficient (β)",
    forest_xlabel_b: str = "LMM coefficient (β)",
) -> plt.Figure:
    """
    Combine two ``create_combined_horizontal_lmm_plot`` panels side by side
    with ONE shared y-axis and ONE shared legend (e.g. RTCV | Commission Rate).

    Both base panels always render on the additive (Path A) layout,
    regardless of each measure's own LRT-preferred model: Path B's
    slope-plot layout is a structurally different shape (not row-aligned
    with Path A), so it cannot share one y-axis with a Path A panel. A
    measure whose own interaction effect is significant still gets the
    fuller Path B treatment in its standalone single-measure figure
    (``create_combined_horizontal_lmm_plot`` called directly, as scripts 05/06
    already do) — this paired view is a compact overview, not a replacement.

    Parameters
    ----------
    measure_a, measure_b : str
        Column names in ``data_a`` / ``data_b``.
    label_a, label_b : str
        X-axis labels for the distribution panels (e.g. "RT Coefficient of
        Variation").
    data_a, data_b : pd.DataFrame
        Probe-level data: ID, treatment, probe_response, <measure>.
    lmm_a, lmm_b : pd.DataFrame
        LMM results: model, measure, coefficient, estimate, ci_lower,
        ci_upper, pvalue_corrected, effect_type.
    title_a, title_b : str
        Short title shown above each panel (e.g. "RTCV", "Commission Rate").
    state_order : list, optional
        Ordered mental-state labels. Defaults to KEY_MENTAL_STATES.
    reference_state : str
        Reference state shown as "ref.". Default "on-task".
    save_path : str, optional
        Base path (no extension); ``.png`` (dpi=DPI) and ``.svg`` are saved.
    forest_xlabel_a, forest_xlabel_b : str
        X-axis label for each panel's forest sub-plot. Default
        ``"LMM coefficient (β)"`` (correct for a Gaussian-LMM measure).
        Pass ``"GLMM coefficient (log-odds)"`` for a binomial-GLMM measure
        (e.g. commission_rate/omission_rate, whose primary model is the
        binomial GLMM, 2026-08-28) — mislabelling a log-odds coefficient as
        an "LMM coefficient" understated nothing numerically (the axis/data
        were already correct) but was still a real, user-reported
        correctness bug in what the label claims (2026-08-31).

    Returns
    -------
    plt.Figure
    """
    if state_order is None:
        state_order = KEY_MENTAL_STATES
    state_order_a = [s for s in state_order if s in data_a["probe_response"].unique()]
    state_order_b = [s for s in state_order if s in data_b["probe_response"].unique()]
    state_order_present = [s for s in state_order_a if s in state_order_b]
    assert state_order_present, (
        f"{measure_a} and {measure_b} share no common mental states — cannot "
        f"align one shared y-axis across the pair."
    )

    npg_colors = list(COLORS.values())
    state_colors = {s: npg_colors[i % len(npg_colors)] for i, s in enumerate(state_order_present)}
    if "about-task" in state_colors:
        state_colors["about-task"] = ABOUT_TASK_COLOR

    panel_w, panel_h = combined_lmm_panel_size(len(state_order_present), "M1_additive")
    w_a = w_b = panel_w * PAIRED_PLOT_PANEL_WIDTH_SCALE

    # Ancho total muy estirado pero sin gap entre paneles
    new_fig_w = (w_a + w_b) * 1.0  # Máximo ancho horizontalmente
    title_h_in = 0.20  # Pequeño espacio para títulos arriba
    new_fig_h = title_h_in + panel_h
    fig = plt.figure(figsize=(new_fig_w, new_fig_h))
    fig.patch.set_facecolor("white")

    # Paneles con pequeña separación visual entre ellos
    gap = 0.01  # 1% gap para marcar el cambio de plot
    frac_a = (1.0 - gap) / 2  # ~0.495
    frac_b = (1.0 - gap) / 2  # ~0.495
    # Fracciones verticales
    panel_frac_h  = panel_h / new_fig_h
    title_frac_h  = title_h_in / new_fig_h

    # Posiciones: paneles con pequeño gap entre ellos
    rect_a = (0.0, 0.0, frac_a, panel_frac_h)
    rect_b = (frac_a + gap, 0.0, frac_b, panel_frac_h)

    create_combined_horizontal_lmm_plot(
        data=data_a, lmm_results=lmm_a, measure=measure_a, measure_label=label_a,
        model="M1_additive", winning_model="M1_additive",
        state_order=state_order_present, reference_state=reference_state,
        forest_xlabel=forest_xlabel_a,
        fig=fig, rect=rect_a, show_legend=False, font_scale=PAIRED_PLOT_TEXT_SCALE,
        _paired_position="left",
        _forest_point_size=PAIRED_PLOT_FOREST_POINT_SIZE,
        _forest_line_width=PAIRED_PLOT_FOREST_LINE_WIDTH,
    )

    # Simplificar label_b para paired plots (quitar detalles innecesarios)
    label_b_short = label_b.replace(" (5 pre-probe epochs)", "").replace(" — trial-locked mean", "")

    create_combined_horizontal_lmm_plot(
        data=data_b, lmm_results=lmm_b, measure=measure_b, measure_label=label_b_short,
        model="M1_additive", winning_model="M1_additive",
        state_order=state_order_present, reference_state=reference_state,
        forest_xlabel=forest_xlabel_b,
        fig=fig, rect=rect_b, show_row_labels=False, show_legend=False,
        font_scale=PAIRED_PLOT_TEXT_SCALE, _hide_left_spine=True, _paired_position="right",
        _forest_point_size=PAIRED_PLOT_FOREST_POINT_SIZE,
        _forest_line_width=PAIRED_PLOT_FOREST_LINE_WIDTH,
    )

    # Títulos ARRIBA de los paneles - centrados sobre el CONTENIDO real
    # (raincloud + forest), no sobre todo el rect del panel — el rect
    # incluye a la izquierda la franja reservada para las etiquetas de fila
    # ("Treatment"/"Mental state" + Methylphenidate/Placebo/...), que no debe
    # contarse en el centrado o el título queda corrido hacia la izquierda.
    # Estas fracciones (0.25/1.0 y 0.0/0.75) replican _gs_left/_gs_right de
    # create_combined_horizontal_lmm_plot para _paired_position="left"/"right".
    # va="top" con un pequeño padding (en vez de centrar en toda title_frac_h)
    # ancla el texto pegado al panel de abajo — centrarlo dejaba tanto aire
    # arriba del título como abajo, y el título quedaba "flotando" separado
    # del panel en vez de leerse como su encabezado.
    title_pad_frac = 0.15 * title_frac_h
    title_y = 1.0 - title_pad_frac
    content_cx_a = frac_a * (0.25 + 1.00) / 2
    content_cx_b = frac_a + gap + frac_b * (0.00 + 0.75) / 2
    fig.text(content_cx_a, title_y, title_a, ha="center", va="top",
              fontsize=10, color="#333333", fontweight="bold")  # Título pequeño
    fig.text(content_cx_b, title_y, title_b, ha="center", va="top",
              fontsize=10, color="#333333", fontweight="bold")  # Título pequeño

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        base = save_path.rsplit(".", 1)[0] if "." in os.path.basename(save_path) else save_path
        fig.savefig(f"{base}.png", dpi=DPI, bbox_inches="tight", pad_inches=0.0)
        fig.savefig(f"{base}.svg", bbox_inches="tight", pad_inches=0.0)

    return fig


def create_paired_interaction_plot(
    measure_a: str,
    label_a: str,
    data_a: pd.DataFrame,
    lmm_a: pd.DataFrame,
    measure_b: str,
    label_b: str,
    data_b: pd.DataFrame,
    lmm_b: pd.DataFrame,
    title_a: str,
    title_b: str,
    state_order: Optional[List[str]] = None,
    reference_state: str = "on-task",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Pair two dependent variables that BOTH have a significant treatment ×
    mental-state interaction (LRT ``M2_vs_M1`` winner), each rendered in the
    full Path B slope-plot layout (paired violins + main-effect forest +
    interaction forest), side by side in ONE figure with a shared y-axis.

    Unlike ``create_paired_behavioral_plot`` (which always uses the additive
    Path A layout for a compact overview regardless of each measure's own
    winning model), this variant is for the case where the interaction
    pattern itself is the point of the figure — e.g. pairing two
    confirmatory markers that both show a significant MPH × mental-state
    interaction.

    Parameters
    ----------
    measure_a, measure_b : str
        Column names in ``data_a`` / ``data_b``.
    label_a, label_b : str
        X-axis labels for the slope-plot panels.
    data_a, data_b : pd.DataFrame
        Probe-level data: ID, treatment, probe_response, <measure>.
    lmm_a, lmm_b : pd.DataFrame
        LMM results: model, measure, coefficient, estimate, ci_lower,
        ci_upper, pvalue_corrected, effect_type. Must include
        ``M2_interaction`` rows for the given measure.
    title_a, title_b : str
        Short title shown above each panel.
    state_order : list, optional
        Ordered mental-state labels. Defaults to KEY_MENTAL_STATES.
    reference_state : str
        Reference state shown as "ref.". Default "on-task".
    save_path : str, optional
        Base path (no extension); ``.png`` (dpi=DPI) and ``.svg`` are saved.

    Returns
    -------
    plt.Figure
    """
    if state_order is None:
        state_order = KEY_MENTAL_STATES
    state_order_a = [s for s in state_order if s in data_a["probe_response"].unique()]
    state_order_b = [s for s in state_order if s in data_b["probe_response"].unique()]
    state_order_present = [s for s in state_order_a if s in state_order_b]
    assert state_order_present, (
        f"{measure_a} and {measure_b} share no common mental states — cannot "
        f"align one shared y-axis across the pair."
    )

    panel_w, panel_h = combined_lmm_panel_size(len(state_order_present), "M2_interaction")
    w_a = w_b = panel_w * PAIRED_PLOT_PANEL_WIDTH_SCALE

    new_fig_w = (w_a + w_b) * 1.0
    title_h_in = 0.20
    new_fig_h = title_h_in + panel_h
    fig = plt.figure(figsize=(new_fig_w, new_fig_h))
    fig.patch.set_facecolor("white")

    gap = 0.01
    frac_a = (1.0 - gap) / 2
    frac_b = (1.0 - gap) / 2
    panel_frac_h = panel_h / new_fig_h
    title_frac_h = title_h_in / new_fig_h

    rect_a = (0.0, 0.0, frac_a, panel_frac_h)
    rect_b = (frac_a + gap, 0.0, frac_b, panel_frac_h)

    create_combined_horizontal_lmm_plot(
        data=data_a, lmm_results=lmm_a, measure=measure_a, measure_label=label_a,
        model="M1_additive", winning_model="M2_interaction",
        state_order=state_order_present, reference_state=reference_state,
        fig=fig, rect=rect_a, show_legend=False, font_scale=PAIRED_PLOT_TEXT_SCALE,
        _paired_position="left",
        _forest_point_size=PAIRED_PLOT_FOREST_POINT_SIZE,
        _forest_line_width=PAIRED_PLOT_FOREST_LINE_WIDTH,
    )

    label_b_short = label_b.replace(" (5 pre-probe epochs)", "").replace(" — trial-locked mean", "")

    create_combined_horizontal_lmm_plot(
        data=data_b, lmm_results=lmm_b, measure=measure_b, measure_label=label_b_short,
        model="M1_additive", winning_model="M2_interaction",
        state_order=state_order_present, reference_state=reference_state,
        fig=fig, rect=rect_b, show_row_labels=False, show_legend=False,
        font_scale=PAIRED_PLOT_TEXT_SCALE, _paired_position="right",
        _forest_point_size=PAIRED_PLOT_FOREST_POINT_SIZE,
        _forest_line_width=PAIRED_PLOT_FOREST_LINE_WIDTH,
    )

    title_pad_frac = 0.15 * title_frac_h
    title_y = 1.0 - title_pad_frac
    content_cx_a = frac_a * 0.5
    content_cx_b = frac_a + gap + frac_b * 0.5
    fig.text(content_cx_a, title_y, title_a, ha="center", va="top",
              fontsize=10, color="#333333", fontweight="bold")
    fig.text(content_cx_b, title_y, title_b, ha="center", va="top",
              fontsize=10, color="#333333", fontweight="bold")

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        base = save_path.rsplit(".", 1)[0] if "." in os.path.basename(save_path) else save_path
        fig.savefig(f"{base}.png", dpi=DPI, bbox_inches="tight", pad_inches=0.0)
        fig.savefig(f"{base}.svg", bbox_inches="tight", pad_inches=0.0)

    return fig
