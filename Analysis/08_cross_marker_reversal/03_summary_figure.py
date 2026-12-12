#!/usr/bin/env python
"""Combined summary figure: main-effects heatmap + cross-marker reversal panel.

Places ``main_effects_heatmap.png/.svg`` (``02_main_effects_heatmap.py``) and
``panel_all_states.png/.svg`` (``01_signature_reversal.py``) side by side in
one figure — heatmap on the left, the 5-scatter + mini-forest small-multiples
panel on the right — matching the layout the user assembled by hand in
Inkscape (``outputs/confirmatory/summary figure.svg``).

Per the project's own multi-panel-merge convention (scientific-plots skill,
``paper-figures.md`` "Merging figures is not pasting them"), a full rebuild
into one shared matplotlib figure was considered first and rejected here:
both source functions (``plot_heatmap``, ``plot_state_panel``) build their
own ``fig`` internally with figure-level decorations (colorbar, ``fig.legend``,
``fig.supylabel``, manual ``subplots_adjust``) that would need a real refactor
of two already-approved, independently-maintained figures to accept an
external axes/figure — a materially larger and riskier change than composing
their already-correct, already-styled exports. Both figures already share
fonts, colours and conventions by construction (same project, same
mental-state/treatment abbreviations, same modality palette), so pasting the
two exports does not run into the "two independently-built figures don't
actually match" failure mode that convention warns about. This script uses
the skill's own ``compose_svg.py`` (nested-viewport SVG composition — each
source keeps its own coordinate system, nothing is rasterised or stretched)
rather than a one-off manual Inkscape/CLI step, so the combined figure is
reproducible from the two source scripts' outputs.

Panel widths are set proportional to each source SVG's own aspect ratio at a
shared height, so neither panel is stretched relative to its standalone
render (see ``_panel_width_mm``).

Run
---
    python Analysis/08_cross_marker_reversal/01_signature_reversal.py   # writes panel_all_states.svg
    python Analysis/08_cross_marker_reversal/02_main_effects_heatmap.py # writes main_effects_heatmap.svg
    python Analysis/08_cross_marker_reversal/03_summary_figure.py       # combines both
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Tuple

import git

PROJECT_ROOT: str = git.Repo(".", search_parent_directories=True).working_tree_dir

# Shared canvas height (mm) both source panels are scaled to before being
# placed side by side — chosen to match the user's own hand-assembled
# reference (``summary figure.svg``, ~213 mm tall).
SHARED_HEIGHT_MM = 213.41465
GUTTER_MM = 4.0  # physical gap between the heatmap and the panel_all_states block.

HEATMAP_SVG = "Analysis/08_cross_marker_reversal/outputs/confirmatory/figures/main_effects_heatmap.svg"
PANEL_SVG = "Analysis/08_cross_marker_reversal/outputs/confirmatory/figures/panel_all_states.svg"
OUT_BASENAME = "Analysis/08_cross_marker_reversal/outputs/confirmatory/figures/summary_figure"
COMPOSE_SVG_SCRIPT = os.path.expanduser(
    "~/.claude/skills/scientific-plots/scripts/compose_svg.py"
)


def _svg_size_pt(svg_path: str) -> Tuple[float, float]:
    """Read a matplotlib-exported SVG's own ``width``/``height`` (in pt).

    Parameters
    ----------
    svg_path : str
        Path to the SVG file.

    Returns
    -------
    tuple of (float, float)
        ``(width_pt, height_pt)`` as declared in the SVG's root element.
    """
    import re

    with open(svg_path, "r") as fh:
        head = fh.read(2000)
    w = re.search(r'width="([\d.]+)pt"', head)
    h = re.search(r'height="([\d.]+)pt"', head)
    assert w and h, f"Could not read width/height from {svg_path}'s SVG header."
    return float(w.group(1)), float(h.group(1))


def _panel_width_mm(svg_path: str, shared_height_mm: float) -> float:
    """Width (mm) that preserves ``svg_path``'s own aspect ratio at a shared height.

    Parameters
    ----------
    svg_path : str
        Path to the source SVG.
    shared_height_mm : float
        Target height (mm) both panels are placed at.

    Returns
    -------
    float
        Width in mm.
    """
    w_pt, h_pt = _svg_size_pt(svg_path)
    return (w_pt / h_pt) * shared_height_mm


def main() -> None:
    """Compose the heatmap + cross-marker-reversal panel into one summary figure."""
    heatmap_path = os.path.join(PROJECT_ROOT, HEATMAP_SVG)
    panel_path = os.path.join(PROJECT_ROOT, PANEL_SVG)
    assert os.path.exists(heatmap_path), (
        f"{heatmap_path} not found — run 02_main_effects_heatmap.py first."
    )
    assert os.path.exists(panel_path), (
        f"{panel_path} not found — run 01_signature_reversal.py first."
    )

    w_heatmap = _panel_width_mm(heatmap_path, SHARED_HEIGHT_MM)
    w_panel = _panel_width_mm(panel_path, SHARED_HEIGHT_MM)
    total_width = w_heatmap + GUTTER_MM + w_panel

    # No "label" key on either entry: panel_all_states.svg already carries its
    # own internal "A"/"B" letters (5-scatter grid vs. mini-forest) — adding a
    # second, outer A/B here would double-letter it.
    layout = [
        {"file": HEATMAP_SVG, "x_mm": 0.0, "y_mm": 0.0, "w_mm": w_heatmap},
        {"file": PANEL_SVG, "x_mm": w_heatmap + GUTTER_MM, "y_mm": 0.0, "w_mm": w_panel},
    ]
    layout_path = os.path.join(PROJECT_ROOT, "Analysis", "08_cross_marker_reversal",
                               "outputs", "confirmatory", "_summary_figure_layout.json")
    with open(layout_path, "w") as fh:
        json.dump(layout, fh, indent=2)

    out_base = os.path.join(PROJECT_ROOT, OUT_BASENAME)
    subprocess.run(
        [sys.executable, COMPOSE_SVG_SCRIPT,
         "--out", out_base,
         "--width-mm", f"{total_width:.4f}",
         "--layout", layout_path],
        check=True, cwd=PROJECT_ROOT,
    )
    os.remove(layout_path)
    print(f"Wrote {out_base}.svg / .png")


if __name__ == "__main__":
    main()
