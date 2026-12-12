"""Nature-style paper figures built from the confirmatory pipeline outputs.

Produces NEW versions of the manuscript figures without touching the originals
in each pipeline's ``outputs/`` folder:

* ``fig_H1_mental_states``   - H1 (multinomial GEE): proportions, odds ratios
  with the preregistered prediction, per-participant paired slopes for sMW.
* ``fig_H3_marker_matrix``   - H3: every confirmatory marker, treatment and
  mental-state effects with 95 % CI on one grammar (forest matrix).
* ``fig_reversal_exploratory`` - exploratory signature reversal (not preregistered).

Every figure carries a badge stating whether it tests a preregistered
hypothesis (``H1``/``H3``) or is exploratory. A source-data CSV is written next
to each figure.

Examples
--------
>>> /path/to/envs/plots/bin/python Analysis/09_paper_figures/make_paper_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
import yaml
from types import SimpleNamespace
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ANALYSIS_ROOT = HERE.parent
MM = 1 / 25.4


# =============================================================================
# Config / style
# =============================================================================
def load_config() -> dict:
    """Load ``config.yaml`` that sits next to this script."""
    with open(HERE / "config.yaml") as fh:
        return yaml.safe_load(fh)


def apply_style(cfg: dict) -> None:
    """Set global matplotlib rcParams (Arial/Helvetica, 7 pt, vector-safe fonts)."""
    f = cfg["figure"]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": f["font_family"],
        "font.size": f["font_size_pt"], "axes.labelsize": f["font_size_pt"],
        "xtick.labelsize": f["small_font_size_pt"], "ytick.labelsize": f["small_font_size_pt"],
        "axes.linewidth": f["line_width_pt"] * 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2, "ytick.major.size": 2, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "hatch.linewidth": 0.6, "legend.frameon": False,
    })


def new_figure(cfg: dict, height_mm: float) -> plt.Figure:
    """Create a figure of the Nature double-column width."""
    return plt.figure(figsize=(cfg["figure"]["width_mm_double"] * MM, height_mm * MM))


def panel_label(ax: plt.Axes, text: str, cfg: dict, dx: float = -0.0, dy: float = 1.02) -> None:
    """Draw a bold lowercase panel letter at the top-left of ``ax``."""
    ax.text(dx, dy, text, transform=ax.transAxes, fontsize=cfg["figure"]["panel_label_size_pt"],
            fontweight="bold", va="bottom", ha="right")


def badge(fig: plt.Figure, kind: str, cfg: dict, x: float = 0.985, y: float = 0.99) -> None:
    """Preregistration badge: filled = preregistered hypothesis, outlined = exploratory."""
    prereg = kind != "exploratory"
    fig.text(x, y, cfg["badges"][kind], ha="right", va="top", fontsize=5.5,
             fontweight="bold", color="white" if prereg else "#333333",
             bbox=dict(boxstyle="round,pad=0.2", fc="#222222" if prereg else "white",
                       ec="#222222", lw=0.8, ls="-" if prereg else (0, (3, 2))))


def save(fig: plt.Figure, name: str, cfg: dict) -> None:
    """Save as vector PDF (submission format) and 300 dpi PNG preview."""
    out = ANALYSIS_ROOT / cfg["output_dir"] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=cfg["figure"]["png_dpi"])
    plt.close(fig)


def save_source(df: pd.DataFrame, name: str, cfg: dict) -> None:
    """Write the source-data CSV of a figure."""
    out = ANALYSIS_ROOT / cfg["output_dir"] / "source_data"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)


def sig_stars(p: float) -> str:
    """Return conventional significance stars for a corrected p-value."""
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def sig_mark(ax: plt.Axes, x: float, y: float, cfg: dict, vertical: bool = False, x_axes: float = 1.0,
             color: str = "black") -> None:
    """Asterisk for a significant estimate (p_Bonf < alpha), outside the plotting area so it never
    covers data: right of the panel at the row's height, or above the panel at the estimate's x
    in vertical forests (vertical=True). Same in every forest of the set. x_axes moves the horizontal
    anchor (axes fraction) for panels with an annotation column inside the right edge (H1 glyphs).
    color: series colour where several dodged series share one x (error windows), so each
    asterisk reads as its estimate's.
    """
    sm = cfg["figure"]["sig_mark"]
    if vertical:
        tr = mtransforms.blended_transform_factory(ax.transData, ax.transAxes); xy = (x, 1.0); off = (0, sm["offset_pt"])
    else:
        tr = mtransforms.blended_transform_factory(ax.transAxes, ax.transData); xy = (x_axes, y); off = (sm["offset_pt"], -sm["drop_pt"])
    ax.annotate(sm["text"], xy, xycoords=tr, xytext=off, textcoords="offset points", ha="center" if vertical else "left",
                va="center", fontsize=sm["size_pt"], fontweight="bold", color=color, zorder=5, annotation_clip=False)


def point(ax: plt.Axes, x: float, y: float, color: str, filled: bool, ms: float = 3.6, marker: str = "o") -> None:
    """Filled marker if significant, hollow if not (same saturation either way)."""
    ax.plot([x], [y], marker=marker, ms=ms, mfc=color if filled else "white", mec=color, mew=0.9, zorder=3)


# =============================================================================
# H1 - mental-state propensity
# =============================================================================
def load_h1(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-participant proportions (wide, zero-filled) and GEE treatment contrasts."""
    h = cfg["h1"]
    prop = pd.read_csv(ANALYSIS_ROOT / h["proportions"])
    prop = prop[~prop["probe_response"].isin(h["excluded_states"])].copy()
    # Renormalise within participant x treatment over the six analysed states and
    # zero-fill states never reported (a participant who never reports MB has 0 %,
    # not a missing value; averaging only the non-zero rows inflates rare states).
    prop["proportion"] = prop["count"] / prop.groupby(["ID", "treatment"])["count"].transform("sum")
    states = cfg["state_order"]
    wide = (prop.pivot_table(index=["ID", "treatment"], columns="probe_response", values="proportion", aggfunc="sum")
            .reindex(columns=states).fillna(0.0).reset_index())
    wide.attrs["n_probes"] = int(prop["count"].sum())
    gee = pd.read_csv(ANALYSIS_ROOT / h["gee"])
    gee = gee[gee["effect_type"] == "treatment"].copy()
    gee["p_bonf"] = np.minimum(1.0, gee["pvalue"] * h["n_comparisons"])
    gee["OR"], gee["OR_lo"], gee["OR_hi"] = np.exp(gee["estimate"]), np.exp(gee["ci_lower"]), np.exp(gee["ci_upper"])
    return wide, gee.set_index("mental_state")


def paired_panel(ax: plt.Axes, wide: pd.DataFrame, state: str, cfg: dict, ylim: float) -> int:
    """Per-participant PBO -> MPH slopes for one state (hollow PBO, filled MPH, black group means)."""
    c = cfg["colors"]
    p = wide.pivot(index="ID", columns="treatment", values=state).dropna() * 100
    for _, r in p.iterrows():
        ax.plot([0, 1], [r["Placebo"], r["Methylphenidate"]], color="#c8c8c8", lw=0.45, zorder=1)
    ax.scatter(np.zeros(len(p)), p["Placebo"], s=6, facecolors="white", edgecolors=c["placebo"], lw=0.6, zorder=2)
    ax.scatter(np.ones(len(p)), p["Methylphenidate"], s=6, color=c["methylphenidate"], lw=0, zorder=2)
    ax.plot([0, 1], [p["Placebo"].mean(), p["Methylphenidate"].mean()], color="black", lw=1.3, zorder=4)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["PBO", "MPH"]); ax.set_xlim(-0.3, 1.3); ax.set_ylim(-2, ylim)
    ax.set_title(cfg["state_abbrev"][state], fontsize=7, fontweight="bold", color="black", pad=5)
    ax.plot([0.1, 0.9], [1.015, 1.015], transform=ax.transAxes, color=cfg["colors"]["states"][state], lw=2.4,
            clip_on=False, solid_capstyle="butt")
    return len(p)


def fig_h1(cfg: dict) -> None:
    """H1 in one row-aligned grammar.

    a: stacked proportions; b: odds ratios vs on-task with the preregistered prediction;
    c: per-participant slopes for the three states named in the H1 prediction.
    """
    wide, gee = load_h1(cfg)
    states, col, ab, tc = cfg["state_order"], cfg["colors"]["states"], cfg["state_abbrev"], cfg["colors"]
    fig = new_figure(cfg, 56)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[0.62, 1.75, 1.25], wspace=0.32,
                  left=0.06, right=0.99, top=0.87, bottom=0.15)
    mean_p = wide.groupby("treatment")[states].mean() * 100
    rows_y = {s: i for i, s in enumerate(states)}

    # a - stacked proportions with % labels
    ax = fig.add_subplot(gs[0]); panel_label(ax, "a", cfg, -0.38, 1.0)
    for xi, (trt, pbo) in enumerate([("Placebo", True), ("Methylphenidate", False)]):
        bottom = 0.0
        for s in states:
            v = mean_p.loc[trt, s]
            ax.bar(xi, v, bottom=bottom, width=0.78, color=col[s], alpha=0.4 if pbo else 1.0,
                   edgecolor=col[s] if pbo else "white", linewidth=0.4, hatch="////" if pbo else None)
            if v >= 5:
                ax.text(xi, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=5.3,
                        color="black" if pbo else "white", fontweight="bold")
            bottom += v
    ax.set_xticks([0, 1]); ax.set_xticklabels(["PBO", "MPH"]); ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("Reports (%)", labelpad=1)

    # b - odds ratios vs on-task; filled = Bonferroni p < .05
    ax = fig.add_subplot(gs[2]); panel_label(ax, "c", cfg, -0.2, 1.0)
    glyph = {"-": "▼", "=": "–", "+": "▲"}; rows = []
    ax.plot([1], [rows_y["on-task"]], "D", ms=3.4, color=col["on-task"])
    ax.text(1.1, rows_y["on-task"], "ref.", fontsize=5.5, va="center", color=col["on-task"], style="italic")
    for s in states[1:]:
        r = gee.loc[s]; y = rows_y[s]
        ax.plot([r.OR_lo, r.OR_hi], [y, y], color=col[s], lw=1.1, solid_capstyle="butt")
        point(ax, r.OR, y, col[s], r.p_bonf < cfg["h1"]["alpha"], ms=4)
        if r.p_bonf < cfg["h1"]["alpha"]:   # tint band and asterisk as in every forest; asterisk before the H1 glyph
            ax.axhspan(y - 0.45, y + 0.45, color=col[s], alpha=0.13, lw=0, zorder=0)
            sig_mark(ax, r.OR_hi, y, cfg, x_axes=cfg["h1"]["sig_mark_x"])
        ax.text(r.OR, y - 0.36, f"{r.OR:.2f}", fontsize=5.2, ha="center", va="bottom", color="#333")
        rows.append(dict(state=s, OR=r.OR, OR_lo=r.OR_lo, OR_hi=r.OR_hi, beta=r.estimate, p_raw=r.pvalue,
                         p_bonferroni=r.p_bonf, h1_prediction=cfg["h1_prediction"][s]))
    for s in states:
        sym = "▲" if s == "on-task" else glyph[cfg["h1_prediction"][s]]
        ax.text(0.97, rows_y[s], sym, transform=ax.get_yaxis_transform(), fontsize=6, ha="center", va="center", color="#333")
    ax.text(0.97, -0.62, "H1", transform=ax.get_yaxis_transform(), fontsize=5.5, ha="center", va="bottom", fontweight="bold")
    ax.axvline(1, color="#777", ls=(0, (3, 2)), lw=0.6)
    ax.set_xscale("log", base=2); ax.set_xlim(0.15, 2.8)
    ax.set_xticks([0.25, 0.5, 1]); ax.set_xticklabels(["0.25", "0.5", "1"])
    ax.set_ylim(len(states) - 0.5, -0.6)
    ax.set_yticks(range(len(states))); ax.set_yticklabels([ab[s] for s in states])
    for t, s in zip(ax.get_yticklabels(), states): t.set_color(col[s]); t.set_fontweight("bold")
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlabel("Odds ratio vs OT (MPH / PBO)", labelpad=1); ax.xaxis.set_label_coords(0.45, -0.13)

    # b - paired slopes for the three states named in the H1 prediction: one shared y axis, panels abutting
    sub = gs[1].subgridspec(1, 3, wspace=0.07); n_paired = 0; first = None
    for k, s_ in enumerate(cfg["h1"]["paired_states"]):
        ax = fig.add_subplot(sub[k], sharey=first); first = first or ax
        n_paired = paired_panel(ax, wide, s_, cfg, cfg["h1"]["paired_ylim"])
        if k == 0:
            panel_label(ax, "b", cfg, -0.42, 1.0); ax.set_ylabel("Reports per participant (%)", labelpad=1)
        else:
            plt.setp(ax.get_yticklabels(), visible=False); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    badge(fig, "H1", cfg)
    save(fig, "fig_H1_mental_states", cfg)
    save_source(pd.DataFrame(rows), "fig_H1_mental_states_forest", cfg)
    save_source(wide.assign(n_paired=n_paired), "fig_H1_mental_states_proportions", cfg)


# =============================================================================
# H3 - marker matrix
# =============================================================================
def norm_coef(name: str) -> str:
    """Normalise patsy / R coefficient names to ``treatment`` or ``state:<name>``."""
    n = name.replace("[T.", "").replace("]", "")
    if n.startswith("treatmentMethylphenidate:mental_state"):
        return "mph_x:" + n[len("treatmentMethylphenidate:mental_state"):]
    if ":" in n:
        return "interaction"
    if n.startswith("treatmentMethylphenidate"):
        return "mph"
    if n.startswith("mental_state"):
        return "state:" + n[len("mental_state"):]
    return "other"


def harvest_marker(m: dict, cfg: dict) -> pd.DataFrame:
    """Return winning-model coefficients (MPH + 5 states) of one marker with 95 % CI."""
    h3 = cfg["h3"]; src = h3["sources"][m["source"]]
    fmt = lambda s: ANALYSIS_ROOT / s.format(m=m["key"])
    res, lrt = pd.read_csv(fmt(src["file"])), pd.read_csv(fmt(src["lrt"]))
    res, lrt = res[res["measure"] == m["key"]], lrt[lrt["measure"] == m["key"]]
    m2 = lrt[lrt["comparison"] == "M2_vs_M1"]
    interaction_sig = bool(m2["significant"].iloc[0]) if len(m2) else False
    force = m["key"] in h3["force_additive"]
    model = "M2_interaction" if (interaction_sig and not force) else "M1_additive"
    r = res[res["model"] == model].copy()
    r["term"] = r["coefficient"].map(norm_coef)
    r = r[r["term"].isin(["mph"] + [f"{p}:{s}" for p in ("state", "mph_x") for s in cfg["state_order"][1:]])]
    r = r.rename(columns={"estimate": "beta", "ci_lower": "lo", "ci_upper": "hi", "pvalue_corrected": "p_corr"})
    r["key"], r["model"], r["interaction_sig_LRT"], r["forced_additive"] = m["key"], model, interaction_sig, force
    return r[["key", "term", "beta", "lo", "hi", "p_corr", "model", "interaction_sig_LRT", "forced_additive"]]


def fig_h3(cfg: dict) -> None:
    """H3 forest matrix: rows = confirmatory markers (grouped by domain), columns = MPH + five states.

    Colour = contrast (treatment or mental state, as in H1); fill = Bonferroni p < .05;
    a light tint marks significant cells so the pattern reads at a glance.
    """
    states = cfg["state_order"][1:]
    ab, col = cfg["state_abbrev"], cfg["colors"]
    markers = cfg["h3"]["markers"]
    tidy = pd.concat([harvest_marker(m, cfg) for m in markers], ignore_index=True)
    meta = pd.DataFrame(markers)
    tidy = tidy.merge(meta[["key", "label", "domain", "family", "tag"]], on="key")
    save_source(tidy, "fig_H3_marker_matrix", cfg)
    terms = ["mph"] + [f"state:{s}" for s in states]
    heads = ["MPH vs PBO"] + [f"{ab[s]} vs OT" for s in states]
    hcol = [col["methylphenidate"]] + [col["states"][s] for s in states]
    gap = 0.45
    # three blocks so behaviour reads as one unit: errors (log-odds, axis on top) directly above
    # RTCV + physiology (SD), then the remaining log-odds marker (gaze) at the bottom
    is_beh = meta["domain"] == "Behavioural"
    blocks = [("logodds", meta[(meta["family"] == "logodds") & is_beh]["key"].tolist(), "top"),
              ("sd", meta[meta["family"] == "sd"]["key"].tolist(), "bottom"),
              ("logodds", meta[(meta["family"] == "logodds") & ~is_beh]["key"].tolist(), "bottom")]
    def layout(keys: list) -> tuple[dict, list, float]:
        sub = meta[meta["key"].isin(keys)]; y = 0.0; last = None; pos = {}; spans = []
        for _, m in sub.iterrows():
            if m["domain"] != last:
                if last is not None: spans[-1][2] = y - 1; y += gap
                spans.append([m["domain"], y, y]); last = m["domain"]
            pos[m["key"]] = y; y += 1.0
        spans[-1][2] = y - 1
        return pos, spans, y
    lay = [layout(keys) for _, keys, _ in blocks]
    fig = new_figure(cfg, 126)
    hr = [l[2] + 0.2 for l in lay]
    outer = GridSpec(4, 7, figure=fig, height_ratios=[hr[0], hr[1], 1.0, hr[2]], width_ratios=[1.18] + [1] * 6,
                     left=0.012, right=0.99, top=0.875, bottom=0.07, wspace=0.08, hspace=0.0)
    row_of = {0: 0, 1: 1, 2: 3}
    # a domain split across blocks (Behavioural, Gaze) gets one bracket spanning both, drawn at the end
    dom_blocks = meta.assign(b=[next(i for i, (_, k, _) in enumerate(blocks) if key in k) for key in meta["key"]])
    split_doms = set(dom_blocks.groupby("domain")["b"].nunique().loc[lambda x: x > 1].index); split_y = {}
    sig = cfg["h3"]["alpha"]
    for b, (fam, keys, axis_side) in enumerate(blocks):
        pos, spans, ymax = lay[b]
        for ci_, term in enumerate(terms):
            ax = fig.add_subplot(outer[row_of[b], ci_ + 1])
            d = tidy[(tidy["term"] == term) & tidy["key"].isin(keys)]
            lim = np.ceil(max(abs(d["lo"]).max(), abs(d["hi"]).max()) * 10) / 10 * 1.08
            ax.axvline(0, color="#888", ls=(0, (3, 2)), lw=0.55, zorder=0)
            for _, r in d.iterrows():
                y_ = pos[r["key"]]; c = hcol[ci_]; is_sig = r["p_corr"] < sig
                if is_sig:
                    ax.axhspan(y_ - 0.5, y_ + 0.5, color=c, alpha=0.13, lw=0, zorder=0)
                ax.plot([r["lo"], r["hi"]], [y_, y_], color=c, lw=1.1, solid_capstyle="butt", zorder=2)
                point(ax, r["beta"], y_, c, is_sig, ms=3.4)
                if is_sig:
                    sig_mark(ax, r["hi"], y_, cfg)
            for _, y0, y1 in spans[1:]:
                ax.axhline(y0 - 0.5 - gap / 2, color="#dddddd", lw=0.5, zorder=0)
            ax.set_xlim(-lim, lim); ax.set_ylim(ymax - 0.4, -0.6)
            ax.set_yticks([]); ax.spines["left"].set_visible(False)
            ax.tick_params(axis="x", labelsize=5.2, pad=1.2, length=1.5)
            ax.xaxis.set_major_locator(plt.MaxNLocator(3, symmetric=True))
            if axis_side == "top":
                ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
                ax.spines["bottom"].set_visible(False); ax.spines["top"].set_visible(True)
                # title + colour bar sit a fixed distance (points) above the top tick labels
                ax.set_title(heads[ci_], fontsize=6.3, fontweight="bold", color="black", pad=19)
                above = ax.transAxes + mtransforms.ScaledTranslation(0, 13 / 72, fig.dpi_scale_trans)
                ax.plot([0.06, 0.94], [1, 1], transform=above, color=hcol[ci_], lw=2.4, clip_on=False, solid_capstyle="butt")
            if b == len(blocks) - 1:   # what each side of zero means, once per column under the matrix
                dir_arrows(ax, "lower", "higher", cfg, "x", -15)
        # labels + vertical domain brackets
        al = fig.add_subplot(outer[row_of[b], 0]); al.set_axis_off(); al.set_ylim(ymax - 0.4, -0.6); al.set_xlim(0, 1)
        if axis_side == "top":
            al.text(0.98, -0.6, "β (log-odds)", fontsize=5.6, ha="right", va="bottom",
                    transform=al.transData + mtransforms.ScaledTranslation(0, 2 / 72, fig.dpi_scale_trans))
        else:   # unit label level with the bottom tick labels, mirroring the top one
            al.text(0.98, ymax - 0.4, "β (SD)" if fam == "sd" else "β (log-odds)", fontsize=5.6, ha="right", va="top",
                    transform=al.transData + mtransforms.ScaledTranslation(0, -2.5 / 72, fig.dpi_scale_trans))
        sub = meta[meta["key"].isin(keys)].set_index("key")
        for k, y_ in pos.items():
            mod = tidy[(tidy["key"] == k) & (tidy["term"] == "mph")].iloc[0]
            # § mirrors the table: additive model reported although the LRT favoured M2 (deviations table)
            suffix = ("‡" if mod["model"] == "M2_interaction" else "") + ("§" if k in cfg["h3"]["force_additive"] else "")
            al.text(0.98, y_, sub.loc[k, "label"] + suffix, fontsize=6, ha="right", va="center")
        for dom, y0, y1 in spans:
            if dom in split_doms:
                to_fig = al.transData + fig.transFigure.inverted()
                split_y.setdefault(dom, []).extend([to_fig.transform((0.1, y0 - 0.35)), to_fig.transform((0.1, y1 + 0.35))])
                continue
            al.plot([0.1, 0.1], [y0 - 0.35, y1 + 0.35], color="#555", lw=0.7)
            short = {"Cardiorespiratory": "Cardioresp."}.get(dom, dom)  # must fit inside its bracket
            al.text(0.04, (y0 + y1) / 2, short, rotation=90, fontsize=5.6,
                    fontweight="bold", ha="center", va="center", color="#333")
    for dom, pts in split_y.items():
        bx = pts[0][0]; ys = [p_[1] for p_ in pts]
        fig.add_artist(Line2D([bx, bx], [max(ys), min(ys)], transform=fig.transFigure, color="#555", lw=0.7))
        fig.text(bx - 0.0105, (max(ys) + min(ys)) / 2, {"Behavioural": "Behav."}.get(dom, dom), rotation=90, fontsize=5.6,
                 fontweight="bold", ha="center", va="center", color="#333")
    badge(fig, "H3", cfg)
    save(fig, "fig_H3_marker_matrix", cfg)


# =============================================================================
# H3 - signals (ERP + topographies) in the same six columns as the matrix
# =============================================================================
def _sig_lookup(cfg: dict, keys: list) -> dict:
    """{(marker, term): p_Bonf < alpha} for the given markers, from the winning model."""
    ms = [m for m in cfg["h3"]["markers"] if m["key"] in keys]
    t = pd.concat([harvest_marker(m, cfg) for m in ms], ignore_index=True)
    return {(r.key, r.term): r.p_corr < cfg["h3"]["alpha"] for r in t.itertuples()}


def subject_deltas(marker: str, term: str) -> np.ndarray:
    """Within-participant difference of the model's outcome ({marker}_norm, global z-score) for one contrast.

    MPH: mean over probes under MPH minus under PBO; state: mean in that state minus on-task
    (participants without both levels are dropped). Descriptive only: the inference is the LMM.
    """
    d = pd.read_csv(ANALYSIS_ROOT / f"04_eeg/markers_analysis/outputs/confirmatory/stats/{marker}_analysis_df.csv")
    col, ref, alt = (("treatment", "Placebo", "Methylphenidate") if term == "mph"
                     else ("mental_state", "on-task", term.split(":")[1]))
    w = d[d[col].isin([ref, alt])].groupby(["subject", col])[f"{marker}_norm"].mean().unstack().dropna()
    return (w[alt] - w[ref]).to_numpy()


def effect_strip(ax, rows: list, cfg: dict, dot_lim: float, top_label: bool, dot_unit: str = "SD", log: bool = False) -> plt.Axes:
    """Forest rows (H3-matrix style) with the participant differences overlaid on a second x axis.

    rows: list of (y, colour, stat, deltas). Bottom axis = winning-model beta and 95 % CI (SD), set
    by the caller to fit the CIs; top grey axis = per-participant differences (SD, +/-dot_lim), both
    symmetric so the zeros coincide. Fill = p_Bonf < .05, tint behind significant rows.
    """
    tw = ax.twiny(); tw.set_xlim(-dot_lim, dot_lim)
    rng = np.random.default_rng(cfg["signals"]["jitter_seed"])
    ax.axvline(1 if log else 0, color="#777", ls=(0, (3, 2)), lw=0.55, zorder=0); ax.set_facecolor("none")
    for y, c, stat, dv in rows:
        if stat is None:   # coefficient absent from this column (e.g. MPH row of an interaction column)
            ax.plot([0.85, 1.18] if log else [-0.02, 0.02], [y, y], color="#bbbbbb", lw=0.8)
            continue
        dv = np.asarray(dv, dtype=float)
        sig = stat.p_corr < cfg["h3"]["alpha"]
        if sig:
            ax.axhspan(y - 0.45, y + 0.45, color=c, alpha=0.13, lw=0, zorder=0)
        jy = y + rng.uniform(-0.3, 0.3, len(dv)); inside = np.abs(dv) <= dot_lim
        tw.scatter(dv[inside], jy[inside], s=4, color="#9a9a9a", alpha=0.55, lw=0, zorder=1)
        tw.scatter(np.sign(dv[~inside]) * dot_lim * 0.97, jy[~inside], s=6, marker=">", color="#9a9a9a", alpha=0.7, lw=0)
        ax.plot([stat.lo, stat.hi], [y, y], color=c, lw=2.2, solid_capstyle="butt", zorder=3)
        ax.plot([stat.beta], [y], "o", ms=5.0, mfc=c if sig else "white", mec=c, mew=1.2, zorder=4)
        if sig:
            sig_mark(ax, stat.hi, y, cfg)
    ax.set_zorder(tw.get_zorder() + 1); ax.patch.set_visible(False)  # estimates drawn above the dots
    tw.set_ylim(ax.get_ylim()); tw.spines["top"].set_color("#9a9a9a"); tw.spines["left"].set_visible(False)
    tw.tick_params(axis="x", colors="#9a9a9a", labelsize=5.0, pad=1, length=1.5)
    h_ = dot_lim / 2; tw.set_xticks([-h_, 0, h_]); tw.set_xticklabels([f"{-h_:g}", "0", f"{h_:g}"])
    if top_label:
        tw.set_xlabel(f"participants ({dot_unit})", fontsize=5.4, color="#9a9a9a", labelpad=1.5)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.tick_params(labelsize=5.4, pad=1, length=1.5); ax.tick_params(axis="y", length=0)
    if not log:
        ax.xaxis.set_major_locator(plt.MaxNLocator(3, symmetric=True))
    return tw


def dir_arrows(ax, neg: str, pos: str, cfg: dict, axis: str = "x", offset_pt: float = -16, at_zero: bool = False) -> None:
    """Direction ruler outside an axis: two thin arrows from the centre outwards, each with what that side means.

    axis 'x': below the axis (offset_pt < 0, in points); axis 'y': left of the axis, reading bottom-to-top.
    at_zero: both arrows start at data 0 instead of the axis centre (call after the limits are final).
    """
    dc = cfg["direction_arrows"]; fig = ax.figure; g = dc["zero_gap"]
    lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()
    z = (0 - lo) / (hi - lo) if at_zero else 0.5
    if axis == "x":
        tr = mtransforms.blended_transform_factory(ax.transAxes, ax.transAxes) + \
            mtransforms.ScaledTranslation(0, offset_pt / 72, fig.dpi_scale_trans)
        for x0, x1, txt, ha in ((z - g, 0.02, neg, "right"), (z + g, 0.98, pos, "left")):
            ax.annotate("", xy=(x1, 0), xytext=(x0, 0), xycoords=tr, textcoords=tr, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.16", color=dc["colour"], lw=0.6,
                                        shrinkA=0, shrinkB=0))
            ax.text((x0 + x1) / 2, 0, txt, transform=tr + mtransforms.ScaledTranslation(0, -1.5 / 72, fig.dpi_scale_trans),
                    ha="center", va="top", fontsize=dc["fontsize"], color=dc["colour"])
    else:
        tr = mtransforms.blended_transform_factory(ax.transAxes, ax.transAxes) + \
            mtransforms.ScaledTranslation(offset_pt / 72, 0, fig.dpi_scale_trans)
        for y0, y1, txt in ((z - g, 0.02, neg), (z + g, 0.98, pos)):
            ax.annotate("", xy=(0, y1), xytext=(0, y0), xycoords=tr, textcoords=tr, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.16", color=dc["colour"], lw=0.6,
                                        shrinkA=0, shrinkB=0))
            ax.text(0, (y0 + y1) / 2, txt, transform=tr + mtransforms.ScaledTranslation(-1.5 / 72, 0, fig.dpi_scale_trans),
                    ha="right", va="center", rotation=90, fontsize=dc["fontsize"], color=dc["colour"])


def nice_lim(values: np.ndarray, q: float) -> float:
    """Symmetric dot-axis limit: the q-th percentile of |values|, rounded up to 1-2-5 x 10^k (points beyond become arrows)."""
    v = np.nanpercentile(np.abs(np.asarray(values, dtype=float)), q)
    k = 10 ** np.floor(np.log10(v)); return float(min(m_ * k for m_ in (1, 2, 2.5, 5, 10) if m_ * k >= v))


def sym_log_lim(lo: list, hi: list) -> tuple:
    """Odds-ratio limits symmetric around 1 in log space, so OR = 1 lines up with the zero of the participant axis."""
    L = 1.12 * max(max(hi), 1 / min(lo)); return 1 / L, L


def set_or_ticks(ax, lim: tuple) -> None:
    ticks = [t for t in (0.125, 0.25, 0.5, 1, 2, 4, 8) if lim[0] <= t <= lim[1]]
    if len(ticks) > 4:
        ticks = ticks[::2] if 1 in ticks[::2] else ticks[1::2]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.xaxis.set_minor_locator(plt.NullLocator())


def zoom(fig, ax_from, x0: float, x1: float, ax_to, colour: str) -> None:
    """Shaded wedge from a data-x range of ax_from (full height) to the left edge of ax_to."""
    from matplotlib.patches import Polygon
    inv = fig.transFigure.inverted()
    (fx0, fy0), (fx1, fy1) = inv.transform(ax_from.transData.transform((x0, ax_from.get_ylim()[0]))), \
        inv.transform(ax_from.transData.transform((x1, ax_from.get_ylim()[1])))
    tb = ax_to.get_position()
    fig.add_artist(Polygon([(fx1, fy1), (tb.x0, tb.y1), (tb.x0, tb.y0), (fx1, fy0)], closed=True,
                           transform=fig.transFigure, fc=colour, ec="none", alpha=0.10, zorder=0))


def fig_signals(cfg: dict) -> None:
    """EEG: signals show the phenomenon; the tested window / ROIs feed the actual test.

    Rows = the two contrasts behind the reversal (MPH vs PBO, sMW vs OT), named on the left.
    a  P3b: ROI grand-average ERP with the tested window, difference wave underneath, and the
       per-participant window-mean differences (mean, 95 % CI) on a horizontal effect axis.
    b,c Alpha / theta: LMM t-map with the two tested ROIs -> per-participant ROI differences.
    Fill = LMM p_Bonf < .05 (winning model), as in the H3 matrix.
    """
    import mne
    from mne.channels.layout import _find_topomap_coords
    sys.path.insert(0, str(ANALYSIS_ROOT / "04_eeg" / "markers_analysis"))
    import make_signal_combined_plot as msp
    sc = cfg["signals"]; cache = ANALYSIS_ROOT / sc["cache_dir"]; col = cfg["colors"]; ab = cfg["state_abbrev"]
    contrasts = [("mph", "MPH", "PBO", col["methylphenidate"], [("Placebo", col["placebo"], "--"), ("Methylphenidate", col["methylphenidate"], "-")]),
                 ("state:spontaneous", ab["spontaneous"], ab["on-task"], col["states"]["spontaneous"],
                  [("on-task", col["states"]["on-task"], "-"), ("spontaneous", col["states"]["spontaneous"], "-")])]
    bands = [("alpha", "Alpha (8–12 Hz)", "b"), ("theta", "Theta (4–8 Hz)", "c")]
    keys = ["P3b"] + [f"{r}_{b}" for b, _, _ in bands for r in ("frontal", "posterior")]
    est = pd.concat([harvest_marker(m, cfg) for m in cfg["h3"]["markers"] if m["key"] in keys]).set_index(["key", "term"])
    sig = {k: v < cfg["h3"]["alpha"] for k, v in est["p_corr"].items()}
    win = np.load(cache / "supp_erp_P3b.npz")["window"]  # per-participant ROI ERPs (cache_signals_supp.py)
    rois = msp.load_rois_def(msp._REPO_ROOT / "Analysis/04_eeg/junifer_markers/2.aggregate_probes/config.yaml")
    ecfg = msp.load_config(ANALYSIS_ROOT / sc["eeg_config"])["markers"]
    topo = {}
    for band, _, _ in bands:
        tp = np.load(cache / f"topo_{band}.npz"); chans = list(tp["channels"])
        info = msp.build_mne_info(msp._REPO_ROOT, chans)
        topo[band] = (tp, info, _find_topomap_coords(info, picks=list(range(len(chans)))),
                      {reg: [chans.index(c) for c in msp.resolve_roi_channels(ecfg[f"{reg}_{band}"]["rois"], rois) if c in chans]
                       for reg in ("frontal", "posterior")})

    fig = new_figure(cfg, 96)
    gs = GridSpec(2, 8, figure=fig, width_ratios=[0.0, 1.2, 0.6, 0.0, 0.78, 0.6, 0.78, 0.6], left=0.055, right=0.985,
                  top=0.86, bottom=0.11, wspace=0.1, hspace=0.42)
    vmax = sc["topo_vmax"]; leaders = []; col_heads = []; forests = {}; row_axes = []; erp_axes = []; twins = []
    for r, (term, alt, ref, c, pr) in enumerate(contrasts):
        # row header: contrast named once, with its colour
        row_axes.append((r, f"{alt} vs {ref}", c))
        # a - ERP + difference wave
        sub = gs[r, 1].subgridspec(2, 1, height_ratios=[1, 0.5], hspace=0.08)
        ax = fig.add_subplot(sub[0]); dx = fig.add_subplot(sub[1], sharex=ax); erp_axes.append((ax, dx))
        draw_trace(ax, dx, dict(file=cache / "supp_erp_P3b.npz", unit="µV", xlabel="Time (ms)", xlim=(-200, 1000),
                                xticks=[0, int(win[0]), int(win[1])]), contrasts[r], legend=True, last_row=r == 1)
        st = fig.add_subplot(gs[r, 2])
        tw = effect_strip(st, [(0, c, est.loc[("P3b", term)], subject_deltas("P3b", term))], cfg, sc["strip_lim"], r == 0)
        forests.setdefault("P3b", []).append(st); twins.append((st, tw))
        st.set_ylim(0.6, -0.6); st.set_yticks([])
        st.set_xlabel(f"β {alt} − {ref} (SD)", labelpad=1, fontsize=6)
        if r == 0:
            col_heads.append((ax, "P3b", True)); col_heads.append((st, "Window mean", False))
        # b, c - band t-maps -> ROI tests
        for j, (band, title, letter) in enumerate(bands):
            tp, info, pos, ri = topo[band]
            tx = fig.add_subplot(gs[r, 4 + 2 * j])
            im, _ = mne.viz.plot_topomap(np.nan_to_num(tp["mph__t" if term == "mph" else "spontaneous__t"]), info, axes=tx,
                                         cmap="RdBu_r", vlim=(-vmax, vmax), contours=0, sensors=False, show=False, res=96)
            for reg, mk in (("frontal", "o"), ("posterior", "s")):
                tx.scatter(pos[ri[reg], 0], pos[ri[reg], 1], s=5, marker=mk, facecolors="black" if sig[(f"{reg}_{band}", term)] else "white",
                           edgecolors="black", linewidths=0.5, zorder=5)
            sa = fig.add_subplot(gs[r, 5 + 2 * j])
            tw = effect_strip(sa, [(0, c, est.loc[(f"frontal_{band}", term)], subject_deltas(f"frontal_{band}", term)),
                                   (1.1, c, est.loc[(f"posterior_{band}", term)], subject_deltas(f"posterior_{band}", term))],
                              cfg, sc["strip_lim"], r == 0); twins.append((sa, tw))
            forests.setdefault(band, []).append(sa)
            sa.set_ylim(1.65, -0.55); sa.set_yticks([0, 1.1]); sa.set_yticklabels(["F", "P"], fontsize=5.6)
            sa.set_xlabel(f"β {alt} − {ref} (SD)", labelpad=1, fontsize=6)
            if r == 0:
                col_heads.append((tx, title, True)); col_heads.append((sa, "ROI power", False))
            leaders.append((tx, sa, pos, ri))
    fig.canvas.draw(); inv = fig.transFigure.inverted()
    for group in forests.values():  # one symmetric range per forest column, fitted to its CIs, shared by both contrasts
        lim = 1.15 * max(max(abs(v) for v in a_.get_xlim()) for a_ in group)
        for a_ in group: a_.set_xlim(-lim, lim)
    for a_, tw in twins: tw.set_ylim(a_.get_ylim())
    fig.canvas.draw()
    for (r, name, c), (erp_ax, dif_ax) in zip(row_axes, erp_axes):  # vertical row title: which contrast this row is
        y0, y1 = dif_ax.get_position().y0, erp_ax.get_position().y1
        fig.add_artist(Line2D([0.024, 0.024], [y0, y1], transform=fig.transFigure, color=c, lw=3.2, solid_capstyle="butt"))
        fig.text(0.011, (y0 + y1) / 2, name, rotation=90, ha="center", va="center", fontsize=8, fontweight="bold")
    ytop = 0.93; letters = iter("abc")
    for a_, txt, main in col_heads:  # one header line for every column, letters on the main panels
        bb = a_.get_position(); xc = (bb.x0 + bb.x1) / 2
        fig.text(xc, ytop, txt, ha="center", va="bottom", fontsize=6.8 if main else 6.2, fontweight="bold" if main else "normal")
        if main:
            fig.text(bb.x0 - 0.035, 0.965, next(letters), ha="left", va="bottom", fontsize=cfg["figure"]["panel_label_size_pt"], fontweight="bold")
    for tx, sa, pos, ri in leaders:
        for reg, yv in (("frontal", 0), ("posterior", 1.1)):
            p0 = inv.transform(tx.transData.transform(pos[ri[reg]].mean(0) + np.array([0.03, 0])))
            p1 = inv.transform(sa.transData.transform((sa.get_xlim()[0], yv)))
            fig.add_artist(Line2D([p0[0], p1[0]], [p0[1], p1[1]], transform=fig.transFigure, color="#999", lw=0.5, ls=(0, (2, 1.5))))
    bb = leaders[-2][0].get_position()  # alpha t-map of the bottom row: colour bar centred under it
    cax = fig.add_axes([bb.x0 + bb.width * 0.15, 0.035, bb.width * 0.7, 0.013])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_ticks([-vmax, 0, vmax]); cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=5.2, length=1.5, pad=1); cax.text(1.06, 0.5, "t", transform=cax.transAxes, fontsize=5.6, va="center")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="black", mec="black", ms=2.6, label="frontal ROI"),
                        Line2D([], [], marker="s", ls="", mfc="black", mec="black", ms=2.6, label="posterior ROI")],
               loc="lower right", bbox_to_anchor=(0.99, -0.005), fontsize=5.3, frameon=False, ncol=2, handletextpad=0.1, columnspacing=0.8)
    badge(fig, "H3", cfg)
    save(fig, "fig_H3_signals_eeg", cfg)
    rows = []
    for term, alt, ref, _, _ in contrasts:
        for mk, sc_ in [("P3b", 1e6)] + [(f"{r_}_{b}", 1) for b, _, _ in bands for r_ in ("frontal", "posterior")]:
            for i, v in enumerate(subject_deltas(mk, term)):
                rows.append(dict(contrast=f"{alt} - {ref}", marker=mk, participant_index=i, delta=v))
    save_source(pd.DataFrame(rows), "fig_H3_signals_eeg_deltas", cfg)


# =============================================================================
# Supplementary signal figures - same grammar as fig_signals
# =============================================================================
def contrast_specs(cfg: dict, states: tuple = ("spontaneous",)) -> list:
    """MPH vs PBO plus one row per state vs OT: (term, alt, ref, colour, [(ref key, colour, ls), (alt key, colour, ls)])."""
    col, ab = cfg["colors"], cfg["state_abbrev"]
    return [("mph", "MPH", "PBO", col["methylphenidate"],
             [("Placebo", col["placebo"], "--"), ("Methylphenidate", col["methylphenidate"], "-")])] + \
           [(f"state:{st}", ab[st], ab["on-task"], col["states"][st],
             [("on-task", col["states"]["on-task"], "-"), (st, col["states"][st], "-")]) for st in states]


def probe_wide(cfg: dict, source: str, marker: str, family: str, term: str, raw: bool = False) -> tuple:
    """Participant x condition means of a non-EEG marker for one contrast -> (table, ref, alt).

    raw=True keeps the marker's own units (rates in %); otherwise as probe_deltas.
    """
    ss = cfg["signals_supp"]
    d = pd.read_csv(ANALYSIS_ROOT.parent / ss["delta_tables"][source])
    d = d.rename(columns={"probe_response": "mental_state"}).dropna(subset=[marker])
    v = d[marker].astype(float)
    if family == "sd" and not raw:
        z = (v - v.mean()) / v.std()
        d = d[z.abs() <= ss["outlier_z"]].copy(); v = d[marker].astype(float)
        d["val"] = (v - v.mean()) / v.std()
    else:
        d["val"] = v * 100 if family == "logodds" else v
    col, ref, alt = (("treatment", "Placebo", "Methylphenidate") if term == "mph"
                     else ("mental_state", "on-task", term.split(":")[1]))
    return d[d[col].isin([ref, alt])].groupby(["ID", col])["val"].mean().unstack().dropna(), ref, alt


def probe_deltas(cfg: dict, source: str, marker: str, family: str, term: str) -> np.ndarray:
    """Participant differences for one contrast from the per-probe table of a non-EEG marker.

    family 'sd': probe values globally z-scored (|z| > outlier_z dropped), participant mean
    difference in SD. family 'logodds' (GLMM rate): raw difference in percentage points.
    """
    ss = cfg["signals_supp"]
    d = pd.read_csv(ANALYSIS_ROOT.parent / ss["delta_tables"][source])
    d = d.rename(columns={"probe_response": "mental_state"}).dropna(subset=[marker])
    v = d[marker].astype(float)
    if family == "sd":
        z = (v - v.mean()) / v.std()
        d = d[z.abs() <= ss["outlier_z"]].copy(); v = d[marker].astype(float)
        d["val"] = (v - v.mean()) / v.std()
    else:
        d["val"] = v * 100
    if term.startswith("mph_x:"):   # interaction: (state - OT) under MPH minus (state - OT) under PBO
        st = term.split(":")[1]
        w = d[d["mental_state"].isin(["on-task", st])].groupby(["ID", "treatment", "mental_state"])["val"].mean().unstack(["treatment", "mental_state"])
        e = {t_: w[(t_, st)] - w[(t_, "on-task")] for t_ in ("Placebo", "Methylphenidate")}
        return (e["Methylphenidate"] - e["Placebo"]).dropna().to_numpy()
    col, ref, alt = (("treatment", "Placebo", "Methylphenidate") if term == "mph"
                     else ("mental_state", "on-task", term.split(":")[1]))
    w = d[d[col].isin([ref, alt])].groupby(["ID", col])["val"].mean().unstack().dropna()
    return (w[alt] - w[ref]).to_numpy()


def marker_deltas(cfg: dict, key: str, term: str) -> np.ndarray:
    """Participant differences of an H3 marker (EEG from the LMM input table, others from probe tables)."""
    m = next(m for m in cfg["h3"]["markers"] if m["key"] == key)
    if m["source"] == "eeg":
        return subject_deltas(key, term)
    return probe_deltas(cfg, m["source"], key, m["family"], term)


def trace_stats(z, ref: str, alt: str, sigma_pts: float) -> dict:
    """Condition means +/- SEM across participants and the paired difference with a 95 % t CI."""
    from scipy import ndimage, stats
    sm = (lambda a: ndimage.gaussian_filter1d(a, sigma_pts, mode="nearest")) if sigma_pts > 0 else (lambda a: a)
    out = {}
    for k in (ref, alt):
        a = z[f"{k}__data"]
        out[k] = (sm(np.nanmean(a, 0)), sm(np.nanstd(a, 0) / np.sqrt(np.sum(np.isfinite(a), 0))))
    sr, sa = list(z[f"{ref}__subj"]), list(z[f"{alt}__subj"]); both = sorted(set(sr) & set(sa))
    dd = z[f"{alt}__data"][[sa.index(s) for s in both]] - z[f"{ref}__data"][[sr.index(s) for s in both]]
    n = np.sum(np.isfinite(dd), 0); m = np.nanmean(dd, 0); h = stats.t.ppf(0.975, n - 1) * np.nanstd(dd, 0, ddof=1) / np.sqrt(n)
    out["diff"] = (sm(m), sm(m - h), sm(m + h)); out["n"] = len(both)
    return out


def draw_trace(ax, dx, spec: dict, contrast: tuple, legend: bool, last_row: bool) -> None:
    """Signal (two conditions, mean +/- SEM) with the paired difference and its 95 % CI underneath."""
    term, alt, ref, c, pr = contrast
    z = np.load(spec["file"]); t = z["t"] * spec.get("t_scale", 1)
    st = trace_stats(z, pr[0][0], pr[1][0], spec.get("sigma_pts", 0))
    win = (z["window"] * spec.get("t_scale", 1)) if "window" in z.files else None
    pts = spec.get("points", False)
    for a_ in (ax, dx):
        if win is not None:
            a_.axvspan(*win, color=c, alpha=0.12, lw=0)
        a_.axhline(0, color="#aaa", lw=0.4) if a_ is dx else None
        if spec.get("zero_line", True):
            a_.axvline(0, color="#aaa", lw=0.4, ls=":")
        a_.tick_params(labelsize=5.4, pad=1, length=1.5)
    for i, (k, cc, ls) in enumerate(pr):
        m, e = st[k]
        if pts:  # discrete positions: dodge the two conditions so their SEM bars do not overlap
            ax.errorbar(t + (i - 0.5) * 0.12, m, e, color=cc, ls=ls, lw=1.0, marker="o", ms=2.6, mfc=cc if ls == "-" else "white",
                        mec=cc, capsize=0, elinewidth=0.6, alpha=0.9)
        else:
            ax.fill_between(t, m - e, m + e, color=cc, alpha=0.18, lw=0); ax.plot(t, m, color=cc, ls=ls, lw=1.0)
    m, lo, hi = st["diff"]
    if pts:
        dx.errorbar(t, m, [m - lo, hi - m], color=c, lw=1.0, marker="o", ms=2.6, capsize=0, elinewidth=0.6)
    else:
        dx.fill_between(t, lo, hi, color=c, alpha=0.22, lw=0); dx.plot(t, m, color=c, lw=1.0)
    ax.set_xlim(*spec["xlim"]); plt.setp(ax.get_xticklabels(), visible=False)
    dx.set_xticks(spec["xticks"]); dx.yaxis.set_major_locator(plt.MaxNLocator(3, symmetric=True))
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_ylabel(spec["unit"], labelpad=1, fontsize=6); dx.set_ylabel("Δ", labelpad=1, fontsize=6)
    if last_row:
        dx.set_xlabel(spec["xlabel"], labelpad=1, fontsize=6)
    if legend:
        ax.legend(handles=[Line2D([], [], color=cc, ls=ls, lw=1, label=lb) for (k, cc, ls), lb in zip(pr, (ref, alt))],
                  loc="lower left", bbox_to_anchor=(0.0, 0.99), fontsize=5.3, handlelength=1.6, borderaxespad=0.1, ncol=2, columnspacing=0.8)
    return st["n"]


def paired_marker(ax, cfg: dict, spec: dict, contrast: tuple, last_row: bool) -> None:
    """Per-participant condition means (raw units) joined by a line; condition means on top."""
    term, alt, ref, c, pr = contrast
    m = next(m for m in cfg["h3"]["markers"] if m["key"] == spec["marker"])
    w, kr, ka = probe_wide(cfg, m["source"], m["key"], m["family"], term, raw=True)
    for _, r_ in w.iterrows():
        ax.plot([0, 1], [r_[kr], r_[ka]], color="#bdbdbd", lw=0.4, zorder=1)
    for x, (k, cc, ls) in zip((0, 1), pr):
        ax.scatter(np.full(len(w), x), w[k], s=5, facecolors=cc if ls == "-" else "white", edgecolors=cc, linewidths=0.5, zorder=2)
    mean = [w[kr].mean(), w[ka].mean()]
    ax.plot([0, 1], mean, color="black", lw=1.4, zorder=3)
    for x, (k, cc, ls), mv in zip((0, 1), pr, mean):
        ax.plot([x], [mv], "o", ms=4.2, mfc=cc if ls == "-" else "white", mec="black", mew=0.9, zorder=4)
    ax.set_xlim(-0.35, 1.35); ax.set_xticks([0, 1]); ax.set_xticklabels([ref, alt], fontsize=5.8)
    ax.set_ylabel(spec["unit"], labelpad=1, fontsize=6); ax.tick_params(labelsize=5.4, pad=1, length=1.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))


def signal_grid(cfg: dict, name: str, cols: list, height_mm: float, badge_kind: str = "H3",
                states: tuple = ("spontaneous",), interaction: bool = False, wspace: float = 0.36) -> None:
    """Rows = contrasts (MPH vs PBO, sMW vs OT); columns = signal traces and LMM effect strips.

    cols: dicts with kind 'trace' (file, unit, xlabel, xlim, xticks, title, letter, ...) or
    'strip' (rows: [(marker key, row label)], dot: 'sd' | 'pp', beta: axis unit, title, letter).
    Strips: winning-model beta and 95 % CI (bottom axis), participant differences (top grey axis);
    fill and tint = p_Bonf < .05 as everywhere in the figure set.
    interaction: state rows also show MPH x state (MPH colour) under the state effect; a grey dash
    when the winning model is additive (no interaction term).
    """
    contrasts = contrast_specs(cfg, states); ss = cfg["signals_supp"]; nr = len(contrasts)
    keys = [k for c in cols if c["kind"] == "strip" for k, _ in c["rows"]]
    est = pd.concat([harvest_marker(m, cfg) for m in cfg["h3"]["markers"] if m["key"] in keys]).set_index(["key", "term"])
    fig = new_figure(cfg, height_mm)
    gs = GridSpec(nr, len(cols), figure=fig, width_ratios=[c["w"] for c in cols], left=0.075, right=0.985,
                  top=1 - 0.14 * 92 / height_mm, bottom=0.11 * 92 / height_mm, wspace=wspace, hspace=0.46)
    strips, twins, heads, row_axes, src = {}, [], [], [], []
    for r, con in enumerate(contrasts):
        term, alt, ref, colour, _ = con; first = None
        for j, c in enumerate(cols):
            if c["kind"] == "gap":  # spacer for row labels of the next strip
                continue
            if c["kind"] == "paired":
                ax = fig.add_subplot(gs[r, j]); paired_marker(ax, cfg, c, con, r == nr - 1); top_ax = ax
                first = first or (ax, ax)
            elif c["kind"] == "trace":
                sub = gs[r, j].subgridspec(2, 1, height_ratios=[1, 0.5], hspace=0.08)
                ax = fig.add_subplot(sub[0]); dx = fig.add_subplot(sub[1], sharex=ax)
                draw_trace(ax, dx, c, con, legend=first is None, last_row=r == nr - 1)
                first = first or (ax, dx); top_ax = ax
            else:
                sa = fig.add_subplot(gs[r, j]); spec = [(k, term, lb, colour) for k, lb in c["rows"]]
                if interaction and term != "mph":   # main state effect, then MPH x state underneath
                    xt = "mph_x:" + term.split(":")[1]
                    spec = [r_ for k, lb in c["rows"] for r_ in ((k, term, lb or alt, colour),
                                                                    (k, xt, "× MPH", cfg["colors"]["methylphenidate"]))]
                ys = [i * 1.1 for i in range(len(spec))]; rows = []
                for y, (k, tm, _, cc) in zip(ys, spec):
                    has = (k, tm) in est.index
                    dv = marker_deltas(cfg, k, tm) if has else np.array([])
                    rows.append((y, cc, est.loc[(k, tm)] if has else None, dv))
                    src += [dict(contrast=f"{alt} - {ref}" if tm == term else f"MPH x ({alt} - {ref})", marker=k, unit=c["dot"],
                                 participant_index=i, delta=v) for i, v in enumerate(dv)]
                tw = effect_strip(sa, rows, cfg, ss["dot_lim"][c["dot"]], r == 0, "SD" if c["dot"] == "sd" else "pp")
                twins.append((sa, tw)); strips.setdefault(j, []).append(sa)
                sa.set_ylim(ys[-1] + 0.55, -0.55); sa.set_yticks(ys); sa.set_yticklabels([lb for *_, lb, _ in spec], fontsize=5.6)
                sa.set_xlabel(f"β {alt} − {ref} ({c['beta']})", labelpad=1, fontsize=6); top_ax = sa
                if first is None:
                    first = (sa, sa)
            if r == 0 and c.get("title"):
                heads.append((top_ax, c["title"], c.get("letter")))
        row_axes.append((f"{alt} vs {ref}", colour, first))
    fig.canvas.draw()
    for group in strips.values():
        lim = 1.15 * max(max(abs(v) for v in a_.get_xlim()) for a_ in group)
        for a_ in group:
            a_.set_xlim(-lim, lim)
    for a_, tw in twins:
        tw.set_ylim(a_.get_ylim())
    fig.canvas.draw()
    for nm, c, (a_top, a_bot) in row_axes:   # row bar + name, fitted to the row
        y0, y1 = a_bot.get_position().y0, a_top.get_position().y1
        fig.add_artist(Line2D([0.024, 0.024], [y0, y1], transform=fig.transFigure, color=c, lw=3.2, solid_capstyle="butt"))
        fig.text(0.011, (y0 + y1) / 2, nm, rotation=90, ha="center", va="center", fontsize=8, fontweight="bold")
    for a_, txt, letter in heads:
        bb = a_.get_position()
        fig.text((bb.x0 + bb.x1) / 2, 0.93, txt, ha="center", va="bottom", fontsize=6.8 if letter else 6.2,
                 fontweight="bold" if letter else "normal")
        if letter:
            fig.text(bb.x0 - 0.035, 0.965, letter, ha="left", va="bottom", fontsize=cfg["figure"]["panel_label_size_pt"], fontweight="bold")
    badge(fig, badge_kind, cfg)
    save(fig, name, cfg)
    save_source(pd.DataFrame(src), f"{name}_deltas", cfg)


def fig_arousal(cfg: dict, slow: dict, cache: Path) -> None:
    """Main arousal figure: tonic pupil, heart rate and respiration rate in two rows.

    Row 1: MPH vs PBO (trace + strip). Row 2: OT, sMW and MB on the same axes, the two
    state-vs-OT differences underneath, the state effects (sMW, MB) in one strip and, beside it,
    the MPH x state interaction of the same rows (omitted when the winning model is additive).
    """
    ac, col, ab = cfg["arousal"], cfg["colors"], cfg["state_abbrev"]; ss = cfg["signals_supp"]
    sts = ac["states"]; ot = "on-task"; mphc = col["methylphenidate"]
    # Pupil: the tonic baseline BPD is read from (the QA probe epochs are baseline-corrected to the probe).
    signals = [("bpd_trial_mean", "supp_pupil_bpd.npz", 1, "z", "Baseline pupil", {}),
               ("hr_mean", "supp_ecg_rate.npz", 1, "bpm", "Heart rate", {}),
               ("rsp_rate_mean", "supp_rsp_rate.npz", 1, "rpm", "Respiration rate", {})]
    est = pd.concat([harvest_marker(m, cfg) for m in cfg["h3"]["markers"] if m["key"] in [k for k, *_ in signals]]).set_index(["key", "term"])
    mph_con = contrast_specs(cfg, ())[0]
    fig = new_figure(cfg, ac["height_mm"])
    w = []
    for _ in signals:
        w += [ac["trace_w"], ac["strip_w"], ac["strip_w"], ac["group_gap"]]
    gs = GridSpec(2, len(w) - 1, figure=fig, width_ratios=w[:-1], left=0.075, right=0.99, top=ac["top"], bottom=0.1,
                  wspace=ac["wspace"], hspace=0.52)
    def sym_ticks(a_: plt.Axes, lim: float) -> None:   # three ticks, short labels: narrow strips
        t_ = max(c for c in (0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0) if c <= 0.8 * lim)
        a_.set_xticks([-t_, 0, t_]); a_.set_xticklabels([f"{-t_:g}", "0", f"{t_:g}"])
    src = []; row_first = [None, None]
    stat = lambda k, tm: est.loc[(k, tm)] if (k, tm) in est.index else None
    for g, (key, fn, tsc, unit, title, xo) in enumerate(signals):
        j = 4 * g; spec = {**slow, "file": cache / fn, "t_scale": tsc, "unit": unit, **xo}
        z = np.load(spec["file"]); t = z["t"] * tsc
        # ---- row 1: MPH vs PBO
        sub = gs[0, j].subgridspec(2, 1, height_ratios=[1, 0.5], hspace=0.08)
        ax = fig.add_subplot(sub[0]); dx = fig.add_subplot(sub[1], sharex=ax)
        draw_trace(ax, dx, spec, mph_con, legend=g == 0, last_row=False); row_first[0] = row_first[0] or (ax, dx)
        sa = fig.add_subplot(gs[0, j + 1:j + 3])
        dv = marker_deltas(cfg, key, "mph"); s_ = stat(key, "mph")
        effect_strip(sa, [(0, mphc, s_, dv)], cfg, ss["dot_lim"]["sd"], True, "SD")
        lim = 1.2 * max(abs(s_.lo), abs(s_.hi)); sa.set_xlim(-lim, lim); sym_ticks(sa, lim); sa.set_ylim(0.6, -0.6); sa.set_yticks([])
        sa.set_xlabel("β MPH − PBO (SD)", labelpad=1, fontsize=6)
        src += [dict(contrast="MPH - PBO", marker=key, delta=v) for v in dv]
        bb = ax.get_position()
        fig.text((bb.x0 + bb.x1) / 2, 0.955, title, ha="center", va="bottom", fontsize=6.8, fontweight="bold")
        fig.text(bb.x0 - 0.03, 0.955, "abc"[g], ha="left", va="bottom", fontsize=cfg["figure"]["panel_label_size_pt"], fontweight="bold")
        # ---- row 2: OT, sMW, MB together
        sub = gs[1, j].subgridspec(2, 1, height_ratios=[1, 0.5], hspace=0.08)
        ax = fig.add_subplot(sub[0]); dx = fig.add_subplot(sub[1], sharex=ax); row_first[1] = row_first[1] or (ax, dx)
        sm = spec["sigma_pts"]; base = trace_stats(z, ot, sts[0], sm)
        for k_, c_, st_ in [(ot, col["states"][ot], base)] + [(s2, col["states"][s2], trace_stats(z, ot, s2, sm)) for s2 in sts]:
            m_, e_ = st_[k_]; ax.fill_between(t, m_ - e_, m_ + e_, color=c_, alpha=0.15, lw=0); ax.plot(t, m_, color=c_, lw=1.0)
            if k_ != ot:
                d_, lo_, hi_ = st_["diff"]; dx.fill_between(t, lo_, hi_, color=c_, alpha=0.2, lw=0); dx.plot(t, d_, color=c_, lw=1.0)
        dx.axhline(0, color="#aaa", lw=0.4)
        for a_ in (ax, dx):
            a_.tick_params(labelsize=5.4, pad=1, length=1.5)
            if "window" in z.files:
                a_.axvspan(*(z["window"] * tsc), color="#e8e8e8", lw=0, zorder=0)
        ax.set_xlim(*spec["xlim"]); plt.setp(ax.get_xticklabels(), visible=False); dx.set_xticks(spec["xticks"])
        ax.yaxis.set_major_locator(plt.MaxNLocator(4)); dx.yaxis.set_major_locator(plt.MaxNLocator(3, symmetric=True))
        ax.set_ylabel(unit, labelpad=1, fontsize=6); dx.set_ylabel("Δ", labelpad=1, fontsize=6)
        dx.set_xlabel(spec["xlabel"], labelpad=1, fontsize=6)
        if g == 0:
            ax.legend(handles=[Line2D([], [], color=col["states"][k_], lw=1, label=ab[k_]) for k_ in [ot] + sts],
                      loc="lower left", bbox_to_anchor=(0.0, 0.99), fontsize=5.3, handlelength=1.1, borderaxespad=0.1, ncol=3, columnspacing=0.5,
                      handletextpad=0.3)
        ys = [i * 1.1 for i in range(len(sts))]; axes2 = []
        for off, (hd, pref) in enumerate((("State", "state"), ("MPH × state", "mph_x"))):
            if pref == "mph_x" and all(stat(key, f"{pref}:{s2}") is None for s2 in sts):
                continue   # additive winning model: no interaction to show
            sa = fig.add_subplot(gs[1, j + 1 + off]); rows = []
            for y, s2 in zip(ys, sts):
                s_ = stat(key, f"{pref}:{s2}"); dv = marker_deltas(cfg, key, f"{pref}:{s2}") if s_ is not None else np.array([])
                rows.append((y, col["states"][s2], s_, dv))
                src += [dict(contrast=f"{pref}:{s2}", marker=key, delta=v) for v in dv]
            effect_strip(sa, rows, cfg, ss["dot_lim"]["sd"], False, "SD")   # rows read by colour (legend), as the traces
            sa.set_ylim(ys[-1] + 0.6, -0.6); sa.set_yticks([])
            sa.set_title(hd, fontsize=5.8, pad=10); axes2.append((sa, rows))
            sa.set_xlabel("β (SD)", labelpad=1, fontsize=6)
            if off == 1:
                sa.tick_params(axis="y", length=0)
        lim = 1.2 * max(max(abs(r_[2].lo), abs(r_[2].hi)) for _, rs in axes2 for r_ in rs if r_[2] is not None)
        for sa, _ in axes2:
            sa.set_xlim(-lim, lim); sym_ticks(sa, lim)
    fig.canvas.draw()
    for r, (nm, cs) in enumerate((("MPH vs PBO", [mphc]), (" · ".join(ab[s2] for s2 in sts) + " vs OT", [col["states"][s2] for s2 in sts]))):
        a_top, a_bot = row_first[r]; y0, y1 = a_bot.get_position().y0, a_top.get_position().y1
        step = (y1 - y0) / len(cs)
        for i, c in enumerate(cs):   # one bar segment per contrast colour
            fig.add_artist(Line2D([0.024, 0.024], [y1 - i * step, y1 - (i + 1) * step], transform=fig.transFigure, color=c,
                                  lw=3.2, solid_capstyle="butt"))
        fig.text(0.011, (y0 + y1) / 2, nm, rotation=90, ha="center", va="center", fontsize=8, fontweight="bold")
    badge(fig, "H3", cfg)
    save(fig, "fig_H3_signals_arousal", cfg)
    save_source(pd.DataFrame(src), "fig_H3_signals_arousal_deltas", cfg)


def fig_supp_signals(cfg: dict, which: tuple = ("eeg", "arousal", "pupil", "cardio", "behaviour")) -> None:
    """Supplementary signal figures (P1 ERPs, pupil, cardiorespiratory, behaviour); ``which`` selects them."""
    cache = ANALYSIS_ROOT / cfg["signals"]["cache_dir"]
    dt_slow = 12.0 / (cfg["signals_supp"]["n_points"] - 1)
    sig_slow = cfg["signals_supp"]["smooth_sigma_s"] / dt_slow
    erp = lambda mk, title, letter: dict(kind="trace", w=1.15, file=cache / f"supp_erp_{mk}.npz", unit="µV", xlabel="Time (ms)",
                                         xlim=(-200, 600), title=title, letter=letter)
    strip = lambda rows, title, letter=None, dot="sd", beta="SD", w=0.6: dict(kind="strip", w=w, rows=rows, title=title, letter=letter, dot=dot, beta=beta)
    if "eeg" in which:
      signal_grid(cfg, "figS_signals_eeg_p1_tbr", [
        {**erp("P1_visual", "P1 visual", "a"), "xticks": [0, 200, 400]}, strip([("P1_visual", "")], "Window mean"),
        {**erp("P1_auditory", "P1 auditory", "b"), "xticks": [0, 200, 400]}, strip([("P1_auditory", "")], "Window mean"),
        dict(kind="gap", w=0.12),
        strip([("frontal_theta_beta_ratio", "F"), ("posterior_theta_beta_ratio", "P")], "θ/β ratio", "c", w=0.6)], 92)
    slow = dict(kind="trace", w=1.1, t_scale=1, xlabel="Time to probe (s)", xlim=(-12, 0), xticks=[-12, -8, -4, 0],
                sigma_pts=sig_slow, zero_line=False)
    if "pupil" in which:
      signal_grid(cfg, "figS_signals_pupil", [
        {**slow, "file": cache / "supp_pupil_bpd.npz", "unit": "z", "title": "Baseline pupil", "letter": "a"},
        strip([("bpd_trial_mean", "")], "Baseline pupil"),
        dict(kind="trace", w=1.1, file=cache / "supp_pupil_evoked.npz", unit="z", xlabel="Time (ms)", xlim=(-300, 1200),
             xticks=[0, 500, 1000], title="Evoked pupil (Go)", letter="b"),
        strip([("epd_mean", "")], "Evoked pupil"), dict(kind="gap", w=0.22),
        strip([("blink_rate_trial_mean", "Blink rate"), ("blink_duration_trial_mean", "Blink dur."),
               ("fixation_n", "Fix. n"), ("fixation_duration_mean", "Fix. dur.")], "Blinks & fixations", "c", w=0.75)], 96)
    if "arousal" in which:
      fig_arousal(cfg, {**slow, "file": None}, cache)
    if "cardio" in which:
      ac = cfg["arousal"]   # variability: same contrasts as the main arousal figure, strips only
      signal_grid(cfg, "figS_signals_variability", [
        strip([("hrv_rmssd", "")], "Heart-rate variability (RMSSD)", "a", w=1.0),
        strip([("rrv_RRV_RMSSD", "")], "Respiration-rate variability (RMSSD)", "b", w=1.0)],
        ac["variability_height_mm"], states=tuple(ac["states"]), interaction=False, wspace=ac["variability_wspace"])   # both additive: no MPH x state term
    if "behaviour" in which:
      pair = lambda mk, unit, title, letter: dict(kind="paired", w=0.5, marker=mk, unit=unit, title=title, letter=letter)
      gap = dict(kind="gap", w=cfg["behaviour"]["asterisk_gap_w"])   # room for the asterisk right of each strip
      signal_grid(cfg, "figS_behaviour", [
        pair("RTCV", "RTCV", "RTCV", "a"), strip([("RTCV", "")], None, w=0.62), gap,
        pair("omission_rate", "Omissions (%)", "Omission rate", "b"), strip([("omission_rate", "")], None, dot="pp", beta="log-odds", w=0.62), gap,
        pair("commission_rate", "Commissions (%)", "Commission rate", "c"), strip([("commission_rate", "")], None, dot="pp", beta="log-odds", w=0.62)], 92)


# =============================================================================
# Supplementary - time on task (H1a)
# =============================================================================
def tot_bins(cfg: dict) -> pd.DataFrame:
    """Probe table with a time bin (quartile of time on SART, within each SART) per probe."""
    tc = cfg["time_on_task"]
    d = pd.read_csv(ANALYSIS_ROOT / tc["data"])
    d = d[d["probe_response"].isin(cfg["state_order"])].copy()
    d["bin"] = d.groupby("sart_order")["time_on_sart"].transform(lambda v: pd.qcut(v, tc["n_bins"], labels=False, duplicates="drop"))
    d["x"] = d["bin"] + (d["sart_order"] - 1) * (tc["n_bins"] + 1)   # one empty slot = the rest between SARTs
    return d


def tot_contrast(d: pd.DataFrame, kind: str, nb: int) -> np.ndarray:
    """Per-participant descriptive contrast matching one time-on-task model term (column 'v' = value)."""
    if kind in ("sart", "mph_x_sart"):
        g, by, ref, alt = d, "sart_order", 1, 2
    else:
        g, by, ref, alt = d[d["bin"].isin([0, nb - 1])], "bin", 0, nb - 1
    if not kind.startswith("mph_x"):
        return wide_diff(g, by, ref, alt).to_numpy()
    w = {t: wide_diff(g[g["treatment"] == t], by, ref, alt) for t in ("Placebo", "Methylphenidate")}
    both = w["Placebo"].index.intersection(w["Methylphenidate"].index)
    return (w["Methylphenidate"][both] - w["Placebo"][both]).to_numpy()


def tot_traces(ax, g: pd.DataFrame, cfg: dict, scale: float) -> None:
    """Participant mean +/- SEM per time bin, PBO dashed/hollow and MPH solid/filled, SART 1 and 2 drawn apart."""
    col = cfg["colors"]; nb = cfg["time_on_task"]["n_bins"]
    for trt, c, ls, filled in (("Placebo", col["placebo"], "--", False), ("Methylphenidate", col["methylphenidate"], "-", True)):
        sub = g[g["treatment"] == trt].groupby(["ID", "x"])["v"].mean().unstack()
        m, e = sub.mean() * scale, sub.sem() * scale
        for xs in (m.index[m.index < nb], m.index[m.index > nb]):
            ax.fill_between(xs, (m - e)[xs], (m + e)[xs], color=c, alpha=0.15, lw=0)
            ax.plot(xs, m[xs], color=c, ls=ls, lw=1.0, marker="o", ms=2.4, mfc=c if filled else "white", mec=c, mew=0.7)
    ax.axvline(nb, color="#bbb", lw=0.5, ls=":")
    ax.set_xticks(list(range(nb)) + list(range(nb + 1, 2 * nb + 1)))
    ax.set_xticklabels([])   # quartiles as bare ticks; SART 1 | SART 2 named once underneath
    ax.tick_params(labelsize=5.4, pad=1, length=1.5); ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_xlim(-0.5, 2 * nb + 0.5)


def tot_sart_labels(ax, nb: int) -> None:
    """'SART 1' / 'SART 2' under the quartile ticks."""
    tr = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for x0, lab in ((0, "SART 1"), (nb + 1, "SART 2")):
        ax.text(x0 + (nb - 1) / 2, -0.05, lab, transform=tr, ha="center", va="top", fontsize=5.6)


def tot_title(ax, text: str, colour: str) -> None:
    """Black panel name with a colour bar above (as the H1 paired panels)."""
    ax.set_title(text, fontsize=6.6, fontweight="bold", pad=5)
    ax.plot([0.1, 0.9], [1.02, 1.02], transform=ax.transAxes, color=colour, lw=2.4, clip_on=False, solid_capstyle="butt")


def fig_time_on_task(cfg: dict) -> None:
    """Time on task (H1a): state and performance trajectories over the two SARTs, and their tests.

    a  proportion of each state per quartile of time on SART (SART 1, rest, SART 2), PBO vs MPH.
    b  performance metrics, same layout, each with its four effects underneath.
    c  odds ratios of the four effects for the five states (reference on-task); the preregistered
       H1a term (MPH x SART 2) is the second column. Fill = corrected p < .05.
    """
    tc = cfg["time_on_task"]; col = cfg["colors"]; ab = cfg["state_abbrev"]; nb = tc["n_bins"]
    d = tot_bins(cfg)
    eff = pd.read_csv(ANALYSIS_ROOT / tc["effects"]).set_index(["measure", "effect"])
    effects = [tuple(e) for e in tc["effect_order"]]
    ecol = [tc["time_colour"], col["methylphenidate"], tc["time_colour"], col["methylphenidate"]]
    fig = new_figure(cfg, 130)
    outer = GridSpec(2, 2, figure=fig, width_ratios=[2.25, 1.0], height_ratios=[1.0, 0.9], left=0.125, right=0.985,
                     top=0.92, bottom=0.07, wspace=0.2, hspace=0.2)
    ga = outer[0, 0].subgridspec(2, 3, hspace=0.42, wspace=0.38)
    src = []
    for i, st in enumerate(cfg["state_order"]):
        ax = fig.add_subplot(ga[i // 3, i % 3])
        g = d.assign(v=(d["probe_response"] == st).astype(float))
        g = g.groupby(["ID", "treatment", "x"])["v"].mean().reset_index()
        tot_traces(ax, g, cfg, 100); tot_title(ax, ab[st], col["states"][st])
        if i % 3 == 0:
            ax.set_ylabel("Reports (%)", fontsize=6, labelpad=1)
        tot_sart_labels(ax, nb)
        if i == 0:
            panel_label(ax, "a", cfg, dx=-0.3, dy=1.12)
        src.append(g.assign(measure=st))
    # b - performance, each with its 4-effect forest
    gb = outer[1, :].subgridspec(2, len(tc["performance"]), height_ratios=[1.0, 0.62], hspace=0.6, wspace=0.42)
    for j, (key, lab, sc) in enumerate(tc["performance"]):
        ax = fig.add_subplot(gb[0, j])
        g = d.dropna(subset=[key]).assign(v=lambda x: x[key]).groupby(["ID", "treatment", "x"])["v"].mean().reset_index()
        tot_traces(ax, g, cfg, sc); tot_sart_labels(ax, nb)
        tot_title(ax, lab.split(" (")[0], "#222222"); ax.set_ylabel(lab, fontsize=6, labelpad=1)
        if j == 0:
            panel_label(ax, "c", cfg, dx=-0.3, dy=1.1)
        fx = fig.add_subplot(gb[1, j])
        dv_all = d.dropna(subset=[key]).assign(v=lambda x: x[key] * sc)
        rows, ext = [], []
        for k, ((ekey, elab, dk), c) in enumerate(zip(effects, ecol)):
            r = eff.loc[(key, ekey)]
            st_ = SimpleNamespace(beta=r["estimate"] * sc, lo=r["ci_lower"] * sc, hi=r["ci_upper"] * sc,
                                  p_corr=0.0 if bool(r["significant_corrected"]) else 1.0)
            rows.append((k, c, st_, tot_contrast(dv_all, dk, nb))); ext += [abs(st_.lo), abs(st_.hi)]
        fx.set_ylim(len(effects) - 0.5, -0.5); lim = 1.15 * max(ext); fx.set_xlim(-lim, lim)
        effect_strip(fx, rows, cfg, nice_lim(np.concatenate([r_[3] for r_ in rows]), cfg["strip_dot_percentile"]),
                     j == 0, "RTCV" if sc == 1 else "pp")
        fx.set_yticks(range(len(effects))); fx.set_yticklabels([e[1] for e in effects] if j == 0 else [], fontsize=5.4)
        if j == 0:
            fx.get_yticklabels()[[k for k, e in enumerate(effects) if "H1a" in e[0]][0]].set_fontweight("bold")
        fx.tick_params(axis="x", labelsize=5.2)
        fx.set_xlabel("β (" + ("RTCV" if sc == 1 else "pp") + ")", fontsize=5.8, labelpad=1)
        src.append(g.assign(measure=key))
    # c - state odds-ratio matrix, participant contrasts (pp of reports) embedded
    states = cfg["state_order"][1:]; cols = []
    for (ekey, elab, dk), c in zip(effects, ecol):
        vals, dl = {}, {}
        for st in states:
            r = eff.loc[(st, ekey)]
            vals[ab[st]] = (r["or"], r["or_ci_lower"], r["or_ci_upper"], bool(r["significant_corrected"]))
            dl[ab[st]] = tot_contrast(d.assign(v=(d["probe_response"] == st) * 100.0), dk, nb)
        cols.append((elab.replace(" × ", " ×\n").replace("SART order", "SART\norder"), c, vals, dl))
    axes_c = or_matrix(fig, outer[0, 1].subgridspec(2, 1, height_ratios=[0.17, 1.0], hspace=0.0)[1, 0], [(ab[s_], col["states"][s_]) for s_ in states], cols, cfg, "Odds ratio (vs OT)",
                       "pp", cfg["strip_dot_percentile"])
    h1a = [k for k, e in enumerate(effects) if "H1a" in e[0]][0]
    axes_c[h1a].axvspan(*axes_c[h1a].get_xlim(), color=ecol[h1a], alpha=tc["h1a_tint"], lw=0, zorder=-1)
    axes_c[h1a].plot([0.08, 0.92], [1.0, 1.0], transform=axes_c[h1a].transAxes, color=ecol[h1a], lw=2.0, clip_on=False,
                     solid_capstyle="butt", zorder=12)
    panel_label(axes_c[0], "b", cfg, dx=-0.5, dy=1.12)
    fig.legend(handles=[Line2D([], [], color=col["placebo"], ls="--", marker="o", mfc="white", ms=2.4, lw=1, label="PBO"),
                        Line2D([], [], color=col["methylphenidate"], marker="o", ms=2.4, lw=1, label="MPH")],
               loc="upper left", bbox_to_anchor=(0.1, 0.995), ncol=2, fontsize=5.6, handlelength=1.8, columnspacing=0.8, frameon=False)
    badge(fig, "H1a", cfg)
    save(fig, "figS_time_on_task", cfg)
    save_source(pd.concat(src, ignore_index=True), "figS_time_on_task_bins", cfg)


# =============================================================================
# Supplementary - task modality (exploratory)
# =============================================================================
def or_matrix(fig, gs_cell, rows: list, cols: list, cfg: dict, xlabel: str, dot_unit: str = "pp",
              dot_q: float = 95, titles: bool = True) -> list:
    """Small-multiple odds-ratio forests in the strip grammar: rows = (label, colour swatch); cols =
    (header, colour, {row: (or, lo, hi, sig[, colour])}, {row: participant deltas} or None).
    Bottom axis = OR (log, symmetric around 1, shared); top grey axis = participant differences."""
    sub = gs_cell.subgridspec(1, len(cols), wspace=0.14); axes = []
    lo = [v[1] for _, _, vals, _ in cols for v in vals.values()]; hi = [v[2] for _, _, vals, _ in cols for v in vals.values()]
    lim = sym_log_lim(lo, hi)
    alld = [x for _, _, _, dl in cols if dl for a_ in dl.values() for x in np.asarray(a_, float)]
    dlim = nice_lim(np.array(alld), dot_q) if alld else 1.0
    for k, (head, c0, vals, dl) in enumerate(cols):
        ax = fig.add_subplot(sub[0, k]); axes.append(ax); ax.set_xscale("log"); ax.set_xlim(lim)
        ax.set_ylim(len(rows) - 0.5, -0.5); srows = []
        for y, (lab, _) in enumerate(rows):
            if lab not in vals:
                srows.append((y, "#bbbbbb", None, [])); continue
            o, l, h, sig = vals[lab][:4]; c = vals[lab][4] if len(vals[lab]) > 4 else c0
            srows.append((y, c, SimpleNamespace(beta=o, lo=l, hi=h, p_corr=0.0 if sig else 1.0),
                          dl.get(lab, []) if dl else []))
        tw = effect_strip(ax, srows, cfg, dlim, k == 0 and bool(dl), dot_unit, log=True)
        if not dl:
            tw.set_xticks([]); tw.spines["top"].set_visible(False)
        set_or_ticks(ax, lim)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows] if k == 0 else [], fontsize=5.8)
        ax.tick_params(axis="y", length=0, pad=9); ax.tick_params(axis="x", labelsize=5.2)
        if titles:   # header above the participant axis (its tick labels sit between header and panel)
            # same offset (points) in every column, clear of the participant tick labels and axis label
            ax.annotate(head, xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 20 if any(c_[3] for c_ in cols) else 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=5.9)
    axes[0].set_xlabel(xlabel, fontsize=5.8, labelpad=1, loc="left")
    tr = mtransforms.blended_transform_factory(axes[0].transAxes, axes[0].transData) + \
        mtransforms.ScaledTranslation(-4 / 72, 0, fig.dpi_scale_trans)
    for y, (_, sw) in enumerate(rows):
        if sw:
            axes[0].plot([0, 0], [y - 0.3, y + 0.3], transform=tr, color=sw, lw=2.6, clip_on=False, solid_capstyle="butt")
    return axes


def wide_diff(d: pd.DataFrame, by: str, ref, alt, value: str = "v") -> pd.Series:
    """Per-participant mean of `value` at alt minus at ref (participants with both levels only)."""
    w = d[d[by].isin([ref, alt])].groupby(["ID", by])[value].mean().unstack().dropna()
    return w[alt] - w[ref]


def fig_modality(cfg: dict) -> None:
    """Task modality (H1b): MPH − PBO report difference per state for auditory vs visual SART (a), GEE ORs (b)."""
    mc = cfg["modality"]; col = cfg["colors"]; ab = cfg["state_abbrev"]
    d = pd.read_csv(ANALYSIS_ROOT / mc["per_subject"])
    co = pd.read_csv(ANALYSIS_ROOT / mc["coefficients"])
    from scipy import stats
    fig = new_figure(cfg, mc["height_mm"])
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0], left=0.075, right=0.985, top=0.76, bottom=0.13, wspace=0.3)
    ax = fig.add_subplot(outer[0, 0]); ax.axhline(0, color="#777", ls=(0, (3, 2)), lw=0.55, zorder=0)
    diffs = {(st, mod): (lambda w: (w["Methylphenidate"] - w["Placebo"]).dropna())(
                 d[(d["probe_response"] == st) & (d["modality"] == mod)].pivot_table(index="ID", columns="treatment", values="proportion") * 100)
             for st in cfg["state_order"] for mod in ("Auditory", "Visual")}
    ylim_ = nice_lim(np.concatenate([v.to_numpy() for v in diffs.values()]), mc["dot_percentile"])
    for i, st in enumerate(cfg["state_order"]):   # participants: grey, paired auditory -> visual, beyond the limit -> edge triangle
        a_, v_ = diffs[(st, "Auditory")], diffs[(st, "Visual")]; both = a_.index.intersection(v_.index)
        xa, xv = i - mc["dodge"], i + mc["dodge"]
        for sid in both:
            ax.plot([xa, xv], np.clip([a_[sid], v_[sid]], -ylim_, ylim_), color=mc["dot_colour"], lw=0.3, alpha=0.5, zorder=1)
        for x_, ser in ((xa, a_), (xv, v_)):
            y_ = ser.to_numpy(); out = np.abs(y_) > ylim_
            ax.scatter(np.full((~out).sum(), x_), y_[~out], s=2.2, color=mc["dot_colour"], alpha=0.6, lw=0, zorder=1)
            for sgn, mk_ in ((1, "^"), (-1, "v")):
                k_ = out & (np.sign(y_) == sgn)
                ax.scatter(np.full(k_.sum(), x_), np.full(k_.sum(), sgn * ylim_), s=5, marker=mk_, color=mc["dot_colour"],
                           lw=0, zorder=1, clip_on=False)
    ax.set_ylim(-ylim_ * 1.03, ylim_ * 1.03)
    for i, st in enumerate(cfg["state_order"]):
        c = col["states"][st]; ys = []
        for dx_, mod, mk in ((-mc["dodge"], "Auditory", "o"), (mc["dodge"], "Visual", "s")):
            v = diffs[(st, mod)]; m = v.mean(); h = stats.t.ppf(0.975, len(v) - 1) * v.sem(); ys.append(m)
            ax.plot([i + dx_] * 2, [m - h, m + h], color=c, lw=1.1, solid_capstyle="butt")
            ax.plot([i + dx_], [m], mk, ms=4.0, mfc=c, mec=c, mew=1.0, zorder=3)
        ax.plot([i - mc["dodge"], i + mc["dodge"]], ys, color=c, lw=0.7)
    ax.set_xticks(range(len(cfg["state_order"]))); ax.set_xticklabels([ab[s_] for s_ in cfg["state_order"]], fontsize=5.8)
    ax.set_xlim(-0.6, len(cfg["state_order"]) - 0.4); ax.tick_params(labelsize=5.4, pad=1, length=1.5)
    ax.set_ylabel("MPH − PBO (reports, pp)", fontsize=6, labelpad=1)
    pa = ax.get_position(); ax.set_position([pa.x0, pa.y0, pa.width, mc["panel_a_top"] - pa.y0])   # a needs no header room
    panel_label(ax, "a", cfg, dx=-0.1, dy=1.04)
    alpha = cfg["h1"]["alpha"]; states = cfg["state_order"][1:]; cols = []
    dm = d.assign(v=d["proportion"] * 100)
    def mod_contrast(st: str, kind: str) -> np.ndarray:
        e = {m_: wide_diff(dm[(dm["probe_response"] == st) & (dm["modality"] == m_)], "treatment", "Placebo", "Methylphenidate")
             for m_ in ("Auditory", "Visual")}
        if kind == "mph_aud":
            return e["Auditory"].to_numpy()
        if kind == "vis_pbo":
            return wide_diff(dm[(dm["probe_response"] == st) & (dm["treatment"] == "Placebo")], "modality", "Auditory", "Visual").to_numpy()
        both = e["Auditory"].index.intersection(e["Visual"].index)
        return (e["Visual"][both] - e["Auditory"][both]).to_numpy()
    for pref, head, ck, dk in mc["terms"]:
        c = col.get(ck, mc["neutral_colour"]); vals, dl = {}, {}
        for i, st in enumerate(states):
            r = co[(co["coefficient"] == f"{pref}{i + 1}") & (co["mental_state"] == st)].iloc[0]
            vals[ab[st]] = (np.exp(r["estimate"]), np.exp(r["ci_lower"]), np.exp(r["ci_upper"]), r["pvalue"] * mc["n_comparisons"] < alpha)
            dl[ab[st]] = mod_contrast(st, dk)
        cols.append((head, c, vals, dl))
    axes = or_matrix(fig, outer[0, 1], [(ab[s_], col["states"][s_]) for s_ in states], cols, cfg, "Odds ratio (vs OT)",
                     "pp", cfg["strip_dot_percentile"])
    panel_label(axes[0], "b", cfg, dx=-0.55, dy=1.3)
    ax.legend(handles=[Line2D([], [], color="#444", marker="o", ls="", ms=3.6, label="Auditory SART"),
                       Line2D([], [], color="#444", marker="s", ls="", ms=3.6, label="Visual SART")],
              loc="upper right", ncol=2, fontsize=5.6, frameon=False, columnspacing=1.2, handletextpad=0.3)
    badge(fig, "H1b", cfg)
    save(fig, "figS_modality", cfg)
    save_source(co, "figS_modality_coefficients", cfg)


# =============================================================================
# Supplementary - blinding and perceived drug effect (exploratory)
# =============================================================================
def fig_perceived_drug(cfg: dict) -> None:
    """Blinding (a), perceived drug effect by treatment (b), states by perceived effect (c), GEE ORs (d)."""
    pc = cfg["perceived_drug"]; col = cfg["colors"]; ab = cfg["state_abbrev"]
    ct = pd.read_csv(ANALYSIS_ROOT / pc["contingency"], index_col=0)
    pr = pd.read_csv(ANALYSIS_ROOT / pc["probes"], low_memory=False)
    pr = pr[pr["probe_response"].isin(cfg["state_order"])].dropna(subset=["perceived_drug", "treatment"])
    co = pd.read_csv(ANALYSIS_ROOT / pc["coefficients"]); co = co[co["model"] == pc["model"]]
    fig = new_figure(cfg, 56)
    gs = GridSpec(1, 4, figure=fig, width_ratios=[0.75, 0.6, 1.0, 1.1], left=0.065, right=0.985, top=0.76, bottom=0.15, wspace=0.42)
    # a - belief vs actual
    ax = fig.add_subplot(gs[0, 0]); trts = ["Placebo", "Methylphenidate"]; short = {"Placebo": "PBO", "Methylphenidate": "MPH"}
    for i, act in enumerate(trts):
        tot = ct.loc[act].sum()
        for j, bel in enumerate(trts):
            n = ct.loc[act, bel]; frac = n / tot; hit = act == bel
            ax.add_patch(plt.Rectangle((j, i), 1, 1, fc=col["methylphenidate"] if act == "Methylphenidate" else col["placebo"],
                                       alpha=0.15 + 0.6 * frac, ec="white", lw=1.5))
            ax.text(j + 0.5, i + 0.5, f"{n}\n{frac:.0%}", ha="center", va="center", fontsize=6.2,
                    fontweight="bold" if hit else "normal", color="white" if frac > 0.55 else "black")
    ax.set_xlim(0, 2); ax.set_ylim(2, 0); ax.set_xticks([0.5, 1.5]); ax.set_yticks([0.5, 1.5])
    ax.set_xticklabels([short[t] for t in trts], fontsize=5.8); ax.set_yticklabels([short[t] for t in trts], fontsize=5.8)
    ax.set_xlabel("Believed", fontsize=6, labelpad=1); ax.set_ylabel("Received", fontsize=6, labelpad=1)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, pad=2); panel_label(ax, "a", cfg, dx=-0.3, dy=1.06)
    # b - perceived drug effect, paired by participant
    ax = fig.add_subplot(gs[0, 1])
    w = pr.groupby(["ID", "treatment"])["perceived_drug"].mean().unstack().dropna()
    for _, r_ in w.iterrows():
        ax.plot([0, 1], [r_["Placebo"], r_["Methylphenidate"]], color="#c8c8c8", lw=0.45, zorder=1)
    ax.scatter(np.zeros(len(w)), w["Placebo"], s=6, facecolors="white", edgecolors=col["placebo"], lw=0.6, zorder=2)
    ax.scatter(np.ones(len(w)), w["Methylphenidate"], s=6, color=col["methylphenidate"], lw=0, zorder=2)
    ax.plot([0, 1], [w["Placebo"].mean(), w["Methylphenidate"].mean()], color="black", lw=1.3, zorder=4)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["PBO", "MPH"], fontsize=5.8); ax.set_xlim(-0.35, 1.35); ax.set_ylim(0.5, 9.3)
    ax.set_yticks([1, 3, 5, 7, 9]); ax.set_ylabel("Perceived drug effect (1–9)", fontsize=6, labelpad=1)
    ax.tick_params(labelsize=5.4, pad=1, length=1.5); panel_label(ax, "b", cfg, dx=-0.45, dy=1.06)
    # c - states by perceived-effect bin
    ax = fig.add_subplot(gs[0, 2])
    pr["bin"] = pd.cut(pr["perceived_drug"], pc["bin_edges"], labels=False, include_lowest=True)
    ends = []
    for st in cfg["state_order"]:
        g = pr.assign(v=(pr["probe_response"] == st) * 100.0).groupby(["ID", "bin"])["v"].mean().unstack()
        m, e = g.mean(), g.sem(); c = col["states"][st]
        ax.fill_between(m.index, m - e, m + e, color=c, alpha=0.15, lw=0)
        ax.plot(m.index, m, color=c, lw=1.1, marker="o", ms=2.6); ends.append([m.iloc[-1], st, m.index[-1]])
    ends.sort(); gap = 3.2   # end labels pushed apart (percentage points) so close lines stay readable
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
    for y, st, x in ends:
        ax.text(x + 0.12, y, ab[st], fontsize=5.4, va="center", color="black")
    ax.set_xticks(range(len(pc["bin_labels"]))); ax.set_xticklabels(pc["bin_labels"], fontsize=5.6); ax.set_xlim(-0.2, len(pc["bin_labels"]) - 0.4)
    ax.set_xlabel("Perceived drug effect", fontsize=6, labelpad=1); ax.set_ylabel("Reports (%)", fontsize=6, labelpad=1)
    ax.tick_params(labelsize=5.4, pad=1, length=1.5); panel_label(ax, "c", cfg, dx=-0.25, dy=1.06)
    # d - ORs: treatment and perceived effect, same model
    states = cfg["state_order"][1:]; cols = []
    for et, head, c in (("treatment", "MPH", col["methylphenidate"]), ("perceived_drug", "Perceived (per SD)", "#5a5a5a")):
        vals, dl = {}, {}
        for st in states:
            r = co[(co["mental_state"] == st) & (co["effect_type"] == et)].iloc[0]
            vals[ab[st]] = (np.exp(r["estimate"]), np.exp(r["ci_lower"]), np.exp(r["ci_upper"]), bool(r["significant_corrected"]))
            dl[ab[st]] = wide_diff(pr.assign(v=(pr["probe_response"] == st) * 100.0), "treatment", "Placebo", "Methylphenidate").to_numpy()
        cols.append((head, c, vals, dl if et == "treatment" else None))   # a continuous covariate has no paired contrast
    axes = or_matrix(fig, gs[0, 3], [(ab[s_], col["states"][s_]) for s_ in states], cols, cfg, "Odds ratio (vs OT)",
                     "pp", cfg["strip_dot_percentile"])
    panel_label(axes[0], "d", cfg, dx=-0.6, dy=1.06)
    badge(fig, "exploratory", cfg)
    save(fig, "figS_perceived_drug", cfg)
    save_source(w.reset_index(), "figS_perceived_drug_participants", cfg)


# =============================================================================
# Supplementary - immersion (H2) and confidence (exploratory)
# =============================================================================
def fig_depth_confidence(cfg: dict) -> None:
    """Immersion (H2, preregistered) and confidence (exploratory), one row each.

    Left: participant mean rating, paired PBO -> MPH. Right: ordinal-GEE odds ratios of the winning model
    (sign-corrected: OR > 1 = higher rating) with the participant differences embedded (rating points):
    MPH - PBO, state - OT (both sessions pooled) and, for the interaction, (MPH - PBO) at the state minus at OT.
    """
    sys.path[:0] = [str(ANALYSIS_ROOT / "05_behavioral"), str(ANALYSIS_ROOT / "05_behavioral" / "scripts")]
    from make_depth_confidence_summary import load_gee_panel_inputs
    dc = cfg["depth_confidence"]; col = cfg["colors"]; ab = cfg["state_abbrev"]; alpha = cfg["h1"]["alpha"]
    states = cfg["state_order"][1:]
    fig = new_figure(cfg, dc["height_mm"])
    loaded = [load_gee_panel_inputs(str(ANALYSIS_ROOT / row["stats_dir"]), row["measure"]) for row in dc["rows"]]
    n_or = [2 if w_ == "M2_interaction" else 1 for _, _, w_ in loaded]
    # one row: [paired | OR columns] per measure, groups sized by their number of panels
    outer = GridSpec(1, len(dc["rows"]), figure=fig, width_ratios=[dc["paired_w"] + k for k in n_or],
                     left=0.055, right=0.985, top=0.74, bottom=0.17, wspace=0.2)
    out = []
    for r, (row, (scores, co, win)) in enumerate(zip(dc["rows"], loaded)):
        co = co[co["model"] == win]; sc = scores.rename(columns={row["measure"]: "v"})
        grp = outer[0, r].subgridspec(1, 2, width_ratios=[dc["paired_w"], n_or[r]], wspace=dc["group_wspace"] / (n_or[r] + 1))
        ax = fig.add_subplot(grp[0, 0])
        w = sc.groupby(["ID", "treatment"])["v"].mean().unstack().dropna()
        for _, r_ in w.iterrows():
            ax.plot([0, 1], [r_["Placebo"], r_["Methylphenidate"]], color="#c8c8c8", lw=0.45, zorder=1)
        ax.scatter(np.zeros(len(w)), w["Placebo"], s=6, facecolors="white", edgecolors=col["placebo"], lw=0.6, zorder=2)
        ax.scatter(np.ones(len(w)), w["Methylphenidate"], s=6, color=col["methylphenidate"], lw=0, zorder=2)
        ax.plot([0, 1], [w["Placebo"].mean(), w["Methylphenidate"].mean()], color="black", lw=1.3, zorder=4)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["PBO", "MPH"], fontsize=5.8); ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(1, 4); ax.set_yticks([1, 2, 3, 4]); ax.set_ylabel(row["ylabel"], fontsize=6, labelpad=1)
        ax.tick_params(labelsize=5.4, pad=1, length=1.5)
        get = lambda name: co[co["coefficient"] == name].iloc[0]
        def orv(rr, c):
            return (np.exp(rr["estimate"]), np.exp(rr["ci_lower"]), np.exp(rr["ci_upper"]), rr["pvalue_corrected"] < alpha, c)
        main = {"MPH": orv(get(dc["mph_term"]), col["methylphenidate"])}
        dmain = {"MPH": wide_diff(sc, "treatment", "Placebo", "Methylphenidate").to_numpy()}
        pooled = sc.groupby(["ID", "probe_response"])["v"].mean().reset_index()
        for s_ in states:
            main[ab[s_]] = orv(get(f"probe_response[T.{s_}]"), col["states"][s_])
            dmain[ab[s_]] = wide_diff(pooled, "probe_response", "on-task", s_).to_numpy()
        cols = [("Main effects", "#5a5a5a", main, dmain)]
        if win == "M2_interaction":
            te = {s_: wide_diff(sc[sc["probe_response"] == s_], "treatment", "Placebo", "Methylphenidate") for s_ in cfg["state_order"]}
            inter, dint = {}, {}
            for s_ in states:
                both = te[s_].index.intersection(te["on-task"].index)
                inter[ab[s_]] = orv(get(f"treatment[T.Methylphenidate]:probe_response[T.{s_}]"), col["states"][s_])
                dint[ab[s_]] = (te[s_][both] - te["on-task"][both]).to_numpy()
            cols.append(("MPH × state", "#5a5a5a", inter, dint))
        or_matrix(fig, grp[0, 1], [("MPH", col["methylphenidate"])] + [(ab[s_], col["states"][s_]) for s_ in states],
                  cols, cfg, "Odds ratio (higher rating)", "points", cfg["strip_dot_percentile"])
        # group title with a bar (as the panel names elsewhere) and the group's own status badge
        bb = outer[0, r].get_position(fig)
        fig.text(bb.x0 - 0.035, 0.955, "ab"[r], ha="left", va="center", fontsize=cfg["figure"]["panel_label_size_pt"], fontweight="bold")
        fig.text(bb.x0, 0.955, row["title"], ha="left", va="center", fontsize=7, fontweight="bold")
        fig.add_artist(Line2D([bb.x0, bb.x1], [0.915, 0.915], transform=fig.transFigure, color="#222222", lw=2.0, solid_capstyle="butt"))
        badge(fig, row["badge"], cfg, x=bb.x1, y=0.985)
        out.append(co.assign(measure=row["measure"], winning_model=win))
    save(fig, "figS_depth_confidence", cfg)
    save_source(pd.concat(out), "figS_depth_confidence_coefficients", cfg)

# =============================================================================
# Supplementary - error-rate window sensitivity (exploratory)
# =============================================================================
def fig_error_windows(cfg: dict) -> None:
    """GLMM β (M1_additive) for omission/commission across pre-probe windows: MPH (top), states vs OT (bottom)."""
    ew = cfg["error_windows"]; col = cfg["colors"]; ab = cfg["state_abbrev"]
    b = pd.read_csv(ANALYSIS_ROOT / ew["trajectory"]); b = b[b["model"] == ew["model"]]
    wins = [w for w, _ in ew["windows"]]; xs = np.arange(len(wins))
    fig = new_figure(cfg, ew["height_mm"])
    gs = GridSpec(2, len(ew["measures"]), figure=fig, height_ratios=[1, 2.2], left=0.08, right=0.985, top=0.86, bottom=0.1,
                  hspace=0.18, wspace=0.28)
    states = cfg["state_order"][1:]
    for j, (meas, head) in enumerate(ew["measures"]):
        d = b[b["measure"] == meas]
        for r, (labels, colours) in enumerate(((["Methylphenidate"], [col["methylphenidate"]]),
                                               (states, [col["states"][s] for s in states]))):
            ax = fig.add_subplot(gs[r, j])
            ax.axvspan(-0.35, 0.35, color="#eeeeee", lw=0, zorder=0)   # confirmatory window
            ax.axhline(0, color="#777", ls=(0, (3, 2)), lw=0.55, zorder=0)
            off = np.linspace(-1, 1, len(labels)) * ew["dodge"] if len(labels) > 1 else [0.0]
            for lab, c, dx_ in zip(labels, colours, off):
                e = d[d["coef_label"] == lab].set_index("window").loc[wins]
                ax.plot(xs + dx_, e["estimate"], color=c, lw=1.4 if r == 0 else 0.9, zorder=2)
                for k, (_, rr) in enumerate(e.iterrows()):
                    ax.plot([xs[k] + dx_] * 2, [rr["ci_lower"], rr["ci_upper"]], color=c, lw=1.1, solid_capstyle="butt", zorder=2)
                    sig = bool(rr["significant_corrected"])
                    ax.plot([xs[k] + dx_], [rr["estimate"]], "o", ms=3.8 if r == 0 else 3.2, mfc=c if sig else "white",
                            mec=c, mew=1.0, zorder=3)
                    if sig:   # state panels: dodged series, so the asterisk takes the series colour
                        sig_mark(ax, xs[k] + dx_, rr["ci_upper"], cfg, vertical=True, color="black" if r == 0 else c)
            ax.set_xlim(-0.5, len(wins) - 0.5); ax.set_xticks(xs)
            ax.set_xticklabels([l for _, l in ew["windows"]] if r == 1 else [], fontsize=5.8)
            ax.tick_params(labelsize=5.4, pad=1, length=1.5); ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            if j == 0:
                ax.set_ylabel("MPH, β (log-odds)" if r == 0 else "State vs OT, β (log-odds)", fontsize=6, labelpad=1)
            if r == 0:
                ax.set_title(head, fontsize=6.4, fontweight="bold", pad=ew["title_pad_pt"])   # clears the asterisk row
                panel_label(ax, "ab"[j], cfg, dx=-0.12, dy=1.12)
            else:
                ax.set_xlabel("Pre-probe window (trials)", fontsize=6, labelpad=1)
    fig.legend(handles=[Line2D([], [], color=col["methylphenidate"], lw=1.4, marker="o", ms=3.2, label="MPH")] +
               [Line2D([], [], color=col["states"][s_], lw=0.9, marker="o", ms=3.2, label=ab[s_]) for s_ in states],
               loc="upper left", bbox_to_anchor=(0.08, 0.995), ncol=6, fontsize=5.6, frameon=False, handlelength=1.6, columnspacing=1.0)
    badge(fig, "exploratory", cfg)
    save(fig, "figS_error_windows", cfg)
    save_source(b[b["measure"].isin([m for m, _ in ew["measures"]])], "figS_error_windows_coefficients", cfg)


# =============================================================================
# Supplementary - variance time course (exploratory)
# =============================================================================
def vtc_examples(cfg: dict) -> pd.DataFrame:
    """Trial-level VTC for the example participants, computed with the pipeline's own compute_vtc_markers
    (VTC is computed within participant x task, so restricting to those participants is exact). Cached."""
    vc = cfg["vtc"]; out = ANALYSIS_ROOT / cfg["signals"]["cache_dir"] / "vtc_examples.csv"
    if out.exists():
        return pd.read_csv(out)
    import importlib.util
    sys.path[:0] = [str(ANALYSIS_ROOT / "05_behavioral"), str(ANALYSIS_ROOT / "05_behavioral" / "scripts")]
    spec = importlib.util.spec_from_file_location("vtc12", ANALYSIS_ROOT / "05_behavioral" / "scripts" / "12_vtc_analysis.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    df = mod.load_data(); df = df[df["ID"].isin([e[0] for e in vc["examples"]])]
    _, _, tr = mod.compute_vtc_markers(df)
    tr = tr[tr["vtc_smoothed"].notna() & tr["time_on_sart"].notna()]
    tr = tr[["ID", "session", "task", "treatment", "segment", "time_on_sart", "vtc_raw", "vtc_smoothed", "vtc_median", "zone_state"]]
    tr.to_csv(out, index=False)
    return tr


def fig_vtc(cfg: dict) -> None:
    """Example VTC sessions (a) and the full-segment LMM with participant differences embedded (b)."""
    from scipy import stats
    vc = cfg["vtc"]; col = cfg["colors"]; ab = cfg["state_abbrev"]; alpha = cfg["h3"]["alpha"]
    tcol = {"Placebo": col["placebo"], "Methylphenidate": col["methylphenidate"]}
    ex = vtc_examples(cfg)
    fig = new_figure(cfg, vc["height_mm"])
    outer = GridSpec(1, 3, figure=fig, width_ratios=[2.6, 0.42, 1.0], left=0.075, right=0.985, top=0.84, bottom=0.12, wspace=0.3)
    rows = [(e, trt) for e in vc["examples"] for trt in ("Placebo", "Methylphenidate")]
    ga = outer[0, 0].subgridspec(len(rows), 1, hspace=0.25)
    for i, ((sid, task, name), trt) in enumerate(rows):
        ax = fig.add_subplot(ga[i, 0]); c = tcol[trt]
        d = ex[(ex["ID"] == sid) & (ex["task"] == task) & (ex["treatment"] == trt)].sort_values("time_on_sart")
        x = np.arange(len(d)); out_ = (d["zone_state"] == "out_zone").to_numpy()
        ax.fill_between(x, 0, vc["ymax"], where=out_, color=c, alpha=0.16, lw=0, step="mid")
        ax.plot(x, d["vtc_raw"], color="#c4c4c4", lw=0.35)
        ax.plot(x, d["vtc_smoothed"], color=c, lw=1.0, ls="-" if trt == "Methylphenidate" else (0, (3, 1.5)))
        ax.axhline(d["vtc_median"].iloc[0], color="#555", lw=0.5, ls=(0, (1, 1.5)))
        ax.set_ylim(0, vc["ymax"]); ax.set_xlim(0, len(d)); ax.tick_params(labelsize=5.2, pad=1, length=1.5)
        ax.set_yticks([0, 2]); ax.set_ylabel("|RT z|", fontsize=6, labelpad=1)
        # condition tag inside the panel: colour swatch in the trace's line style + black text (as the legends)
        ax.plot([0.008, 0.035], [0.88, 0.88], transform=ax.transAxes, color=c, lw=1.2,
                ls="-" if trt == "Methylphenidate" else (0, (3, 1.5)), clip_on=False)
        ax.text(0.042, 0.88, ("MPH" if trt == "Methylphenidate" else "PBO") + f" · session {d['session'].iloc[0].upper()}",
                transform=ax.transAxes,
                fontsize=5.8, va="center", ha="left", fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
        if i < len(rows) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Go trial", fontsize=6, labelpad=1)
        if i == 0:
            panel_label(ax, "a", cfg, dx=-0.07, dy=1.3)
    # one vertical bold title per example participant, with a bar spanning its two rows (as the signal figures)
    for k, (sid, task, name) in enumerate(vc["examples"]):
        y1 = ga[2 * k, 0].get_position(fig).y1; y0 = ga[2 * k + 1, 0].get_position(fig).y0
        fig.add_artist(Line2D([0.026, 0.026], [y0, y1], transform=fig.transFigure, color="#222222", lw=3.2, solid_capstyle="butt"))
        fig.text(0.012, (y0 + y1) / 2, name, rotation=90, ha="center", va="center", fontsize=6.6, fontweight="bold")
    # b - forest of the LMM (full segment) with the participant differences embedded (as the other strips).
    #     The in/out split is a median pooled over both sessions, so a participant's PBO and MPH proportions are
    #     complementary (sum ~100 %): only the paired difference is informative, which is what the dots show.
    from types import SimpleNamespace
    m = pd.read_csv(ANALYSIS_ROOT / vc["markers"]); m["v"] = m["prop_out_zone"] * 100
    states = cfg["state_order"][1:]
    r = pd.read_csv(ANALYSIS_ROOT / vc["coefficients"])
    r = r[(r["measure"] == "prop_out_zone") & (r["model"] == vc["model"])].set_index("coefficient")
    def diff(colname, ref, alt):
        w = m[m[colname].isin([ref, alt])].groupby(["ID", colname])["v"].mean().unstack().dropna()
        return (w[alt] - w[ref]).to_numpy()
    spec = [("MPH", col["methylphenidate"], "treatment[T.Methylphenidate]", diff("treatment", "Placebo", "Methylphenidate"))]
    spec += [(ab[s_], col["states"][s_], f"mental_state[T.{s_}]", diff("probe_response", "on-task", s_)) for s_ in states]
    # b - paired participant proportions (full segment); complementary by construction, kept to show the data
    w = m.groupby(["ID", "treatment"])["v"].mean().unstack().dropna()
    ax = fig.add_subplot(outer[0, 1])
    for _, r_ in w.iterrows():
        ax.plot([0, 1], [r_["Placebo"], r_["Methylphenidate"]], color="#c8c8c8", lw=0.45, zorder=1)
    ax.scatter(np.zeros(len(w)), w["Placebo"], s=6, facecolors="white", edgecolors=col["placebo"], lw=0.6, zorder=2)
    ax.scatter(np.ones(len(w)), w["Methylphenidate"], s=6, color=col["methylphenidate"], lw=0, zorder=2)
    ax.plot([0, 1], [w["Placebo"].mean(), w["Methylphenidate"].mean()], color="black", lw=1.3, zorder=4)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["PBO", "MPH"], fontsize=5.8); ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel("Out of the zone (%)", fontsize=6, labelpad=1); ax.tick_params(labelsize=5.4, pad=1, length=1.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4)); panel_label(ax, "b", cfg, dx=-0.9, dy=1.12)
    ax = fig.add_subplot(outer[0, 2]); rows = []
    for y, (lab, c, nm, dv) in enumerate(spec):
        e = r.loc[nm]
        rows.append((y, c, SimpleNamespace(beta=e["estimate"] * 100, lo=e["ci_lower"] * 100, hi=e["ci_upper"] * 100,
                                           p_corr=e["pvalue_corrected"]), dv))
    ax.set_ylim(len(spec) - 0.5, -0.5)
    lim = 1.15 * max(max(abs(rr[2].lo), abs(rr[2].hi)) for rr in rows); ax.set_xlim(-lim, lim)
    effect_strip(ax, rows, cfg, vc["dot_lim_pp"], True, "pp")
    ax.set_yticks(range(len(spec))); ax.set_yticklabels([sp_[0] for sp_ in spec], fontsize=5.8); ax.tick_params(axis="y", pad=9)
    ax.set_xlabel("β (pp)", fontsize=5.8, labelpad=1)
    tr = mtransforms.blended_transform_factory(ax.transAxes, ax.transData) + \
        mtransforms.ScaledTranslation(-4 / 72, 0, fig.dpi_scale_trans)
    for y, (_, sw, _, _) in enumerate(spec):
        ax.plot([0, 0], [y - 0.3, y + 0.3], transform=tr, color=sw, lw=2.6, clip_on=False, solid_capstyle="butt")
    panel_label(ax, "c", cfg, dx=-0.32, dy=1.12)
    out = [r.reset_index()]
    fig.legend(handles=[Patch(fc=col["placebo"], alpha=0.25, label="Out of the zone"),
                        Line2D([], [], color="#c4c4c4", lw=0.8, label="Trial |RT z|"),
                        Line2D([], [], color="#555", lw=1.0, label="VTC (smoothed)"),
                        Line2D([], [], color="#555", lw=0.6, ls=(0, (1, 1.5)), label="Median split")],
               loc="upper left", bbox_to_anchor=(0.075, 0.995), ncol=4, fontsize=5.6, frameon=False, handlelength=1.6)
    badge(fig, "exploratory", cfg)
    save(fig, "figS_vtc", cfg)
    save_source(pd.concat(out), "figS_vtc_coefficients", cfg)


# =============================================================================
# Exploratory - signature reversal
# =============================================================================
def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of two vectors."""
    return float(np.corrcoef(x, y)[0, 1])


def reversal_panel(ax, b: pd.DataFrame, state: str, keys: list, cfg: dict, r_row: pd.Series, labels: bool) -> None:
    """One beta_MPH vs beta_state scatter: colour = state, fill = how many of the two effects
    are Bonferroni-significant (full / half / none); fit line solid black only if p_perm < .05."""
    rv, ab = cfg["reversal"], cfg["state_abbrev"]; c = cfg["colors"]["states"][state]; alpha = cfg["h3"]["alpha"]
    x, y = b.loc[keys, f"beta_{state}"].to_numpy(), b.loc[keys, "beta_mph"].to_numpy()
    ax.axhline(0, color="#888", lw=0.5, ls=(0, (3, 2))); ax.axvline(0, color="#888", lw=0.5, ls=(0, (3, 2)))
    big = 1e3   # opposite-sign (reversal) quadrants, faint tint; axis limits are set by the caller
    for x0, y0 in ((0, -big), (-big, 0)):
        ax.add_patch(plt.Rectangle((x0, y0), big, big, color=c, alpha=rv["quadrant_alpha"], lw=0, zorder=0))
    sig_fit = r_row.pearson_p_perm < 0.05
    sl, ic = np.polyfit(x, y, 1); xs = np.linspace(x.min() - .04, x.max() + .04, 10)
    ax.plot(xs, sl * xs + ic, color="black" if sig_fit else "#9a9a9a", lw=0.9 if sig_fit else 0.7,
            ls="-" if sig_fit else (0, (3, 2)), zorder=2)
    for k, xi, yi in zip(keys, x, y):
        if labels:
            sx, sy = b.loc[k, f"se_{state}"], b.loc[k, "se_mph"]
            ax.plot([xi - 1.96 * sx, xi + 1.96 * sx], [yi, yi], color="#d4d4d4", lw=0.5, zorder=1)
            ax.plot([xi, xi], [yi - 1.96 * sy, yi + 1.96 * sy], color="#d4d4d4", lw=0.5, zorder=1)
        n_sig = int(b.loc[k, "pvalue_corrected_mph"] < alpha) + int(b.loc[k, f"pvalue_corrected_{state}"] < alpha)
        ax.plot([xi], [yi], "o", ms=4.2 if labels else 3.0, color=c, mec=c, mew=0.8,
                fillstyle={2: "full", 1: "left", 0: "none"}[n_sig], markerfacecoloralt="white", zorder=3)
        if labels and k in rv["label_markers"]:
            ax.annotate(rv["marker_labels"][k], (xi, yi), xytext=(3, 2.5), textcoords="offset points", fontsize=5.5)
    ax.text(0.96, 0.96, f"r = {r_row.pearson_r:.2f}\np$_{{perm}}$ = {r_row.pearson_p_perm:.3f}",
            transform=ax.transAxes, fontsize=6 if labels else 5.5, ha="right", va="top", linespacing=1.15,
            fontweight="bold" if sig_fit else "normal")
    ax.text(0.03, 0.97, ab[state], transform=ax.transAxes, fontsize=7 if labels else 6, ha="left", va="top", color=c,
            fontweight="bold")


def fig_reversal(cfg: dict) -> None:
    """Exploratory signature reversal as small multiples with one shared grammar.

    a: beta_MPH vs beta_sMW across confirmatory markers (the one reversal that survives);
    b: the same scatter for the other four states, same axes, so the contrast is visual.
    Robustness (drop a domain / HR / any one marker) is written to source data for the caption.
    """
    rv = cfg["reversal"]; ab = cfg["state_abbrev"]
    betas = pd.read_csv(ANALYSIS_ROOT / rv["betas"]).set_index("measure")
    cor = pd.read_csv(ANALYSIS_ROOT / rv["correlations"]).set_index("state")
    prim = rv["primary_state"]; others = [s for s in cfg["state_order"][1:] if s != prim]
    keys = {s: cor.loc[s, "markers"].split(",") for s in cfg["state_order"][1:]}
    for s, k in keys.items():
        r = pearson_r(betas.loc[k, f"beta_{s}"].to_numpy(), betas.loc[k, "beta_mph"].to_numpy())
        assert abs(r - cor.loc[s, "pearson_r"]) < 1e-6, f"scatter r does not match stored correlation ({s})"
    allx = np.concatenate([betas.loc[k, f"beta_{s}"].to_numpy() for s, k in keys.items()])
    ally = betas.loc[keys[prim], "beta_mph"].to_numpy()
    xlim = (allx.min() - 0.12, allx.max() + 0.12); ylim = (ally.min() - 0.12, ally.max() + 0.38)  # headroom so r / p never sit on a point
    xp = betas.loc[keys[prim], f"beta_{prim}"].to_numpy(); pad = rv["primary_pad"]

    fig = new_figure(cfg, rv["height_mm"])
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1, 1], left=0.095, right=0.99, top=0.93, bottom=0.135, wspace=0.22)
    ax = fig.add_subplot(outer[0]); panel_label(ax, "a", cfg, -0.1, 1.0)
    reversal_panel(ax, betas, prim, keys[prim], cfg, cor.loc[prim], labels=True)
    ax.set_xlim(xp.min() - pad, xp.max() + pad); ax.set_ylim(ylim[0], ally.max() + 0.12)   # a on its own sMW range
    ax.set_box_aspect(1)
    ax.set_xlabel(f"β {ab[prim]} vs OT (SD)", labelpad=1); ax.set_ylabel("β MPH vs PBO (SD)", labelpad=1)
    dir_arrows(ax, f"lower in {ab[prim]}", f"higher in {ab[prim]}", cfg, "x", -27, at_zero=True)
    dir_arrows(ax, "lower with MPH", "higher with MPH", cfg, "y", -33, at_zero=True)
    pc = cfg["colors"]["states"][prim]
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=pc, fillstyle=f, markerfacecoloralt="white", ms=4.2, label=l)
                       for f, l in (("full", "both"), ("left", "one"), ("none", "neither"))],
              loc="lower left", fontsize=5.3, handletextpad=0.1, borderaxespad=0.2, labelspacing=0.2,
              title="p$_{Bonf}$ < .05", title_fontsize=5.3, alignment="left")
    inner = outer[1].subgridspec(2, 2, wspace=0.12, hspace=0.14)
    for i, s in enumerate(others):
        ax = fig.add_subplot(inner[i // 2, i % 2])
        if i == 0: panel_label(ax, "b", cfg, -0.2, 1.0)
        reversal_panel(ax, betas, s, keys[s], cfg, cor.loc[s], labels=False)
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_box_aspect(1)
        if i // 2 == 0: ax.set_xticklabels([])
        if i % 2 == 1: ax.set_yticklabels([])
    fig.canvas.draw()   # square boxes shrink the axes: place the shared label under the real b row
    bb = [a_.get_position() for a_ in fig.axes[-2:]]
    fig.text((bb[0].x0 + bb[1].x1) / 2, bb[0].y0 - 15.5 / 72 / fig.get_figheight(), "β state vs OT (SD)", ha="center", va="center", fontsize=7)
    for ax_ in fig.axes[-2:]:   # bottom row of b: same direction ruler from 0
        dir_arrows(ax_, "lower", "higher", cfg, "x", -27, at_zero=True)
    badge(fig, "exploratory", cfg)
    save(fig, "fig_reversal_exploratory", cfg)

    # source data: correlations + robustness of the primary r (reported in the caption, not drawn)
    x, y = betas.loc[keys[prim], f"beta_{prim}"].to_numpy(), betas.loc[keys[prim], "beta_mph"].to_numpy()
    dom = [rv["marker_domain"][k] for k in keys[prim]]
    rows = [dict(item=s, r=cor.loc[s, "pearson_r"], ci_lo=cor.loc[s, "pearson_r_ci_low"], ci_hi=cor.loc[s, "pearson_r_ci_high"],
                 p_perm=cor.loc[s, "pearson_p_perm"]) for s in cfg["state_order"][1:]]
    for d in sorted(set(dom)):
        keep = np.array([dd != d for dd in dom]); rows.append(dict(item=f"robustness {prim}: drop {d}", r=pearson_r(x[keep], y[keep])))
    keep = np.array([kk != "hr_mean" for kk in keys[prim]]); rows.append(dict(item=f"robustness {prim}: drop hr_mean", r=pearson_r(x[keep], y[keep])))
    loo = [pearson_r(np.delete(x, i), np.delete(y, i)) for i in range(len(x))]
    rows.append(dict(item=f"robustness {prim}: leave-one-marker-out", ci_lo=min(loo), ci_hi=max(loo)))
    save_source(pd.DataFrame(rows), "fig_reversal_exploratory_stats", cfg)
    cols = ["beta_mph", "se_mph", "pvalue_corrected_mph"] + [f"{c}_{s}" for s in cfg["state_order"][1:] for c in ("beta", "se", "pvalue_corrected")]
    save_source(betas.loc[keys[prim], cols].reset_index(), "fig_reversal_exploratory_betas", cfg)


# =============================================================================
# Supplementary - individual-difference moderators (exploratory)
# =============================================================================
def load_moderators(cfg: dict) -> pd.DataFrame:
    """Tidy M2 interaction terms (treatment x moderator, one per state) of every moderator in config order,
    as exp(beta) with 95 % CI, plus the Wald test M2 vs M1 (all five interaction terms jointly)."""
    mc = cfg["moderators"]; rows = []
    for g in mc["groups"]:
        for k in g["items"]:
            d = ANALYSIS_ROOT / mc["stats_dir"] / k
            co, wald = pd.read_csv(d / "all_coefficients.csv"), pd.read_csv(d / "model_comparison.csv")
            w = wald[wald["comparison"] == "M2_vs_M1"].iloc[0]
            it = co[(co["model"] == "M2_interaction") & (co["effect_type"] == "interaction")]
            for _, r in it.iterrows():
                rows.append({"moderator": k, "label": mc["labels"][k], "group": g["group"], "state": r["mental_state"],
                             "beta": r["estimate"], "se": r["se"], "lo": r["ci_lower"], "hi": r["ci_upper"],
                             "ror": np.exp(r["estimate"]), "ror_lo": np.exp(r["ci_lower"]), "ror_hi": np.exp(r["ci_upper"]),
                             "p": r["pvalue"], "p_corr": r["pvalue_corrected"],
                             "wald_chi2": w["chi2"], "wald_df": w["df"], "wald_p": w["pvalue"]})
    return pd.DataFrame(rows)


def fig_supp_moderators(cfg: dict) -> None:
    """Moderators of the MPH effect: rows = moderators grouped by domain, columns = the five states vs OT.

    Each cell is the change in the MPH odds ratio per +1 SD of the moderator (exp of the M2 interaction
    beta, log axis shared by all columns). Colour = state, fill + tint + asterisk = corrected p < alpha;
    the 'Overall moderation' column gives the Wald test M2 vs M1 (all five interaction terms): filled = p < alpha.
    """
    mc = cfg["moderators"]; states = cfg["state_order"][1:]; ab, col = cfg["state_abbrev"], cfg["colors"]
    tidy = load_moderators(cfg); save_source(tidy, "fig_supp_moderators", cfg)
    gap = 0.95; y = 0.0; pos = {}; heads = []
    for g in mc["groups"]:
        heads.append((g["group"], y)); y += gap
        for k in g["items"]:
            pos[k] = y; y += 1.0
    ymax = y - 1
    lim = (1 / mc["ci_clip"], mc["ci_clip"])
    fig = new_figure(cfg, 104)
    gs = GridSpec(1, 6, figure=fig, width_ratios=[1.25] + [1] * 5, left=0.01, right=0.975, top=0.88, bottom=0.12, wspace=0.12)
    for ci_, s_ in enumerate(states):
        ax = fig.add_subplot(gs[0, ci_ + 1]); c = col["states"][s_]
        ax.set_xscale("log"); ax.set_xlim(lim); ax.set_ylim(ymax + 0.6, -0.6)
        ax.axvline(1, color="#888", ls=(0, (3, 2)), lw=0.55, zorder=0)
        for _, y0 in heads[1:]:
            ax.axhline(y0 - 0.3, color="#dddddd", lw=0.5, zorder=0)
        for _, r in tidy[tidy["state"] == s_].iterrows():
            yy = pos[r["moderator"]]; sig = r["p_corr"] < mc["alpha"]
            if sig:
                ax.axhspan(yy - 0.45, yy + 0.45, color=c, alpha=0.13, lw=0, zorder=0)
            lo_, hi_ = max(r["ror_lo"], lim[0]), min(r["ror_hi"], lim[1])
            ax.plot([lo_, hi_], [yy, yy], color=c, lw=1.6, solid_capstyle="butt", zorder=2)
            for edge, clipped, mk in ((lim[0], r["ror_lo"] < lim[0], "<"), (lim[1], r["ror_hi"] > lim[1], ">")):
                if clipped:
                    ax.plot([edge], [yy], marker=mk, ms=3.0, color=c, mew=0, zorder=2, clip_on=False)
            point(ax, r["ror"], yy, c, sig, ms=4.2)
            if sig:
                sig_mark(ax, hi_, yy, cfg)
        set_or_ticks(ax, lim); ax.tick_params(axis="x", labelsize=5.4, pad=1.2, length=1.5)
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.set_title(f"{ab[s_]} vs OT", fontsize=6.3, fontweight="bold", color="black", pad=9)
        above = ax.transAxes + mtransforms.ScaledTranslation(0, 4 / 72, fig.dpi_scale_trans)
        ax.plot([0.06, 0.94], [1, 1], transform=above, color=c, lw=2.4, clip_on=False, solid_capstyle="butt")
        dir_arrows(ax, "lower", "higher", cfg, "x", -14)   # symmetric log limits: OR = 1 is the axis centre
    al = fig.add_subplot(gs[0, 0]); al.set_axis_off(); al.set_ylim(ymax + 0.6, -0.6); al.set_xlim(0, 1)
    wald = tidy.groupby("moderator")["wald_p"].first()
    for name, y0 in heads:
        al.text(0.02, y0 - 0.05, name, fontsize=5.8, fontweight="bold", color="#555", ha="left", va="center")
    x_lab, x_dot = 0.80, 0.91   # label column, then the overall-moderation column (titled like the state columns)
    # same baseline as the state titles (axes title: baseline, 9 pt above the panel) and a neutral bar like theirs
    hdr = mtransforms.blended_transform_factory(al.transAxes, al.transAxes)
    al.text(x_dot, 1, "Overall\nmoderation", fontsize=6.0, fontweight="bold", ha="center", va="baseline", linespacing=1.0,
            transform=hdr + mtransforms.ScaledTranslation(0, 9 / 72 + 1.2 / 72, fig.dpi_scale_trans))
    al.plot([x_dot - 0.05, x_dot + 0.05], [1, 1], transform=hdr + mtransforms.ScaledTranslation(0, 4 / 72, fig.dpi_scale_trans),
            color="black", lw=2.4, clip_on=False, solid_capstyle="butt")
    for k, yy in pos.items():
        al.text(x_lab, yy, mc["labels"][k], fontsize=6, ha="right", va="center")
        point(al, x_dot, yy, "black", wald[k] < mc["alpha"], ms=3.8)
    al.text(x_lab, ymax + 0.6, "MPH odds-ratio change\nper +1 SD", fontsize=5.6, ha="right", va="top", linespacing=1.0,
            transform=al.transData + mtransforms.ScaledTranslation(0, -2.5 / 72, fig.dpi_scale_trans))
    badge(fig, "exploratory", cfg)
    save(fig, "fig_supp_moderators", cfg)


# =============================================================================
if __name__ == "__main__":
    config = load_config()
    apply_style(config)
    fig_h1(config)
    fig_h3(config)
    fig_reversal(config)
    fig_signals(config)
    fig_supp_signals(config)
    fig_time_on_task(config)
    fig_modality(config)
    fig_perceived_drug(config)
    fig_depth_confidence(config)
    fig_error_windows(config)
    fig_vtc(config)
    fig_supp_moderators(config)
