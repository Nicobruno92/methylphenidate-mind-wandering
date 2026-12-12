"""LaTeX tables that complement the paper figures, merged into as few tables as possible.

The figures show estimates as marks; these tables give the numbers behind them (estimate, 95 % CI,
corrected p, winning model and its M2-vs-M1 test). Three supplementary tables cover every figure:

* ``tab_mental_states``  every multinomial-GEE model of the mental states (H1, H1a and time on SART,
  H1b, perceived drug effect), one column per term, plus the performance measures over time on task;
* ``tab_markers``        every outcome analysed per mental state, one column per term (MPH + the five
  states): the H3 markers with their MPH x state rows, immersion and confidence, the variance time
  course and the error rates in the wider pre-probe windows;
* ``tab_moderators``     the exploratory moderators of the MPH effect.

Every cell is read from the figure's own source-data CSV (``outputs/source_data``, written by
make_paper_figures.py) or from the pipeline file the figure reads, so table and figure cannot disagree.
Run make_paper_figures.py first. Significant entries (corrected p < alpha, the figures' filled marks)
are set in bold with an asterisk. Required LaTeX packages: booktabs, makecell, threeparttable, rotating.

Usage
-----
    python 09_paper_figures/make_paper_tables.py          # from Analysis/, writes outputs/tables/*.tex
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_paper_figures as mpf  # noqa: E402  (shares config, paths and model harvesting)

ANALYSIS_ROOT = mpf.ANALYSIS_ROOT


# =============================================================================
# Formatting
# =============================================================================
def tex(text: str, cfg: dict) -> str:
    """Plain label -> LaTeX (Greek letters and symbols from tables.latex_symbols)."""
    text = text.replace("_", r"\_")
    for k, v in cfg["tables"]["latex_symbols"].items():
        text = text.replace(k, v)
    return text


def fmt_p(p: float) -> str:
    """APA-style p (no leading zero; < .001 below that)."""
    if pd.isna(p):
        return "--"
    return "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def fmt_num(x: float, nd: int) -> str:
    """Number with a true minus sign (no negative zero)."""
    v = round(float(x), nd)
    return f"{v + 0.0:.{nd}f}".replace("-", "$-$") if v != 0 else f"{0:.{nd}f}"


def est_cell(b: float, lo: float, hi: float, sig: bool, nd: int, p: float | None = None) -> str:
    """'b [lo, hi]' (bold + asterisk if significant), optionally with p on a second line."""
    top = f"{fmt_num(b, nd)} [{fmt_num(lo, nd)}, {fmt_num(hi, nd)}]"
    if sig:
        top = r"\textbf{" + top + "}*"
    if p is None:
        return top
    pt = "$p < .001$" if p < 0.001 else "$p$ = " + fmt_p(p)
    return r"\makecell{" + top + r" \\ {\footnotesize " + pt + "}}"


def chi_cell(chi2: float, df: float, p: float) -> str:
    """'chi2 (df), p' of a model comparison."""
    return f"{fmt_num(chi2, 1)} ({int(df)}), {fmt_p(p)}"


def tabular(colspec: str, header: list[str], body: list[str], header_pre: list[str] | None = None) -> list[str]:
    """One booktabs tabular; header_pre: optional lines above the column header (grouped titles)."""
    return [f"\\begin{{tabular}}{{{colspec}}}", r"\toprule", *(header_pre or []), " & ".join(header) + r" \\",
            r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]


def write_table(name: str, caption: str, label: str, tab: list[str], notes: str, cfg: dict,
                sideways: bool = False) -> None:
    """Write one table (tabular + threeparttable notes) to outputs/tables/<name>.tex.

    Tabular and notes sit in an adjustbox capped at the page's text block, so a wide or tall table is
    scaled down to fit instead of running off the page (caption kept outside the box).
    """
    env = "sidewaystable" if sideways else "table"
    tc = cfg["tables"]
    fit = tc["fit_sideways"] if sideways else tc["fit_portrait"]
    lines = [f"\\begin{{{env}}}[htbp]", r"\centering", r"\scriptsize", f"\\setlength{{\\tabcolsep}}{{{tc['tabcolsep']}}}",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\begin{{adjustbox}}{{{fit},center}}",
             r"\begin{threeparttable}", *tab, r"\begin{tablenotes}\footnotesize", f"\\item {notes}",
             r"\end{tablenotes}", r"\end{threeparttable}", r"\end{adjustbox}", f"\\end{{{env}}}", ""]
    out = ANALYSIS_ROOT / cfg["output_dir"] / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.tex").write_text("\n".join(lines))
    print(f"wrote tables/{name}.tex")


def source(name: str, cfg: dict) -> pd.DataFrame:
    """A figure's source-data CSV."""
    return pd.read_csv(ANALYSIS_ROOT / cfg["output_dir"] / "source_data" / f"{name}.csv")


def ref(key: str, cfg: dict) -> str:
    """Manuscript cross-reference of the figure a table complements (tables.figure_refs)."""
    return cfg["tables"]["figure_refs"][key]


def block_row(title: str, n_cols: int) -> str:
    """Italic block title spanning the whole table."""
    return f"\\multicolumn{{{n_cols}}}{{l}}{{\\textit{{{title}}}}} \\\\"


SIG_NOTE = "Bold with an asterisk: corrected $p < .05$ (filled marks in the figures)."


# =============================================================================
# Table 1 - mental-state models (H1, H1a / time on SART, H1b, perceived drug effect)
# =============================================================================
def h1_cells(cfg: dict) -> dict[tuple[str, str], str]:
    """H1: odds ratio of each state vs on-task, MPH vs PBO (Bonferroni over the five states)."""
    a = cfg["h1"]["alpha"]
    return {(r.state, "h1"): est_cell(r.OR, r.OR_lo, r.OR_hi, r.p_bonferroni < a, 2, r.p_bonferroni)
            for r in source("fig_H1_mental_states_forest", cfg).itertuples()}


def time_on_task_cells(cfg: dict) -> dict[tuple[str, str], str]:
    """SART order and time on SART (and their MPH interactions): states as OR, performance as beta."""
    tc = cfg["time_on_task"]; nd = cfg["tables"]["performance_decimals"]
    col_of = {effect: key for effect, _, key in tc["effect_order"]}
    cells = {}
    for _, r in pd.read_csv(ANALYSIS_ROOT / tc["effects"]).iterrows():
        use_or = pd.notna(r["or"])   # mental states (GEE) carry an OR; performance LMMs only a beta
        b, lo, hi = (r["or"], r["or_ci_lower"], r["or_ci_upper"]) if use_or else (r["estimate"], r["ci_lower"], r["ci_upper"])
        cells[(r["measure"], col_of[r["effect"]])] = est_cell(b, lo, hi, bool(r["significant_corrected"]),
                                                              2 if use_or else nd, r["pvalue_corrected"])
    return cells


def modality_cells(cfg: dict) -> dict[tuple[str, str], str]:
    """H1b: MPH in the auditory SART, visual vs auditory under PBO, and MPH x visual, as OR.

    Bonferroni over the five states (modality.n_comparisons), as the figure's filled marks.
    """
    mc = cfg["modality"]; a = cfg["h1"]["alpha"]
    d = source("figS_modality_coefficients", cfg).copy()
    d["term"] = d["coefficient"].str.replace(r":\d+$", "", regex=True)
    col_of = {"treatmentMethylphenidate": "mod_mph", "modalitysartvisual": "mod_vis",
              "treatmentMethylphenidate:modalitysartvisual": "mod_x"}
    cells = {}
    for r in d[d["term"].isin(col_of)].itertuples():
        p = min(r.pvalue * mc["n_comparisons"], 1.0)
        cells[(r.mental_state, col_of[r.term])] = est_cell(np.exp(r.estimate), np.exp(r.ci_lower), np.exp(r.ci_upper),
                                                           p < a, 2, p)
    return cells


def perceived_cells(cfg: dict) -> dict[tuple[str, str], str]:
    """Exploratory: MPH and the z-scored perceived-drug rating entered together (additive GEE), as OR."""
    pc = cfg["perceived_drug"]
    d = pd.read_csv(ANALYSIS_ROOT / pc["coefficients"])
    d = d[(d["model"] == pc["model"]) & d["effect_type"].isin(["treatment", "perceived_drug"])]
    col_of = {"treatment": "pd_mph", "perceived_drug": "pd_perc"}
    return {(r.mental_state, col_of[r.effect_type]): est_cell(np.exp(r.estimate), np.exp(r.ci_lower), np.exp(r.ci_upper),
                                                             bool(r.significant_corrected), 2, r.pvalue_corrected)
            for r in d.itertuples()}


def table_mental_states(cfg: dict) -> None:
    """Every mental-state model in one table (rows = terms, columns = the five states vs on-task),
    followed by the performance measures over time on task (rows = measures, columns = time-on-task terms)."""
    ab = cfg["state_abbrev"]; tc = cfg["time_on_task"]; states = cfg["state_order"][1:]; n = len(states) + 1
    cells = {**h1_cells(cfg), **time_on_task_cells(cfg), **modality_cells(cfg), **perceived_cells(cfg)}
    blocks = [("H1, preregistered", [("h1", "MPH vs PBO")]),
              ("H1a, preregistered, and time on SART, exploratory", [(key, tex(head, cfg)) for _, head, key in tc["effect_order"]]),
              ("H1b, preregistered", [("mod_mph", "MPH (auditory SART)"), ("mod_vis", "Visual vs auditory (PBO)"),
                                      ("mod_x", "MPH $\\times$ visual")]),
              ("Perceived drug effect, exploratory", [("pd_mph", "MPH"), ("pd_perc", "Perceived effect (per SD)")])]
    body = []
    for title, terms in blocks:
        body.append(block_row(title, n))
        body += [f"{name} & " + " & ".join(cells.get((s, key), "--") for s in states) + r" \\" for key, name in terms]
        body.append(r"\addlinespace")
    # performance over time on task: a second header inside the same tabular (columns = time-on-task terms)
    perf_cols = [key for _, _, key in tc["effect_order"]]
    body = body[:-1] + [r"\midrule", "Performance & " + " & ".join(tex(h, cfg) for _, h, _ in tc["effect_order"])
             + " & " * (n - 1 - len(perf_cols)) + r" \\", r"\midrule"]
    for k, label, _ in tc["performance"]:
        name = tex(cfg["tables"]["row_labels"].get(k, label), cfg)
        body.append(f"{name} & " + " & ".join(cells.get((k, c), "--") for c in perf_cols)
                    + " & " * (n - 1 - len(perf_cols)) + r" \\")
    write_table("tab_mental_states",
                "Mental-state models and performance over time on task "
                f"({ref('h1', cfg)}; {ref('time_on_task', cfg)}; {ref('modality', cfg)}; {ref('perceived_drug', cfg)}).",
                "tab:states", tabular("l" + "c" * len(states), ["Term"] + [f"{ab[s]} vs OT" for s in states], body),
                "Mental states: odds ratio [95\\% CI] of each state versus on-task, multinomial GEE (references: "
                "placebo, SART 1, auditory SART). H1: Bonferroni over the five states. SART order: SART 2 versus SART 1 "
                "(MPH $\\times$ SART order is the H1a test). Time: within-SART time, z-scored; the model also includes "
                "SART order $\\times$ time, so this is the slope in SART 1. Time-on-task models: $p$ FDR-corrected "
                "(Benjamini--Hochberg) within model, as run by the time-on-task script. H1b: Bonferroni over the five "
                "states. Perceived drug effect: MPH and the z-scored pre-block rating entered together, Bonferroni "
                "within model. Performance: $\\beta$ [95\\% CI] from linear mixed models (RTCV in its own units, rates "
                "as proportions), Bonferroni within model. " + SIG_NOTE, cfg)


# =============================================================================
# Table 2 - every outcome analysed per mental state (H3 markers, ratings, VTC, error windows)
# =============================================================================
def h3_lrt(cfg: dict) -> pd.DataFrame:
    """M2-vs-M1 likelihood-ratio test of every H3 marker, from the pipeline LRT files."""
    rows = []
    for m in cfg["h3"]["markers"]:
        src = cfg["h3"]["sources"][m["source"]]
        lrt = pd.read_csv(ANALYSIS_ROOT / src["lrt"].format(m=m["key"]))
        if "measure" in lrt.columns:
            lrt = lrt[lrt["measure"] == m["key"]]
        r = lrt[lrt["comparison"] == "M2_vs_M1"].iloc[0]
        rows.append(dict(key=m["key"], chi2=r["chi2"], df=r["df"], p_lrt=r["pvalue"]))
    return pd.DataFrame(rows).set_index("key")


def h3_groups(cfg: dict) -> list[tuple[str, list[dict]]]:
    """Markers grouped by domain, in figure order."""
    groups: list[tuple[str, list[dict]]] = []
    for m in cfg["h3"]["markers"]:
        if not groups or groups[-1][0] != m["domain"]:
            groups.append((m["domain"], []))
        groups[-1][1].append(m)
    return groups


def term_column(coefficient: str, cfg: dict) -> str | None:
    """Pipeline coefficient name -> table column: 'mph', a state, 'x:<state>' (MPH x state) or None (not shown)."""
    label = cfg["tables"]["row_labels"].get(coefficient, coefficient)
    state_of = {v: k for k, v in cfg["state_abbrev"].items()}
    if label == "MPH":
        return "mph"
    if label in state_of:
        return state_of[label]
    if label.startswith("MPH × ") and label[6:] in state_of:
        return "x:" + state_of[label[6:]]
    return None


def outcome_rows(label: str, model: str, chi: str, cells: dict[str, str], states: list[str]) -> list[str]:
    """Main-effect row and, when the model has MPH x state terms, an interaction row under it."""
    rows = [f"{label} & {model} & {chi} & " + " & ".join(cells.get(c, "--") for c in ["mph"] + states) + r" \\"]
    if any(k.startswith("x:") for k in cells):
        rows.append(r"\quad MPH $\times$ state & & & -- & " + " & ".join(cells.get("x:" + s, "--") for s in states) + r" \\")
    return rows


def h3_block(cfg: dict, states: list[str], n_cols: int) -> list[str]:
    """Confirmatory markers: winning model, its LRT, and MPH / state (and MPH x state) coefficients."""
    d = source("fig_H3_marker_matrix", cfg); a = cfg["h3"]["alpha"]; lrt = h3_lrt(cfg)
    col_of = {"mph": "mph", **{f"state:{s}": s for s in states}, **{f"mph_x:{s}": "x:" + s for s in states}}
    body = []
    for dom, ms in h3_groups(cfg):
        body.append(block_row(dom, n_cols))
        for m in ms:
            sub = d[d["key"] == m["key"]]
            cells = {col_of[r.term]: est_cell(r.beta, r.lo, r.hi, r.p_corr < a, 2, r.p_corr)
                     for r in sub.itertuples() if r.term in col_of}
            r0 = sub[sub["term"] == "mph"].iloc[0]; L = lrt.loc[m["key"]]
            model = "M2" if r0["model"] == "M2_interaction" else ("M1$^{\\S}$" if r0["forced_additive"] else "M1")
            unit = "" if m["family"] == "sd" else "$^{\\P}$"
            body += outcome_rows(f"{tex(m['label'], cfg)}{unit}", model, chi_cell(L["chi2"], L["df"], L["p_lrt"]),
                                 cells, states)
        body.append(r"\addlinespace")
    return body


def ratings_block(cfg: dict, states: list[str], n_cols: int) -> list[str]:
    """Immersion (H2) and confidence (exploratory): ordinal GEE on the winning model, with its Wald test."""
    dc = cfg["depth_confidence"]; d = source("figS_depth_confidence_coefficients", cfg)
    body = [block_row("H2 and exploratory: ratings (ordinal GEE, log-odds)", n_cols)]
    for row in dc["rows"]:
        sub = d[d["measure"] == row["measure"]]
        cells = {term_column(r.coefficient, cfg): est_cell(r.estimate, r.ci_lower, r.ci_upper, bool(r.significant), 2,
                                                           r.pvalue_corrected)
                 for r in sub.itertuples() if term_column(r.coefficient, cfg)}
        w = pd.read_csv(ANALYSIS_ROOT / row["stats_dir"] / dc["comparison_file"])
        w = w[w["alt_model"] == dc["m2_name"]].iloc[0]
        model = tex(cfg["tables"]["row_labels"][sub["winning_model"].iloc[0]], cfg)
        body += outcome_rows(row["title"], model, chi_cell(w["chi2"], w["df"], w["pvalue"]), cells, states)
    return body + [r"\addlinespace"]


def vtc_block(cfg: dict, states: list[str], n_cols: int) -> list[str]:
    """Exploratory variance time course: additive LMM of the out-of-the-zone proportion, with its LRT."""
    vc = cfg["vtc"]; d = source("figS_vtc_coefficients", cfg)
    cells = {term_column(r.coefficient, cfg): est_cell(r.estimate, r.ci_lower, r.ci_upper, bool(r.significant_corrected),
                                                       cfg["tables"]["performance_decimals"], r.pvalue_corrected)
             for r in d.itertuples() if term_column(r.coefficient, cfg)}
    lrt = pd.read_csv(ANALYSIS_ROOT / vc["lrt"])
    L = lrt[(lrt["measure"] == "prop_out_zone") & (lrt["comparison"] == "M2_vs_M1")].iloc[0]
    return [block_row("Exploratory: variance time course (LMM, proportion of trials)", n_cols),
            *outcome_rows("Out of the zone", "M1", chi_cell(L["chi2"], L["df"], L["pvalue"]), cells, states),
            r"\addlinespace"]


def error_window_block(cfg: dict, states: list[str], n_cols: int) -> list[str]:
    """Exploratory: omission and commission GLMMs (additive model) in every pre-probe window."""
    d = source("figS_error_windows_coefficients", cfg); rl = cfg["tables"]["row_labels"]
    body = [block_row("Exploratory: error rates by pre-probe window (binomial GLMM, additive, log-odds)", n_cols)]
    for (measure, window), sub in d.groupby(["measure", "window"], sort=False):
        cells = {("mph" if r.coef_label == "Methylphenidate" else r.coef_label):
                 est_cell(r.estimate, r.ci_lower, r.ci_upper, bool(r.significant_corrected), 2, r.pvalue_corrected)
                 for r in sub.itertuples()}
        body += outcome_rows(f"{rl[measure]}, {rl[window].lower()}", "M1", "--", cells, states)
    return body


def per_state_header(cfg: dict) -> list[str]:
    """Header shared by the per-state outcome tables."""
    ab = cfg["state_abbrev"]
    return (["Outcome", "Model", r"$\chi^2_{\mathrm{M2\,vs\,M1}}$ (df), $p$", "MPH vs PBO"]
            + [f"{ab[s]} vs OT" for s in cfg["state_order"][1:]])


M2_NOTE = ("Model: M1 = treatment + mental state, M2 = adds MPH $\\times$ state, chosen by the M2 vs M1 test "
           "($\\chi^2$ (df), $p$, uncorrected). Under M2, the MPH coefficient is the effect at on-task, the state "
           "coefficients the effect under placebo, and the MPH $\\times$ state row the difference of the MPH effect "
           "between the state and on-task. $p$: Bonferroni-corrected within model. ")


def table_h3(cfg: dict) -> None:
    """Confirmatory markers (H3): winning model, its LRT, MPH / state and MPH x state coefficients."""
    states = cfg["state_order"][1:]; header = per_state_header(cfg)
    body = h3_block(cfg, states, len(header))[:-1]
    write_table("tab_H3", "Confirmatory behavioural and physiological markers: effect of methylphenidate and of "
                f"each mental state ({ref('h3', cfg)}; {ref('arousal', cfg)}).", "tab:h3",
                tabular("llc" + "c" * (len(states) + 1), header, body),
                "Winning-model coefficients, $\\beta$ [95\\% CI] in SD of the globally z-scored marker ($^{\\P}$ bounded "
                "proportions, log-odds: binomial GLMMs for the error rates, beta-binomial for the fixation location "
                f"rate). {M2_NOTE}$^{{\\S}}$ Additive model reported although the test favoured M2 "
                f"({cfg['tables']['deviations_table']}). " + SIG_NOTE, cfg, sideways=True)


def table_outcomes(cfg: dict) -> None:
    """Immersion and confidence, variance time course and error rates by window, per mental state."""
    states = cfg["state_order"][1:]; header = per_state_header(cfg); n = len(header)
    body = ratings_block(cfg, states, n) + vtc_block(cfg, states, n) + error_window_block(cfg, states, n)
    write_table("tab_outcomes", "Ratings, variance time course and error rates by pre-probe window: effect of "
                f"methylphenidate and of each mental state ({ref('depth_confidence', cfg)}; {ref('vtc', cfg)}; "
                f"{ref('error_windows', cfg)}).", "tab:outcomes",
                tabular("llc" + "c" * (len(states) + 1), header, body),
                "Winning-model coefficients, $\\beta$ [95\\% CI]. " + M2_NOTE + "Ratings: ordinal GEE (Wald test), "
                "sign-corrected so that a negative $\\beta$ is a lower rating. Error windows: 5, 10 or 20 Go trials "
                "before the probe or the full inter-probe segment, additive model at every window for comparability "
                "(5 trials is the confirmatory window). " + SIG_NOTE, cfg, sideways=True)


# =============================================================================
# Table 3 - moderators (exploratory)
# =============================================================================
def moderator_n(cfg: dict, key: str) -> int:
    """Participants entering the moderator's M2 fit (first 'N = ... from k participants' line of its summary)."""
    txt = (ANALYSIS_ROOT / cfg["moderators"]["stats_dir"] / key / "M2_interaction_summary.txt").read_text()
    line = next(l for l in txt.splitlines() if l.startswith("N = "))
    return int(line.split("from")[1].split()[0])


def table_moderators(cfg: dict) -> None:
    """Exploratory moderators: change in the MPH odds ratio per +1 SD, per state, with the joint Wald test."""
    d = source("fig_supp_moderators", cfg).set_index(["moderator", "state"]); ab = cfg["state_abbrev"]
    mc = cfg["moderators"]; a = mc["alpha"]; states = cfg["state_order"][1:]
    header = ["Moderator", "$N$", r"\makecell{Overall moderation \\ Wald $\chi^2$ (df), $p$}"] + [f"MPH $\\times$ mod.: {ab[s]}" for s in states]
    body = []
    for g in mc["groups"]:
        body.append(f"\\multicolumn{{{len(header)}}}{{l}}{{\\textit{{{tex(g['group'], cfg)}}}}} \\\\")
        for k in g["items"]:
            r0 = d.loc[(k, states[0])]
            wald = f"{fmt_num(r0['wald_chi2'], 1)} ({int(r0['wald_df'])}), {fmt_p(r0['wald_p'])}"
            if r0["wald_p"] < a:
                wald = r"\textbf{" + wald + "}"
            cells = [est_cell(d.loc[(k, s), "ror"], d.loc[(k, s), "ror_lo"], d.loc[(k, s), "ror_hi"],
                              d.loc[(k, s), "p_corr"] < a, 2, d.loc[(k, s), "p_corr"]) for s in states]
            body.append(f"{tex(mc['labels'][k], cfg)} & {moderator_n(cfg, k)} & {wald} & " + " & ".join(cells) + r" \\")
        body.append(r"\addlinespace")
    write_table("tab_moderators", "Exploratory: individual differences as moderators of the methylphenidate effect "
                f"on each mental state ({ref('moderators', cfg)}).", "tab:moderators",
                tabular("lcc" + "c" * len(states), header, body[:-1]),
                "One multinomial GEE per moderator (z-scored), mental state $\\sim$ treatment $\\times$ moderator. "
                "Cells: ratio of odds ratios [95\\% CI], the factor by which the MPH odds ratio of the state versus "
                "on-task changes per +1 SD of the moderator (1 = no moderation). Overall moderation: Wald test of the five interaction terms "
                "jointly (M2 vs M1, uncorrected; bold if $p < .05$). $N$: participants with the moderator recorded. "
                "Sleep quality: Groningen Sleep Quality Scale sum, session level; higher scores mean worse sleep. "
                "$p$: Bonferroni-corrected over the 15 non-intercept terms of the model. Not preregistered. " + SIG_NOTE,
                cfg, sideways=True)


if __name__ == "__main__":
    config = mpf.load_config()
    for build in (table_mental_states, table_h3, table_outcomes, table_moderators):
        build(config)
