"""
Utilities for generating publication-ready markdown reports for behavioral analyses.

Each report covers one analysis (01-12) and contains:
  - Hypothesis / research question
  - Methods (model formulas, correction, reference levels)
  - Participant filtering summary
  - Full stepped model coefficient tables (M0 -> M1 -> M2)
  - Model comparison (LRT / Wald) table
  - Significant effects summary
  - Figure inventory
  - Interpretation guide (Placebo as treatment reference)

Treatment reference convention (all analyses, project-wide):
  Reference = Placebo
  Coefficient "Methylphenidate" = log-odds of that state under MPH vs Placebo
  Positive beta  -> MPH shows MORE of that state than Placebo
  Negative beta  -> MPH shows LESS of that state than Placebo
"""

import os
from datetime import datetime
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np

from .config import (
    LMM_RT_MARKERS, LMM_ERROR_MARKERS,
    GEE_MENTAL_STATES, CORRECTION_ALPHA, CORRECTION_METHOD,
    RT_OUTLIER_METHOD, RT_OUTLIER_THRESHOLD, MIN_PROBE_RESPONSES,
)


# =============================================================================
# HELPERS
# =============================================================================

def _sig_stars(p: float) -> str:
    """Return APA-style significance stars for a p-value."""
    if pd.isna(p):
        return ""
    p = float(p)
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _correction_method_label(method: str) -> str:
    """Format correction method name for display in reports."""
    if method == "fdr_bh":
        return "Benjamini–Hochberg (FDR)"
    elif method == "bonferroni":
        return "Bonferroni"
    elif method == "holm":
        return "Holm–Bonferroni"
    elif method == "none":
        return "None"
    else:
        return method


def _fmt_p(p: float) -> str:
    """Format a p-value: <.001 notation or 3 decimal places."""
    if pd.isna(p):
        return "NA"
    p = float(p)
    if p < 0.001:
        return "<.001"
    return f"{p:.3f}"


def _fmt_beta(v: float) -> str:
    """Format a coefficient or SE: 3 decimal places."""
    if pd.isna(v):
        return "NA"
    return f"{float(v):.3f}"


def _format_coef_table(df: pd.DataFrame) -> str:
    """
    Render a coefficient DataFrame as a clean markdown table.

    Expects columns: coefficient, estimate, se, ci_lower, ci_upper,
    pvalue, pvalue_corrected.  Any subset is accepted.
    Intercept rows are excluded.
    """
    # Drop intercept rows
    display = df.copy()
    if "effect_type" in display.columns:
        display = display[display["effect_type"] != "intercept"]
    if "coefficient" in display.columns:
        pattern = r"intercept|^beta[0-9]+$"
        coef_lower = display["coefficient"].str.lower()
        mask = coef_lower.str.contains(pattern, regex=True)
        display = display[~mask]

    if display.empty:
        return "_No non-intercept coefficients found._\n\n"

    rows = []
    for _, row in display.iterrows():
        coef = row.get("coefficient", "")
        b = _fmt_beta(row.get("estimate", np.nan))
        se = _fmt_beta(row.get("se", np.nan))
        ci_l = _fmt_beta(row.get("ci_lower", np.nan))
        ci_u = _fmt_beta(row.get("ci_upper", np.nan))
        p = _fmt_p(row.get("pvalue", np.nan))
        p_fdr = _fmt_p(row.get("pvalue_corrected", np.nan))
        p_ref = row.get("pvalue_corrected", row.get("pvalue", np.nan))
        stars = _sig_stars(p_ref)
        state = row.get("mental_state", "") or ""
        rows.append(
            f"| {coef} | {b} | {se} | "
            f"[{ci_l}, {ci_u}] | {p} | {p_fdr}{stars} | {state} |"
        )

    header = (
        "| Coefficient | β | SE | 95% CI | p | p (FDR) | Mental State |\n"
        "|-------------|---|----|---------|----|---------|---------------|\n"
    )
    return header + "\n".join(rows) + "\n\n"


def _format_model_comparison(df: pd.DataFrame) -> str:
    """
    Render a model-comparison DataFrame as a markdown table.

    Accepts column name variants from both R GEE (chi_squared, p_value)
    and Python LMM (chi2, pvalue) conventions.
    """
    if df is None or df.empty:
        return "_Model comparison not available._\n\n"

    # Normalise column names
    df = df.copy()
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    chi_names = ["chi2", "chi_squared", "wald_chi_sq", "chi_sq"]
    chi_col = next((c for c in chi_names if c in df.columns), None)
    p_col = next((c for c in ["pvalue", "p_value"] if c in df.columns), None)
    df_col = next((c for c in ["df"] if c in df.columns), None)
    null_col = "null_model" if "null_model" in df.columns else None
    alt_col = "alt_model" if "alt_model" in df.columns else None
    comp_col = "comparison" if "comparison" in df.columns else None

    has_aic = "delta_aic" in df.columns and "delta_bic" in df.columns

    rows = []
    for _, row in df.iterrows():
        comp = str(row.get(comp_col, "")) if comp_col else "—"
        null = str(row.get(null_col, "")) if null_col else ""
        alt = str(row.get(alt_col, "")) if alt_col else ""
        chi2_val = row.get(chi_col, np.nan) if chi_col else np.nan
        chi2 = _fmt_beta(chi2_val) if pd.notna(chi2_val) else "NA"
        # df can be NaN for non-nested AIC/BIC-only rows (e.g. the
        # M0_mindstate_vs_M0_treatment exploratory comparison). Guard against
        # NaN before casting to int.
        df_val = row.get(df_col, np.nan) if df_col else np.nan
        dfs = str(int(df_val)) if pd.notna(df_val) else "NA"
        pv_val = row.get(p_col, np.nan) if p_col else np.nan
        pv = _fmt_p(pv_val) if pd.notna(pv_val) else "NA"
        stars = _sig_stars(pv_val) if pd.notna(pv_val) else ""
        if has_aic:
            d_aic_val = row.get("delta_aic", np.nan)
            d_bic_val = row.get("delta_bic", np.nan)
            d_aic = (
                f"{d_aic_val:+.2f}" if pd.notna(d_aic_val) else "NA"
            )
            d_bic = (
                f"{d_bic_val:+.2f}" if pd.notna(d_bic_val) else "NA"
            )
            is_explor = bool(row.get("exploratory", False)) if "exploratory" in df.columns else False
            tag = " *(exploratory)*" if is_explor else ""
            rows.append(
                f"| {comp}{tag} | {null} | {alt} | {chi2} | {dfs} | "
                f"{pv}{stars} | {d_aic} | {d_bic} |"
            )
        else:
            rows.append(
                f"| {comp} | {null} | {alt} | {chi2} | {dfs} | {pv}{stars} |"
            )

    if has_aic:
        header = (
            "| Comparison | Null Model | Alt Model | χ² | df | p | ΔAIC | ΔBIC |\n"
            "|-----------|------------|-----------|-----|-----|---|------|------|\n"
        )
    else:
        header = (
            "| Comparison | Null Model | Alt Model | χ² | df | p |\n"
            "|-----------|------------|-----------|-----|-----|---|\n"
        )
    return header + "\n".join(rows) + "\n\n"


def _load_gee_results(stats_dir: str) -> tuple:
    """
    Return (coef_df, comparison_df) for GEE analyses.

    Searches for canonical coefficient and model-comparison CSVs in
    priority order.  Returns (None, None) if nothing is found.
    """
    coef_candidates = [
        "gee_stepped_models.csv",
        "all_coefficients.csv",
        "gee_treatment_effects.csv",
    ]
    comparison_candidates = [
        "model_comparison_lrt.csv",
        "model_comparison.csv",
    ]

    coef_df = None
    for name in coef_candidates:
        path = os.path.join(stats_dir, name)
        if os.path.exists(path):
            coef_df = pd.read_csv(path)
            break

    comp_df = None
    for name in comparison_candidates:
        path = os.path.join(stats_dir, name)
        if os.path.exists(path):
            comp_df = pd.read_csv(path)
            break

    return coef_df, comp_df


def _load_lmm_results(stats_dir: str) -> tuple:
    """
    Return (coef_df, comparison_df) for LMM analyses.

    Searches for `lmm_stepped_results.csv` or `vtc_lmm_stepped_results.csv`,
    plus `model_comparison_lrt.csv`.
    """
    coef_candidates = [
        "lmm_stepped_results.csv",
        "vtc_lmm_stepped_results.csv",
    ]
    coef_df = None
    for name in coef_candidates:
        path = os.path.join(stats_dir, name)
        if os.path.exists(path):
            coef_df = pd.read_csv(path)
            break

    comp_path = os.path.join(stats_dir, "model_comparison_lrt.csv")
    comp_df = pd.read_csv(comp_path) if os.path.exists(comp_path) else None

    return coef_df, comp_df


def _significant_effects_summary(df: pd.DataFrame, model_col: str = "model") -> str:
    """
    Return a bulleted markdown list of significant effects from a coefficient table.
    Uses pvalue_corrected if available, else pvalue.
    """
    if df is None or df.empty:
        return "_No results loaded._\n\n"

    p_col = (
        "pvalue_corrected" if "pvalue_corrected" in df.columns else "pvalue"
    )

    # Exclude intercepts
    if "effect_type" in df.columns:
        df = df[df["effect_type"] != "intercept"]

    sig = df[df[p_col].notna() & (df[p_col].astype(float) < CORRECTION_ALPHA)]
    if sig.empty:
        return "_No significant effects after correction._\n\n"

    lines = []
    for _, row in sig.iterrows():
        model = row.get(model_col, "")
        coef = row.get("coefficient", "")
        b = _fmt_beta(row.get("estimate", np.nan))
        ci_l = _fmt_beta(row.get("ci_lower", np.nan))
        ci_u = _fmt_beta(row.get("ci_upper", np.nan))
        pv = _fmt_p(row.get(p_col, np.nan))
        state = row.get("mental_state", "") or ""
        stars = _sig_stars(row.get(p_col, np.nan))
        state_str = f" - {state}" if state else ""
        ci_str = f"[{ci_l}, {ci_u}]"
        lines.append(
            f"- **{model}** | `{coef}`{state_str}: "
            f"b = {b} {ci_str}, p_FDR = {pv}{stars}"
        )

    return "\n".join(lines) + "\n\n"


def _figures_section(figures_dir: str) -> str:
    """List all PNG figures with embedded markdown image links."""
    if not figures_dir or not os.path.exists(figures_dir):
        return ""
    figures = sorted(f for f in os.listdir(figures_dir) if f.endswith(".png"))
    if not figures:
        return ""

    lines = ["## Figures\n"]
    for fig in figures:
        label = fig.replace(".png", "").replace("_", " ").title()
        lines.append(f"### {label}\n\n![{label}](figures/{fig})\n")
    return "\n".join(lines) + "\n"


def _data_summary_section(pipeline_exclusions: Optional[Dict[str, str]] = None) -> str:
    """
    Read filtering_report.json and return a detailed participant filtering section.

    Shows per-subject exclusion reasons, partial-data warnings for kept subjects,
    the complete list of included subjects, and any pipeline-specific exclusions.

    Parameters
    ----------
    pipeline_exclusions : dict, optional
        Additional exclusions specific to this pipeline, keyed by subject ID
        (string or int) with reason strings as values.
        Example: {"42": "Missing ADHD severity score"}
    """
    import json
    from .config import REPO_ROOT

    report_path = os.path.join(
        REPO_ROOT, "data", "processed", "filtering_report.json"
    )
    if not os.path.exists(report_path):
        return ""

    with open(report_path) as f:
        r = json.load(f)

    n_initial = r.get("expected_n", 0)
    n_final_global = r.get("final_n", 0)
    tot_miss: List[str] = [str(s) for s in r.get("totally_missing", [])]
    filtered: Dict[str, str] = {str(k): v for k, v in r.get("removed_during_filtering", {}).items()}
    partial_miss: Dict[str, List[str]] = {str(k): v for k, v in r.get("partially_missing", {}).items()}
    final_subs: List[str] = [str(s) for s in r.get("final_subjects", [])]

    # Normalise pipeline_exclusions keys to strings
    pipeline_excl: Dict[str, str] = {}
    if pipeline_exclusions:
        pipeline_excl = {str(k): v for k, v in pipeline_exclusions.items()}

    n_pipeline_excl = len(pipeline_excl)
    n_final = n_final_global - n_pipeline_excl

    # Count by exclusion category
    n_no_data = len(tot_miss)
    n_insuf = len(filtered)

    lines = [
        "## Participants\n",
        "### Sample size\n",
        "| Criterion | N |",
        "|-----------|---|",
        f"| Expected (config range) | {n_initial} |",
        f"| Excluded — no data files | {n_no_data} |",
        f"| Excluded — insufficient probes | {n_insuf} |",
    ]
    if n_pipeline_excl:
        lines.append(f"| Excluded — pipeline-specific | {n_pipeline_excl} |")
    lines += [
        f"| **Final N** | **{n_final}** |\n",
    ]

    # Per-subject exclusion table
    all_excl_rows: List[tuple[str, str, str]] = []

    for sid in tot_miss:
        all_excl_rows.append((f"sub-{sid}", "No data files", "No behavioral CSV files found in results/"))

    for sid, reason in filtered.items():
        all_excl_rows.append((f"sub-{sid}", "Insufficient probe responses", reason))

    for sid, reason in pipeline_excl.items():
        all_excl_rows.append((f"sub-{sid}", "Pipeline-specific exclusion", reason))

    if all_excl_rows:
        lines += [
            "### Excluded subjects\n",
            "| Subject | Category | Detail |",
            "|---------|----------|--------|",
        ]
        for sub, cat, detail in all_excl_rows:
            lines.append(f"| `{sub}` | {cat} | {detail} |")
        lines.append("")

    # Subjects with partial data who were retained
    # Exclude those who were already removed from the kept set
    removed_ids = set(tot_miss) | set(filtered.keys()) | set(pipeline_excl.keys())
    kept_partial = {sid: files for sid, files in partial_miss.items() if sid not in removed_ids}
    if kept_partial:
        lines += [
            "### Included subjects with partial data\n",
            "The following subjects were retained but had missing files for some sessions/tasks:\n",
        ]
        for sid, missing_files in kept_partial.items():
            file_list = ", ".join(f"`{f}`" for f in missing_files)
            lines.append(f"- `sub-{sid}`: {file_list}")
        lines.append("")

    # Full list of included subjects
    # Remove any pipeline-specific exclusions from the final list
    included = [s for s in final_subs if s not in pipeline_excl]
    if included:
        formatted = [f"sub-{s.zfill(2)}" for s in sorted(included, key=int)]
        sub_str = ", ".join(f"`{s}`" for s in formatted)
        lines += [
            f"### Included subjects (N = {n_final})\n",
            sub_str + "\n",
        ]

    return "\n".join(lines) + "\n"


def _output_files_section(stats_dir: str) -> str:
    """List CSV outputs in the stats directory."""
    if not stats_dir or not os.path.exists(stats_dir):
        return ""
    csvs = sorted(f for f in os.listdir(stats_dir) if f.endswith(".csv"))
    if not csvs:
        return ""
    lines = ["## Output Files\n", "**Statistical tables (stats/):**\n"]
    for f in csvs:
        lines.append(f"- `stats/{f}`")
    return "\n".join(lines) + "\n\n"


def save_report(report_path: str, content: str) -> None:
    """Write report content to a markdown file."""
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  Report saved: {report_path}")


# =============================================================================
# PUBLIC API — unchanged call signature
# =============================================================================

def create_report_header(
    title: str,
    analysis_type: str,
    timestamp: Optional[str] = None,
) -> str:
    """Create markdown header section."""
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return (
        f"# {title}\n\n"
        f"**Analysis type:** {analysis_type}  \n"
        f"**Generated:** {timestamp}  \n"
        f"**Pipeline:** Wandering Mind — Behavioral Analysis\n\n---\n\n"
    )


def create_data_summary_section(
    n_participants_initial: Optional[int] = None,
    n_participants_removed: Optional[int] = None,
    n_participants_final: Optional[int] = None,
    removal_reasons: Optional[Dict[str, int]] = None,
    pipeline_exclusions: Optional[Dict[str, str]] = None,
) -> str:
    """Wrapper kept for backward compatibility. Delegates to _data_summary_section."""
    return _data_summary_section(pipeline_exclusions=pipeline_exclusions)


def create_results_section(
    results: Dict[str, Any], section_title: str = "Results"
) -> str:
    """Generic results section from a dictionary (backward compat)."""
    section = f"## {section_title}\n\n"
    for key, value in results.items():
        if isinstance(value, pd.DataFrame):
            section += f"### {key}\n\n{value.to_markdown(index=False)}\n\n"
        elif isinstance(value, dict):
            section += f"### {key}\n\n"
            for k, v in value.items():
                section += f"- **{k}:** {v}\n"
            section += "\n"
        elif isinstance(value, list):
            section += f"### {key}\n\n"
            for item in value:
                section += f"- {item}\n"
            section += "\n"
        else:
            section += f"### {key}\n{value}\n\n"
    return section


def create_figures_section(
    figures_dir: Optional[str] = None,
    embed_images: bool = True,
) -> str:
    """Backward-compatible wrapper around _figures_section."""
    return _figures_section(figures_dir) if figures_dir else ""


def create_files_section(
    output_dir: str,
    figures_dir: Optional[str] = None,
    stats_dir: Optional[str] = None,
) -> str:
    """Backward-compatible wrapper around _output_files_section."""
    return _output_files_section(stats_dir) if stats_dir else ""


def create_methods_section(
    description: str,
    parameters: Optional[Dict[str, Any]] = None,
) -> str:
    """Create methods section (backward compat)."""
    section = f"## Methods\n\n{description}\n\n"
    if parameters:
        section += "### Parameters\n\n"
        for param, value in parameters.items():
            section += f"- **{param}:** `{value}`\n"
        section += "\n"
    return section


# =============================================================================
# GEE REPORT (01, 02, 03, 04, 07, 08, 09, 10, 11)
# =============================================================================

_GEE_INTERPRETATION = """\
## Interpretation Guide

**Treatment reference:** Placebo.
All treatment coefficients reflect the MPH effect relative to Placebo:
- **Positive β** → MPH shows MORE of that state than Placebo
- **Negative β** → MPH shows LESS of that state than Placebo

**Mental state reference:** on-task.
All mental-state and interaction coefficients are log-odds relative to on-task.

**Multiple comparison correction:** Applied within each model step (M0, M1, M2 separately).
The starred model is the one selected by the LRT/Wald test.

**Significance stars:** * p < .05, ** p < .01, *** p < .001

---
*Generated automatically by the Wandering Mind behavioral analysis pipeline*
"""

_LMM_INTERPRETATION = """\
## Interpretation Guide

**Treatment reference:** Placebo.
The coefficient `treatment[T.Methylphenidate]` shows the MPH effect relative to Placebo:
- **Positive β** → MPH shows higher values than Placebo
- **Negative β** → MPH shows lower values than Placebo

**Mental state reference:** on-task.

**Multiple comparison correction:** Applied within each model step.

**Significance stars:** * p < .05, ** p < .01, *** p < .001

---
*Generated automatically by the Wandering Mind behavioral analysis pipeline*
"""


def generate_subjective_probe_report(
    report_path: str,
    n_initial: int,
    n_removed: int,
    n_final: int,
    removal_reasons: Dict[str, int],
    analyses_run: List[str],
    output_dir: str,
    figures_dir: str,
    stats_dir: str,
    parameters: Dict[str, Any],
    pipeline_exclusions: Optional[Dict[str, str]] = None,
    correction_method: Optional[str] = None,
) -> None:
    """
    Generate a publication-ready report for GEE mental-state analyses (01–04, 07–11).

    The report includes:
    - Research hypothesis (from parameters['hypothesis'] if present)
    - Methods: model formulas, reference levels, correction
    - Detailed participant filtering summary (per-subject reasons, included list)
    - Full stepped coefficient tables per model step
    - LRT / Wald model comparison table
    - Significant effects summary
    - Figure inventory
    - Interpretation guide

    Parameters
    ----------
    report_path : str
        Full path for the output REPORT.md file.
    n_initial, n_removed, n_final, removal_reasons
        Sample metadata (may be None; falls back to filtering_report.json).
    analyses_run : list of str
        Human-readable names of analyses performed.
    output_dir, figures_dir, stats_dir : str
        Paths to output, figures, and stats directories.
    parameters : dict
        Passed through from the calling script; used for hypothesis, treatment
        variable, mental states, etc.
    pipeline_exclusions : dict, optional
        Additional subject exclusions specific to this pipeline.
        Keys are subject IDs (str or int), values are reason strings.
        Example: {"42": "Missing ADHD severity score"}
    """
    title = analyses_run[0] if analyses_run else "Behavioral Analysis Report"
    hypothesis = parameters.get("hypothesis", "")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    out = [
        f"# {title}\n",
        f"**Generated:** {timestamp}  ",
        f"**Pipeline:** Wandering Mind — Behavioral Analysis\n",
        "---\n",
    ]

    # Hypothesis
    if hypothesis:
        out.append(f"## Hypothesis\n\n{hypothesis}\n")

    # Methods
    corstr = GEE_MENTAL_STATES.get("corstr", "independence")
    ref_mental = GEE_MENTAL_STATES.get("reference_category", "on-task")
    # Use passed correction_method, fall back to config default
    corr_method = correction_method if correction_method else CORRECTION_METHOD
    corr_label = _correction_method_label(corr_method)

    out.append(
        f"""## Methods

### Statistical model

Multinomial GEE (R package: `multgee`, function `nomLORgee`) with independence working correlation.

| Setting | Value |
|---------|-------|
| Treatment reference | Methylphenidate (MPH) |
| Mental state reference | {ref_mental} |
| Correlation structure | {corstr} |
| Multiple comparison correction | {corr_label} (within model) |
| Significance threshold | α = {CORRECTION_ALPHA} |

**Stepped model comparison:**

| Step | Formula |
|------|---------|
| M0 | mental\\_state ~ treatment |
| M1 | mental\\_state ~ treatment + moderator |
| M2 | mental\\_state ~ treatment × moderator |

Wald tests at each transition determine model selection.

### Mental state categories

| Category | Label |
|----------|-------|
| on-task | Focused on the primary task (reference) |
| about-task | Task-related off-task thought |
| distracted | Stimulus-driven distraction |
| deliberate | Intentional mind-wandering |
| spontaneous | Spontaneous mind-wandering |
| blank | Mind blanking |

### Participant inclusion criterion

Minimum {MIN_PROBE_RESPONSES} valid probe responses per session.
"""
    )

    # Participants
    out.append(_data_summary_section(pipeline_exclusions=pipeline_exclusions))

    # Load results from stats dir
    coef_df, comp_df = _load_gee_results(stats_dir)

    # Also check first-level subdirectories (e.g. 07_time_on_task structure)
    sub_results: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    if stats_dir and os.path.exists(stats_dir):
        for entry in sorted(os.listdir(stats_dir)):
            sub = os.path.join(stats_dir, entry)
            if os.path.isdir(sub):
                sub_coef, sub_comp = _load_gee_results(sub)
                if sub_coef is not None:
                    sub_results.append((entry, sub_coef, sub_comp))

    out.append("## Statistical Results\n")

    def _emit_results(
        label: str, c_df: pd.DataFrame, cmp_df: pd.DataFrame
    ) -> None:
        if label:
            out.append(f"### Analysis: {label.replace('_', ' ').title()}\n")

        # Model comparison first
        if cmp_df is not None and not cmp_df.empty:
            out.append("#### Model Comparison (Wald / LRT)\n")
            out.append(_format_model_comparison(cmp_df))

        # Coefficient tables per model step
        if c_df is not None and not c_df.empty:
            model_col = "model" if "model" in c_df.columns else None
            if model_col:
                canonical = ["M0_treatment", "M1_additive", "M2_interaction"]
                present = [m for m in canonical if m in c_df[model_col].values]
                # Include non-canonical models (e.g. treatment-only baselines)
                for m in c_df[model_col].unique():
                    if m not in present and "intercept" not in str(m).lower():
                        present.append(m)
                for model_name in present:
                    subset = c_df[c_df[model_col] == model_name].copy()
                    out.append(f"#### {model_name}\n")
                    out.append(_format_coef_table(subset))
            else:
                out.append("#### Coefficients\n")
                out.append(_format_coef_table(c_df))

        # Significant effects
        if c_df is not None:
            out.append("#### Significant Effects\n")
            out.append(_significant_effects_summary(c_df))

    # Primary stats_dir results
    if coef_df is not None or comp_df is not None:
        _emit_results("", coef_df, comp_df)

    # Subdirectory results (e.g. 07_time_on_task structure)
    for sub_name, sub_coef, sub_comp in sub_results:
        _emit_results(sub_name, sub_coef, sub_comp)

    if coef_df is None and not sub_results:
        out.append(
            "_No statistical results found. "
            "Run the corresponding R script first._\n\n"
        )

    # Figures
    out.append(_figures_section(figures_dir))

    # Output files
    out.append(_output_files_section(stats_dir))

    # Interpretation
    out.append(_GEE_INTERPRETATION)

    save_report(report_path, "\n".join(out))


# =============================================================================
# LMM REPORT (05, 06, 12)
# =============================================================================

def generate_objective_markers_report(
    report_path: str,
    n_initial: int,
    n_removed: int,
    n_final: int,
    removal_reasons: Dict[str, int],
    behavioral_markers: Optional[pd.DataFrame],
    error_markers: Optional[pd.DataFrame],
    output_dir: str,
    figures_dir: str,
    stats_dir: str,
    parameters: Dict[str, Any],
    pipeline_exclusions: Optional[Dict[str, str]] = None,
    correction_method: Optional[str] = None,
) -> None:
    """
    Generate a publication-ready report for LMM behavioral marker analyses (05, 06, 12).

    Includes:
    - Methods: LMM formula, normalization, reference levels
    - Detailed participant filtering (per-subject reasons, included list)
    - Full stepped coefficient tables (M0, M1, M2) per outcome measure
    - LRT model comparison table
    - Significant effects summary
    - Descriptive statistics tables by treatment and mental state
    - Figure inventory

    Parameters
    ----------
    behavioral_markers : pd.DataFrame or None
        Probe-level behavioral marker data (for descriptive statistics).
    error_markers : pd.DataFrame or None
        Probe-level error marker data (for descriptive statistics).
    pipeline_exclusions : dict, optional
        Additional subject exclusions specific to this pipeline.
        Keys are subject IDs (str or int), values are reason strings.
    """
    analysis_name = parameters.get("analysis_name", "Behavioral Markers Analysis")
    hypothesis = parameters.get("hypothesis", "")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    default_formula = "{measure}_norm ~ treatment + task"
    rt_formula = LMM_RT_MARKERS.get("formula", default_formula)
    err_formula = LMM_ERROR_MARKERS.get("formula", default_formula)
    optimizer = LMM_RT_MARKERS.get("optimizer", "powell")
    corr_method = correction_method or CORRECTION_METHOD
    corr_label = _correction_method_label(corr_method)

    out = [
        f"# {analysis_name}\n",
        f"**Generated:** {timestamp}  ",
        f"**Pipeline:** Wandering Mind — Behavioral Analysis\n",
        "---\n",
    ]

    if hypothesis:
        out.append(f"## Hypothesis\n\n{hypothesis}\n")

    out.append(
        f"""## Methods

### Statistical model

Linear Mixed Model (LMM, statsmodels `MixedLM`) with random intercept per participant.

| Setting | Value |
|---------|-------|
| RT markers formula | `{rt_formula}` |
| Error markers formula | `{err_formula}` |
| Random effects | `~1` (random intercept by participant) |
| Optimization | `{optimizer}` |
| Treatment reference | Methylphenidate (MPH) |
| Mental state reference | on-task |
| Multiple comparison correction | {corr_label} (within model step) |
| Significance threshold | α = {CORRECTION_ALPHA} |

**Stepped model comparison:**

| Step | Formula |
|------|---------|
| M0 | measure\\_norm ~ treatment + task |
| M1 | measure\\_norm ~ treatment + mental\\_state + task |
| M2 | measure\\_norm ~ treatment × mental\\_state + task |

LRT (Likelihood Ratio Test with ML fitting) at each step.

### Outcome measures

| Marker | Description |
|--------|-------------|
| RT\\_mean | Mean reaction time (correct Go trials, z-scored per subject) |
| RTCV | RT coefficient of variation = SD(RT) / Mean(RT) |
| omission\\_rate | Proportion of missed Go trials |
| commission\\_rate | Proportion of false alarms to NoGo stimuli |
| total\\_error\\_rate | (omissions + commissions) / total trials |

### Trial selection

- Correct Go trials with RT > 200 ms
- {parameters.get('trials_before_probe', 5)} trials immediately preceding each probe
- Minimum 3 trials per probe segment for valid aggregation
- RT outliers: method = `{RT_OUTLIER_METHOD}`, threshold = {RT_OUTLIER_THRESHOLD}
- Participant inclusion: ≥ {MIN_PROBE_RESPONSES} valid probe responses per session
"""
    )

    # Participants
    out.append(_data_summary_section(pipeline_exclusions=pipeline_exclusions))

    # Load LMM results
    coef_df, comp_df = _load_lmm_results(stats_dir)

    out.append("## Statistical Results\n")

    if coef_df is not None and not coef_df.empty:
        # Iterate by measure, then by model
        measure_col = "measure" if "measure" in coef_df.columns else None
        if measure_col:
            for measure in coef_df[measure_col].unique():
                out.append(f"### {measure}\n")

                # Model comparison for this measure
                if comp_df is not None and "measure" in comp_df.columns:
                    m_comp = comp_df[comp_df["measure"] == measure]
                    out.append("#### Model Comparison (LRT)\n")
                    out.append(_format_model_comparison(m_comp))

                m_coefs = coef_df[coef_df[measure_col] == measure]
                for model_name in ["M0_treatment", "M1_additive", "M2_interaction"]:
                    subset = m_coefs[m_coefs["model"] == model_name]
                    if subset.empty:
                        continue
                    out.append(f"#### {model_name}\n")
                    out.append(_format_coef_table(subset))

                out.append("#### Significant Effects\n")
                out.append(_significant_effects_summary(m_coefs))
        else:
            # No measure column — just dump everything
            if comp_df is not None:
                out.append("#### Model Comparison (LRT)\n")
                out.append(_format_model_comparison(comp_df))
            out.append("#### Coefficients\n")
            out.append(_format_coef_table(coef_df))
            out.append("#### Significant Effects\n")
            out.append(_significant_effects_summary(coef_df))
    else:
        out.append(
            "_No LMM results found. Run the analysis Python script first._\n\n"
        )

    # Descriptive statistics
    def _desc_table(df: pd.DataFrame, cols: list) -> None:
        available = [c for c in cols if c in df.columns]
        has_grouping = (
            "probe_response" in df.columns and "treatment" in df.columns
        )
        if not available or not has_grouping:
            return
        out.append("### Descriptive Statistics\n")
        for col in available:
            summary = (
                df.groupby(["probe_response", "treatment"], observed=True)[col]
                .agg(["mean", "std", "count"])
                .round(3)
            )
            out.append(f"**{col}** (mean +/- SD by mental state x treatment):\n\n")
            out.append(summary.to_markdown() + "\n\n")

    if behavioral_markers is not None and len(behavioral_markers) > 0:
        _desc_table(behavioral_markers, ["RT_mean", "RTCV"])

    error_cols = ["omission_rate", "commission_rate", "total_error_rate"]
    if error_markers is not None and len(error_markers) > 0:
        _desc_table(error_markers, error_cols)

    # Figures
    out.append(_figures_section(figures_dir))

    # Output files
    out.append(_output_files_section(stats_dir))

    # Interpretation
    out.append(_LMM_INTERPRETATION)

    save_report(report_path, "\n".join(out))
