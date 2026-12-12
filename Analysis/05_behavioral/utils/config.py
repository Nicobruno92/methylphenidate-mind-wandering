"""
Thin YAML loader for the behavioral analysis pipeline.

Reads config.yaml and exposes all settings as module-level constants.
No functions, no logic — just data.
"""

import os
from typing import List, Dict, Tuple, Optional

import yaml

# ==========================================
# Load YAML (config.yaml lives one level up, next to the analysis scripts)
# ==========================================
_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "config.yaml"
)

with open(_CONFIG_PATH, "r") as _f:
    _cfg = yaml.safe_load(_f)

# ==========================================
# Repo root (utils/ is at Analysis/05_behavioral/utils/ → 3 levels up)
# ==========================================
REPO_ROOT: str = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)

# ==========================================
# Experiment
# ==========================================
_subj_range = _cfg["subjects_range"]
SUBJECTS: List[str] = [f"{i:02d}" for i in range(_subj_range[0], _subj_range[1])]
SESSIONS: List[str] = _cfg["sessions"]
TASKS: List[str] = _cfg["tasks"]

# ==========================================
# Probe categories
# ==========================================
PROBE_RESPONSE_ORDER: List[str] = _cfg["probe_response_order"]
KEY_MENTAL_STATES: List[str] = _cfg["key_mental_states"]
MENTAL_STATE_MAPPING: Dict[str, str] = _cfg["mental_state_mapping"]

# ==========================================
# Category mappings
# ==========================================
DEPTH_MAP: Dict[int, str] = {int(k): v for k, v in _cfg["depth_map"].items()}
CONFIDENCE_MAP: Dict[int, str] = {int(k): v for k, v in _cfg["confidence_map"].items()}

# ==========================================
# Paths (absolute, built from repo root)
# ==========================================
RESULTS_FOLDER: str = _cfg["results_folder"]
DATA_FOLDER: str = os.path.join(REPO_ROOT, _cfg["data_folder"])
STATS_FOLDER: str = os.path.join(REPO_ROOT, _cfg["stats_folder"])
METADATA_FILE: str = os.path.join(REPO_ROOT, _cfg["metadata_file"])

# ==========================================
# Output directories (organized by analysis)
# ==========================================
OUTPUT_BASE: str = os.path.join(REPO_ROOT, _cfg["output"]["base_dir"])

# Treatment analysis
TREATMENT_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["treatment_analysis"]["dir"])
TREATMENT_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["treatment_analysis"]["figures"])
TREATMENT_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["treatment_analysis"]["stats"])
TREATMENT_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"]["treatment_analysis"]["report"])

# Belief analysis
BELIEF_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["belief_analysis"]["dir"])
BELIEF_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["belief_analysis"]["figures"])
BELIEF_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["belief_analysis"]["stats"])
BELIEF_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"]["belief_analysis"]["report"])
BELIEF_PHASE1_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["belief_analysis"]["phase1_belief_assessment"])
BELIEF_PHASE2_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["belief_analysis"]["phase2_main_model"])
BELIEF_PHASE3_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["belief_analysis"]["phase3_sensitivity"])

# Depth interaction
DEPTH_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["depth"]["dir"])
DEPTH_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["depth"]["figures"])
DEPTH_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["depth"]["stats"])
DEPTH_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"]["depth"]["report"])

# ADHD interaction
ADHD_INTERACTION_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["adhd"]["dir"])
ADHD_INTERACTION_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["adhd"]["figures"])
ADHD_INTERACTION_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["adhd"]["stats"])
ADHD_INTERACTION_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"]["adhd"]["report"])

# RT markers
RT_MARKERS_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["rt_markers"]["dir"])
RT_MARKERS_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["rt_markers"]["figures"])
RT_MARKERS_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["rt_markers"]["stats"])
RT_MARKERS_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"]["rt_markers"]["report"])

# Error markers — window-aware (multiple confirmatory pre-probe windows are
# generated every run; see config.yaml::statistics.error_markers.windows).
_ERR_WINDOWS_CFG = _cfg["statistics"]["error_markers"]["windows"]
ERROR_MARKERS_WINDOWS: List[int] = list(_ERR_WINDOWS_CFG["values"])
ERROR_MARKERS_CONFIRMATORY_WINDOW: int = int(_ERR_WINDOWS_CFG["confirmatory"])
assert ERROR_MARKERS_CONFIRMATORY_WINDOW in ERROR_MARKERS_WINDOWS, (
    "config.yaml::statistics.error_markers.windows.confirmatory must be one "
    "of statistics.error_markers.windows.values"
)

ERROR_MARKERS_BASE_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["error_markers"]["dir"])


def error_markers_window_dirs(window: int, model: str = "glmm") -> Dict[str, str]:
    """
    Build the output/figures/stats/report paths for one error-markers window.

    As of 2026-08-31, the binomial GLMM (``06d_error_markers_binomial_glmm.py``)
    is the PRIMARY analysis for `omission_rate`/`commission_rate` — its
    outputs live directly under ``n{window}/``, not in a `binomial_glmm/`
    subfolder (a primary result should not be nested under a "which model"
    subfolder; the earlier `binomial_glmm/` layout inverted this and caused
    real confusion navigating the tree). The Gaussian LMM
    (``06_error_markers_analysis.py``) is now the sensitivity companion and
    moved DOWN into ``n{window}/lmm_gaussian/``.

    Parameters
    ----------
    window : int
        Pre-probe window size in trials (must be a member of
        ``ERROR_MARKERS_WINDOWS``).
    model : {"glmm", "gaussian"}
        Which model's dirs to return. ``"glmm"`` (default — the primary
        model) returns ``n{window}/{figures,stats}`` directly. ``"gaussian"``
        (the sensitivity companion) returns ``n{window}/lmm_gaussian/{figures,stats}``.

    Returns
    -------
    dict of str
        Keys ``"output"``, ``"figures"``, ``"stats"``, ``"report"``.
    """
    assert model in ("glmm", "gaussian"), (
        f"Unexpected model '{model}' — must be 'glmm' (primary) or "
        f"'gaussian' (sensitivity companion)."
    )
    window_base = os.path.join(ERROR_MARKERS_BASE_DIR, f"n{window}")
    base = window_base if model == "glmm" else os.path.join(window_base, "lmm_gaussian")
    return {
        "output": base,
        "figures": os.path.join(base, "figures"),
        "stats": os.path.join(base, "stats"),
        "report": os.path.join(base, "REPORT.md"),
    }


# Confirmatory-window aliases. ERROR_MARKERS_*_DIR historically meant "the
# error-markers pipeline's output" back when there was only one model
# (Gaussian LMM) — every existing importer of these names
# (06_error_markers_analysis.py, 07_generate_paired_plots.py's
# rt_markers/lmm reads, quick_regenerate_all_reports.py, etc.) still expects
# THE GAUSSIAN LMM's dirs specifically, so these aliases keep pointing at
# model="gaussian" (n{window}/lmm_gaussian/) rather than silently becoming
# the GLMM's dirs out from under those callers. Code that wants the
# GLMM-primary dirs calls error_markers_window_dirs(window) directly
# (model="glmm" is the default) — see 06d_error_markers_binomial_glmm.py.
_CONFIRMATORY_DIRS = error_markers_window_dirs(ERROR_MARKERS_CONFIRMATORY_WINDOW, model="gaussian")
ERROR_MARKERS_OUTPUT_DIR: str = _CONFIRMATORY_DIRS["output"]
ERROR_MARKERS_FIGURES_DIR: str = _CONFIRMATORY_DIRS["figures"]
ERROR_MARKERS_STATS_DIR: str = _CONFIRMATORY_DIRS["stats"]
ERROR_MARKERS_REPORT: str = _CONFIRMATORY_DIRS["report"]

# Time-on-task analysis
TIME_ON_TASK_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["time_on_task"]["dir"])
TIME_ON_TASK_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["time_on_task"]["figures"])
TIME_ON_TASK_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["time_on_task"]["stats"])
TIME_ON_TASK_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"]["time_on_task"]["report"])

# Modality analysis
MODALITY_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["modality"]["dir"])
MODALITY_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["modality"]["figures"])
MODALITY_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["modality"]["stats"])
MODALITY_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"]["modality"]["report"])

# Sleep analysis (KSS + Sleep Hours sub-analyses)
SLEEP_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["sleep"]["dir"])
SLEEP_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"]["sleep"]["report"])
SLEEP_KSS_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["sleep"]["kss"]["dir"])
SLEEP_KSS_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["sleep"]["kss"]["figures"])
SLEEP_KSS_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["sleep"]["kss"]["stats"])
SLEEP_HOURS_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["sleep"]["sleep_hours"]["dir"])
SLEEP_HOURS_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["sleep"]["sleep_hours"]["figures"])
SLEEP_HOURS_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["sleep"]["sleep_hours"]["stats"])
SLEEP_GSQS_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["sleep"]["gsqs"]["dir"])
SLEEP_GSQS_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["sleep"]["gsqs"]["figures"])
SLEEP_GSQS_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["sleep"]["gsqs"]["stats"])

# KSS mediation analysis (Treatment → KSS → Mind State)
KSS_MEDIATION_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["kss_mediation"]["dir"])
KSS_MEDIATION_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["kss_mediation"]["figures"])
KSS_MEDIATION_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["kss_mediation"]["stats"])
KSS_MEDIATION_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"]["kss_mediation"]["report"])

# Blinding Session interaction
BLINDING_SESSION_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("blinding_session", {}).get("dir", "Analysis/05_behavioral/outputs/11_blinding_session_interaction"))
BLINDING_SESSION_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("blinding_session", {}).get("figures", "Analysis/05_behavioral/outputs/11_blinding_session_interaction/figures"))
BLINDING_SESSION_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("blinding_session", {}).get("stats", "Analysis/05_behavioral/outputs/11_blinding_session_interaction/stats"))
BLINDING_SESSION_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"].get("blinding_session", {}).get("report", "Analysis/05_behavioral/outputs/11_blinding_session_interaction/REPORT.md"))

# VTC Analysis
VTC_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("vtc_analysis", {}).get("dir", "Analysis/05_behavioral/outputs/12_vtc_analysis"))
VTC_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("vtc_analysis", {}).get("figures", "Analysis/05_behavioral/outputs/12_vtc_analysis/figures"))
VTC_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("vtc_analysis", {}).get("stats", "Analysis/05_behavioral/outputs/12_vtc_analysis/stats"))
VTC_PROFILES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("vtc_analysis", {}).get("profiles", "Analysis/05_behavioral/outputs/12_vtc_analysis/vtc_profiles"))
VTC_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"].get("vtc_analysis", {}).get("report", "Analysis/05_behavioral/outputs/12_vtc_analysis/REPORT.md"))

# 19: Correct belief (unblinding) × Treatment on objective markers
CORRECT_BELIEF_MARKERS_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("correct_belief_markers", {}).get("dir", "Analysis/05_behavioral/outputs/19_correct_belief_markers"))
CORRECT_BELIEF_MARKERS_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("correct_belief_markers", {}).get("figures", "Analysis/05_behavioral/outputs/19_correct_belief_markers/figures"))
CORRECT_BELIEF_MARKERS_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("correct_belief_markers", {}).get("stats", "Analysis/05_behavioral/outputs/19_correct_belief_markers/stats"))
CORRECT_BELIEF_MARKERS_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"].get("correct_belief_markers", {}).get("report", "Analysis/05_behavioral/outputs/19_correct_belief_markers/REPORT.md"))

# Confidence prompt interaction
CONFIDENCE_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["confidence"]["dir"])
CONFIDENCE_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["confidence"]["figures"])
CONFIDENCE_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"]["confidence"]["stats"])
CONFIDENCE_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"]["confidence"]["report"])

# 14: Perceived drug effect — MODULATOR (stepped GEE, no KSS)
PERCEIVED_DRUG_MODULATOR_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("perceived_drug_modulator", {}).get("dir", "Analysis/05_behavioral/outputs/14_perceived_drug_modulator"))
PERCEIVED_DRUG_MODULATOR_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("perceived_drug_modulator", {}).get("figures", "Analysis/05_behavioral/outputs/14_perceived_drug_modulator/figures"))
PERCEIVED_DRUG_MODULATOR_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("perceived_drug_modulator", {}).get("stats", "Analysis/05_behavioral/outputs/14_perceived_drug_modulator/stats"))
PERCEIVED_DRUG_MODULATOR_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"].get("perceived_drug_modulator", {}).get("report", "Analysis/05_behavioral/outputs/14_perceived_drug_modulator/REPORT.md"))

# 16: Parallel mediation — KSS + perceived_drug simultaneously
PARALLEL_MEDIATION_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("parallel_mediation", {}).get("dir", "Analysis/05_behavioral/outputs/16_parallel_mediation"))
PARALLEL_MEDIATION_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("parallel_mediation", {}).get("figures", "Analysis/05_behavioral/outputs/16_parallel_mediation/figures"))
PARALLEL_MEDIATION_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("parallel_mediation", {}).get("stats", "Analysis/05_behavioral/outputs/16_parallel_mediation/stats"))
PARALLEL_MEDIATION_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"].get("parallel_mediation", {}).get("report", "Analysis/05_behavioral/outputs/16_parallel_mediation/REPORT.md"))

# 15: Perceived drug effect — MEDIATOR (mediation paths, no KSS)
PERCEIVED_DRUG_MEDIATOR_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("perceived_drug_mediator", {}).get("dir", "Analysis/05_behavioral/outputs/15_perceived_drug_mediator"))
PERCEIVED_DRUG_MEDIATOR_FIGURES_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("perceived_drug_mediator", {}).get("figures", "Analysis/05_behavioral/outputs/15_perceived_drug_mediator/figures"))
PERCEIVED_DRUG_MEDIATOR_STATS_DIR: str = os.path.join(REPO_ROOT, _cfg["output"].get("perceived_drug_mediator", {}).get("stats", "Analysis/05_behavioral/outputs/15_perceived_drug_mediator/stats"))
PERCEIVED_DRUG_MEDIATOR_REPORT: str = os.path.join(REPO_ROOT, _cfg["output"].get("perceived_drug_mediator", {}).get("report", "Analysis/05_behavioral/outputs/15_perceived_drug_mediator/REPORT.md"))

# Exploratory analyses
_expl_cfg = _cfg["output"].get("exploratory", {})
_mod_cfg = _expl_cfg.get("modulators", {})
EXPLORATORY_BASE_DIR: str = os.path.join(
    REPO_ROOT,
    _expl_cfg.get("base_dir", "Analysis/05_behavioral/outputs/exploratory"),
)
EXPLORATORY_FIGURES_DIR: str = os.path.join(
    REPO_ROOT,
    _expl_cfg.get("figures", "Analysis/05_behavioral/outputs/exploratory/figures"),
)
MODULATORS_MERGED_DATA: str = os.path.join(
    REPO_ROOT,
    _mod_cfg.get("merged_data", "data/processed/all_modulators_probe_data.csv"),
)
MODULATORS_CONFIG: List = _mod_cfg.get("items", [])
MODULATOR_GROUPS: List = _expl_cfg.get("modulator_groups", [])


# ==========================================
# Participant filtering
# ==========================================
MIN_PROBE_RESPONSES: int = _cfg["min_probe_responses_per_session"]

# ==========================================
# RT outlier removal
# ==========================================
_stats_cfg = _cfg.get("statistics", {})
RT_OUTLIER_METHOD: str = _stats_cfg.get("rt_outlier_method", "modified_zscore")
RT_OUTLIER_THRESHOLD: float = _stats_cfg.get("rt_outlier_threshold", 3.5)

# ==========================================
# Probe-level outlier removal
# ==========================================
_outlier_cfg = _stats_cfg.get("outliers", {})
PROBE_OUTLIER_METHOD: str = _outlier_cfg.get("method", "zscore")
PROBE_OUTLIER_THRESHOLD: float = float(_outlier_cfg.get("threshold", 3.0))
PROBE_OUTLIER_SCOPE: str = _outlier_cfg.get("scope", "global")
PARTICIPANT_EXCLUSION_SD: float = float(_outlier_cfg.get("participant_exclusion_sd", 3.0))
MIN_PROBES_AFTER_REMOVAL: int = int(_outlier_cfg.get("min_probes_after_removal", 5))

# Error markers (omission_rate, commission_rate, total_error_rate) use their
# OWN outlier block (`statistics.error_markers_outliers`), not the shared one
# above — z-score outlier removal is inappropriate for these sparse,
# near-floor rates (see config.yaml's comment on that block for the
# omission_rate/5-trial-window degeneracy this fixes). Consumed by
# 06_error_markers_analysis.py and 06c_error_markers_window_lmm.py only.
_error_outlier_cfg = _stats_cfg.get("error_markers_outliers", {})
ERROR_PROBE_OUTLIER_METHOD: str = _error_outlier_cfg.get("method", "none")
ERROR_PROBE_OUTLIER_THRESHOLD: float = float(_error_outlier_cfg.get("threshold", 3.0))
ERROR_PROBE_OUTLIER_SCOPE: str = _error_outlier_cfg.get("scope", "global")
_error_participant_sd = _error_outlier_cfg.get("participant_exclusion_sd", None)
ERROR_PARTICIPANT_EXCLUSION_SD: Optional[float] = (
    float(_error_participant_sd) if _error_participant_sd is not None else None
)
ERROR_MIN_PROBES_AFTER_REMOVAL: int = int(_error_outlier_cfg.get("min_probes_after_removal", 5))

# ==========================================
# Behavioral markers aggregation
# ==========================================
AGGREGATION_CONFIG: Dict = _stats_cfg.get("aggregation", {})
AGGREGATION_ENABLED: bool = AGGREGATION_CONFIG.get("enabled", True)
AGGREGATION_TRIALS_BEFORE_PROBE: int = AGGREGATION_CONFIG.get("trials_before_probe", 5)
AGGREGATION_FILTER_CORRECT_ONLY: bool = AGGREGATION_CONFIG.get("filter_correct_only", False)
AGGREGATION_RT_MIN: float = AGGREGATION_CONFIG.get("rt_min_threshold", 0.200)
AGGREGATION_MIN_TRIALS: int = AGGREGATION_CONFIG.get("min_trials_per_probe", 3)
AGGREGATION_OUTPUT_DIR: str = os.path.join(REPO_ROOT, AGGREGATION_CONFIG.get("output_dir", "data/aggregated_features/behavior"))
# Note: Aggregation uses global RT_OUTLIER_METHOD and RT_OUTLIER_THRESHOLD (no duplication)

# ==========================================
# Statistical Models Configuration
# ==========================================
STATISTICS_CONFIG: Dict = _cfg.get("statistics", {})

# LMM configurations - read directly from statistics section (YAML-driven, strict).
# Inject key_mental_states so fit_lmm_full is decoupled from the module-level
# KEY_MENTAL_STATES constant (each pipeline owns the list it fits with).
LMM_RT_MARKERS: Dict = {**STATISTICS_CONFIG["rt_markers"], "key_mental_states": KEY_MENTAL_STATES}
LMM_ERROR_MARKERS: Dict = {**STATISTICS_CONFIG["error_markers"], "key_mental_states": KEY_MENTAL_STATES}
LMM_VTC_MARKERS: Dict = {**STATISTICS_CONFIG["vtc_analysis"], "key_mental_states": KEY_MENTAL_STATES}

# Confidence sensitivity variants: same LMM params but stepped_formulas include confidence_z.
# The confidence_sensitivity sub-dict is extracted from the parent YAML section and merged
# with the base config so that optimizer, normalisation, etc. are identical.
_rt_conf_sens = STATISTICS_CONFIG["rt_markers"].get("confidence_sensitivity", {})
LMM_RT_MARKERS_CONF_SENS: Dict = {
    **LMM_RT_MARKERS,
    "stepped_formulas": _rt_conf_sens.get("stepped_formulas", []),
}

_err_conf_sens = STATISTICS_CONFIG["error_markers"].get("confidence_sensitivity", {})
LMM_ERROR_MARKERS_CONF_SENS: Dict = {
    **LMM_ERROR_MARKERS,
    "stepped_formulas": _err_conf_sens.get("stepped_formulas", []),
}

_vtc_conf_sens = STATISTICS_CONFIG["vtc_analysis"].get("confidence_sensitivity", {})
LMM_VTC_MARKERS_CONF_SENS: Dict = {
    **LMM_VTC_MARKERS,
    "stepped_formulas": _vtc_conf_sens.get("stepped_formulas", []),
}

LMM_CORRECT_BELIEF_MARKERS: Dict = {
    **STATISTICS_CONFIG["correct_belief_markers"],
    "key_mental_states": KEY_MENTAL_STATES,
}

# GEE configurations
GEE_CONFIG: Dict = STATISTICS_CONFIG.get("gee", {})
GEE_MENTAL_STATES: Dict = GEE_CONFIG.get("mental_states", {
    "formula": "mental_state ~ treatment",
    "family": "multinomial",
    "corstr": "exchangeable",
    "reference_category": "on-task"
})
GEE_ADHD_INTERACTION: Dict = GEE_CONFIG.get("adhd_interaction", {})
GEE_DEPTH_INTERACTION: Dict = GEE_CONFIG.get("depth_interaction", {})

# Multiple comparison correction — single global key: statistics.correction_method
CORRECTION_METHOD: str = STATISTICS_CONFIG.get("correction_method", "fdr_bh")
CORRECTION_ALPHA: float = STATISTICS_CONFIG.get("alpha", 0.05)

# Diagnostics
DIAGNOSTICS_CONFIG: Dict = STATISTICS_CONFIG.get("diagnostics", {})

# ==========================================
# Visualization
# ==========================================
COLORS: Dict[str, str] = _cfg["colors"]
HEATMAP_COLOR: str = _cfg["colors"].get("heatmap_color", "#4DBBD5")
TREATMENT_PALETTE: List[str] = _cfg["treatment_palette"]
DEPTH_PALETTE: List[str] = _cfg["depth_palette"]
DEFAULT_FIGSIZE: Tuple[int, int] = tuple(_cfg["figure"]["default_figsize"])
DPI: int = _cfg["figure"]["dpi"]
FIGURE_DEFAULTS: Dict = _cfg["figure"]
RAINCLOUD_DEFAULTS: Dict = _cfg["raincloud"]

# Forest plot configuration
FOREST_PLOT_CONFIG: Dict = _cfg.get("forest_plot", {})
FOREST_PLOT_FIGSIZE: Tuple[int, int] = tuple(FOREST_PLOT_CONFIG.get("figsize", [6, 3]))
FOREST_PLOT_POINT_SIZE: int = FOREST_PLOT_CONFIG.get("point_size", 2)  # Nearly invisible
FOREST_PLOT_LINE_WIDTH: float = FOREST_PLOT_CONFIG.get("line_width", 0.8)  # Very thin lines
FOREST_PLOT_COLORS: Dict[str, str] = FOREST_PLOT_CONFIG.get("colors", {
    "main_effect": "#2E86AB",
    "interaction_effect": "#F18F01",
    "treatment_effect": "#DE237B",
    "moderator_effect": "#9AC529",
    "significant": "#000000",
    "non_significant": "#888888",
    "null_line": "#666666"
})
FOREST_PLOT_EFFECT_PALETTE: Dict[str, str] = FOREST_PLOT_CONFIG.get("effect_palette", {
    "treatment": "#42B9B2",
    "depth": "#9AC529",
    "adhd": "#9AC529",
    "interaction": "#F38A31",
})
FOREST_PLOT_MARKERS: Dict[str, str] = FOREST_PLOT_CONFIG.get("markers", {
    "main": "o",
    "interaction": "s",
    "treatment": "D"
})
FOREST_PLOT_ALPHA: Dict[str, float] = FOREST_PLOT_CONFIG.get("alpha", {
    "significant": 1.0,
    "non_significant": 0.4
})
FOREST_PLOT_TREATMENT_ALPHA: List[float] = FOREST_PLOT_CONFIG.get("treatment_alpha", [0.4, 0.85])

# Stepped forest plot configuration
FOREST_PLOT_STEPPED: Dict = FOREST_PLOT_CONFIG.get("stepped", {})
FOREST_PLOT_STEPPED_FIGSIZE: Tuple[int, int] = tuple(
    FOREST_PLOT_STEPPED.get("figsize_per_panel", [3, 4])
)
FOREST_PLOT_SHOW_FORMULA: bool = FOREST_PLOT_STEPPED.get("show_formula", True)
FOREST_PLOT_SHOW_LL: bool = FOREST_PLOT_STEPPED.get("show_ll", True)
FOREST_PLOT_SHOW_LRT: bool = FOREST_PLOT_STEPPED.get("show_lrt", True)

# Paired combined-plot layout (two DVs side by side, shared y-axis + legend)
PAIRED_PLOT_CONFIG: Dict = _cfg.get("paired_plot", {})
PAIRED_PLOT_PANEL_WIDTH_SCALE: float = PAIRED_PLOT_CONFIG.get("panel_width_scale", 0.22)
PAIRED_PLOT_TEXT_SCALE: float = PAIRED_PLOT_CONFIG.get("text_scale", 0.80)
PAIRED_PLOT_TITLE_H_IN: float = PAIRED_PLOT_CONFIG.get("title_height_in", 0.34)
PAIRED_PLOT_LEGEND_H_IN: float = PAIRED_PLOT_CONFIG.get("legend_height_in", 0.62)
PAIRED_PLOT_LEFT_MARGIN_IN: float = PAIRED_PLOT_CONFIG.get("left_margin_in", 0.40)
PAIRED_PLOT_BASE_DPI: int = PAIRED_PLOT_CONFIG.get("base_image_dpi", 300)
PAIRED_PLOT_FOREST_POINT_SIZE: float = PAIRED_PLOT_CONFIG.get("forest_point_size", 2)
PAIRED_PLOT_FOREST_LINE_WIDTH: float = PAIRED_PLOT_CONFIG.get("forest_line_width", 0.8)

# ==========================================
# Label cleaning
# ==========================================
LABEL_CLEANING: Dict = _cfg.get("label_cleaning", {})
LABEL_TREATMENT_MAP: Dict[str, str] = LABEL_CLEANING.get("treatment_map", {})
LABEL_MENTAL_STATE_MAP: Dict[str, str] = LABEL_CLEANING.get("mental_state_map", {})
LABEL_TASK_MAP: Dict[str, str] = LABEL_CLEANING.get("task_map", {})
LABEL_INTERACTION_SEP: str = LABEL_CLEANING.get("interaction_separator", " × ")
LABEL_EFFECT_TYPE_COLORS: Dict[str, str] = LABEL_CLEANING.get("effect_type_colors", {
    "treatment": "#42B9B2",
    "mental_state": "#9AC529",
    "task": "#888888",
    "interaction": "#F38A31",
    "moderator": "#DE237B",
    "other": "#666666",
})

# ==========================================
# Markov transition analysis (12_markov_transitions_analysis.py)
# ==========================================
_markov = _cfg["markov_analysis"]

MARKOV_STATE_MODES: List[str] = _markov["state_modes"]
MARKOV_BINARY_ON_TASK_STATES: List[str] = _markov["binary_on_task_states"]
MARKOV_MIN_SUBJECTS_PER_CELL: int = int(_markov["min_subjects_per_cell"])
MARKOV_CORRECTION_METHOD: str = _markov["correction_method"]
MARKOV_CORRECTION_ALPHA: float = float(_markov["correction_alpha"])

MARKOV_OUTPUT_DIR: str = os.path.join(REPO_ROOT, _markov["output"]["dir"])
MARKOV_FIGURES_DIR: str = os.path.join(REPO_ROOT, _markov["output"]["figures"])
MARKOV_STATS_DIR: str = os.path.join(REPO_ROOT, _markov["output"]["stats"])
