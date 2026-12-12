"""
Behavioral analysis pipeline utilities.

Provides configuration, data loading, and plotting functions.
Import from here for convenience:
    from utils import SUBJECTS, load_beh_data, create_raincloud_plot
"""

from .config import (
    REPO_ROOT, SUBJECTS, SESSIONS, TASKS,
    PROBE_RESPONSE_ORDER, KEY_MENTAL_STATES, MENTAL_STATE_MAPPING,
    DEPTH_MAP, CONFIDENCE_MAP,
    RESULTS_FOLDER, DATA_FOLDER, STATS_FOLDER,
    METADATA_FILE,
    OUTPUT_BASE,
    BELIEF_OUTPUT_DIR, BELIEF_FIGURES_DIR, BELIEF_STATS_DIR, BELIEF_REPORT,
    BELIEF_PHASE1_DIR, BELIEF_PHASE2_DIR, BELIEF_PHASE3_DIR,
    TREATMENT_OUTPUT_DIR, TREATMENT_FIGURES_DIR, TREATMENT_STATS_DIR, TREATMENT_REPORT,
    DEPTH_OUTPUT_DIR, DEPTH_FIGURES_DIR, DEPTH_STATS_DIR, DEPTH_REPORT,
    ADHD_INTERACTION_OUTPUT_DIR, ADHD_INTERACTION_FIGURES_DIR, ADHD_INTERACTION_STATS_DIR, ADHD_INTERACTION_REPORT,
    RT_MARKERS_OUTPUT_DIR, RT_MARKERS_FIGURES_DIR, RT_MARKERS_STATS_DIR, RT_MARKERS_REPORT,
    ERROR_MARKERS_OUTPUT_DIR, ERROR_MARKERS_FIGURES_DIR, ERROR_MARKERS_STATS_DIR, ERROR_MARKERS_REPORT,
    ERROR_MARKERS_WINDOWS, ERROR_MARKERS_CONFIRMATORY_WINDOW, ERROR_MARKERS_BASE_DIR, error_markers_window_dirs,
    TIME_ON_TASK_OUTPUT_DIR, TIME_ON_TASK_FIGURES_DIR, TIME_ON_TASK_STATS_DIR, TIME_ON_TASK_REPORT,
    MODALITY_OUTPUT_DIR, MODALITY_FIGURES_DIR, MODALITY_STATS_DIR, MODALITY_REPORT,
    SLEEP_OUTPUT_DIR, SLEEP_REPORT,
    SLEEP_KSS_OUTPUT_DIR, SLEEP_KSS_FIGURES_DIR, SLEEP_KSS_STATS_DIR,
    SLEEP_HOURS_OUTPUT_DIR, SLEEP_HOURS_FIGURES_DIR, SLEEP_HOURS_STATS_DIR,
    SLEEP_GSQS_OUTPUT_DIR, SLEEP_GSQS_FIGURES_DIR, SLEEP_GSQS_STATS_DIR,
    KSS_MEDIATION_OUTPUT_DIR, KSS_MEDIATION_FIGURES_DIR,
    KSS_MEDIATION_STATS_DIR, KSS_MEDIATION_REPORT,
    PERCEIVED_DRUG_MODULATOR_OUTPUT_DIR, PERCEIVED_DRUG_MODULATOR_FIGURES_DIR,
    PERCEIVED_DRUG_MODULATOR_STATS_DIR, PERCEIVED_DRUG_MODULATOR_REPORT,
    PERCEIVED_DRUG_MEDIATOR_OUTPUT_DIR, PERCEIVED_DRUG_MEDIATOR_FIGURES_DIR,
    PERCEIVED_DRUG_MEDIATOR_STATS_DIR, PERCEIVED_DRUG_MEDIATOR_REPORT,
    BLINDING_SESSION_OUTPUT_DIR, BLINDING_SESSION_FIGURES_DIR,
    BLINDING_SESSION_STATS_DIR, BLINDING_SESSION_REPORT,
    VTC_OUTPUT_DIR, VTC_FIGURES_DIR, VTC_STATS_DIR, VTC_PROFILES_DIR, VTC_REPORT,
    CORRECT_BELIEF_MARKERS_OUTPUT_DIR, CORRECT_BELIEF_MARKERS_FIGURES_DIR,
    CORRECT_BELIEF_MARKERS_STATS_DIR, CORRECT_BELIEF_MARKERS_REPORT,
    CONFIDENCE_OUTPUT_DIR, CONFIDENCE_FIGURES_DIR, CONFIDENCE_STATS_DIR, CONFIDENCE_REPORT,
    EXPLORATORY_BASE_DIR,
    EXPLORATORY_FIGURES_DIR,
    MODULATORS_MERGED_DATA, MODULATORS_CONFIG, MODULATOR_GROUPS,
    MIN_PROBE_RESPONSES, RT_OUTLIER_METHOD, RT_OUTLIER_THRESHOLD,
    PROBE_OUTLIER_METHOD, PROBE_OUTLIER_THRESHOLD, PROBE_OUTLIER_SCOPE,
    PARTICIPANT_EXCLUSION_SD, MIN_PROBES_AFTER_REMOVAL,
    ERROR_PROBE_OUTLIER_METHOD, ERROR_PROBE_OUTLIER_THRESHOLD, ERROR_PROBE_OUTLIER_SCOPE,
    ERROR_PARTICIPANT_EXCLUSION_SD, ERROR_MIN_PROBES_AFTER_REMOVAL,
    AGGREGATION_CONFIG, AGGREGATION_ENABLED, AGGREGATION_TRIALS_BEFORE_PROBE,
    AGGREGATION_FILTER_CORRECT_ONLY, AGGREGATION_RT_MIN, AGGREGATION_MIN_TRIALS, AGGREGATION_OUTPUT_DIR,
    # Statistical model configurations
    STATISTICS_CONFIG, LMM_RT_MARKERS, LMM_ERROR_MARKERS, LMM_VTC_MARKERS,
    LMM_RT_MARKERS_CONF_SENS, LMM_ERROR_MARKERS_CONF_SENS, LMM_VTC_MARKERS_CONF_SENS,
    LMM_CORRECT_BELIEF_MARKERS,
    GEE_CONFIG, GEE_MENTAL_STATES, GEE_ADHD_INTERACTION, GEE_DEPTH_INTERACTION,
    CORRECTION_METHOD, CORRECTION_ALPHA, DIAGNOSTICS_CONFIG,
    COLORS, HEATMAP_COLOR, TREATMENT_PALETTE, DEPTH_PALETTE,
    FIGURE_DEFAULTS, RAINCLOUD_DEFAULTS, DPI,
    # Stepped forest plot & label cleaning
    LABEL_EFFECT_TYPE_COLORS, CORRECTION_ALPHA,
)

from .data_loading import (
    load_beh_data, propagate_probes, compute_outlier,
    standardize_session_column,
    aggregate_behavior_by_probe, apply_rt_outlier_removal,
    load_treatment_data, load_belief_data, merge_treatment_and_belief,
    load_sart_order, merge_sart_order, compute_time_on_task,
    propagate_kss, propagate_drug_key, load_sleep_hours, merge_sleep_hours,
    load_gsqs, merge_gsqs,
    load_pharmacokinetic_columns,
    load_unified_trial_data, load_unified_probe_data,
    merge_confidence_into_markers,
    detect_outliers, remove_probe_outliers, remove_participant_outliers,
    apply_manual_exclusions,
)

from .plotting import (
    create_raincloud_plot, create_violin_scatter_plot, save_figure,
    get_significance_symbol, add_significance_bars,
    create_forest_plot, create_forest_plot_from_csv, create_forest_plot_from_gee,
    create_combined_forest_plot, create_forest_plot_by_effect, create_forest_plot_faceted,
    create_combined_gee_plot, create_combined_winning_gee_plot,
    get_significance_from_gee, parse_effect_type_from_coefficient, extract_level_from_coefficient,
    # Standardized stepped forest plot and label utilities
    create_stepped_forest_plot, clean_coefficient_label, classify_effect_type_lmm,
    # Per-subject spaghetti grid (shared by scripts 01, 03, 05, 06, 12)
    create_spaghetti_grid,
    # Combined horizontal raincloud + LMM forest (all pipelines)
    create_combined_horizontal_lmm_plot,
    # Scale-by-mindstate plots (shared by scripts 10 and 14)
    compute_subject_proportions_by_scale,
    create_mindstate_by_scale_lineplot,
    create_mindstate_by_scale_bins_lineplot,
    create_mindstate_by_scale_bins_barplot,
    create_ontask_vs_offtask_by_scale_lineplot,
)

from .plotting_paired import (
    create_paired_behavioral_plot,
    create_paired_interaction_plot,
)

from .reporting import (
    generate_subjective_probe_report,
    generate_objective_markers_report,
    create_report_header,
    save_report,
)

from .preprocessing import (
    filter_participants,
    compute_proportions,
    compute_proportions_by_treatment,
    compute_proportions_by_moderator,
    export_trial_level_data,
    prepare_data_for_analysis,
    get_descriptive_stats,
)

from .stats import (
    apply_multiple_comparison_correction,
    format_pvalue,
    get_significance_stars,
    format_results_table,
    extract_effect_type,
    extract_mental_state_from_coefficient,
    prepare_forest_plot_data,
    compute_effect_size_cohens_d,
    # Shared LMM helpers (used by scripts 05, 06, 12)
    fit_lmm_full,
    compute_lrt,
    run_stepped_lmm,
    # Confidence sensitivity sub-pipeline (exploratory, used by scripts 05, 06, 12)
    run_confidence_sensitivity_pipeline,
    # GEE output normalisation (used by scripts 04, 08, 09)
    normalize_gee_results,
    normalize_gee_model_comparison,
)
