"""
EEG markers analysis pipeline utilities.
"""

from .config import (
    REPO_ROOT,
    FEATURES_DIR,
    TREATMENT_FILE,
    OUTPUT_BASE,
    CONFIRMATORY_OUTPUT_DIR,
    CONFIRMATORY_FIGURES_DIR,
    CONFIRMATORY_STATS_DIR,
    EXPLORATORY_OUTPUT_DIR,
    EXPLORATORY_FIGURES_DIR,
    EXPLORATORY_STATS_DIR,
    SUBJECTS,
    SESSIONS,
    TASKS,
    MENTAL_STATE_MAPPING,
    KEY_MENTAL_STATES,
    REFERENCE_MENTAL_STATE,
    REFERENCE_TREATMENT,
    MARKERS_CONFIG,
    CONFIRMATORY_MARKERS,
    EXPLORATORY_MARKERS,
    ALL_ENABLED_MARKERS,
    LMM_RANDOM_EFFECTS,
    LMM_GROUPS,
    LMM_OPTIMIZER,
    LMM_NORMALIZE,
    LMM_MIN_OBSERVATIONS,
    LMM_MIN_PROBES_PER_SESSION,
    LMM_STRATIFY_BY_TASK,
    OUTLIER_METHOD,
    OUTLIER_THRESHOLD,
    OUTLIER_SCOPE,
    PARTICIPANT_EXCLUSION_SD,
    MIN_PROBES_AFTER_REMOVAL,
    CORRECTION_METHOD,
    CORRECTION_ALPHA,
    DPI,
    TREATMENT_PALETTE,
    EFFECT_COLORS,
    QA_SUMMARY_FILE,
    QA_EXCLUDE_ON,
    QA_ON_MISSING,
)

from .data_loading import (
    load_eeg_aggregated_data,
    join_treatment,
    extract_marker,
    apply_qa_filter,
    build_analysis_df,
    remove_probe_outliers,
    remove_participant_outliers,
)

from .plotting import (
    create_raincloud_plot,
    save_figure,
)
