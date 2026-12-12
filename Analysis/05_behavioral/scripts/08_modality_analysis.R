#!/usr/bin/env Rscript
# =============================================================================
# 08 - Modality Analysis (H1b)
# =============================================================================
# Multinomial GEE analysis for modality-specific treatment effects.
#
# Preregistered Hypothesis H1b: Modality-Specific Effects
#   Tests if the effects of methylphenidate on mental state occurrences
#   are more pronounced for the visual SART than the auditory SART.
#
# STEPPED MODEL COMPARISON:
#   M0: mental_state ~ treatment
#   M1: mental_state ~ treatment + modality
#   M2: mental_state ~ treatment * modality
#
# Outputs:
#   - Model summary txt files for each model
#   - CSV with coefficients, CIs, p-values
#   - Wald test comparison with chi-squared statistics
#   - Forest plot data for Python visualization
#
# Statistical companion to: 08_modality_analysis.py
# =============================================================================

library(dplyr)
library(tidyr)
library(multgee)
library(yaml)

# =============================================================================
# DETECT REPO ROOT AND SOURCE UTILITIES
# =============================================================================
# Detect repository root based on script location
script_path <- commandArgs(trailingOnly = FALSE)
script_file <- sub("^--file=", "", script_path[grep("^--file=", script_path)])

if (length(script_file) > 0) {
  # Running as Rscript - normalize path first, then extract directory
  script_full_path <- normalizePath(script_file, mustWork = TRUE)
  script_dir <- dirname(script_full_path)
  
  # Determine REPO_ROOT based on script location
  # Script is at: REPO_ROOT/Analysis/05_behavioral/scripts/08_modality_analysis.R
  # Navigate up from script directory: scripts -> behavioral -> Analysis -> REPO_ROOT
  behavioral_dir <- dirname(script_dir)  # scripts -> behavioral
  analysis_dir <- dirname(behavioral_dir)  # behavioral -> Analysis
  REPO_ROOT <- dirname(analysis_dir)  # Analysis -> wandering-mind
} else {
  # Running interactively or from different context
  REPO_ROOT <- getwd()
  # If we're in a subdirectory, navigate to repo root
  while (!file.exists(file.path(REPO_ROOT, "Analysis/05_behavioral/utils/preprocessing.R")) && 
         REPO_ROOT != dirname(REPO_ROOT)) {
    REPO_ROOT <- dirname(REPO_ROOT)
  }
}

# Source shared utilities with absolute path
utils_path <- file.path(REPO_ROOT, "Analysis/05_behavioral/utils/preprocessing.R")
if (!file.exists(utils_path)) {
  stop("Cannot find preprocessing.R at: ", utils_path, 
       "\nREPO_ROOT detected as: ", REPO_ROOT,
       "\nScript location: ", ifelse(length(script_file) > 0, script_full_path, "interactive"))
}
source(utils_path)

# Source shared stats utilities
stats_path <- file.path(REPO_ROOT, "Analysis/05_behavioral/utils/stats.R")
source(stats_path)

# =============================================================================
# CONFIGURATION
# =============================================================================

# Load config
config_path <- file.path(REPO_ROOT, "Analysis/05_behavioral/config.yaml")
config <- load_config(config_path)

OUTPUT_DIR <- file.path(REPO_ROOT, "Analysis/05_behavioral/outputs/08_modality_analysis")
STATS_DIR <- file.path(OUTPUT_DIR, "stats")

TREATMENT_VAR <- "treatment"
ALPHA <- 0.05
CORRECTION_METHOD <- config$statistics$modality_analysis$correction_method
if (is.null(CORRECTION_METHOD)) CORRECTION_METHOD <- "fdr"

# Mental state levels for GEE (on-task = reference = last)
GEE_OUTCOME_LEVELS <- c("about-task", "distracted", "deliberate", "spontaneous", "blank", "on-task")
CATEGORY_NAMES <- c("about-task", "distracted", "deliberate", "spontaneous", "blank")

# String concatenation helper
`%+%` <- function(a, b) paste0(a, b)

# =============================================================================
# MODEL FITTING FUNCTIONS
# =============================================================================

# Local model fitting and coefficient extraction functions have been moved to Analysis/05_behavioral/utils/preprocessing.R


# extract_coefficients is now part of run_gee_model in preprocessing.R


apply_correction <- function(df, method = "fdr_bh") {
  #' Apply multiple comparison correction WITHIN each model separately.
  #'
  #' Correction is per model (M0, M1, M2) — never pooled across models.
  #' Only non-intercept effects are corrected.
  #'
  #' @param df Data frame with pvalue, model, and effect_type columns.
  #' @param method Correction method: "fdr_bh" | "bonferroni" | "holm".
  #' @return Data frame with pvalue_corrected and significant columns.

  if (is.null(df) || nrow(df) == 0) return(df)

  r_method <- ifelse(method == "fdr_bh", "BH", method)

  df$pvalue_corrected <- df$pvalue

  for (model_name in unique(df$model)) {
    model_mask <- df$model == model_name
    model_df <- df[model_mask, ]
    non_intercept <- model_df$effect_type != "intercept"
    if (sum(non_intercept) > 1) {
      df$pvalue_corrected[model_mask][non_intercept] <- p.adjust(
        model_df$pvalue[non_intercept], method = r_method
      )
    }
  }

  df$significant <- df$pvalue_corrected < ALPHA
  df$significant_uncorrected <- df$pvalue < ALPHA

  return(df)
}


# =============================================================================
# WALD TEST FOR MODEL COMPARISON (GEE alternative to LRT)
# =============================================================================

compute_wald_test <- function(model_full, model_reduced, param_names = NULL) {
  #' Compute Wald test for nested model comparison.
  #'
  #' @param model_full Full model result list (from fit_gee_model).
  #' @param model_reduced Reduced model result list (from fit_gee_model).
  #' @param param_names Kept for interface compatibility; no longer used.
  #' @return List with chi_sq, df, and p_value.

  if (is.null(model_full) || is.null(model_reduced)) {
    return(list(chi_sq = NA, df = NA, p_value = NA))
  }
  # Use compare_gee_models (utils/stats.R): proper quadratic form
  # beta' V^{-1} beta with the sandwich vcov, not sum(z^2).
  result   <- compare_gee_models(model_reduced$model, model_full$model)
  wald_stat <- result$statistic
  df        <- result$df
  p_value   <- result$pvalue
  
  return(list(
    chi_sq = wald_stat,
    df = df,
    p_value = p_value
  ))
}


# =============================================================================
# MAIN ANALYSIS
# =============================================================================

# =============================================================================
# MAIN
# =============================================================================

main <- function() {
  cat(paste(rep("=", 80), collapse = "") %+% "\n")
  cat("08 - MODALITY ANALYSIS (H1b)\n")
  cat(paste(rep("=", 80), collapse = "") %+% "\n")
  
  # Create output directories
  dir.create(STATS_DIR, recursive = TRUE, showWarnings = FALSE)
  
  # 1. Load and prepare unified probe data
  cat("\n1. Loading preprocessed unified probe data...\n")
  df <- load_probe_data()
  
  # 2. Prepare analysis variables using shared utility
  # This handles modality factor (Auditory vs Visual) from 'task' column
  df_gee <- prepare_analysis_variables(df)
  
  # Check if modality data exists (created in prepare_analysis_variables)
  if (!"modality" %in% names(df_gee) || all(is.na(df_gee$modality))) {
    cat("  ⚠ No modality data found in unified dataset\n")
    return(invisible(NULL))
  }
  
  cat("  Final dataset for GEE:", nrow(df_gee), "observations from", 
      length(unique(df_gee$participant_id)), "participants\n")
  cat("  Modality levels:", paste(levels(df_gee$modality), collapse = ", "), "\n")

  # ==========================================================================
  # STEPPED MODEL COMPARISON
  # ==========================================================================
  cat("\n" %+% paste(rep("=", 70), collapse = "") %+% "\n")
  cat("STEPPED MODEL COMPARISON\n")
  cat(paste(rep("=", 70), collapse = "") %+% "\n")

  # M0: Treatment only
  m0 <- run_gee_model(df_gee, y ~ treatment, "M0_treatment_only", STATS_DIR)
  
  # M1: Treatment + modality (additive)
  m1 <- run_gee_model(df_gee, y ~ treatment + modality, "M1_additive", STATS_DIR)
  
  # M2: Treatment × modality (interaction)
  m2 <- run_gee_model(df_gee, y ~ treatment * modality, "M2_interaction", STATS_DIR)
  
  # Extract and save interaction effects
  comparison <- compare_stepped_models(
    list(m0, m1, m2), 
    c("modalityVisual", "treatmentmethylphenidate:modalityVisual"),
    STATS_DIR
  )

  # ==========================================================================
  # SUMMARY
  # ==========================================================================
  cat("\n" %+% paste(rep("=", 80), collapse = "") %+% "\n")
  cat("SUMMARY\n")
  cat(paste(rep("=", 80), collapse = "") %+% "\n")

  # Save coefficients from all models
  all_coefs <- bind_rows(
    if(!is.null(m0)) m0$coefficients,
    if(!is.null(m1)) m1$coefficients,
    if(!is.null(m2)) m2$coefficients
  )
  
  if (nrow(all_coefs) > 0) {
    write.csv(all_coefs, file.path(STATS_DIR, "all_coefficients.csv"), row.names = FALSE)
  }
  
  # Forest plot data from interaction model
  if (!is.null(m2)) {
    write.csv(m2$forest_data, file.path(STATS_DIR, "forest_plot_data.csv"), row.names = FALSE)
    cat("  ✓ Forest plot data saved\n")
  }

  cat("\n" %+% paste(rep("=", 80), collapse = "") %+% "\n")
  cat("✓ MODALITY ANALYSIS COMPLETE\n")
  cat(paste(rep("=", 80), collapse = "") %+% "\n")
}

# Run if executed directly
if (!interactive()) {
  main()
}
