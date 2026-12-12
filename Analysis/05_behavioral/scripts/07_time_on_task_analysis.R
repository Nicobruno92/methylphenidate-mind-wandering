#!/usr/bin/env Rscript
# =============================================================================
# 07 - Time-on-Task Analysis (H1a)
# =============================================================================
# Multinomial GEE analysis for time-on-task effect on mental states.
#
# Preregistered Hypothesis H1a: Reduced Time-on-Task Effect
#   Tests if methylphenidate reduces the time-on-task effect, leading to
#   less pronounced increase in off-task reports during SART 2 vs SART 1.
#
# TWO SEPARATE ANALYSES:
#   A) SART ORDER (Categorical): SART 1 vs SART 2
#      M0: mental_state ~ treatment
#      M1: mental_state ~ treatment + sart_order
#      M2: mental_state ~ treatment * sart_order
#
#   B) TIME-ON-TASK (Continuous): Trial counter within session
#      M3: mental_state ~ treatment
#      M4: mental_state ~ treatment + time_on_task
#      M5: mental_state ~ treatment * time_on_task
#
# Outputs:
#   - Model summary txt files for each model
#   - CSV with coefficients, CIs, p-values
#   - LRT comparison with chi-squared statistics
#   - Forest plot data for Python visualization
#
# Statistical companion to: 07_time_on_task_analysis.py
# =============================================================================

library(dplyr)
library(tidyr)
library(multgee)
library(lmtest)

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
  # Script is at: REPO_ROOT/Analysis/05_behavioral/scripts/07_time_on_task_analysis.R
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

OUTPUT_DIR <- file.path(REPO_ROOT, "Analysis/05_behavioral/outputs/07_time_on_task")
STATS_DIR <- file.path(OUTPUT_DIR, "stats")
SART_ORDER_DIR <- file.path(STATS_DIR, "sart_order")
TIME_ON_TASK_DIR <- file.path(STATS_DIR, "time_on_task")
TIME_ON_SART_DIR <- file.path(STATS_DIR, "time_on_sart")
BLOCK_X_TIME_DIR <- file.path(STATS_DIR, "sart_order_x_time_on_sart")

TREATMENT_VAR <- "treatment"
ALPHA <- 0.05
CORRECTION_METHOD <- "fdr_bh"

# Use canonical hyphenated mental state levels from preprocessing.R (already sourced).
# GEE_OUTCOME_LEVELS and CATEGORY_NAMES are defined there — do not redefine here.

# String concatenation helper
`%+%` <- function(a, b) paste0(a, b)

# =============================================================================
# MODEL FITTING FUNCTIONS
# =============================================================================

fit_gee_model <- function(df, formula, model_name, output_dir) {
  cat("\n" %+% paste(rep("-", 60), collapse = "") %+% "\n")
  cat(model_name, "\n")
  cat("Formula:", deparse(formula), "\n")
  cat("N =", nrow(df), "from", length(unique(df$participant_id)), "participants\n")

  model <- multgee::nomLORgee(
    formula,
    id = participant_id,
    data = df,
    LORstr = "independence"
  )

  model_summary <- summary(model)

  sink(file.path(output_dir, paste0(model_name, "_summary.txt")))
  cat("=" %+% paste(rep("=", 60), collapse = "") %+% "\n")
  cat(model_name, "\n")
  cat("Formula:", deparse(formula), "\n")
  cat("N =", nrow(df), "observations from", length(unique(df$participant_id)), "participants\n")
  cat("=" %+% paste(rep("=", 60), collapse = "") %+% "\n\n")
  print(model_summary)
  cat("\n\nOverall Wald test p-value:", format(model_summary$pvalue, scientific = TRUE), "\n")
  sink()

  cat("  ✓ Fitted. Overall p =", format(model_summary$pvalue, scientific = TRUE), "\n")

  list(
    model = model,
    summary = model_summary,
    coefficients = model_summary$coefficients,
    overall_p = model_summary$pvalue,
    name = model_name,
    formula = deparse(formula),
    n_obs = nrow(df),
    n_participants = length(unique(df$participant_id))
  )
}


extract_coefficients <- function(model_result) {
  if (is.null(model_result)) return(NULL)
  
  coefs <- model_result$coefficients
  coef_names <- rownames(coefs)
  
  df <- data.frame(
    model = model_result$name,
    coefficient = coef_names,
    estimate = coefs[, "Estimate"],
    se = coefs[, "san.se"],
    z_value = coefs[, "san.z"],
    pvalue = coefs[, "Pr(>|san.z|)"],
    stringsAsFactors = FALSE,
    row.names = NULL
  )
  
  # Add CI
  df$ci_lower <- df$estimate - 1.96 * df$se
  df$ci_upper <- df$estimate + 1.96 * df$se
  
  # Extract mental state from coefficient name (e.g., "treatment:1" -> about_task)
  df$mental_state <- NA
  for (i in seq_along(CATEGORY_NAMES)) {
    df$mental_state[grepl(paste0(":", i, "$"), df$coefficient)] <- CATEGORY_NAMES[i]
  }
  
  # Classify effect type
  df$effect_type <- "intercept"
  df$effect_type[grepl("treatment", df$coefficient, ignore.case = TRUE) & 
                   !grepl("sart_order|time_on_task|time_on_sart", df$coefficient, ignore.case = TRUE)] <- "treatment"
  df$effect_type[grepl("sart_order", df$coefficient, ignore.case = TRUE) & 
                   !grepl("treatment", df$coefficient, ignore.case = TRUE)] <- "sart_order"
  df$effect_type[grepl("time_on_task", df$coefficient, ignore.case = TRUE) & 
                   !grepl("treatment", df$coefficient, ignore.case = TRUE)] <- "time_on_task"
  df$effect_type[grepl("time_on_sart", df$coefficient, ignore.case = TRUE) & 
                   !grepl("treatment", df$coefficient, ignore.case = TRUE)] <- "time_on_sart"
  df$effect_type[grepl("treatment", df$coefficient, ignore.case = TRUE) &
                   grepl("sart_order|time_on_task|time_on_sart", df$coefficient, ignore.case = TRUE)] <- "interaction"
  # sart_order:time_on_sart compound terms without treatment are moderator interactions
  df$effect_type[grepl("sart_order", df$coefficient, ignore.case = TRUE) &
                   grepl("time_on_sart", df$coefficient, ignore.case = TRUE) &
                   !grepl("treatment", df$coefficient, ignore.case = TRUE)] <- "interaction"
  
  return(df)
}


apply_correction <- function(df, method = "fdr_bh") {
  #' Apply multiple comparison correction WITHIN each model separately.
  #'
  #' Correction is applied per model (M0, M1, M2) independently — never pooled
  #' across models. Only non-intercept effects are corrected.
  #'
  #' @param df Data frame with pvalue, model, and effect_type columns.
  #' @param method Correction method: "fdr_bh" | "bonferroni" | "holm".
  #' @return Data frame with pvalue_corrected and significant columns.

  if (is.null(df) || nrow(df) == 0) return(df)

  # Map fdr_bh -> R's "BH"; all other valid R p.adjust methods pass through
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

  # significant uses the corrected p-value; preserve raw threshold separately
  df$significant <- df$pvalue_corrected < ALPHA
  df$significant_uncorrected <- df$pvalue < ALPHA

  return(df)
}


# Wald model comparisons use compare_gee_models() from utils/stats.R,
# which properly accounts for coefficient correlations via the vcov matrix.


# =============================================================================
# ANALYSIS A: SART ORDER (Categorical)
# =============================================================================

run_sart_order_analysis <- function(df_gee, output_dir) {
  cat("\n" %+% paste(rep("=", 70), collapse = "") %+% "\n")
  cat("ANALYSIS A: SART ORDER (Categorical: SART 1 vs SART 2)\n")
  cat(paste(rep("=", 70), collapse = "") %+% "\n")
  
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  
  # M0: Treatment only (canonical baseline — Placebo = reference)
  m0 <- fit_gee_model(df_gee, y ~ treatment, "M0_treatment", output_dir)

  # M1: Treatment + SART order (additive effect)
  m1 <- fit_gee_model(df_gee, y ~ treatment + sart_order, "M1_additive", output_dir)

  # M2: Treatment × SART order (interaction — H1a)
  m2 <- fit_gee_model(df_gee, y ~ treatment * sart_order, "M2_interaction", output_dir)

  # Extract and combine coefficients; apply per-model FDR-BH correction
  all_coefs <- bind_rows(
    extract_coefficients(m0),
    extract_coefficients(m1),
    extract_coefficients(m2)
  )
  all_coefs <- apply_correction(all_coefs, CORRECTION_METHOD)
  write.csv(all_coefs, file.path(output_dir, "all_coefficients.csv"), row.names = FALSE)

  # Wald tests (proper joint test via vcov matrix, not sum of squared z-scores)
  cat("\n" %+% paste(rep("-", 60), collapse = "") %+% "\n")
  cat("MODEL COMPARISON (Wald Tests)\n")
  cat(paste(rep("-", 60), collapse = "") %+% "\n")

  wald_m0_m1 <- compare_gee_models(m0$model, m1$model)
  wald_m1_m2 <- compare_gee_models(m1$model, m2$model)

  cat(sprintf("M1 vs M0 (SART order main): χ²(%d) = %.3f, p = %.4f %s\n",
              wald_m0_m1$df, wald_m0_m1$statistic, wald_m0_m1$pvalue,
              ifelse(wald_m0_m1$pvalue < ALPHA, "*", "")))
  cat(sprintf("M2 vs M1 (interaction):     χ²(%d) = %.3f, p = %.4f %s\n",
              wald_m1_m2$df, wald_m1_m2$statistic, wald_m1_m2$pvalue,
              ifelse(wald_m1_m2$pvalue < ALPHA, "*", "")))

  comparison <- data.frame(
    comparison  = c("M1_vs_M0",      "M2_vs_M1"),
    null_model  = c("M0_treatment",  "M1_additive"),
    alt_model   = c("M1_additive",   "M2_interaction"),
    wald_chi_sq = c(wald_m0_m1$statistic, wald_m1_m2$statistic),
    df          = c(wald_m0_m1$df,   wald_m1_m2$df),
    p_value     = c(wald_m0_m1$pvalue, wald_m1_m2$pvalue),
    significant = c(wald_m0_m1$pvalue < ALPHA, wald_m1_m2$pvalue < ALPHA),
    stringsAsFactors = FALSE
  )
  write.csv(comparison, file.path(output_dir, "model_comparison.csv"), row.names = FALSE)

  list(
    models = list(m0 = m0, m1 = m1, m2 = m2),
    coefficients = all_coefs,
    comparison = comparison
  )
}


# =============================================================================
# ANALYSIS B: TIME-ON-TASK (Continuous)
# =============================================================================

run_time_on_task_analysis <- function(df_gee, output_dir) {
  cat("\n" %+% paste(rep("=", 70), collapse = "") %+% "\n")
  cat("ANALYSIS B: TIME-ON-TASK (Continuous trial counter)\n")
  cat(paste(rep("=", 70), collapse = "") %+% "\n")
  
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  
  # Check if time_on_task exists
  if (!"time_on_task" %in% names(df_gee)) {
    cat("  WARNING: time_on_task column not found. Skipping continuous analysis.\n")
    return(NULL)
  }
  
  # Filter and standardize
  df_cont <- df_gee %>%
    filter(!is.na(time_on_task)) %>%
    mutate(time_on_task_z = scale(time_on_task)[, 1])
  
  if (nrow(df_cont) == 0) {
    cat("  WARNING: No valid time_on_task data. Skipping continuous analysis.\n")
    return(NULL)
  }
  
  cat("  Using", nrow(df_cont), "observations with valid time_on_task\n")
  
  # M0: Treatment only (canonical baseline)
  m0 <- fit_gee_model(df_cont, y ~ treatment, "M0_treatment", output_dir)

  # M1: Treatment + time_on_task_z (additive)
  m1 <- fit_gee_model(df_cont, y ~ treatment + time_on_task_z, "M1_additive", output_dir)

  # M2: Treatment × time_on_task_z (interaction — H1a continuous)
  m2 <- fit_gee_model(df_cont, y ~ treatment * time_on_task_z, "M2_interaction", output_dir)

  all_coefs <- bind_rows(
    extract_coefficients(m0),
    extract_coefficients(m1),
    extract_coefficients(m2)
  )
  all_coefs <- apply_correction(all_coefs, CORRECTION_METHOD)
  write.csv(all_coefs, file.path(output_dir, "all_coefficients.csv"), row.names = FALSE)

  cat("\n" %+% paste(rep("-", 60), collapse = "") %+% "\n")
  cat("MODEL COMPARISON (Wald Tests)\n")
  cat(paste(rep("-", 60), collapse = "") %+% "\n")

  wald_m0_m1 <- compare_gee_models(m0$model, m1$model)
  wald_m1_m2 <- compare_gee_models(m1$model, m2$model)

  cat(sprintf("M1 vs M0 (time_on_task main): χ²(%d) = %.3f, p = %.4f %s\n",
              wald_m0_m1$df, wald_m0_m1$statistic, wald_m0_m1$pvalue,
              ifelse(wald_m0_m1$pvalue < ALPHA, "*", "")))
  cat(sprintf("M2 vs M1 (interaction):       χ²(%d) = %.3f, p = %.4f %s\n",
              wald_m1_m2$df, wald_m1_m2$statistic, wald_m1_m2$pvalue,
              ifelse(wald_m1_m2$pvalue < ALPHA, "*", "")))

  comparison <- data.frame(
    comparison  = c("M1_vs_M0",      "M2_vs_M1"),
    null_model  = c("M0_treatment",  "M1_additive"),
    alt_model   = c("M1_additive",   "M2_interaction"),
    wald_chi_sq = c(wald_m0_m1$statistic, wald_m1_m2$statistic),
    df          = c(wald_m0_m1$df,   wald_m1_m2$df),
    p_value     = c(wald_m0_m1$pvalue, wald_m1_m2$pvalue),
    significant = c(wald_m0_m1$pvalue < ALPHA, wald_m1_m2$pvalue < ALPHA),
    stringsAsFactors = FALSE
  )
  write.csv(comparison, file.path(output_dir, "model_comparison.csv"), row.names = FALSE)

  list(
    models = list(m0 = m0, m1 = m1, m2 = m2),
    coefficients = all_coefs,
    comparison = comparison
  )
}


# =============================================================================
# ANALYSIS C: TRIALS PER SART (Continuous)
# =============================================================================

run_time_on_sart_analysis <- function(df_gee, output_dir) {
  cat("\n" %+% paste(rep("=", 70), collapse = "") %+% "\n")
  cat("ANALYSIS C: TIME-ON-SART (Continuous trial counter within block)\n")
  cat(paste(rep("=", 70), collapse = "") %+% "\n")
  
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  
  # Check column — Python saves raw time_on_sart; z-score it here
  if (!"time_on_sart" %in% names(df_gee)) {
    cat("  WARNING: time_on_sart column not found. Skipping analysis.\n")
    return(NULL)
  }

  df_cont <- df_gee %>%
    filter(!is.na(time_on_sart)) %>%
    mutate(time_on_sart_z = scale(time_on_sart)[, 1])

  if (nrow(df_cont) == 0) {
    cat("  WARNING: No valid time_on_sart data. Skipping analysis.\n")
    return(NULL)
  }

  cat("  Using", nrow(df_cont), "observations with valid time_on_sart\n")

  # M0: Treatment only (canonical baseline)
  m0 <- fit_gee_model(df_cont, y ~ treatment, "M0_treatment", output_dir)

  # M1: Treatment + time_on_sart_z (additive)
  m1 <- fit_gee_model(df_cont, y ~ treatment + time_on_sart_z, "M1_additive", output_dir)

  # M2: Treatment × time_on_sart_z (interaction)
  m2 <- fit_gee_model(df_cont, y ~ treatment * time_on_sart_z, "M2_interaction", output_dir)

  all_coefs <- bind_rows(
    extract_coefficients(m0),
    extract_coefficients(m1),
    extract_coefficients(m2)
  )
  all_coefs <- apply_correction(all_coefs, CORRECTION_METHOD)
  write.csv(all_coefs, file.path(output_dir, "all_coefficients.csv"), row.names = FALSE)

  cat("\n" %+% paste(rep("-", 60), collapse = "") %+% "\n")
  cat("MODEL COMPARISON (Wald Tests)\n")
  cat(paste(rep("-", 60), collapse = "") %+% "\n")

  wald_m0_m1 <- compare_gee_models(m0$model, m1$model)
  wald_m1_m2 <- compare_gee_models(m1$model, m2$model)

  cat(sprintf("M1 vs M0 (time_on_sart main): χ²(%d) = %.3f, p = %.4f %s\n",
              wald_m0_m1$df, wald_m0_m1$statistic, wald_m0_m1$pvalue,
              ifelse(wald_m0_m1$pvalue < ALPHA, "*", "")))
  cat(sprintf("M2 vs M1 (interaction):       χ²(%d) = %.3f, p = %.4f %s\n",
              wald_m1_m2$df, wald_m1_m2$statistic, wald_m1_m2$pvalue,
              ifelse(wald_m1_m2$pvalue < ALPHA, "*", "")))

  comparison <- data.frame(
    comparison  = c("M1_vs_M0",      "M2_vs_M1"),
    null_model  = c("M0_treatment",  "M1_additive"),
    alt_model   = c("M1_additive",   "M2_interaction"),
    wald_chi_sq = c(wald_m0_m1$statistic, wald_m1_m2$statistic),
    df          = c(wald_m0_m1$df,   wald_m1_m2$df),
    p_value     = c(wald_m0_m1$pvalue, wald_m1_m2$pvalue),
    significant = c(wald_m0_m1$pvalue < ALPHA, wald_m1_m2$pvalue < ALPHA),
    stringsAsFactors = FALSE
  )
  write.csv(comparison, file.path(output_dir, "model_comparison.csv"), row.names = FALSE)

  list(
    models = list(m0 = m0, m1 = m1, m2 = m2),
    coefficients = all_coefs,
    comparison = comparison
  )
}



# =============================================================================
# ANALYSIS D: SART ORDER × TIME-ON-SART (Block-specific temporal slope)
# =============================================================================

run_sart_order_x_time_on_sart_analysis <- function(df_gee, output_dir) {
  cat("\n" %+% paste(rep("=", 70), collapse = "") %+% "\n")
  cat("ANALYSIS D: BLOCK × SART TIME (sart_order * time_on_sart_z)\n")
  cat(paste(rep("=", 70), collapse = "") %+% "\n")

  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

  if (!all(c("sart_order", "time_on_sart") %in% names(df_gee))) {
    cat("  WARNING: sart_order or time_on_sart column not found. Skipping.\n")
    return(NULL)
  }

  df_cont <- df_gee %>%
    filter(!is.na(sart_order), !is.na(time_on_sart)) %>%
    mutate(
      sart_order     = factor(sart_order, levels = c(1, 2)),
      time_on_sart_z = scale(time_on_sart)[, 1]
    )

  if (nrow(df_cont) == 0) {
    cat("  WARNING: No valid observations. Skipping.\n")
    return(NULL)
  }

  cat("  Using", nrow(df_cont), "observations with valid sart_order and time_on_sart\n")

  # M0: Treatment only (canonical baseline)
  m0 <- fit_gee_model(df_cont, y ~ treatment, "M0_treatment", output_dir)

  # M1: Treatment + block structure + within-block slope + block × slope interaction
  m1 <- fit_gee_model(
    df_cont,
    y ~ treatment + sart_order * time_on_sart_z,
    "M1_additive", output_dir
  )

  # M2: all pairwise (2-way) interactions among treatment, sart_order and the
  # within-block slope. This restores the preregistered H1a test — whether MPH
  # modulates the time-on-task slope (treatment × time_on_sart_z) — which the
  # additive M1 structurally cannot represent.
  #
  # The FULL 3-way (treatment × sart_order × time_on_sart_z) is deliberately
  # EXCLUDED: it is non-identifiable for nomLORgee with this sample — the robust
  # covariance matrix is non-positive-definite (verified empirically). The 2-way
  # model is the largest interaction structure that converges with stable robust
  # SEs, so block-specific MPH modulation (the 3-way term) is not testable here.
  m2 <- fit_gee_model(
    df_cont,
    y ~ (treatment + sart_order + time_on_sart_z)^2,
    "M2_interaction", output_dir
  )

  all_coefs <- bind_rows(
    extract_coefficients(m0),
    extract_coefficients(m1),
    extract_coefficients(m2)
  )
  all_coefs <- apply_correction(all_coefs, CORRECTION_METHOD)
  write.csv(all_coefs, file.path(output_dir, "all_coefficients.csv"), row.names = FALSE)

  cat("\n" %+% paste(rep("-", 60), collapse = "") %+% "\n")
  cat("MODEL COMPARISON (Wald Tests)\n")
  cat(paste(rep("-", 60), collapse = "") %+% "\n")

  wald_m0_m1 <- compare_gee_models(m0$model, m1$model)
  wald_m1_m2 <- compare_gee_models(m1$model, m2$model)

  cat(sprintf("M1 vs M0 (block × time main):   χ²(%d) = %.3f, p = %.4f %s\n",
              wald_m0_m1$df, wald_m0_m1$statistic, wald_m0_m1$pvalue,
              ifelse(wald_m0_m1$pvalue < ALPHA, "*", "")))
  cat(sprintf("M2 vs M1 (2-way interactions):  χ²(%d) = %.3f, p = %.4f %s\n",
              wald_m1_m2$df, wald_m1_m2$statistic, wald_m1_m2$pvalue,
              ifelse(wald_m1_m2$pvalue < ALPHA, "*", "")))

  comparison <- data.frame(
    comparison  = c("M1_vs_M0",      "M2_vs_M1"),
    null_model  = c("M0_treatment",  "M1_additive"),
    alt_model   = c("M1_additive",   "M2_interaction"),
    wald_chi_sq = c(wald_m0_m1$statistic, wald_m1_m2$statistic),
    df          = c(wald_m0_m1$df,        wald_m1_m2$df),
    p_value     = c(wald_m0_m1$pvalue,    wald_m1_m2$pvalue),
    significant = c(wald_m0_m1$pvalue < ALPHA, wald_m1_m2$pvalue < ALPHA),
    stringsAsFactors = FALSE
  )
  write.csv(comparison, file.path(output_dir, "model_comparison.csv"), row.names = FALSE)

  list(
    models     = list(m0 = m0, m1 = m1, m2 = m2),
    coefficients = all_coefs,
    comparison = comparison
  )
}


# =============================================================================
# MAIN
# =============================================================================

main <- function() {
  cat(paste(rep("=", 80), collapse = "") %+% "\n")
  cat("07 - TIME-ON-TASK ANALYSIS (H1a)\n")
  cat(paste(rep("=", 80), collapse = "") %+% "\n")
  
  # Create output directories
  dir.create(STATS_DIR, recursive = TRUE, showWarnings = FALSE)
  dir.create(SART_ORDER_DIR, recursive = TRUE, showWarnings = FALSE)
  dir.create(TIME_ON_TASK_DIR, recursive = TRUE, showWarnings = FALSE)
  dir.create(TIME_ON_SART_DIR, recursive = TRUE, showWarnings = FALSE)
  dir.create(BLOCK_X_TIME_DIR, recursive = TRUE, showWarnings = FALSE)
  
  # ==========================================================================
  # ANALYSIS A: SART ORDER (Categorical)
  # ==========================================================================
  cat("\nLoading probe data for SART order analysis...\n")
  
  # Load unified probe data directly
  probe_data <- load_probe_data()
  
  # Filter to valid observations with sart_order, treatment, and probe_response
  sart_data <- probe_data %>%
    filter(!is.na(sart_order), !is.na(.data[[TREATMENT_VAR]]), !is.na(probe_response))
  
  cat("  Loaded", nrow(sart_data), "probe observations\n")
  cat("  Unique subjects:", length(unique(sart_data$ID)), "\n")
  
  # Prepare data for GEE
  df_gee <- sart_data %>%
    mutate(
      participant_id = as.factor(ID),
      treatment = factor(
        .data[[TREATMENT_VAR]],
        levels = c("Placebo", "Methylphenidate")
      ),
      sart_order = factor(sart_order, levels = c(1, 2)),
      mental_state = factor(probe_response, levels = GEE_OUTCOME_LEVELS),
      y = as.numeric(mental_state)
    ) %>%
    filter(!is.na(treatment), !is.na(mental_state), !is.na(y)) %>%
    arrange(participant_id)
  
  cat("\n  Prepared", nrow(df_gee), "observations from",
      length(unique(df_gee$participant_id)), "participants\n")
  cat("  Mental state categories:", length(unique(df_gee$y)), "\n")
  
  # Run SART order analysis
  sart_results <- run_sart_order_analysis(df_gee, SART_ORDER_DIR)
  
  # ==========================================================================
  # ANALYSIS B: TIME-ON-TASK (Continuous)
  # ==========================================================================
  # Re-use probe_data which already has time_on_task and time_on_sart columns
  # This matches the original CSV structure (probe-level with time features)
  df_trial <- sart_data %>%
    filter(!is.na(time_on_task)) %>%
    mutate(
      participant_id = as.factor(ID),
      sart_order     = factor(sart_order, levels = c(1, 2)),
      treatment      = factor(.data[[TREATMENT_VAR]],
                              levels = c("Placebo", "Methylphenidate")),
      mental_state   = factor(probe_response, levels = GEE_OUTCOME_LEVELS),
      y              = as.numeric(mental_state)
    ) %>%
    filter(!is.na(treatment), !is.na(mental_state), !is.na(y)) %>%
    arrange(participant_id)
  
  cat("\n  Prepared", nrow(df_trial), "observations for continuous analysis\n")
  
  # Run continuous time_on_task analysis
  tot_results <- NULL
  if (nrow(df_trial) > 0) {
    tot_results <- run_time_on_task_analysis(df_trial, TIME_ON_TASK_DIR)
  } else {
    cat("  No observations with time_on_task - skipping\n")
  }
  
  # Run continuous time_on_sart analysis
  tos_results <- NULL
  if ("time_on_sart" %in% names(df_trial)) {
    df_trial_sart <- df_trial %>% filter(!is.na(time_on_sart))
    if (nrow(df_trial_sart) > 0) {
        tos_results <- run_time_on_sart_analysis(df_trial, TIME_ON_SART_DIR)
    }
  }

  # ==========================================================================
  # ANALYSIS D: BLOCK × SART TIME (sart_order × time_on_sart)
  # ==========================================================================
  bxt_results <- NULL
  if (all(c("sart_order", "time_on_sart") %in% names(df_trial))) {
    df_bxt <- df_trial %>% filter(!is.na(sart_order), !is.na(time_on_sart))
    if (nrow(df_bxt) > 0) {
      bxt_results <- run_sart_order_x_time_on_sart_analysis(df_bxt, BLOCK_X_TIME_DIR)
    }
  }

  # ==========================================================================
  # COMBINED SUMMARY
  # ==========================================================================
  cat("\n" %+% paste(rep("=", 80), collapse = "") %+% "\n")
  cat("SUMMARY\n")
  cat(paste(rep("=", 80), collapse = "") %+% "\n")
  
  # Canonical outputs already saved per-analysis; Python reads each directly
  
  # Print significant effects
  cat("\n  Significant effects (SART Order analysis, corrected):\n")
  sig_effects <- sart_results$coefficients %>%
    filter(significant, effect_type != "intercept")
  
  if (nrow(sig_effects) > 0) {
    print(sig_effects %>% 
            select(model, coefficient, estimate, pvalue_corrected, mental_state, effect_type) %>%
            arrange(model, effect_type))
  } else {
    cat("  No significant effects after correction\n")
  }
  
  cat("\n" %+% paste(rep("=", 80), collapse = "") %+% "\n")
  cat("✓ TIME-ON-TASK ANALYSIS COMPLETE\n")
  cat("  SART Order outputs:", SART_ORDER_DIR, "\n")
  cat("  Time-on-Task outputs:", TIME_ON_TASK_DIR, "\n")
  cat(paste(rep("=", 80), collapse = "") %+% "\n")
}

# Run if executed directly
if (!interactive()) {
  main()
}
