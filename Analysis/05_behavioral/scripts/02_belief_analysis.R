#!/usr/bin/env Rscript
# =============================================================================
# 02 - Belief Analysis (R Companion) - EXPECTATION/PLACEBO EFFECT
# =============================================================================
# Multinomial GEE for PERCEIVED drug effect on mental states
# Uses 'belief' variable (what participants thought they received)
# 
# Includes:
# - Chi-square test for belief success
# - Bang Index
# - GEE for expectation effects
# 
# Python companion: 02_belief_analysis.py (visualizations)
# =============================================================================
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
  script_full_path <- normalizePath(script_file, mustWork = TRUE)
  script_dir <- dirname(script_full_path)
  behavioral_dir <- dirname(script_dir)  
  analysis_dir <- dirname(behavioral_dir)
  REPO_ROOT <- dirname(analysis_dir) 
} else {
  REPO_ROOT <- getwd()
  while (!file.exists(file.path(REPO_ROOT, "Analysis/05_behavioral/utils/preprocessing.R")) && 
         REPO_ROOT != dirname(REPO_ROOT)) {
    REPO_ROOT <- dirname(REPO_ROOT)
  }
}

utils_path <- file.path(REPO_ROOT, "Analysis/05_behavioral/utils/preprocessing.R")
source(utils_path)
stats_path <- file.path(REPO_ROOT, "Analysis/05_behavioral/utils/stats.R")
source(stats_path)

# =============================================================================
# CONFIGURATION
# =============================================================================

config_path <- file.path(REPO_ROOT, "Analysis/05_behavioral/config.yaml")
config <- load_config(config_path)

# Get correction method from config (global for all phases)
correction_method <- config$statistics$belief_analysis$correction_method
if (is.null(correction_method)) correction_method <- "fdr_bh"
r_method <- ifelse(correction_method == "fdr_bh", "BH", correction_method)

# Output directories
OUTPUT_DIR <- file.path(REPO_ROOT, config$output$belief_analysis$dir)
STATS_DIR <- file.path(REPO_ROOT, config$output$belief_analysis$stats)

# Create directories if they don't exist
if (!dir.exists(STATS_DIR)) {
  dir.create(STATS_DIR, recursive = TRUE, showWarnings = FALSE)
}

TREATMENT_VAR <- "treatment"  # Actual drug column from python
PREDICTION_VAR <- "correct_belief"  # whether they guessed correctly

ALPHA <- config$statistics$alpha
if (is.null(ALPHA)) ALPHA <- 0.05

CORRECTION_METHOD <- config$statistics$belief_analysis$correction_method
if (is.null(CORRECTION_METHOD)) CORRECTION_METHOD <- "fdr_bh"

GEE_OUTCOME_LEVELS <- c("about-task", "distracted", "deliberate", "spontaneous", "blank", "on-task")
CATEGORY_NAMES <- c("about-task", "distracted", "deliberate", "spontaneous", "blank")

`%+%` <- function(a, b) paste0(a, b)

# =============================================================================
# BLINDING ASSESSMENT (Chi-square + Fisher + Bang Index)
# =============================================================================
# =============================================================================
# DATA LOADING AND PREPARATION
# =============================================================================

cat("\n1. Loading and preparing data...\n")

# Load from unified source
df_raw <- load_probe_data()

# Prepare variables (factors, levels, reference: Placebo → coefficients show MPH effect)
df <- prepare_analysis_variables(df_raw, treatment_ref = "Placebo")

cat(sprintf("  Observations: %d from %d participants\n", 
            nrow(df), length(unique(df$participant_id))))

# =============================================================================
# BELIEF ASSESSMENT (Chi-square + Fisher + Bang Index)
# =============================================================================

cat("\n2. Assessing belief success (Belief vs Treatment)...\n")

# Reconstruct session-level blinding data from unified probes
blinding_data <- df %>%
  distinct(participant_id, session, treatment, belief) %>%
  filter(!is.na(treatment), !is.na(belief)) %>%
  rename(actual = treatment)

cat(sprintf("  Session-observations for blinding assessment: %d\n", nrow(blinding_data)))

# OVERALL ANALYSIS
chi_matrix_overall <- with(blinding_data, table(actual, belief))
cat("\n  Contingency table (Actual vs Belief):\n")
print(chi_matrix_overall)

chi_test_overall <- chisq.test(chi_matrix_overall)
fisher_test_overall <- fisher.test(chi_matrix_overall)

# Bang Index
calc_bang_index <- function(actual, perceived) {
  if (length(actual) == 0) return(NA)
  correct <- sum(actual == perceived)
  incorrect <- sum(actual != perceived)
  total <- length(actual)
  (correct - incorrect) / total
}

bang_overall <- calc_bang_index(blinding_data$actual, blinding_data$belief)
bang_placebo <- blinding_data %>% filter(actual == "Placebo") %>% with(calc_bang_index(actual, belief))
bang_mth <- blinding_data %>% filter(actual == "Methylphenidate") %>% with(calc_bang_index(actual, belief))

cat(sprintf("\n  Bang Index:\n"))
cat(sprintf("    Overall: %.3f\n", bang_overall))
cat(sprintf("    Placebo sessions: %.3f\n", bang_placebo))
cat(sprintf("    Methylphenidate sessions: %.3f\n", bang_mth))

# Save assessment Results
write.csv(as.data.frame.matrix(chi_matrix_overall), file.path(STATS_DIR, "contingency_table_overall.csv"))

# =============================================================================
# STEPPED MODEL COMPARISON (GEE)
# =============================================================================

cat("\n3. Fitting stepped GEE models...\n")

# Prepare data
# Reorder levels so on-task is LAST (reference category in multinomial GEE)
mental_state_levels <- c(
  setdiff(config$key_mental_states, "on-task"),  # All except on-task
  "on-task"                                       # on-task last = reference
)
df$mental_state <- factor(df$probe_response, levels = mental_state_levels)
df$session_factor <- factor(df$session)
df$ID <- factor(df$participant_id)

df <- df %>% arrange(ID)

# M0: Treatment only
m0 <- run_gee_model(df, y ~ treatment, "M0_treatment_only")

# M1: Additive (Treatment + Prediction accuracy)
m1 <- run_gee_model(df, y ~ treatment + prediction, "M1_additive")

# M2: Interaction (Treatment * Prediction accuracy)
m2 <- run_gee_model(df, y ~ treatment * prediction, "M2_interaction")

# Extract and Save Coefficients
coefs_m0 <- extract_gee_coefficients(m0$model, correction_method = CORRECTION_METHOD) %>% mutate(model = "M0")
coefs_m1 <- extract_gee_coefficients(m1$model, correction_method = CORRECTION_METHOD) %>% mutate(model = "M1")
coefs_m2 <- extract_gee_coefficients(m2$model, correction_method = CORRECTION_METHOD) %>% mutate(model = "M2")

all_coefs <- bind_rows(coefs_m0, coefs_m1, coefs_m2)
write.csv(all_coefs, file.path(STATS_DIR, "all_coefficients.csv"), row.names = FALSE)

# Save forest plot data for M2 (Interaction Model)
save_forest_plot_data(coefs_m2, file.path(STATS_DIR, "forest_plot_data.csv"))

# Model Comparison (Wald Tests)
cat("\n4. Comparing Models (Wald Tests)...\n")
comp_m0_m1 <- compare_gee_models(m0$model, m1$model)
comp_m1_m2 <- compare_gee_models(m1$model, m2$model)

comparison_results <- data.frame(
  comparison = c("M0 vs M1 (Prediction Addition)", "M1 vs M2 (Interaction)"),
  wald_chi_sq = c(comp_m0_m1$statistic, comp_m1_m2$statistic),
  df = c(comp_m0_m1$df, comp_m1_m2$df),
  p_value = c(comp_m0_m1$pvalue, comp_m1_m2$pvalue)
)
write.csv(comparison_results, file.path(STATS_DIR, "model_comparison.csv"), row.names = FALSE)

print(comparison_results)

# Simple expectation model (for visualizations)
cat("\n5. Simple expectation model (for visualizations)...\n")

tryCatch({
  fit_belief <- nomLORgee(
    formula = mental_state ~ belief,
    data = df,
    id = ID,
    LORstr = "independence"
  )
  
  # Extract coefficients with CI
  coefs <- coef(fit_belief)
  se <- sqrt(diag(vcov(fit_belief)))
  z_vals <- coefs / se
  p_vals <- 2 * pnorm(-abs(z_vals))
  
  results_belief <- data.frame(
    coefficient = names(coefs),
    estimate = coefs,
    se = se,
    ci_lower = coefs - 1.96 * se,
    ci_upper = coefs + 1.96 * se,
    z_value = z_vals,
    pvalue = p_vals,
    row.names = NULL
  )
  
  results_belief$pvalue_corrected <- p.adjust(results_belief$pvalue, method = r_method)
  results_belief$significant <- results_belief$pvalue < 0.05
  results_belief$significant_corrected <- results_belief$pvalue_corrected < 0.05
  
  write.csv(results_belief, file.path(STATS_DIR, "gee_expectation_effects.csv"), row.names = FALSE)
  
  cat("  Expectation effects saved for forest plot\n")
  
}, error = function(e) {
  cat(sprintf("  ERROR: %s\n", e$message))
})

# =============================================================================
# DESCRIPTIVE STATISTICS
# =============================================================================

cat("\n5. Computing descriptive statistics...\n")

props_ind <- df %>%
  group_by(participant_id, treatment, prediction, probe_response) %>%
  summarise(n = n(), .groups = "drop_last") %>%
  mutate(total = sum(n), proportion = n / total) %>%
  ungroup()

summary_stats <- compute_descriptive_stats(props_ind, group_vars = c("treatment", "prediction", "probe_response"))
write.csv(summary_stats, file.path(STATS_DIR, "descriptive_stats_r.csv"), row.names = FALSE)

cat("\n", "=" , rep("=", 78), "\n", sep = "")
cat("✓ UNBLINDING INTERACTION ANALYSIS COMPLETE\n")
cat("=" , rep("=", 78), "\n", sep = "")
