#!/usr/bin/env Rscript
# =============================================================================
# 01 - Treatment Analysis (R Companion) - PHARMACOLOGICAL EFFECT
# =============================================================================
# Multinomial GEE for ACTUAL drug effect on mental states
# Uses 'treatment' variable (what participants actually received)
# 
# Python companion: 01_treatment_analysis.py (visualizations)
# =============================================================================

library(multgee)
library(tidyverse)
library(yaml)

# Get script directory
args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("--file=", "", args[grep("--file=", args)])
if (length(script_path) == 0) {
  script_dir <- getwd()
} else {
  script_dir <- dirname(script_path)
}

# Source utilities
utils_path <- file.path(dirname(script_dir), "utils", "preprocessing.R")
source(utils_path)

stats_path <- file.path(dirname(script_dir), "utils", "stats.R")
source(stats_path)

reporting_path <- file.path(dirname(script_dir), "utils", "reporting.R")
source(reporting_path)

# Load config
config_path <- file.path(dirname(script_dir), "config.yaml")
config <- load_config(config_path)

# Output directories
OUTPUT_DIR <- file.path(REPO_ROOT, config$output$treatment_analysis$dir)
STATS_DIR <- file.path(REPO_ROOT, config$output$treatment_analysis$stats)

dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(STATS_DIR, recursive = TRUE, showWarnings = FALSE)

cat("=" , rep("=", 78), "\n", sep = "")
cat("PHARMACOLOGICAL EFFECT ANALYSIS - GEE STATISTICS\n")
cat("=" , rep("=", 78), "\n", sep = "")

# =============================================================================
# DATA LOADING
# =============================================================================

cat("\n1. Loading and preparing data...\n")

# Load from unified source
df_raw <- load_probe_data()

# Prepare variables (factors, levels, reference: Placebo → coefficients show MPH effect)
df <- prepare_analysis_variables(df_raw, treatment_ref = "Placebo")

cat(sprintf("  Observations: %d from %d participants\n", 
            nrow(df), length(unique(df$participant_id))))

# =============================================================================
# MULTINOMIAL GEE
# =============================================================================

cat("\n2. Fitting multinomial GEE...\n")

# Prepare data - use treatment (actual drug)
# Reorder levels so on-task is LAST (reference category in multinomial GEE)
mental_state_levels <- c(
  setdiff(config$key_mental_states, "on-task"),  # All except on-task
  "on-task"                                       # on-task last = reference
)
df$mental_state <- factor(df$probe_response, levels = mental_state_levels)
df$ID <- factor(df$participant_id)

# Define formula based on config/standard
# mental_state ~ treatment
formula_treatment <- y ~ treatment

res <- run_gee_model(df, formula_treatment, model_name = "Pharmacological Effect (Actual Drug)")

if (!is.null(res)) {
  # Save raw summary
  sink(file.path(STATS_DIR, "gee_model_summary.txt"))
  print(res$summary)
  sink()
  
  # Extract formatted effects for forest plots
  correction_method <- config$statistics$treatment_analysis$correction_method
  if (is.null(correction_method)) correction_method <- "fdr_bh"
  
  # extract_gee_coefficients handles mental state mapping and correction
  results <- extract_gee_coefficients(res$model, correction_method = correction_method)
  
  # Save for Python forest plots
  save_forest_plot_data(results, file.path(STATS_DIR, "gee_treatment_effects.csv"))
  
  cat("\n3. Results (Fixed Effects):\n")
  print(results %>% filter(effect_type == "treatment") %>% select(mental_state, estimate, z_value, pvalue_corrected, significant_corrected))
}

# =============================================================================
# DESCRIPTIVE STATISTICS
# =============================================================================

cat("\n4. Computing descriptive statistics...\n")

# Compute proportions per participant and treatment
props_ind <- df %>%
  group_by(participant_id, treatment, probe_response) %>%
  summarise(n = n(), .groups = "drop_last") %>%
  mutate(total = sum(n), proportion = n / total) %>%
  ungroup()

# Use shared utility for descriptive stats
summary_stats <- compute_descriptive_stats(props_ind, group_vars = c("treatment", "probe_response"))

write.csv(summary_stats, file.path(STATS_DIR, "descriptive_stats.csv"), row.names = FALSE)

cat("  Descriptive statistics saved to:", file.path(STATS_DIR, "descriptive_stats.csv"), "\n")

cat("\n", "=" , rep("=", 78), "\n", sep = "")
cat("✓ PHARMACOLOGICAL EFFECT ANALYSIS COMPLETE\n")
cat("=" , rep("=", 78), "\n", sep = "")
