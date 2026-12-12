#!/usr/bin/env Rscript
# =============================================================================
# 13 - Confidence Prompt Analysis (R Companion)
# =============================================================================
# Ordinal regression models for confidence prompt as dependent variable.
# Both CLMM (subject-specific, LRT-comparable) and ordinal GEE (marginal,
# Wald-comparable) are fit for robustness.
#
# Preregistered Hypotheses:
#   H13:  confidence ~ treatment + (1|participant)
#        Tests if methylphenidate increases confidence reports vs placebo
#   H13a: confidence ~ treatment x mental_state + (1|participant)
#        Tests if mental state moderates the treatment effect on confidence
#
# Model comparison:
#   CLMM: Likelihood Ratio Test via anova() - valid because CLMM maximises a likelihood
#   GEE:  Wald chi-square test - LRT not valid for GEE (no optimised likelihood)
#
# Python companion: 13_confidence_analysis.py (visualizations)
# =============================================================================

library(ordinal)
library(multgee)
library(geepack)
library(tidyverse)
library(yaml)
library(lmtest)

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
OUTPUT_DIR <- file.path(REPO_ROOT, config$output$confidence$dir)
STATS_DIR  <- file.path(REPO_ROOT, config$output$confidence$stats)

dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(STATS_DIR,  recursive = TRUE, showWarnings = FALSE)

cat("=", rep("=", 78), "\n", sep = "")
cat("CONFIDENCE PROMPT ANALYSIS - ORDINAL CLMM + GEE STATISTICS\n")
cat("=", rep("=", 78), "\n", sep = "")

# =============================================================================
# DATA LOADING
# =============================================================================

cat("\n1. Loading data...\n")

df <- load_probe_data()
# treatment is already present in the unified probe data - no merge needed
cat(sprintf("  Loaded %d observations, %d participants\n",
            nrow(df), length(unique(df$ID))))

df <- df %>%
  filter(
    !is.na(probe_response),
    !is.na(treatment),
    !is.na(confidence_key),
    probe_response %in% config$key_mental_states
  )

cat(sprintf("  After filtering: %d observations\n", nrow(df)))

# =============================================================================
# PREPARE VARIABLES
# =============================================================================

cat("\n2. Preparing variables...\n")

# Confidence as ordered factor (1-4 scale).
# as.integer() handles float-encoded values from CSV (e.g., 3.0 -> 3).
df$confidence <- factor(as.integer(df$confidence_key), levels = 1:4, ordered = TRUE)
stopifnot(
  "confidence_key produced all-NA after as.integer() - check column type/values" =
    !all(is.na(df$confidence))
)

# Integer confidence for ordinal GEE (ordLORgee requires consecutive integers 1..K)
df$confidence_int <- as.integer(df$confidence)

# Treatment factor (Placebo = reference -> coefficients show MPH effect)
df$treatment <- factor(df$treatment, levels = c("Placebo", "Methylphenidate"))

# Mental state factor (on-task = reference)
mental_state_levels <- c("on-task", setdiff(config$key_mental_states, "on-task"))
df$mental_state <- factor(df$probe_response, levels = mental_state_levels)

# Participant ID as factor; sort for GEE
df$participant <- factor(df$ID)
df <- df %>% arrange(participant)

cat(sprintf("  Treatment levels: %s\n",     paste(levels(df$treatment),    collapse = ", ")))
cat(sprintf("  Mental state levels: %s\n",  paste(levels(df$mental_state), collapse = ", ")))
cat(sprintf("  Confidence levels: %s\n",    paste(levels(df$confidence),   collapse = ", ")))

# Correction method (applied within each model independently)
correction_method <- config$statistics$confidence_analysis$correction_method
if (is.null(correction_method)) correction_method <- "fdr_bh"
r_method <- ifelse(correction_method == "fdr_bh", "BH", correction_method)

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

# Extract non-threshold CLMM coefficients into a tidy data frame
extract_clmm_coefs <- function(fit, hypothesis, model_label) {
  cs          <- summary(fit)$coefficients
  thresh_idx  <- which(grepl("\\|", rownames(cs)))
  coef_idx    <- setdiff(seq_len(nrow(cs)), thresh_idx)

  res <- data.frame(
    hypothesis  = hypothesis,
    model       = model_label,
    coefficient = rownames(cs)[coef_idx],
    estimate    = cs[coef_idx, "Estimate"],
    se          = cs[coef_idx, "Std. Error"],
    z_value     = cs[coef_idx, "z value"],
    pvalue      = cs[coef_idx, "Pr(>|z|)"],
    row.names   = NULL
  )
  res$ci_lower    <- res$estimate - 1.96 * res$se
  res$ci_upper    <- res$estimate + 1.96 * res$se
  res$odds_ratio  <- exp(res$estimate)
  res$or_ci_lower <- exp(res$ci_lower)
  res$or_ci_upper <- exp(res$ci_upper)
  res
}

# Extract ordinal GEE coefficients (sandwich SE from san.se column)
extract_gee_ord_coefs <- function(fit, hypothesis, model_label) {
  cs  <- summary(fit)$coefficients

  res <- data.frame(
    hypothesis  = hypothesis,
    model       = model_label,
    coefficient = rownames(cs),
    estimate    = cs[, "Estimate"],
    se          = cs[, "san.se"],
    z_value     = cs[, "san.z"],
    pvalue      = cs[, "Pr(>|san.z|)"],
    row.names   = NULL
  )
  res$ci_lower <- res$estimate - 1.96 * res$se
  res$ci_upper <- res$estimate + 1.96 * res$se
  res
}

# Classify effect types by coefficient name
classify_effects <- function(res) {
  res$effect_type <- dplyr::case_when(
    grepl("treatment.*mental_state|mental_state.*treatment", res$coefficient) ~ "interaction",
    grepl("treatment",    res$coefficient)                                    ~ "treatment",
    grepl("mental_state", res$coefficient)                                    ~ "mental_state",
    TRUE                                                                      ~ "intercept"
  )
  res
}

# Within-model FDR correction on non-intercept rows only
apply_within_model_correction <- function(res) {
  non_int <- res$effect_type != "intercept"
  res$pvalue_corrected <- res$pvalue
  if (sum(non_int) > 1) {
    res$pvalue_corrected[non_int] <- p.adjust(res$pvalue[non_int], method = r_method)
  }
  res$significant             <- res$pvalue_corrected < 0.05
  res$significant_uncorrected <- res$pvalue < 0.05
  res
}

# Wald chi-square test for GEE model comparison (LRT not applicable to GEE)
wald_test_gee <- function(fit_full, param_pattern) {
  cs   <- summary(fit_full)$coefficients
  idx  <- grep(param_pattern, rownames(cs), ignore.case = TRUE)
  stopifnot("No matching parameters found for Wald test" = length(idx) > 0)
  beta <- cs[idx, "Estimate"]
  # Use sandwich vcov submatrix for the proper quadratic form beta' V^{-1} beta.
  # sum(z^2) ignores off-diagonal covariances and is incorrect for joint tests.
  V    <- vcov(fit_full)[idx, idx, drop = FALSE]
  chi2 <- as.numeric(t(beta) %*% solve(V) %*% beta)
  df   <- length(idx)
  list(chi2 = chi2, df = df, pvalue = pchisq(chi2, df = df, lower.tail = FALSE))
}

# =============================================================================
# HYPOTHESIS 13: confidence ~ treatment + (1|participant)
# =============================================================================

cat("\n", "=", rep("=", 78), "\n", sep = "")
cat("HYPOTHESIS 13: Treatment effect on confidence\n")
cat("=", rep("=", 78), "\n", sep = "")

cat("\n--- CLMM ---\n")
cat("Formula: confidence ~ treatment + (1|participant)\n")

fit_h13_clmm <- clmm(confidence ~ treatment + (1|participant), data = df, link = "logit")
cat("  Model fitted successfully\n")

sink(file.path(STATS_DIR, "h13_clmm_summary.txt"))
cat("HYPOTHESIS 13 (CLMM): Treatment effect on confidence\n")
cat("Formula: confidence ~ treatment + (1|participant)\n")
cat("=", rep("=", 60), "\n\n", sep = "")
print(summary(fit_h13_clmm))
sink()

h13_clmm <- extract_clmm_coefs(fit_h13_clmm, "H13", "M0_treatment_clmm")
h13_clmm <- classify_effects(h13_clmm)
h13_clmm <- apply_within_model_correction(h13_clmm)
write.csv(h13_clmm, file.path(STATS_DIR, "h13_clmm_treatment_effect.csv"), row.names = FALSE)

treatment_row <- h13_clmm[h13_clmm$effect_type == "treatment", ]
if (nrow(treatment_row) > 0) {
  cat(sprintf("  MPH vs Placebo: beta=%.3f, SE=%.3f, z=%.3f, p=%.4f, OR=%.3f\n",
              treatment_row$estimate[1], treatment_row$se[1], treatment_row$z_value[1],
              treatment_row$pvalue[1], treatment_row$odds_ratio[1]))
}

cat("\n--- Ordinal GEE ---\n")
cat("Formula: confidence_int ~ treatment  (ordLORgee, independence)\n")

fit_h13_gee <- multgee::ordLORgee(
  confidence_int ~ treatment,
  id     = participant,
  data   = df,
  LORstr = "independence"
)
cat("  Model fitted successfully. Overall p =",
    format(summary(fit_h13_gee)$pvalue, scientific = TRUE), "\n")

sink(file.path(STATS_DIR, "h13_gee_summary.txt"))
cat("HYPOTHESIS 13 (Ordinal GEE): Treatment effect on confidence\n")
cat("Formula: confidence_int ~ treatment\n")
cat("=", rep("=", 60), "\n\n", sep = "")
print(summary(fit_h13_gee))
sink()

h13_gee <- extract_gee_ord_coefs(fit_h13_gee, "H13", "M0_treatment_gee")
h13_gee <- classify_effects(h13_gee)
h13_gee <- apply_within_model_correction(h13_gee)
write.csv(h13_gee, file.path(STATS_DIR, "h13_gee_treatment_effect.csv"), row.names = FALSE)

# =============================================================================
# HYPOTHESIS 13a: confidence ~ treatment x mental_state + (1|participant)
# =============================================================================

cat("\n", "=", rep("=", 78), "\n", sep = "")
cat("HYPOTHESIS 13a: Mental state x treatment interaction\n")
cat("=", rep("=", 78), "\n", sep = "")

cat("\n--- CLMM ---\n")
cat("Formula: confidence ~ treatment * mental_state + (1|participant)\n")

fit_h13a_clmm <- clmm(confidence ~ treatment * mental_state + (1|participant), data = df, link = "logit")
cat("  Model fitted successfully\n")

sink(file.path(STATS_DIR, "h13a_clmm_summary.txt"))
cat("HYPOTHESIS 13a (CLMM): Mental state as cofactor\n")
cat("Formula: confidence ~ treatment * mental_state + (1|participant)\n")
cat("=", rep("=", 60), "\n\n", sep = "")
print(summary(fit_h13a_clmm))
sink()

h13a_clmm <- extract_clmm_coefs(fit_h13a_clmm, "H13a", "M2_interaction_clmm")
h13a_clmm <- classify_effects(h13a_clmm)
h13a_clmm <- apply_within_model_correction(h13a_clmm)
write.csv(h13a_clmm, file.path(STATS_DIR, "h13a_clmm_full_results.csv"), row.names = FALSE)
cat(sprintf("  Significant effects (%s corrected): %d / %d\n",
            r_method, sum(h13a_clmm$significant), nrow(h13a_clmm)))

cat("\n--- Ordinal GEE ---\n")
cat("Formula: confidence_int ~ treatment * mental_state  (ordLORgee, independence)\n")

fit_h13a_gee <- multgee::ordLORgee(
  confidence_int ~ treatment * mental_state,
  id     = participant,
  data   = df,
  LORstr = "independence"
)
cat("  Model fitted successfully. Overall p =",
    format(summary(fit_h13a_gee)$pvalue, scientific = TRUE), "\n")

sink(file.path(STATS_DIR, "h13a_gee_summary.txt"))
cat("HYPOTHESIS 13a (Ordinal GEE): Mental state as cofactor\n")
cat("Formula: confidence_int ~ treatment * mental_state\n")
cat("=", rep("=", 60), "\n\n", sep = "")
print(summary(fit_h13a_gee))
sink()

h13a_gee <- extract_gee_ord_coefs(fit_h13a_gee, "H13a", "M2_interaction_gee")
h13a_gee <- classify_effects(h13a_gee)
h13a_gee <- apply_within_model_correction(h13a_gee)
write.csv(h13a_gee, file.path(STATS_DIR, "h13a_gee_full_results.csv"), row.names = FALSE)

# =============================================================================
# HYPOTHESIS 13b: confidence ~ treatment + mental_state + (1|participant)  [ADDITIVE]
# =============================================================================

cat("\n", "=", rep("=", 78), "\n", sep = "")
cat("HYPOTHESIS 13b: Additive model (no interaction)\n")
cat("=", rep("=", 78), "\n", sep = "")

cat("\n--- CLMM ---\n")
cat("Formula: confidence ~ treatment + mental_state + (1|participant)\n")

fit_h13b_clmm <- clmm(confidence ~ treatment + mental_state + (1|participant), data = df, link = "logit")
cat("  Model fitted successfully\n")

sink(file.path(STATS_DIR, "h13b_clmm_summary.txt"))
cat("HYPOTHESIS 13b (CLMM): Additive model\n")
cat("Formula: confidence ~ treatment + mental_state + (1|participant)\n")
cat("=", rep("=", 60), "\n\n", sep = "")
print(summary(fit_h13b_clmm))
sink()

h13b_clmm <- extract_clmm_coefs(fit_h13b_clmm, "H13b", "M1_additive_clmm")
h13b_clmm <- classify_effects(h13b_clmm)
h13b_clmm <- apply_within_model_correction(h13b_clmm)
write.csv(h13b_clmm, file.path(STATS_DIR, "h13b_clmm_additive_results.csv"), row.names = FALSE)
cat(sprintf("  Significant effects (%s corrected): %d / %d\n",
            r_method, sum(h13b_clmm$significant), nrow(h13b_clmm)))

cat("\n--- Ordinal GEE ---\n")
cat("Formula: confidence_int ~ treatment + mental_state  (ordLORgee, independence)\n")

fit_h13b_gee <- multgee::ordLORgee(
  confidence_int ~ treatment + mental_state,
  id     = participant,
  data   = df,
  LORstr = "independence"
)
cat("  Model fitted successfully. Overall p =",
    format(summary(fit_h13b_gee)$pvalue, scientific = TRUE), "\n")

sink(file.path(STATS_DIR, "h13b_gee_summary.txt"))
cat("HYPOTHESIS 13b (Ordinal GEE): Additive model\n")
cat("Formula: confidence_int ~ treatment + mental_state\n")
cat("=", rep("=", 60), "\n\n", sep = "")
print(summary(fit_h13b_gee))
sink()

h13b_gee <- extract_gee_ord_coefs(fit_h13b_gee, "H13b", "M1_additive_gee")
h13b_gee <- classify_effects(h13b_gee)
h13b_gee <- apply_within_model_correction(h13b_gee)
write.csv(h13b_gee, file.path(STATS_DIR, "h13b_gee_additive_results.csv"), row.names = FALSE)

# =============================================================================
# MODEL COMPARISON
# =============================================================================

cat("\n", "=", rep("=", 78), "\n", sep = "")
cat("MODEL COMPARISON\n")
cat("=", rep("=", 78), "\n", sep = "")

# --- CLMM: Likelihood Ratio Tests -------------------------------------------
# LRT is valid for CLMM because it maximises a (marginal) likelihood.

cat("\n--- CLMM: Likelihood Ratio Tests ---\n")

lr_test_all <- anova(fit_h13_clmm, fit_h13b_clmm, fit_h13a_clmm)

sink(file.path(STATS_DIR, "clmm_model_comparison.txt"))
cat("CLMM MODEL COMPARISON - Likelihood Ratio Tests\n")
cat("=", rep("=", 60), "\n\n", sep = "")
cat("H13:  confidence ~ treatment + (1|participant)\n")
cat("H13b: confidence ~ treatment + mental_state + (1|participant)\n")
cat("H13a: confidence ~ treatment * mental_state + (1|participant)\n\n")
print(lr_test_all)
sink()

clmm_comparison <- data.frame(
  comparison  = c("H13b_vs_H13",         "H13a_vs_H13b"),
  null_model  = c("M0_treatment_clmm",  "M1_additive_clmm"),
  alt_model   = c("M1_additive_clmm",   "M2_interaction_clmm"),
  loglik_null = c(logLik(fit_h13_clmm)[1],  logLik(fit_h13b_clmm)[1]),
  loglik_alt  = c(logLik(fit_h13b_clmm)[1], logLik(fit_h13a_clmm)[1]),
  aic_null    = c(AIC(fit_h13_clmm),  AIC(fit_h13b_clmm)),
  aic_alt     = c(AIC(fit_h13b_clmm), AIC(fit_h13a_clmm)),
  chi2        = c(lr_test_all$LR.stat[2],        lr_test_all$LR.stat[3]),
  df          = c(lr_test_all$df[2],              lr_test_all$df[3]),
  pvalue      = c(lr_test_all$`Pr(>Chisq)`[2],   lr_test_all$`Pr(>Chisq)`[3]),
  test        = "LRT",
  stringsAsFactors = FALSE
)
clmm_comparison$significant <- clmm_comparison$pvalue < 0.05

write.csv(clmm_comparison, file.path(STATS_DIR, "clmm_model_comparison.csv"), row.names = FALSE)

cat(sprintf("  H13b vs H13:  chi2(%d) = %.3f, p = %.4f %s\n",
            clmm_comparison$df[1], clmm_comparison$chi2[1], clmm_comparison$pvalue[1],
            ifelse(clmm_comparison$significant[1], "*", "")))
cat(sprintf("  H13a vs H13b: chi2(%d) = %.3f, p = %.4f %s\n",
            clmm_comparison$df[2], clmm_comparison$chi2[2], clmm_comparison$pvalue[2],
            ifelse(clmm_comparison$significant[2], "*", "")))

# --- GEE: Wald Tests ---------------------------------------------------------
# LRT is NOT valid for GEE - Wald chi-square is the standard comparison method.

cat("\n--- GEE: Wald Chi-Square Tests ---\n")

wald_h13b_vs_h13  <- wald_test_gee(fit_h13b_gee, "mental_state")
wald_h13a_vs_h13b <- wald_test_gee(fit_h13a_gee, "treatment.*mental_state|mental_state.*treatment")

gee_comparison <- data.frame(
  comparison  = c("H13b_vs_H13",        "H13a_vs_H13b"),
  null_model  = c("M0_treatment_gee",  "M1_additive_gee"),
  alt_model   = c("M1_additive_gee",   "M2_interaction_gee"),
  loglik_null = NA_real_,
  loglik_alt  = NA_real_,
  aic_null    = NA_real_,
  aic_alt     = NA_real_,
  chi2        = c(wald_h13b_vs_h13$chi2,   wald_h13a_vs_h13b$chi2),
  df          = c(wald_h13b_vs_h13$df,     wald_h13a_vs_h13b$df),
  pvalue      = c(wald_h13b_vs_h13$pvalue, wald_h13a_vs_h13b$pvalue),
  test        = "Wald",
  stringsAsFactors = FALSE
)
gee_comparison$significant <- gee_comparison$pvalue < 0.05

sink(file.path(STATS_DIR, "gee_model_comparison.txt"))
cat("GEE MODEL COMPARISON - Wald Chi-Square Tests\n")
cat("=", rep("=", 60), "\n\n", sep = "")
cat("M0: confidence_int ~ treatment\n")
cat("M1: confidence_int ~ treatment + mental_state\n")
cat("M2: confidence_int ~ treatment * mental_state\n\n")
cat(sprintf("M1 vs M0 (mental_state main effect):  Wald chi2(%d) = %.3f, p = %.4f\n",
            gee_comparison$df[1], gee_comparison$chi2[1], gee_comparison$pvalue[1]))
cat(sprintf("M2 vs M1 (treatment x mental_state): Wald chi2(%d) = %.3f, p = %.4f\n",
            gee_comparison$df[2], gee_comparison$chi2[2], gee_comparison$pvalue[2]))
sink()

write.csv(gee_comparison, file.path(STATS_DIR, "gee_model_comparison.csv"), row.names = FALSE)

cat(sprintf("  H13b vs H13:  Wald chi2(%d) = %.3f, p = %.4f %s\n",
            gee_comparison$df[1], gee_comparison$chi2[1], gee_comparison$pvalue[1],
            ifelse(gee_comparison$significant[1], "*", "")))
cat(sprintf("  H13a vs H13b: Wald chi2(%d) = %.3f, p = %.4f %s\n",
            gee_comparison$df[2], gee_comparison$chi2[2], gee_comparison$pvalue[2],
            ifelse(gee_comparison$significant[2], "*", "")))

# =============================================================================
# DESCRIPTIVE STATISTICS
# =============================================================================

cat("\n", "=", rep("=", 78), "\n", sep = "")
cat("DESCRIPTIVE STATISTICS\n")
cat("=", rep("=", 78), "\n", sep = "")

confidence_by_treatment <- df %>%
  group_by(treatment) %>%
  summarise(
    n               = n(),
    mean_confidence = mean(as.numeric(confidence), na.rm = TRUE),
    sd_confidence   = sd(as.numeric(confidence),   na.rm = TRUE),
    median_confidence = median(as.numeric(confidence), na.rm = TRUE),
    .groups = "drop"
  )

write.csv(confidence_by_treatment, file.path(STATS_DIR, "confidence_by_treatment.csv"), row.names = FALSE)
cat("\n  Confidence by treatment:\n")
print(confidence_by_treatment)

confidence_by_treatment_state <- df %>%
  group_by(treatment, mental_state) %>%
  summarise(
    n               = n(),
    mean_confidence = mean(as.numeric(confidence), na.rm = TRUE),
    sd_confidence   = sd(as.numeric(confidence),   na.rm = TRUE),
    median_confidence = median(as.numeric(confidence), na.rm = TRUE),
    .groups = "drop"
  )

write.csv(confidence_by_treatment_state,
          file.path(STATS_DIR, "confidence_by_treatment_state.csv"), row.names = FALSE)
cat("\n  Confidence by treatment and mental state:\n")
print(confidence_by_treatment_state)

confidence_distribution <- df %>%
  group_by(treatment, confidence) %>%
  summarise(n = n(), .groups = "drop") %>%
  group_by(treatment) %>%
  mutate(proportion = n / sum(n)) %>%
  ungroup()

write.csv(confidence_distribution, file.path(STATS_DIR, "confidence_distribution.csv"), row.names = FALSE)
cat("\n  Confidence distribution by treatment:\n")
print(confidence_distribution)

# =============================================================================
# CANONICAL OUTPUTS FOR STEPPED FOREST PLOT
# =============================================================================

cat("\n  Preparing canonical stepped outputs for forest plot...\n")

canonical_cols <- c("model", "coefficient", "estimate", "se", "ci_lower", "ci_upper",
                    "z_value", "pvalue", "effect_type", "pvalue_corrected",
                    "significant", "significant_uncorrected")

assemble_canonical <- function(res) {
  for (col in canonical_cols) {
    if (!col %in% names(res)) res[[col]] <- NA
  }
  res[, canonical_cols]
}

clmm_all <- do.call(rbind, list(
  assemble_canonical(h13_clmm),
  assemble_canonical(h13b_clmm),
  assemble_canonical(h13a_clmm)
))
write.csv(clmm_all, file.path(STATS_DIR, "clmm_all_coefficients.csv"), row.names = FALSE)
cat(sprintf("  clmm_all_coefficients.csv saved (%d rows)\n", nrow(clmm_all)))

gee_all <- do.call(rbind, list(
  assemble_canonical(h13_gee),
  assemble_canonical(h13b_gee),
  assemble_canonical(h13a_gee)
))
write.csv(gee_all, file.path(STATS_DIR, "gee_all_coefficients.csv"), row.names = FALSE)
cat(sprintf("  gee_all_coefficients.csv saved (%d rows)\n", nrow(gee_all)))

# Primary canonical output used by Python stepped forest plot (GEE is the default,
# matching other pipelines). CLMM-specific output remains available separately.
write.csv(gee_all, file.path(STATS_DIR, "all_coefficients.csv"), row.names = FALSE)

# Unified model comparison table combining both methods
all_comparisons <- rbind(
  cbind(method = "CLMM", clmm_comparison),
  cbind(method = "GEE",  gee_comparison)
)
write.csv(all_comparisons, file.path(STATS_DIR, "model_comparison.csv"), row.names = FALSE)
cat("  model_comparison.csv saved\n")

cat("\n", "=", rep("=", 78), "\n", sep = "")
cat("CONFIDENCE PROMPT ANALYSIS COMPLETE\n")
cat("  Outputs: ", STATS_DIR, "\n", sep = "")
cat("=", rep("=", 78), "\n", sep = "")
