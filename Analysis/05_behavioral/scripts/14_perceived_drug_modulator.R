#!/usr/bin/env Rscript
# =============================================================================
# 14 - Perceived Drug Effect — MODULATOR Analysis
# =============================================================================
# Exploratory stepped GEE: Does perceived drug effect MODERATE treatment's
# impact on mental states?
#
# Stepped model ladder (same pattern as script 09 / sleep analysis):
#   M0_drug_only  : y ~ perceived_drug_z
#   M0_treatment  : y ~ treatment
#   M1_additive   : y ~ treatment + perceived_drug_z
#   M2_interaction: y ~ treatment * perceived_drug_z
#
# Wald tests:
#   M0_drug_only  vs M1 → treatment main effect
#   M0_treatment  vs M1 → perceived_drug main effect
#   M1            vs M2 → treatment × perceived_drug interaction
#
# All findings are EXPLORATORY.
#
# Outputs:
#   stats/stepped_all_coefficients.csv
#   stats/model_comparison.csv
#   stats/model_comparison.txt
#   stats/forest_plot_data.csv
#   stats/M0_drug_only_summary.txt  (and other model summaries)
#
# Statistical companion to: 14_perceived_drug_modulator.py
# =============================================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(multgee)
  library(lme4)
  library(yaml)
})

# =============================================================================
# REPO ROOT + UTILITIES
# =============================================================================

script_path <- commandArgs(trailingOnly = FALSE)
script_file <- sub("^--file=", "", script_path[grep("^--file=", script_path)])

if (length(script_file) > 0) {
  script_full_path <- normalizePath(script_file, mustWork = TRUE)
  script_dir       <- dirname(script_full_path)
  behavioral_dir   <- dirname(script_dir)
  analysis_dir     <- dirname(behavioral_dir)
  REPO_ROOT        <- dirname(analysis_dir)
} else {
  REPO_ROOT <- getwd()
  while (!file.exists(file.path(REPO_ROOT, "Analysis/05_behavioral/utils/preprocessing.R")) &&
         REPO_ROOT != dirname(REPO_ROOT)) {
    REPO_ROOT <- dirname(REPO_ROOT)
  }
}

source(file.path(REPO_ROOT, "Analysis/05_behavioral/utils/preprocessing.R"))
source(file.path(REPO_ROOT, "Analysis/05_behavioral/utils/stats.R"))

# =============================================================================
# CONFIGURATION
# =============================================================================

config_path <- file.path(REPO_ROOT, "Analysis/05_behavioral/config.yaml")
config      <- load_config(config_path)

OUTPUT_DIR <- file.path(REPO_ROOT, "Analysis/05_behavioral/outputs/14_perceived_drug_modulator")
STATS_DIR  <- file.path(OUTPUT_DIR, "stats")
dir.create(STATS_DIR, recursive = TRUE, showWarnings = FALSE)

ALPHA             <- config$statistics$alpha
if (is.null(ALPHA)) ALPHA <- 0.05

CORRECTION_METHOD <- config$statistics$perceived_drug_modulator_analysis$correction_method
if (is.null(CORRECTION_METHOD)) CORRECTION_METHOD <- "fdr_bh"

GEE_OUTCOME_LEVELS <- c("about-task", "distracted", "deliberate", "spontaneous", "blank", "on-task")
CATEGORY_NAMES     <- c("about-task", "distracted", "deliberate", "spontaneous", "blank")

`%+%` <- function(a, b) paste0(a, b)

r_method <- ifelse(CORRECTION_METHOD == "fdr_bh", "BH", CORRECTION_METHOD)


# =============================================================================
# DATA LOADING AND PREPARATION
# =============================================================================

load_and_prepare <- function() {
  #' Load and prepare probe-level data for perceived_drug modulator analysis.
  #'
  #' Reads trial_level_data.csv from STATS_DIR if available (exported by
  #' 14_perceived_drug_modulator.py), otherwise falls back to load_probe_data().
  #' Z-scores perceived_drug. Does NOT require kss.
  #'
  #' @return Data frame ready for GEE modelling.

  trial_file <- file.path(STATS_DIR, "trial_level_data.csv")

  if (file.exists(trial_file)) {
    cat("  Loading from", trial_file, "\n")
    df_raw <- read.csv(trial_file, stringsAsFactors = FALSE)
  } else {
    cat("  trial_level_data.csv not found — loading from unified probe data\n")
    df_raw <- load_probe_data()
  }

  cat("  Loaded", nrow(df_raw), "observations\n")

  # Check required columns (no kss required here)
  required <- c("perceived_drug", "treatment", "probe_response", "ID")
  missing  <- required[!required %in% names(df_raw)]
  if (length(missing) > 0) {
    stop(
      "Missing required columns: ", paste(missing, collapse = ", "),
      "\nRe-run 00_prepare_dataset.py and then 14_perceived_drug_modulator.py first."
    )
  }

  df <- prepare_analysis_variables(df_raw)

  # Z-score perceived_drug only
  df$perceived_drug <- as.numeric(df$perceived_drug)
  df <- df %>%
    filter(!is.na(treatment), !is.na(mental_state), !is.na(y),
           !is.na(perceived_drug)) %>%
    mutate(
      perceived_drug_z = scale(perceived_drug)[, 1]
    ) %>%
    arrange(participant_id)

  cat(sprintf(
    "  Analysis set: %d observations, %d participants\n",
    nrow(df), length(unique(df$participant_id))
  ))
  cat(sprintf(
    "  perceived_drug (raw) range: %.1f – %.1f\n",
    min(df$perceived_drug), max(df$perceived_drug)
  ))

  df
}


# =============================================================================
# HELPER: extract coefficients from nomLORgee result
# =============================================================================

extract_coefs <- function(model, path_label) {
  #' Extract coefficient table from a nomLORgee model.
  #'
  #' Classifies each coefficient as treatment, perceived_drug, interaction,
  #' intercept, or covariate.  Parses mental_state from trailing ":N" index.
  #'
  #' @param model      nomLORgee fitted model.
  #' @param path_label Character scalar identifying the model/path.
  #' @return Data frame with one row per coefficient.

  msum     <- summary(model)
  coef_tbl <- msum$coefficients
  coef_names <- rownames(coef_tbl)

  df <- data.frame(
    path        = path_label,
    coefficient = coef_names,
    estimate    = coef_tbl[, "Estimate"],
    se          = coef_tbl[, "san.se"],
    z_value     = coef_tbl[, "san.z"],
    pvalue      = coef_tbl[, "Pr(>|san.z|)"],
    stringsAsFactors = FALSE,
    row.names = NULL
  )
  df$ci_lower <- df$estimate - 1.96 * df$se
  df$ci_upper <- df$estimate + 1.96 * df$se

  # Classify effect type (no kss term in these models)
  df$effect_type <- "intercept"
  df$effect_type[grepl("treatment",      df$coefficient, ignore.case = TRUE) &
                   !grepl("perceived_drug", df$coefficient, ignore.case = TRUE)] <- "treatment"
  df$effect_type[grepl("perceived_drug", df$coefficient, ignore.case = TRUE) &
                   !grepl("treatment",   df$coefficient, ignore.case = TRUE)] <- "perceived_drug"
  df$effect_type[grepl("treatment",      df$coefficient, ignore.case = TRUE) &
                   grepl("perceived_drug", df$coefficient, ignore.case = TRUE)] <- "interaction"

  # Extract mental state from trailing ":N" index
  df$mental_state <- NA_character_
  for (i in seq_along(CATEGORY_NAMES)) {
    df$mental_state[grepl(paste0(":", i, "$"), df$coefficient)] <- CATEGORY_NAMES[i]
  }

  df
}


# =============================================================================
# STEPPED GEE ANALYSIS
# =============================================================================

run_stepped_gee <- function(df) {
  #' Stepped multinomial GEE for perceived_drug moderation of mental states.
  #'
  #' Four models (same ladder as script 09 / sleep analysis):
  #'   M0_drug_only  : y ~ perceived_drug_z
  #'   M0_treatment  : y ~ treatment
  #'   M1_additive   : y ~ treatment + perceived_drug_z
  #'   M2_interaction: y ~ treatment * perceived_drug_z
  #'
  #' Wald tests:
  #'   M0_drug_only  vs M1 → treatment main effect
  #'   M0_treatment  vs M1 → perceived_drug main effect
  #'   M1            vs M2 → interaction effect
  #'
  #' Outputs: stepped_all_coefficients.csv, model_comparison.csv,
  #'          model_comparison.txt, forest_plot_data.csv
  #'
  #' @param df Data frame prepared by load_and_prepare (z-scored predictors).
  #' @return Named list with model objects and coefficient data frames.

  cat("\n" %+% paste(rep("=", 70), collapse = "") %+% "\n")
  cat("STEPPED GEE: perceived_drug moderation of treatment × mental states\n")
  cat(paste(rep("=", 70), collapse = "") %+% "\n")

  dir.create(STATS_DIR, recursive = TRUE, showWarnings = FALSE)

  # --- Fit models ---
  fit_gee <- function(formula_obj, model_name) {
    cat("\n  Fitting", model_name, "...\n")
    cat("  Formula:", deparse(formula_obj), "\n")
    model <- multgee::nomLORgee(
      formula_obj,
      id     = participant_id,
      data   = df,
      LORstr = "independence"
    )
    msum <- summary(model)
    cat("  Overall Wald p =", format(msum$pvalue, scientific = TRUE), "\n")

    sink(file.path(STATS_DIR, paste0(model_name, "_summary.txt")))
    cat(model_name, "\n")
    cat("Formula:", deparse(formula_obj), "\n")
    cat("N =", nrow(df), "observations from",
        length(unique(df$participant_id)), "participants\n\n")
    print(msum)
    sink()

    list(model = model, summary = msum, name = model_name,
         formula = deparse(formula_obj))
  }

  m0_drug  <- fit_gee(y ~ perceived_drug_z,             "M0_drug_only")
  m0_treat <- fit_gee(y ~ treatment,                    "M0_treatment_only")
  m1       <- fit_gee(y ~ treatment + perceived_drug_z, "M1_additive")
  m2       <- fit_gee(y ~ treatment * perceived_drug_z, "M2_interaction")

  # --- Extract coefficients ---
  extract <- function(result) {
    ct     <- result$summary$coefficients
    df_out <- data.frame(
      model       = result$name,
      formula     = result$formula,
      coefficient = rownames(ct),
      estimate    = ct[, "Estimate"],
      se          = ct[, "san.se"],
      z_value     = ct[, "san.z"],
      pvalue      = ct[, "Pr(>|san.z|)"],
      stringsAsFactors = FALSE, row.names = NULL
    )
    df_out$ci_lower <- df_out$estimate - 1.96 * df_out$se
    df_out$ci_upper <- df_out$estimate + 1.96 * df_out$se

    df_out$mental_state <- NA_character_
    for (i in seq_along(CATEGORY_NAMES)) {
      df_out$mental_state[grepl(paste0(":", i, "$"), df_out$coefficient)] <- CATEGORY_NAMES[i]
    }
    df_out$effect_type <- "intercept"
    df_out$effect_type[
      grepl("treatment",      df_out$coefficient, ignore.case = TRUE) &
      !grepl("perceived_drug", df_out$coefficient, ignore.case = TRUE)] <- "treatment"
    df_out$effect_type[
      grepl("perceived_drug", df_out$coefficient, ignore.case = TRUE) &
      !grepl("treatment",     df_out$coefficient, ignore.case = TRUE)] <- "perceived_drug"
    df_out$effect_type[
      grepl("treatment",      df_out$coefficient, ignore.case = TRUE) &
      grepl("perceived_drug", df_out$coefficient, ignore.case = TRUE)] <- "interaction"
    df_out
  }

  all_coefs <- bind_rows(
    extract(m0_drug), extract(m0_treat), extract(m1), extract(m2)
  )

  # BH correction within each model, non-intercept only
  all_coefs$pvalue_corrected <- all_coefs$pvalue
  for (mn in unique(all_coefs$model)) {
    mask <- all_coefs$model == mn & all_coefs$effect_type != "intercept"
    if (sum(mask) > 1) {
      all_coefs$pvalue_corrected[mask] <-
        p.adjust(all_coefs$pvalue[mask], method = r_method)
    }
  }
  all_coefs$significant           <- all_coefs$pvalue           < ALPHA
  all_coefs$significant_corrected <- all_coefs$pvalue_corrected < ALPHA

  write.csv(all_coefs,
            file.path(STATS_DIR, "stepped_all_coefficients.csv"), row.names = FALSE)

  # Forest plot data: M2 non-intercept effects → read by Python stepped forest plot
  forest_data <- all_coefs %>%
    filter(model == "M2_interaction", effect_type != "intercept")
  write.csv(forest_data,
            file.path(STATS_DIR, "forest_plot_data.csv"), row.names = FALSE)

  # --- Wald tests ---
  wald <- function(model_full, model_reduced, pattern) {
    ct_full <- model_full$summary$coefficients
    idx     <- grep(pattern, rownames(ct_full), ignore.case = TRUE)
    if (length(idx) == 0) return(list(chi_sq = NA, df = NA, p_value = NA))
    beta     <- ct_full[idx, "Estimate"]
    ses      <- ct_full[idx, "san.se"]
    chi2     <- sum((beta / ses)^2)
    dof      <- length(idx)
    list(chi_sq = chi2, df = dof, p_value = pchisq(chi2, dof, lower.tail = FALSE))
  }

  w_treat <- wald(m1, m0_drug,  "treatment")
  w_drug  <- wald(m1, m0_treat, "perceived_drug")
  w_inter <- wald(m2, m1,       "treatment.*perceived_drug|perceived_drug.*treatment")

  comparison <- data.frame(
    comparison = c(
      "M0_drug vs M1 (treatment main effect)",
      "M0_treat vs M1 (perceived_drug main effect)",
      "M1 vs M2 (treatment × perceived_drug interaction)"
    ),
    null_model  = c("M0_drug_only", "M0_treatment_only", "M1_additive"),
    alt_model   = c("M1_additive",  "M1_additive",        "M2_interaction"),
    wald_chi_sq = c(w_treat$chi_sq, w_drug$chi_sq, w_inter$chi_sq),
    df          = c(w_treat$df,     w_drug$df,     w_inter$df),
    p_value     = c(w_treat$p_value, w_drug$p_value, w_inter$p_value),
    significant = c(
      !is.na(w_treat$p_value) && w_treat$p_value < ALPHA,
      !is.na(w_drug$p_value)  && w_drug$p_value  < ALPHA,
      !is.na(w_inter$p_value) && w_inter$p_value < ALPHA
    ),
    stringsAsFactors = FALSE
  )
  write.csv(comparison,
            file.path(STATS_DIR, "model_comparison.csv"), row.names = FALSE)

  sink(file.path(STATS_DIR, "model_comparison.txt"))
  cat("14 - PERCEIVED DRUG MODULATOR: STEPPED GEE MODEL COMPARISON  [EXPLORATORY]\n")
  cat("Models:\n")
  cat("  M0_drug:  y ~ perceived_drug_z\n")
  cat("  M0_treat: y ~ treatment\n")
  cat("  M1:       y ~ treatment + perceived_drug_z\n")
  cat("  M2:       y ~ treatment * perceived_drug_z\n\n")
  cat("Wald Tests (GEE alternative to LRT):\n\n")
  for (i in seq_len(nrow(comparison))) {
    r <- comparison[i, ]
    cat(sprintf("%s:\n  Wald chi2(%d) = %.3f, p = %.4f %s\n\n",
                r$comparison, r$df, r$wald_chi_sq, r$p_value,
                ifelse(!is.na(r$p_value) && r$p_value < ALPHA, "*", "")))
  }
  sink()

  cat("\n  Wald tests:\n")
  for (i in seq_len(nrow(comparison))) {
    r <- comparison[i, ]
    cat(sprintf("  %s: chi2(%d)=%.3f p=%.4f %s\n",
                r$comparison, r$df, r$wald_chi_sq, r$p_value,
                ifelse(!is.na(r$p_value) && r$p_value < ALPHA, "*", "")))
  }

  list(
    m0_drug = m0_drug, m0_treat = m0_treat, m1 = m1, m2 = m2,
    all_coefs = all_coefs, comparison = comparison
  )
}


# =============================================================================
# MAIN
# =============================================================================

main <- function() {
  cat(paste(rep("=", 80), collapse = "") %+% "\n")
  cat("14 - PERCEIVED DRUG MODULATOR ANALYSIS  [EXPLORATORY]\n")
  cat("Does perceived drug effect MODERATE treatment's impact on mental states?\n")
  cat(paste(rep("=", 80), collapse = "") %+% "\n\n")

  df      <- load_and_prepare()
  stepped <- run_stepped_gee(df)

  cat("\n" %+% paste(rep("=", 80), collapse = "") %+% "\n")
  cat("14 - PERCEIVED DRUG MODULATOR ANALYSIS COMPLETE  [EXPLORATORY]\n")
  cat("Outputs:", STATS_DIR, "\n")
  cat(paste(rep("=", 80), collapse = "") %+% "\n")
}

if (!interactive()) {
  main()
}
