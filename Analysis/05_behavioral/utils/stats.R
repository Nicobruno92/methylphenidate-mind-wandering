# =============================================================================
# Shared R statistical utilities for behavioral analysis pipeline
# =============================================================================
# Source this file at the top of each R analysis script:
#   source("Analysis/05_behavioral/utils/stats.R")
#
# This module provides standardized functions for:
# - Multiple comparison correction
# - Coefficient extraction and formatting
# - Forest plot data preparation
# =============================================================================

library(tidyverse)

# --- Multiple Comparison Correction ------------------------------------------

#' Apply multiple comparison correction to p-values
#'
#' Standard correction function used across all R analysis scripts.
#' Ensures consistent handling of multiple comparisons.
#'
#' @param pvalues Numeric vector of uncorrected p-values
#' @param method Correction method: "bonferroni", "holm", "fdr_bh", "none"
#' @param alpha Significance threshold (default 0.05)
#' @return Data frame with corrected p-values and significance flags
apply_correction <- function(pvalues, method = "fdr_bh", alpha = 0.05) {
  if (method == "none" || length(pvalues) == 0) {
    return(data.frame(
      pvalue = pvalues,
      pvalue_corrected = pvalues,
      significant = pvalues < alpha
    ))
  }
  
  # Map method names to R's p.adjust methods
  r_method <- switch(method,
    "fdr_bh" = "BH",
    "bonferroni" = "bonferroni",
    "holm" = "holm",
    method  # fallback to original
  )
  
  corrected <- p.adjust(pvalues, method = r_method)
  
  data.frame(
    pvalue = pvalues,
    pvalue_corrected = corrected,
    significant = corrected < alpha
  )
}


# --- Coefficient Extraction --------------------------------------------------

#' Extract and format coefficients from GEE model
#'
#' Standard coefficient extraction function for multinomial GEE models.
#' Extracts coefficients, computes CIs, and adds effect type labels.
#'
#' @param model GEE model object from nomLORgee
#' @param correction_method Multiple comparison correction method
#' @return Data frame with formatted coefficients
extract_gee_coefficients <- function(model, correction_method = "fdr_bh") {
  model_summary <- summary(model)
  # Use sandwich SE (san.se) directly from the model summary — single source of
  # truth, identical to what nomLORgee reports in its printed output.
  coef_table <- model_summary$coefficients
  coefs    <- coef_table[, "Estimate"]
  se       <- coef_table[, "san.se"]
  z_vals   <- coef_table[, "san.z"]
  p_vals   <- coef_table[, "Pr(>|san.z|)"]

  results <- data.frame(
    coefficient = rownames(coef_table),
    estimate = coefs,
    se = se,
    ci_lower = coefs - 1.96 * se,
    ci_upper = coefs + 1.96 * se,
    z_value = z_vals,
    pvalue = p_vals,
    row.names = NULL
  )
  
  # Apply correction within this single model's non-intercept effects only.
  # Never pool p-values across M0/M1/M2 — correction is per-model.
  non_int <- results$effect_type != "intercept"
  correction <- apply_correction(results$pvalue[non_int], method = correction_method)
  results$pvalue_corrected <- results$pvalue
  results$pvalue_corrected[non_int] <- correction$pvalue_corrected
  # significant_corrected uses corrected p-value; significant_uncorrected preserves raw threshold
  results$significant_corrected <- results$pvalue_corrected < 0.05
  results$significant_uncorrected <- results$pvalue < 0.05
  results$significant <- results$significant_corrected
  
  # Add effect type
  results$effect_type <- sapply(results$coefficient, extract_effect_type)
  
  # Add mental state
  results$mental_state <- sapply(results$coefficient, extract_mental_state)
  
  results
}


#' Extract effect type from coefficient name
#'
#' @param coef_name Coefficient name string
#' @return Effect type: "intercept", "treatment", "moderator", "interaction"
extract_effect_type <- function(coef_name) {
  coef_lower <- tolower(coef_name)
  
  if (grepl("intercept", coef_lower)) {
    return("intercept")
  }
  if (grepl(":", coef_lower)) {
    # Check if it's a treatment:mental_state interaction (not a moderator interaction)
    if (grepl("treatment", coef_lower) && !grepl("adhd|depth|kss|sleep|modality|sart_order", coef_lower)) {
      return("treatment")
    }
    return("interaction")
  }
  if (grepl("treatment|methylphenidate", coef_lower)) {
    return("treatment")
  }
  return("moderator")
}


#' Extract mental state from coefficient name
#'
#' GEE coefficients are named like "treatmentmethylphenidate:2" where
#' the number corresponds to the mental state index.
#'
#' @param coef_name Coefficient name string
#' @return Mental state name
extract_mental_state <- function(coef_name) {
  # Standard GEE ordering: on-task is LAST (reference category)
  index_to_state <- c(
    "1" = "about-task",
    "2" = "distracted",
    "3" = "deliberate",
    "4" = "spontaneous",
    "5" = "blank"
  )
  
  if (grepl(":", coef_name)) {
    parts <- strsplit(coef_name, ":")[[1]]
    idx <- parts[length(parts)]
    if (idx %in% names(index_to_state)) {
      return(index_to_state[idx])
    }
    return(idx)
  }
  return(NA_character_)
}


# --- Forest Plot Data Preparation --------------------------------------------

#' Prepare coefficient data for forest plot visualization
#'
#' Creates a standardized data frame that can be saved as CSV and
#' read by Python plotting functions.
#'
#' @param results Data frame from extract_gee_coefficients
#' @param exclude_intercepts If TRUE, exclude intercept terms
#' @return Data frame ready for forest plot
prepare_forest_plot_data <- function(results, exclude_intercepts = TRUE) {
  df <- results
  
  if (exclude_intercepts) {
    df <- df %>% filter(effect_type != "intercept")
  }
  
  if (nrow(df) == 0) {
    return(df)
  }
  
  # Ensure all required columns exist
  required_cols <- c("coefficient", "estimate", "se", "ci_lower", "ci_upper",
                     "pvalue", "pvalue_corrected", "effect_type", "mental_state",
                     "significant", "significant_corrected")
  
  for (col in required_cols) {
    if (!col %in% names(df)) {
      df[[col]] <- NA
    }
  }
  
  # Select and order columns
  df <- df %>% select(all_of(required_cols))
  
  df
}


#' Save forest plot data to CSV
#'
#' @param results Data frame from extract_gee_coefficients
#' @param output_path Path to save CSV
#' @param exclude_intercepts If TRUE, exclude intercept terms
save_forest_plot_data <- function(results, output_path, exclude_intercepts = TRUE) {
  df <- prepare_forest_plot_data(results, exclude_intercepts)
  write.csv(df, output_path, row.names = FALSE)
  print(paste("Forest plot data saved:", output_path))
}


# --- Descriptive Statistics --------------------------------------------------

#' Compute descriptive statistics for proportions
#'
#' @param df Data frame with proportions
#' @param group_vars Variables to group by
#' @param value_col Column to summarize
#' @return Summary statistics data frame
compute_descriptive_stats <- function(df, group_vars, value_col = "proportion") {
  df %>%
    group_by(across(all_of(group_vars))) %>%
    summarise(
      mean = mean(.data[[value_col]], na.rm = TRUE),
      sd = sd(.data[[value_col]], na.rm = TRUE),
      n = n(),
      se = sd / sqrt(n),
      ci_lower = mean - 1.96 * se,
      ci_upper = mean + 1.96 * se,
      .groups = "drop"
    )
}


# --- Model Comparison --------------------------------------------------------

#' Compare nested GEE models using Wald test
#'
#' @param model_simple Simpler (nested) model
#' @param model_full Full model
#' @return List with test statistic, df, and p-value
compare_gee_models <- function(model_simple, model_full) {
  # Get coefficient names
  coefs_simple <- names(coef(model_simple))
  coefs_full <- names(coef(model_full))
  
  # Find additional coefficients in full model
  new_coefs <- setdiff(coefs_full, coefs_simple)
  
  if (length(new_coefs) == 0) {
    warning("No additional coefficients in full model")
    return(list(statistic = NA, df = 0, pvalue = NA))
  }
  
  # Get estimates and variance-covariance matrix for new coefficients
  beta <- coef(model_full)[new_coefs]
  V <- vcov(model_full)[new_coefs, new_coefs, drop = FALSE]
  
  # Wald statistic
  wald_stat <- as.numeric(t(beta) %*% solve(V) %*% beta)
  df <- length(new_coefs)
  pvalue <- pchisq(wald_stat, df = df, lower.tail = FALSE)
  
  list(
    statistic = wald_stat,
    df = df,
    pvalue = pvalue,
    new_coefficients = new_coefs
  )
}


# --- Formatting Helpers ------------------------------------------------------

#' Format p-value for display
#'
#' @param p P-value
#' @param threshold Threshold for "< threshold" display
#' @return Formatted string
format_pvalue <- function(p, threshold = 0.001) {
  if (is.na(p)) return("")
  if (p < threshold) return(paste0("< ", threshold))
  return(sprintf("%.4f", p))
}


#' Get significance stars
#'
#' @param p P-value
#' @return Significance indicator: "***", "**", "*", or ""
get_significance_stars <- function(p) {
  if (is.na(p)) return("")
  if (p < 0.001) return("***")
  if (p < 0.01) return("**")
  if (p < 0.05) return("*")
  return("")
}


#' Add significance stars to results table
#'
#' @param df Results data frame with pvalue column
#' @param pvalue_col Name of p-value column
#' @return Data frame with added sig column
add_significance_stars <- function(df, pvalue_col = "pvalue") {
  df$sig <- sapply(df[[pvalue_col]], get_significance_stars)
  df
}
