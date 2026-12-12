#!/usr/bin/env Rscript
# =============================================================================
# 06d - Error Markers: Binomial GLMM (logit link) - R fitter
# =============================================================================
# Fits stepped binomial GLMMs (lme4::glmer) for the error markers, modelling
# successes/trials instead of the Gaussian LMM on the rate (06). Each probe is
# weighted by its number of relevant trials (nogo for commission, go for
# omission). on-task is the mental_state reference and Placebo the treatment
# reference, so coefficients match the rest of the project.
#
# Reads:  binomial_glmm/stats/error_counts.csv (produced by the .py companion)
# Writes: binomial_glmm/stats/lmm_stepped_results.csv
#         binomial_glmm/stats/model_comparison_lrt.csv
#
# Python companion: 06d_error_markers_binomial_glmm.py (counts + forest plots)
# =============================================================================

library(lme4)
library(yaml)

# --- Locate repo / config ----------------------------------------------------
args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("--file=", "", args[grep("--file=", args)])
script_dir <- if (length(script_path) == 0) getwd() else dirname(script_path)

source(file.path(dirname(script_dir), "utils", "preprocessing.R"))  # REPO_ROOT, load_config
config <- load_config(file.path(dirname(script_dir), "config.yaml"))

cfg        <- config$statistics$error_markers$binomial_glmm
markers    <- cfg$markers
formulas   <- cfg$stepped_formulas
correction <- cfg$correction_method
key_states <- config$key_mental_states

# Optional positional arg: stats dir to read counts from / write results to.
# Lets the window-sensitivity companion (06e) reuse this fitter per window.
# The Python caller (06d_error_markers_binomial_glmm.py) always supplies
# this arg, so the fallback below is not exercised in normal operation —
# kept in sync anyway for correctness if this script is ever run standalone.
# Binomial GLMM is PRIMARY (2026-08-31): its dir is n{window}/ directly,
# not a "binomial_glmm/" subfolder (that's the confirmatory default window
# only, since a bare fallback has no window argument to build n{window}/ from).
trailing <- commandArgs(trailingOnly = TRUE)
STATS_DIR <- if (length(trailing) >= 1) trailing[1] else
  file.path(REPO_ROOT, config$output$error_markers$dir,
            paste0("n", config$statistics$error_markers$windows$confirmatory), "stats")
counts <- read.csv(file.path(STATS_DIR, "error_counts.csv"),
                   stringsAsFactors = FALSE)

cat("=", rep("=", 78), "\n", sep = "")
cat("ERROR MARKERS - BINOMIAL GLMM (logit link)\n")
cat("=", rep("=", 78), "\n", sep = "")

# --- Factor prep -------------------------------------------------------------
counts <- counts[counts$probe_response %in% key_states, ]
counts$participant_id <- factor(counts$ID)
counts$treatment   <- relevel(factor(counts$treatment,
                              levels = c("Placebo", "Methylphenidate")), ref = "Placebo")
counts$mental_state <- relevel(factor(counts$probe_response, levels = key_states),
                               ref = "on-task")
counts$task <- relevel(factor(counts$task,
                       levels = c("sartauditiva", "sartvisual")), ref = "sartauditiva")

# --- Helpers -----------------------------------------------------------------
classify_effect <- function(name) {
  if (grepl(":", name)) return("interaction")
  if (grepl("Intercept", name)) return("intercept")
  if (startsWith(name, "treatment")) return("treatment")
  if (startsWith(name, "mental_state")) return("mental_state")
  if (startsWith(name, "task")) return("task")
  "other"
}

# bobyqa + high iteration cap: deterministic, aids convergence of the binomial
# random-intercept models (no stochastic component).
glmm_control <- glmerControl(optimizer = "bobyqa",
                             optCtrl = list(maxfun = 2e5))

#' Fit one stepped binomial GLMM and return its coefficient table + fitted model.
fit_one <- function(formula_tmpl, model_name, success, trials, dat) {
  resp <- sprintf("cbind(%s, %s - %s)", success, trials, success)
  f <- as.formula(sub("resp", resp, formula_tmpl, fixed = TRUE))
  cat(sprintf("    %s: %s\n", model_name, deparse(f, width.cutoff = 200)))
  m <- glmer(f, data = dat, family = binomial, control = glmm_control)

  co <- as.data.frame(coef(summary(m)))   # Estimate, Std. Error, z value, Pr(>|z|)
  names(co) <- c("estimate", "se", "tvalue", "pvalue")
  co$coefficient <- rownames(co)
  co$model <- model_name
  rownames(co) <- NULL
  list(coef = co, model = m)
}

# --- Fit per marker ----------------------------------------------------------
all_results <- list()
all_lrt <- list()

for (mk in markers) {
  measure <- mk$name
  success <- mk$success
  trials  <- mk$trials

  # Drop probes with empty denominator (binomial needs trials >= 1).
  dat <- counts[counts[[trials]] > 0, ]
  # Manual per-cell exclusions (config-driven; shared with the LMM pipeline).
  dat <- apply_manual_exclusions(dat, measure,
                                 config$statistics$error_markers$manual_exclusions)
  cat(sprintf("\n%s  [success=%s / trials=%s]  N=%d probes\n",
              measure, success, trials, nrow(dat)))

  fitted <- list()
  coef_tabs <- list()
  for (fm in formulas) {
    res <- fit_one(fm$formula, fm$name, success, trials, dat)
    fitted[[fm$name]] <- res$model
    coef_tabs[[fm$name]] <- res$coef
  }
  res_df <- do.call(rbind, coef_tabs)
  res_df$measure <- measure
  res_df$effect_type <- vapply(res_df$coefficient, classify_effect, character(1))

  # Within-model correction, excluding the intercept from the family.
  res_df$pvalue_corrected <- NA_real_
  for (mn in unique(res_df$model)) {
    sel <- res_df$model == mn & res_df$effect_type != "intercept" & !is.na(res_df$pvalue)
    res_df$pvalue_corrected[sel] <- p.adjust(res_df$pvalue[sel], method = correction)
  }
  res_df$significant <- res_df$pvalue < 0.05
  res_df$significant_corrected <- !is.na(res_df$pvalue_corrected) & res_df$pvalue_corrected < 0.05
  res_df$ci_lower <- res_df$estimate - 1.96 * res_df$se
  res_df$ci_upper <- res_df$estimate + 1.96 * res_df$se
  all_results[[measure]] <- res_df

  # LRT model comparisons (same pairs as the LMM pipeline).
  lrt_pairs <- list(
    list(null = "M0_treatment", alt = "M1_additive",    label = "M1_vs_M0"),
    list(null = "M0_mindstate", alt = "M1_additive",    label = "M1_vs_M0_mindstate"),
    list(null = "M1_additive",  alt = "M2_interaction", label = "M2_vs_M1")
  )
  lrt_rows <- list()
  for (p in lrt_pairs) {
    an <- anova(fitted[[p$null]], fitted[[p$alt]])
    lrt_rows[[p$label]] <- data.frame(
      measure = measure, comparison = p$label, alt_model = p$alt,
      chi2 = an$Chisq[2], df = an$Df[2], pvalue = an$`Pr(>Chisq)`[2],
      significant = an$`Pr(>Chisq)`[2] < 0.05,
      ll_null = as.numeric(logLik(fitted[[p$null]])),
      ll_alt  = as.numeric(logLik(fitted[[p$alt]]))
    )
  }
  all_lrt[[measure]] <- do.call(rbind, lrt_rows)
}

# --- Write outputs -----------------------------------------------------------
results <- do.call(rbind, all_results)
lrt <- do.call(rbind, all_lrt)

col_order <- c("measure", "model", "coefficient", "estimate", "se", "tvalue",
               "pvalue", "pvalue_corrected", "significant", "significant_corrected",
               "ci_lower", "ci_upper", "effect_type")
results <- results[, col_order]

write.csv(results, file.path(STATS_DIR, "lmm_stepped_results.csv"), row.names = FALSE)
write.csv(lrt, file.path(STATS_DIR, "model_comparison_lrt.csv"), row.names = FALSE)

cat("\n--- Treatment & LRT summary (logit scale) ---\n")
trt <- results[results$effect_type == "treatment" & results$model == "M1_additive",
               c("measure", "coefficient", "estimate", "se", "pvalue",
                 "pvalue_corrected", "significant_corrected")]
print(trt, row.names = FALSE)
cat("\nLRT:\n"); print(lrt[, c("measure","comparison","chi2","df","pvalue","significant")],
                        row.names = FALSE)
cat("\nWrote results to", STATS_DIR, "\n")
