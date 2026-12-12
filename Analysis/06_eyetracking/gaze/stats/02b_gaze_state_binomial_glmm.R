#!/usr/bin/env Rscript
# =============================================================================
# 02b - Gaze State-Epoch: Beta-Binomial GLMM (logit link) - R fitter
# =============================================================================
# Fits stepped beta-binomial GLMMs (glmmTMB, family = betabinomial) for
# fixation_location_rate, modelling successes/trials (fixation_aoi_n /
# fixation_n) instead of the Gaussian LMM on the rate (02_gaze_state_lmm.py).
# on-task is the mental_state reference and Placebo the treatment reference,
# matching every other pipeline in the project.
#
# WHY BETA-BINOMIAL (not a plain binomial GLMM, 2026-09-09):
#   The state-epoch fixation_location_rate is a proportion over ~37 fixations
#   per probe, and consecutive fixations inside a 12 s window are strongly
#   spatially autocorrelated. A plain binomial GLMM (1 | participant_id) treats
#   every fixation as an independent Bernoulli trial and is badly overdispersed
#   (Pearson ratio ~5.9), which shrinks the SEs ~2.4x and inflates the LRT
#   chi-square ~6x — it manufactured a spurious "MPH reduces central fixation"
#   effect (beta ~ -0.7 log-odds, p ~ 1e-10) and a winning interaction model.
#   The beta-binomial adds a dispersion parameter that absorbs the extra-
#   binomial variance directly; with it, and with the OLRE refit, and with the
#   Gaussian LMM sensitivity, the treatment effect and interaction all vanish
#   (see reports/review_gaze_fixation_location_rate_2026-09-09.md).
#   fixation_location_rate is ~90% ceiling (probe-level rate == 1.0) and carries
#   no interpretable treatment or mental-state effect; the beta-binomial GLMM
#   is retained as the preregistered "GLMM for each marker" but reported with
#   that ceiling caveat.
#
# Reads:  <STATS_DIR>/gaze_counts.csv (produced by the .py companion)
# Writes: <STATS_DIR>/lmm_stepped_results.csv   (coefficients, logit scale)
#         <STATS_DIR>/model_comparison_lrt.csv  (LRT model comparison)
#
# Python companion: 02b_gaze_state_binomial_glmm.py (counts + forest plots)
# Environment: run under the `plots` conda env (carries glmmTMB); the .py
#   companion runs there too.
# =============================================================================

library(glmmTMB)
library(yaml)

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("--file=", "", args[grep("--file=", args)])
script_dir <- if (length(script_path) == 0) getwd() else dirname(script_path)

# Shared preprocessing helpers live in the behavioral pipeline's utils/
# (project-wide convention — every non-behavioral R fitter that needs
# REPO_ROOT/load_config/apply_manual_exclusions sources this same file).
project_root_guess <- normalizePath(file.path(script_dir, "..", "..", "..", ".."))
source(file.path(project_root_guess, "Analysis", "05_behavioral", "utils", "preprocessing.R"))
config <- load_config(file.path(script_dir, "config.yaml"))

cfg        <- config$statistics$gaze_binomial_glmm
markers    <- cfg$markers
formulas   <- cfg$stepped_formulas
correction <- cfg$correction_method
key_states <- config$key_mental_states

trailing <- commandArgs(trailingOnly = TRUE)
STATS_DIR <- if (length(trailing) >= 1) trailing[1] else
  file.path(REPO_ROOT, config$output$gaze_state_binomial_glmm$stats)
counts <- read.csv(file.path(STATS_DIR, "gaze_counts.csv"),
                   stringsAsFactors = FALSE)

cat("=", rep("=", 78), "\n", sep = "")
cat("GAZE STATE-EPOCH — BETA-BINOMIAL GLMM (glmmTMB, logit link)\n")
cat("=", rep("=", 78), "\n", sep = "")

counts <- counts[counts$probe_response %in% key_states, ]
counts$participant_id <- factor(counts$ID)
counts$treatment   <- relevel(factor(counts$treatment,
                              levels = c("Placebo", "Methylphenidate")), ref = "Placebo")
counts$mental_state <- relevel(factor(counts$probe_response, levels = key_states),
                               ref = "on-task")
counts$task <- relevel(factor(counts$task,
                       levels = c("sartauditiva", "sartvisual")), ref = "sartauditiva")

classify_effect <- function(name) {
  if (grepl(":", name)) return("interaction")
  if (grepl("Intercept", name)) return("intercept")
  if (startsWith(name, "treatment")) return("treatment")
  if (startsWith(name, "mental_state")) return("mental_state")
  if (startsWith(name, "task")) return("task")
  "other"
}

#' Plain-binomial Pearson overdispersion ratio for the additive model.
#' Printed as the diagnostic that motivates the beta-binomial choice — a ratio
#' >> 1 means a plain binomial GLMM would understate the SEs.
binomial_overdispersion <- function(formula_tmpl, success, trials, dat) {
  resp <- sprintf("cbind(%s, %s - %s)", success, trials, success)
  f <- as.formula(sub("resp", resp, formula_tmpl, fixed = TRUE))
  m <- glmmTMB(f, data = dat, family = binomial)
  rp <- residuals(m, type = "pearson")
  rdf <- nrow(dat) - length(fixef(m)$cond) - 1L  # -1 for the RE variance
  sum(rp^2) / rdf
}

#' Fit one stepped beta-binomial GLMM and return its coefficient table + model.
fit_one <- function(formula_tmpl, model_name, success, trials, dat) {
  resp <- sprintf("cbind(%s, %s - %s)", success, trials, success)
  f <- as.formula(sub("resp", resp, formula_tmpl, fixed = TRUE))
  cat(sprintf("    %s: %s\n", model_name, deparse(f, width.cutoff = 200)))
  m <- glmmTMB(f, data = dat, family = betabinomial)

  co <- as.data.frame(coef(summary(m))$cond)
  names(co) <- c("estimate", "se", "tvalue", "pvalue")
  co$coefficient <- rownames(co)
  co$model <- model_name
  rownames(co) <- NULL
  list(coef = co, model = m)
}

all_results <- list()
all_lrt <- list()

for (mk in markers) {
  measure <- mk$name
  success <- mk$success
  trials  <- mk$trials

  dat <- counts[counts[[trials]] > 0, ]
  dat <- apply_manual_exclusions(dat, measure, cfg$manual_exclusions)

  od <- binomial_overdispersion(formulas[[3]]$formula, success, trials, dat)
  cat(sprintf("\n%s  [success=%s / trials=%s]  N=%d probes\n",
              measure, success, trials, nrow(dat)))
  cat(sprintf("  plain-binomial Pearson overdispersion (M1_additive) = %.2f  "
              , od))
  cat(if (od > 1.5) "-> beta-binomial warranted\n" else "-> ~well specified\n")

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
      chi2 = an$Chisq[2], df = an[["Chi Df"]][2], pvalue = an[["Pr(>Chisq)"]][2],
      significant = an[["Pr(>Chisq)"]][2] < 0.05,
      ll_null = as.numeric(logLik(fitted[[p$null]])),
      ll_alt  = as.numeric(logLik(fitted[[p$alt]]))
    )
  }
  all_lrt[[measure]] <- do.call(rbind, lrt_rows)
}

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
