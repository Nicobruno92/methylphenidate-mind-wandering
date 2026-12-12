# =============================================================================
# R utilities for generating markdown reports
# =============================================================================

#' Generate markdown report header
#'
#' @param title Report title
#' @param analysis_type Type of analysis
#' @param timestamp Optional timestamp (defaults to current time)
#' @return Character string with markdown header
generate_report_header <- function(title, analysis_type, timestamp = NULL) {
  if (is.null(timestamp)) {
    timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
  }
  
  paste0(
    "# ", title, "\n\n",
    "**Analysis Type:** ", analysis_type, "  \n",
    "**Generated:** ", timestamp, "  \n",
    "**Pipeline:** Wandering Mind - Behavioral Analysis\n\n",
    "---\n\n"
  )
}


#' Generate data summary section
#'
#' @param n_participants Number of participants in analysis
#' @param n_observations Number of observations
#' @return Character string with markdown data summary
generate_data_summary <- function(n_participants, n_observations) {
  paste0(
    "## 📊 Data Summary\n\n",
    "- **Participants:** ", n_participants, "\n",
    "- **Total observations:** ", n_observations, "\n\n"
  )
}


#' Generate results section from data frame
#'
#' @param results_df Data frame with results
#' @param section_title Title for results section
#' @return Character string with markdown results table
generate_results_section <- function(results_df, section_title = "Results") {
  if (is.null(results_df) || nrow(results_df) == 0) {
    return(paste0("## 📈 ", section_title, "\n\nNo results available.\n\n"))
  }
  
  # Convert data frame to markdown table
  header <- paste0("| ", paste(names(results_df), collapse = " | "), " |\n")
  separator <- paste0("| ", paste(rep("---", ncol(results_df)), collapse = " | "), " |\n")
  
  rows <- apply(results_df, 1, function(row) {
    paste0("| ", paste(row, collapse = " | "), " |\n")
  })
  
  table_md <- paste0(header, separator, paste(rows, collapse = ""))
  
  paste0("## 📈 ", section_title, "\n\n", table_md, "\n")
}


#' Generate methods section
#'
#' @param description Method description
#' @param parameters Named list of parameters
#' @return Character string with markdown methods section
generate_methods_section <- function(description, parameters = NULL) {
  section <- paste0("## 🔬 Methods\n\n", description, "\n\n")
  
  if (!is.null(parameters) && length(parameters) > 0) {
    section <- paste0(section, "### Analysis Parameters\n\n")
    for (name in names(parameters)) {
      section <- paste0(section, "- **", name, ":** `", parameters[[name]], "`\n")
    }
    section <- paste0(section, "\n")
  }
  
  section
}


#' Generate files section
#'
#' @param stats_dir Directory containing stats files
#' @return Character string with markdown files section
generate_files_section <- function(stats_dir) {
  section <- "## 📁 Output Files\n\n"
  
  if (dir.exists(stats_dir)) {
    files <- list.files(stats_dir, pattern = "\\.csv$", recursive = TRUE)
    if (length(files) > 0) {
      section <- paste0(section, "### Statistical Results\n")
      for (file in sort(files)) {
        section <- paste0(section, "- `", file, "`\n")
      }
      section <- paste0(section, "\n")
    }
  }
  
  section
}


#' Generate complete GEE analysis report
#'
#' @param report_path Path to save report
#' @param n_participants Number of participants
#' @param n_observations Number of observations
#' @param analyses_run Character vector of analyses performed
#' @param significant_results Data frame with significant results
#' @param stats_dir Directory containing stats files
#' @param parameters Named list of analysis parameters
generate_gee_report <- function(
  report_path,
  n_participants,
  n_observations,
  analyses_run,
  significant_results = NULL,
  stats_dir,
  parameters = NULL
) {
  
  report <- generate_report_header(
    "Multinomial GEE Analysis Report",
    "Generalized Estimating Equations for Mental State Outcomes"
  )
  
  report <- paste0(report, generate_methods_section(
    paste0(
      "This analysis uses multinomial Generalized Estimating Equations (GEE) to model ",
      "mental state outcomes as a function of experimental manipulations.\n\n",
      "**Model Specification:**\n",
      "- Outcome: Mental state (6 categories: on-task, about-task, distracted, iTUT, uTUT, mind-blanking)\n",
      "- Reference category: on-task\n",
      "- Link function: Multinomial logit\n",
      "- Correlation structure: Exchangeable\n",
      "- Clustering: Participant ID\n\n",
      "**Analyses Performed:**\n",
      paste0("- ", analyses_run, collapse = "\n"), "\n\n",
      "All p-values are corrected for multiple comparisons using Bonferroni correction."
    ),
    parameters
  ))
  
  report <- paste0(report, generate_data_summary(n_participants, n_observations))
  
  if (!is.null(significant_results) && nrow(significant_results) > 0) {
    report <- paste0(report, generate_results_section(
      significant_results,
      "Significant Treatment Effects (Bonferroni-corrected)"
    ))
  } else {
    report <- paste0(report, "## 📈 Results\n\nNo significant effects found after correction.\n\n")
  }
  
  report <- paste0(report, generate_files_section(stats_dir))
  
  report <- paste0(
    report,
    "## 📝 Notes\n\n",
    "- Coefficients represent log-odds ratios relative to on-task state\n",
    "- Negative coefficients indicate reduction in that mental state\n",
    "- Primary hypothesis: uTUT (spontaneous mind-wandering)\n",
    "- Bonferroni correction applied across all mental states (n=5)\n\n",
    "---\n\n",
    "*Generated automatically by the Wandering Mind behavioral analysis pipeline*\n"
  )
  
  # Create directory if needed
  dir.create(dirname(report_path), recursive = TRUE, showWarnings = FALSE)
  
  # Write report
  writeLines(report, report_path)
  print(paste("Report saved:", report_path))
}
