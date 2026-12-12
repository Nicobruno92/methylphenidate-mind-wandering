library(geepack)
library(tidyverse)
library(broom.mixed)
library(doParallel)

# Import and execute helper_script.R
# source("power_helpers.R")


# Example parameters
n_trials <- 20
p_placebo <- c(on_task = 0.274718, about_task = 0.2563505, distracted = 0.0962445, iTUT = 0.08674, uTUT = 0.199288, mind_blanking = 0.0866565 )

max_effect_size <- 1.6  # Example effect size in log-odds
eff_list <- seq(-max_effect_size, max_effect_size,.2)      # effect sizes to check


n_subjects <- 75                # maximum sample size to consider
sub_list <- seq(20,n_subjects,5) # sample sizes to check 

n_trials <- 16                  # number of trials to consider

subj_int <- .05                 # subject-varying intercept 
sd <- .05                       # residual error of the model in log odds

n_simulations <- 1000            # number of simulations 
alpha <- .001                   # type 1 error threshold 
power <- .99                    # desired power 
n_cores <- detectCores() - 5   # how many cores to run parallel


# Define the power analysis function
power_analysis <- function(n_subjects, n_trials, p_placebo, effect_size, alpha, subj_int, sd, n_simulations) {
  significant_results <- foreach(i = 1:n_simulations, .combine = '+', 
                                 .packages=c('tidyverse','broom.mixed', 'geepack')) %dopar% {
    # Function to convert probability to log odds using the logistic function
probability_to_log_odds <- function(probability) {
  log_odds <- log(probability / (1 - probability))
  return(log_odds)
}

# Function to convert log odds to probability using the logistic function
log_odds_to_probability <- function(log_odds) {
  probability <- exp(log_odds) / (1 + exp(log_odds))
  return(probability)
}

create_condition_effects <- function(p_base, added_log) {
  new_log <- probability_to_log_odds(p_base[1]) + added_log
  added_p <- log_odds_to_probability(new_log) - p_base[1]


  other_p <- runif(4)
  other_p <- (other_p / sum(other_p)) * added_p
  
  new_p <- c(added_p, 0,-other_p)
  return(new_p)
}





simulate_condition_change <- function(n_subjects, n_trials, p_base, p_change, subj_int, sd, reference_level = "on_task", binarize = FALSE) {
  # Step 1: Create a dataframe for trial conditions
  items <- data.frame(
    trial_id = rep(seq(n_trials), 2),  # Trial IDs repeated for both conditions
    condition = rep(c("placebo", "methylphenidate"), each = n_trials)  # Condition labels
  )
  
  # Step 2: Create a dataframe for subjects
  subjects <- data.frame(
    subj_id = seq_len(n_subjects),  # Unique subject IDs
    T_0s = I(replicate(n_subjects, list(rnorm(6, mean = 0, sd = subj_int))))  # Random intercepts for each category
  )
  
  # Step 3: Calculate probabilities for each subject and condition
  calculate_probabilities <- function(subj_int, p_base, p_change, condition, sd) {
    e_si <- rnorm(6, mean = 0, sd = sd)
    subj_trial_probabilities <- p_base + subj_int + p_change * (condition == "methylphenidate") + e_si
    post_probs <- pmax(0.01, pmin(1, subj_trial_probabilities))
    result <- unlist(post_probs) / sum(unlist(post_probs))
    return(result)
  }
  
  subjects <- subjects %>%
    mutate(
      prob_placebo = lapply(T_0s, calculate_probabilities, p_base, 0, "placebo", sd),
      prob_methylphenidate = lapply(T_0s, calculate_probabilities, p_base, p_change, "methylphenidate", sd)
    )
  
  # Step 4: Combine subjects and items dataframes
  df <- crossing(subjects, items) %>% 
    rowwise() %>%
    mutate(
      result = ifelse(condition == "placebo", list(prob_placebo), list(prob_methylphenidate)),
      y = list(which(rmultinom(1, n = 1, prob = unlist(result)) == 1))
    ) %>%
    ungroup()
  
  # Step 5: Extract the sampled outcome category
  df$y <- sapply(df$y, `[`, 1)
  
  # Step 6: Convert outcome to factor with labels for each category
  levels_order <- c("on_task", "about_task", "distracted", "iTUT", "uTUT", "mind_blanking")
  df <- df %>%
    mutate(y.factor = factor(y, levels = 1:6, labels = levels_order))

  levels_order <- levels(df$y.factor)
  levels_order <- levels_order[levels_order != reference_level]
  new_levels_order <- c(levels_order, reference_level)

  df <- df %>%
    mutate(y = as.numeric(factor(y.factor, levels = new_levels_order)))

  df <- df %>%
    mutate(condition = relevel(factor(condition), ref = "placebo"))

  # Step 7: Extract and save the final probabilities for each condition
  prob_cols <- c("prob_on_task", "prob_about_task", "prob_distracted", "prob_iTUT", "prob_uTUT", "prob_mind_blanking")
  
  df <- df %>%
    rowwise() %>%
    mutate(
      prob_on_task = result[1],
      prob_about_task = result[2],
      prob_distracted = result[3],
      prob_iTUT = result[4],
      prob_uTUT = result[5],
      prob_mind_blanking = result[6]
    ) %>%
    ungroup() %>%
    select(subj_id, trial_id, condition, all_of(prob_cols), y, y.factor)


  if (binarize) {
    # Step 1: Combine iTUT and uTUT into TUT
    df <- df %>%
      mutate(y.factor = ifelse(y.factor %in% c("iTUT", "uTUT"), "TUT", as.character(y.factor)))

    # Step 2: Filter to only include on_task and TUT
    df <- df %>%
      filter(y.factor %in% c("on_task", "TUT"))

    # Step 3: Relevel the factors to have on_task as 1 and TUT as 0
    df <- df %>%
      mutate(y.factor = factor(y.factor, levels = c("TUT", "on_task")),
            y = as.numeric(y.factor) - 1)
  }

  return(df)
}


fit_binomial_gee <- function(data) {
  # Fit the binomial GEE model
  model <- geeglm(y ~ condition, id = subj_id, data = data, family = binomial, corstr = "independence")
  return(model)
}

    
    # Simulate data
    p_change <- create_condition_effects(p_placebo, effect_size)
    data <- simulate_condition_change(n_subjects, n_trials, p_placebo, p_change, subj_int, sd, reference_level = "on_task", binarize = TRUE)
    
    # Fit the model
    model <- fit_binomial_gee(data)
    
    # Extract p-values for the condition effects
    p_value <- summary(model)$coefficients['conditionmethylphenidate','Pr(>|W|)']
    
    # Check if the effects for categories 2, 3, 4, and 5 are significant
    if (p_value < alpha
        ) {
      return(1)
    } else {
      return(0)
    }
  } # close foreach
  
  
  # Calculate power
  power <- significant_results / n_simulations
  return(power)
} #close function

# Initialize an empty dataframe to store the results
results <- data.frame(n_subjects = numeric(), effect_size = numeric(), power = numeric())

print("Starting Power Simulations")
for (n_subjects in sub_list) {
  for (effect_size in eff_list) {
    cl <- makeCluster(n_cores)
    registerDoParallel(cl)
    power <- power_analysis(n_subjects = n_subjects, p_placebo = p_placebo, 
                           effect_size = effect_size, n_trials = n_trials, alpha = alpha, 
                           subj_int = subj_int, sd = sd, n_simulations = n_simulations)
    stopCluster(cl)
    
    # Append the results to the dataframe
    results <- rbind(results, data.frame(n_subjects = n_subjects, effect_size = effect_size, power = power))

    print(paste("n_subjects:", n_subjects, "effect_size:", effect_size, "power:", power))
  }
}

# Save the results to a CSV file
write.csv(results, "power_analysis_results_binomial_TUT.csv", row.names = FALSE)

print("Power analysis completed and results saved to 'power_analysis_results_binomial_TUT.csv'")