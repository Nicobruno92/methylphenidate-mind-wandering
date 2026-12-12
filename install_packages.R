# Installer script for Wandering Mind R dependencies

packages <- c(
  "broom.mixed",
  "doParallel",
  "dplyr",
  "geepack",
  "multgee",
  "tidyverse"
)

# Function to check and install packages
install_if_missing <- function(pkg) {
  if (!require(pkg, character.only = TRUE)) {
    message(paste("Installing", pkg, "..."))
    install.packages(pkg, dependencies = TRUE)
    if (!require(pkg, character.only = TRUE)) {
      stop(paste("Failed to install", pkg))
    }
  } else {
    message(paste(pkg, "is already installed."))
  }
}

# Install packages
invisible(lapply(packages, install_if_missing))

message("All R requirements installed successfully.")
