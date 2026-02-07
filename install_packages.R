# Install required packages for the hierarchical MCMC project
# Run this script once to install all dependencies

# List of required packages
required_packages <- c(
  "MCMCpack",     # MCMC utilities
  "truncnorm",    # Truncated normal distribution (for Gibbs sampler)
  "tibble",       # Modern data frames
  "ggplot2",      # Plotting
  "pilot",        # Pilot utilities
  "reshape2",     # Data reshaping (for Gibbs sampler)
  "plyr",         # Data manipulation (for Gibbs sampler)
  "progress"      # Progress bars
)

# Function to install packages if not already installed
install_if_missing <- function(packages) {
  for (pkg in packages) {
    if (!require(pkg, character.only = TRUE, quietly = TRUE)) {
      cat(sprintf("Installing package: %s\n", pkg))
      install.packages(pkg, dependencies = TRUE)
    } else {
      cat(sprintf("Package already installed: %s\n", pkg))
    }
  }
}

# Install packages
cat("Checking and installing required packages...\n")
install_if_missing(required_packages)
cat("\nAll required packages are installed!\n")
