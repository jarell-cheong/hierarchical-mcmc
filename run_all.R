# run_all.R
# Master script to run the full hierarchical MCMC analysis pipeline
#
# Usage: Rscript run_all.R [--gibbs-only | --em-only | --all]
#
# This script:
#   1. Sets up output directories
#   2. Runs the Gibbs sampler
#   3. Runs the Monte Carlo EM algorithm
#   4. Reports total elapsed time

source("config.R")

# ---- Parse command-line arguments ----
args <- commandArgs(trailingOnly = TRUE)

run_gibbs <- TRUE
run_em <- TRUE

if (length(args) > 0) {
  if ("--gibbs-only" %in% args) {
    run_em <- FALSE
  } else if ("--em-only" %in% args) {
    run_gibbs <- FALSE
  } else if ("--all" %in% args) {
    # default: run both
  } else {
    cat("Unknown argument(s):", paste(args, collapse = ", "), "\n")
    cat("Usage: Rscript run_all.R [--gibbs-only | --em-only | --all]\n")
    quit(status = 1)
  }
}

# ---- Setup ----
set.seed(SEED)
setup_directories()

cat("============================================\n")
cat("  Hierarchical MCMC Analysis Pipeline\n")
cat("============================================\n\n")

total_start <- proc.time()

# ---- Verify data exists ----
if (!file.exists(OBS_DATA_PATH)) {
  stop(paste("ERROR: Observed data not found at", OBS_DATA_PATH))
}
cat("Data found at:", OBS_DATA_PATH, "\n")
y <- load_observations()
cat("Loaded", length(y), "observations\n\n")

# ---- Run Gibbs sampler ----
if (run_gibbs) {
  cat("---- Step 1: Gibbs Sampler ----\n")
  gibbs_start <- proc.time()
  source("gibbs_sampler.R", local = TRUE)
  gibbs_elapsed <- (proc.time() - gibbs_start)["elapsed"]
  cat(sprintf("Gibbs sampler completed in %.1f seconds\n\n", gibbs_elapsed))
} else {
  cat("---- Skipping Gibbs Sampler (--em-only) ----\n\n")
}

# ---- Run Monte Carlo EM ----
if (run_em) {
  cat("---- Step 2: Monte Carlo EM ----\n")
  em_start <- proc.time()
  source("monte_carlo_EM.R", local = TRUE)
  em_elapsed <- (proc.time() - em_start)["elapsed"]
  cat(sprintf("Monte Carlo EM completed in %.1f seconds\n\n", em_elapsed))
} else {
  cat("---- Skipping Monte Carlo EM (--gibbs-only) ----\n\n")
}

# ---- Summary ----
total_elapsed <- (proc.time() - total_start)["elapsed"]
cat("============================================\n")
cat(sprintf("  Total elapsed time: %.1f seconds\n", total_elapsed))
cat("  Figures saved to:", FIGURES_DIR, "\n")
cat("============================================\n")
