# config.R
# Shared configuration and model parameters for the hierarchical MCMC project
#
# This file centralizes all constants, hyperparameters, and settings
# so they can be sourced by any script in the project.

# ---- Random seed ----
SEED <- 221

# ---- Data paths ----
DATA_DIR <- "data"
FIGURES_DIR <- "figures"
DOCS_DIR <- "docs"
OBS_DATA_PATH <- file.path(DATA_DIR, "obs.csv")

# ---- Model structure ----
# Number of hidden states in the Markov chain
D <- 3

# Initial state and hidden variable
I_0 <- 1
Z_0 <- 0

# ---- Prior hyperparameters ----
# Inverse-gamma prior for sigma^2: IG(nu_0/2, nu_0*tau_0/2)
NU_0 <- 4
TAU_0 <- 2

# Dirichlet prior concentration parameter for transition rows
DIRICHLET_ALPHA <- rep(1, D)  # Uniform Dirichlet prior

# ---- Gibbs sampler settings ----
GIBBS_ITERATIONS <- 5000
GIBBS_BURN_IN <- 500
GIBBS_THIN <- 1

# ---- Monte Carlo EM settings ----
MCEM_ITERATIONS <- 2000
MCEM_MC_SAMPLES <- 200

# ---- Output settings ----
FIGURE_WIDTH <- 10
FIGURE_HEIGHT <- 6
FIGURE_DPI <- 150
FIGURE_FORMAT <- "png"

# ---- Helper: load observed data ----
load_observations <- function(path = OBS_DATA_PATH) {
  if (!file.exists(path)) {
    stop(paste("Observation data not found at:", path))
  }
  y <- read.csv(path)[, "x"]
  return(y)
}

# ---- Helper: setup output directories ----
setup_directories <- function() {
  for (d in c(DATA_DIR, FIGURES_DIR, DOCS_DIR)) {
    if (!dir.exists(d)) {
      dir.create(d, recursive = TRUE)
    }
  }
}
