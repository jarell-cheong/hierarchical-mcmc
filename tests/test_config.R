# test_config.R
# Tests for config.R to verify constants and data loading
#
# Run with: Rscript tests/test_config.R

source("config.R")

tests_passed <- 0
tests_failed <- 0

assert <- function(condition, message) {
  if (condition) {
    cat(sprintf("  PASS: %s\n", message))
    tests_passed <<- tests_passed + 1
  } else {
    cat(sprintf("  FAIL: %s\n", message))
    tests_failed <<- tests_failed + 1
  }
}

cat("\n--- Testing config constants ---\n")

assert(is.numeric(SEED), "SEED is numeric")
assert(D == 3, "D (number of hidden states) is 3")
assert(I_0 == 1, "I_0 (initial state) is 1")
assert(Z_0 == 0, "Z_0 (initial hidden variable) is 0")
assert(NU_0 > 0, "NU_0 is positive")
assert(TAU_0 > 0, "TAU_0 is positive")
assert(length(DIRICHLET_ALPHA) == D, "Dirichlet alpha vector has length D")
assert(all(DIRICHLET_ALPHA > 0), "All Dirichlet alpha values are positive")

cat("\n--- Testing Gibbs sampler settings ---\n")

assert(GIBBS_ITERATIONS > 0, "GIBBS_ITERATIONS is positive")
assert(GIBBS_BURN_IN >= 0, "GIBBS_BURN_IN is non-negative")
assert(GIBBS_BURN_IN < GIBBS_ITERATIONS, "GIBBS_BURN_IN < GIBBS_ITERATIONS")
assert(GIBBS_THIN >= 1, "GIBBS_THIN is at least 1")

cat("\n--- Testing MCEM settings ---\n")

assert(MCEM_ITERATIONS > 0, "MCEM_ITERATIONS is positive")
assert(MCEM_MC_SAMPLES > 0, "MCEM_MC_SAMPLES is positive")

cat("\n--- Testing output settings ---\n")

assert(FIGURE_WIDTH > 0, "FIGURE_WIDTH is positive")
assert(FIGURE_HEIGHT > 0, "FIGURE_HEIGHT is positive")
assert(FIGURE_DPI > 0, "FIGURE_DPI is positive")
assert(is.character(FIGURE_FORMAT), "FIGURE_FORMAT is a string")

cat("\n--- Testing path constants ---\n")

assert(is.character(DATA_DIR), "DATA_DIR is a string")
assert(is.character(FIGURES_DIR), "FIGURES_DIR is a string")
assert(is.character(OBS_DATA_PATH), "OBS_DATA_PATH is a string")

cat("\n--- Testing load_observations ---\n")

y <- load_observations()
assert(is.numeric(y), "Loaded observations are numeric")
assert(length(y) == 500, sprintf("Loaded 500 observations (got %d)", length(y)))
assert(min(y) > -30, "Minimum observation is reasonable (> -30)")
assert(max(y) < 30, "Maximum observation is reasonable (< 30)")

cat("\n--- Testing setup_directories ---\n")

setup_directories()
assert(dir.exists(DATA_DIR), "DATA_DIR exists after setup")
assert(dir.exists(FIGURES_DIR), "FIGURES_DIR exists after setup")
assert(dir.exists(DOCS_DIR), "DOCS_DIR exists after setup")

cat(sprintf("\n============================\n"))
cat(sprintf("Tests passed: %d\n", tests_passed))
cat(sprintf("Tests failed: %d\n", tests_failed))
cat(sprintf("============================\n"))

if (tests_failed > 0) {
  quit(status = 1)
}
