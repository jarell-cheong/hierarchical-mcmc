# test_utils.R
# Unit tests for utility functions in utils.R
#
# Run with: Rscript tests/test_utils.R

source("utils.R")

# Track test results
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

assert_near <- function(actual, expected, tol = 1e-6, message = "") {
  assert(abs(actual - expected) < tol,
         paste0(message, " (expected ", expected, ", got ", actual, ")"))
}

# ==== Test log_sum_exp ====
cat("\n--- Testing log_sum_exp ---\n")

assert_near(log_sum_exp(c(0, 0)), log(2),
            message = "log_sum_exp(c(0,0)) == log(2)")

assert_near(log_sum_exp(c(1000, 1000)), 1000 + log(2),
            message = "log_sum_exp handles large values without overflow")

assert_near(log_sum_exp(c(-1000, -1000)), -1000 + log(2),
            message = "log_sum_exp handles small values without underflow")

assert_near(log_sum_exp(c(5)), 5,
            message = "log_sum_exp of single value returns that value")

# ==== Test normalize_log_probs ====
cat("\n--- Testing normalize_log_probs ---\n")

probs <- normalize_log_probs(c(0, 0, 0))
assert_near(sum(probs), 1.0, message = "Normalized probs sum to 1")
assert_near(probs[1], 1/3, message = "Equal log-probs give uniform distribution")

probs2 <- normalize_log_probs(c(log(0.7), log(0.2), log(0.1)))
assert_near(probs2[1], 0.7, tol = 1e-5, message = "Recovers original probs from log-probs")
assert_near(probs2[2], 0.2, tol = 1e-5, message = "Second prob recovered correctly")

# ==== Test hpd_interval ====
cat("\n--- Testing hpd_interval ---\n")

set.seed(42)
normal_samples <- rnorm(100000, mean = 0, sd = 1)
hpd <- hpd_interval(normal_samples, prob = 0.95)
assert(abs(hpd["lower"] - (-1.96)) < 0.1,
       sprintf("HPD lower bound near -1.96 for N(0,1) (got %.3f)", hpd["lower"]))
assert(abs(hpd["upper"] - 1.96) < 0.1,
       sprintf("HPD upper bound near 1.96 for N(0,1) (got %.3f)", hpd["upper"]))

hpd_50 <- hpd_interval(normal_samples, prob = 0.50)
assert(hpd_50["upper"] - hpd_50["lower"] < hpd["upper"] - hpd["lower"],
       "50% HPD is narrower than 95% HPD")

# ==== Test effective_sample_size ====
cat("\n--- Testing effective_sample_size ---\n")

set.seed(123)
iid_samples <- rnorm(1000)
ess_iid <- effective_sample_size(iid_samples)
assert(ess_iid > 800, sprintf("ESS for iid samples is high (got %.0f)", ess_iid))

correlated <- numeric(1000)
correlated[1] <- rnorm(1)
for (i in 2:1000) correlated[i] <- 0.95 * correlated[i-1] + rnorm(1, sd = sqrt(1 - 0.95^2))
ess_corr <- effective_sample_size(correlated)
assert(ess_corr < ess_iid, sprintf("ESS for correlated samples (%.0f) < iid (%.0f)", ess_corr, ess_iid))

# ==== Test fmt ====
cat("\n--- Testing fmt ---\n")

assert(nchar(fmt(3.14159265, digits = 3)) > 0, "fmt returns non-empty string")
assert(fmt(0, digits = 4) == "0", "fmt(0) returns '0'")

# ==== Test posterior_summary ====
cat("\n--- Testing posterior_summary ---\n")

set.seed(99)
test_samples <- list(
  alpha = rnorm(500, mean = 2, sd = 0.5),
  beta = rnorm(500, mean = -1, sd = 0.3)
)
summary_df <- posterior_summary(test_samples, prob = 0.95)

assert(nrow(summary_df) == 2, "Summary has 2 rows for 2 parameters")
assert(all(c("parameter", "mean", "sd", "median", "hpd_lower", "hpd_upper", "ess") %in% names(summary_df)),
       "Summary has all expected columns")
assert(abs(summary_df$mean[1] - 2) < 0.15, "Alpha mean is near 2")
assert(abs(summary_df$mean[2] - (-1)) < 0.15, "Beta mean is near -1")

# ==== Test ensure_dir ====
cat("\n--- Testing ensure_dir ---\n")

test_dir <- file.path(tempdir(), "test_ensure_dir_xyz")
if (dir.exists(test_dir)) unlink(test_dir, recursive = TRUE)
ensure_dir(test_dir)
assert(dir.exists(test_dir), "ensure_dir creates directory")
ensure_dir(test_dir)  # Should not error on existing dir
assert(dir.exists(test_dir), "ensure_dir is idempotent")
unlink(test_dir, recursive = TRUE)

# ==== Final report ====
cat(sprintf("\n============================\n"))
cat(sprintf("Tests passed: %d\n", tests_passed))
cat(sprintf("Tests failed: %d\n", tests_failed))
cat(sprintf("============================\n"))

if (tests_failed > 0) {
  quit(status = 1)
}
