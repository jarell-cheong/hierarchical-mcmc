# utils.R
# Shared utility functions for the hierarchical MCMC project

#' Compute the log-sum-exp in a numerically stable way
#' @param x Numeric vector of log-values
#' @return log(sum(exp(x)))
log_sum_exp <- function(x) {
  max_x <- max(x)
  max_x + log(sum(exp(x - max_x)))
}

#' Normalize a vector of log-probabilities to probabilities
#' @param log_probs Numeric vector of log-probabilities
#' @return Numeric vector of probabilities summing to 1
normalize_log_probs <- function(log_probs) {
  log_norm <- log_sum_exp(log_probs)
  exp(log_probs - log_norm)
}

#' Compute the effective sample size (ESS) for an MCMC chain
#' @param chain Numeric vector of MCMC samples
#' @return Effective sample size (scalar)
effective_sample_size <- function(chain) {
  n <- length(chain)
  if (n < 2) return(n)

  acf_vals <- acf(chain, lag.max = n - 1, plot = FALSE)$acf[, , 1]

  # Find the first negative autocorrelation
  neg_idx <- which(acf_vals < 0)
  if (length(neg_idx) == 0) {
    max_lag <- length(acf_vals)
  } else {
    max_lag <- neg_idx[1] - 1
  }

  if (max_lag < 1) return(n)

  tau <- 1 + 2 * sum(acf_vals[2:(max_lag + 1)])
  return(n / tau)
}

#' Compute the Gelman-Rubin R-hat diagnostic for multiple chains
#' @param chains A list of numeric vectors, each representing one MCMC chain
#' @return The R-hat statistic (values near 1.0 indicate convergence)
gelman_rubin_rhat <- function(chains) {
  m <- length(chains)
  n <- min(sapply(chains, length))

  chain_means <- sapply(chains, function(ch) mean(ch[1:n]))
  chain_vars <- sapply(chains, function(ch) var(ch[1:n]))

  overall_mean <- mean(chain_means)

  B <- n / (m - 1) * sum((chain_means - overall_mean)^2)
  W <- mean(chain_vars)

  var_hat <- ((n - 1) / n) * W + (1 / n) * B
  rhat <- sqrt(var_hat / W)

  return(rhat)
}

#' Compute the highest posterior density (HPD) interval
#' @param samples Numeric vector of posterior samples
#' @param prob Probability mass for the interval (default 0.95)
#' @return Named numeric vector with "lower" and "upper" bounds
hpd_interval <- function(samples, prob = 0.95) {
  sorted <- sort(samples)
  n <- length(sorted)
  interval_size <- ceiling(prob * n)

  if (interval_size >= n) {
    return(c(lower = sorted[1], upper = sorted[n]))
  }

  widths <- sorted[(interval_size + 1):n] - sorted[1:(n - interval_size)]
  best <- which.min(widths)

  return(c(lower = sorted[best], upper = sorted[best + interval_size]))
}

#' Format a number with a specified number of significant digits
#' @param x Numeric value
#' @param digits Number of significant digits (default 4)
#' @return Character string
fmt <- function(x, digits = 4) {
  formatC(x, digits = digits, format = "g")
}

#' Create a summary table for posterior samples
#' @param samples Named list of numeric vectors (posterior samples)
#' @param prob HPD interval probability (default 0.95)
#' @return A data.frame with mean, sd, median, and HPD bounds
posterior_summary <- function(samples, prob = 0.95) {
  results <- data.frame(
    parameter = character(),
    mean = numeric(),
    sd = numeric(),
    median = numeric(),
    hpd_lower = numeric(),
    hpd_upper = numeric(),
    ess = numeric(),
    stringsAsFactors = FALSE
  )

  for (name in names(samples)) {
    s <- samples[[name]]
    hpd <- hpd_interval(s, prob)
    ess <- effective_sample_size(s)

    results <- rbind(results, data.frame(
      parameter = name,
      mean = mean(s),
      sd = sd(s),
      median = median(s),
      hpd_lower = hpd["lower"],
      hpd_upper = hpd["upper"],
      ess = ess,
      stringsAsFactors = FALSE
    ))
  }

  rownames(results) <- NULL
  return(results)
}

#' Safely create a directory if it does not exist
#' @param path Directory path
ensure_dir <- function(path) {
  if (!dir.exists(path)) {
    dir.create(path, recursive = TRUE)
  }
}

#' Timer utility: returns elapsed time since start
#' @param start_time A proc.time() value
#' @return Elapsed wall-clock time in seconds
elapsed <- function(start_time) {
  (proc.time() - start_time)["elapsed"]
}
