# diagnostics.R
# MCMC convergence diagnostics and visualization tools
#
# Provides trace plots, autocorrelation plots, running mean plots,
# and formal convergence tests for MCMC output.

library(ggplot2)
library(reshape2)
source("utils.R")

#' Generate a trace plot for one or more MCMC parameters
#' @param samples A matrix where rows are iterations and columns are parameters,
#'   or a named list of numeric vectors
#' @param param_names Optional character vector of parameter names
#' @param burn_in Number of burn-in samples to shade (default 0)
#' @param output_path File path to save the plot (NULL to display only)
trace_plot <- function(samples, param_names = NULL, burn_in = 0, output_path = NULL) {
  if (is.list(samples) && !is.matrix(samples)) {
    max_len <- max(sapply(samples, length))
    mat <- matrix(NA, nrow = max_len, ncol = length(samples))
    for (i in seq_along(samples)) {
      mat[1:length(samples[[i]]), i] <- samples[[i]]
    }
    if (is.null(param_names)) param_names <- names(samples)
    samples <- mat
  }

  if (is.null(param_names)) {
    param_names <- paste0("param_", 1:ncol(samples))
  }

  colnames(samples) <- param_names
  df <- as.data.frame(samples)
  df$iteration <- 1:nrow(df)
  df_long <- melt(df, id.vars = "iteration", variable.name = "parameter", value.name = "value")

  p <- ggplot(df_long, aes(x = iteration, y = value)) +
    geom_line(alpha = 0.6, linewidth = 0.3) +
    facet_wrap(~parameter, scales = "free_y") +
    theme_minimal() +
    labs(title = "MCMC Trace Plots", x = "Iteration", y = "Value")

  if (burn_in > 0) {
    p <- p + geom_vline(xintercept = burn_in, linetype = "dashed", color = "red", alpha = 0.6) +
      annotate("rect", xmin = 0, xmax = burn_in, ymin = -Inf, ymax = Inf,
               alpha = 0.1, fill = "red")
  }

  if (!is.null(output_path)) {
    ensure_dir(dirname(output_path))
    ggsave(output_path, plot = p, width = 10, height = 6, dpi = 150)
    cat("Trace plot saved to:", output_path, "\n")
  }

  return(p)
}

#' Generate autocorrelation plots for MCMC parameters
#' @param samples A matrix or named list (see trace_plot)
#' @param param_names Optional character vector of parameter names
#' @param max_lag Maximum lag for ACF computation (default 50)
#' @param output_path File path to save the plot (NULL to display only)
acf_plot <- function(samples, param_names = NULL, max_lag = 50, output_path = NULL) {
  if (is.list(samples) && !is.matrix(samples)) {
    param_names <- if (is.null(param_names)) names(samples) else param_names
    samples_list <- samples
  } else {
    if (is.null(param_names)) param_names <- paste0("param_", 1:ncol(samples))
    samples_list <- lapply(1:ncol(samples), function(j) samples[, j])
  }

  acf_data <- data.frame()
  for (i in seq_along(samples_list)) {
    chain <- samples_list[[i]]
    chain <- chain[!is.na(chain)]
    acf_obj <- acf(chain, lag.max = max_lag, plot = FALSE)
    acf_data <- rbind(acf_data, data.frame(
      lag = acf_obj$lag[, , 1],
      acf = acf_obj$acf[, , 1],
      parameter = param_names[i]
    ))
  }

  p <- ggplot(acf_data, aes(x = lag, y = acf)) +
    geom_bar(stat = "identity", width = 0.5, fill = "steelblue", alpha = 0.7) +
    geom_hline(yintercept = 0, color = "black") +
    geom_hline(yintercept = c(-1, 1) * 1.96 / sqrt(length(samples_list[[1]])),
               linetype = "dashed", color = "blue", alpha = 0.5) +
    facet_wrap(~parameter) +
    theme_minimal() +
    labs(title = "Autocorrelation Plots", x = "Lag", y = "ACF")

  if (!is.null(output_path)) {
    ensure_dir(dirname(output_path))
    ggsave(output_path, plot = p, width = 10, height = 6, dpi = 150)
    cat("ACF plot saved to:", output_path, "\n")
  }

  return(p)
}

#' Generate running mean plots to visually assess convergence
#' @param samples A matrix or named list
#' @param param_names Optional character vector of parameter names
#' @param output_path File path to save the plot (NULL to display only)
running_mean_plot <- function(samples, param_names = NULL, output_path = NULL) {
  if (is.list(samples) && !is.matrix(samples)) {
    param_names <- if (is.null(param_names)) names(samples) else param_names
    samples_list <- samples
  } else {
    if (is.null(param_names)) param_names <- paste0("param_", 1:ncol(samples))
    samples_list <- lapply(1:ncol(samples), function(j) samples[, j])
  }

  rm_data <- data.frame()
  for (i in seq_along(samples_list)) {
    chain <- samples_list[[i]]
    chain <- chain[!is.na(chain)]
    running_means <- cumsum(chain) / seq_along(chain)
    rm_data <- rbind(rm_data, data.frame(
      iteration = seq_along(chain),
      running_mean = running_means,
      parameter = param_names[i]
    ))
  }

  p <- ggplot(rm_data, aes(x = iteration, y = running_mean)) +
    geom_line(color = "darkgreen", alpha = 0.8) +
    facet_wrap(~parameter, scales = "free_y") +
    theme_minimal() +
    labs(title = "Running Mean Plots", x = "Iteration", y = "Running Mean")

  if (!is.null(output_path)) {
    ensure_dir(dirname(output_path))
    ggsave(output_path, plot = p, width = 10, height = 6, dpi = 150)
    cat("Running mean plot saved to:", output_path, "\n")
  }

  return(p)
}

#' Print a convergence diagnostics summary
#' @param samples Named list of numeric vectors (posterior samples)
#' @param burn_in Number of burn-in samples to discard before computing
print_convergence_summary <- function(samples, burn_in = 0) {
  cat("=== MCMC Convergence Diagnostics ===\n\n")

  for (name in names(samples)) {
    chain <- samples[[name]]
    if (burn_in > 0 && burn_in < length(chain)) {
      chain <- chain[(burn_in + 1):length(chain)]
    }
    ess <- effective_sample_size(chain)

    cat(sprintf("Parameter: %s\n", name))
    cat(sprintf("  Chain length (post burn-in): %d\n", length(chain)))
    cat(sprintf("  ESS: %.1f (%.1f%% efficiency)\n", ess, 100 * ess / length(chain)))
    cat(sprintf("  Mean: %s\n", fmt(mean(chain))))
    cat(sprintf("  SD: %s\n", fmt(sd(chain))))

    hpd <- hpd_interval(chain, 0.95)
    cat(sprintf("  95%% HPD: [%s, %s]\n", fmt(hpd["lower"]), fmt(hpd["upper"])))
    cat("\n")
  }
}
