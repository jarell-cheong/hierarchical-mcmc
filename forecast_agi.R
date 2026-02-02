# AGI Emergence Forecast using Hierarchical Model
# This script fits the model and forecasts future time periods

# Preamble
library(MCMCpack)
library(truncnorm)
library(ggplot2)
library(progress)
library(reshape2)
set.seed(221)

# Load and prepare data
y <- read.csv("data/obs.csv")[, 'x']
n <- length(y)
y <- c(0, y)
d <- 3
I_0 <- 1
z_0 <- 0
nu_0 <- 4
tau_0 <- 2

cat("=== AGI Emergence Forecast ===\n")
cat("Loaded", n, "historical observations\n")
cat("Fitting hierarchical state-space model...\n\n")

# Helper multinomial function
mult_helper <- function(p) {
  sample <- rmultinom(1, 1, p)
  return(which(sample == max(sample)))
}

# Initialization for Gibbs Sampler
iterations <- 5000  # Reduced for faster execution
I <- matrix(rep(0, iterations * (n + 1)), nrow = iterations)
I[, 1] <- I_0
z <- matrix(rep(0, iterations * (n + 1)), nrow = iterations)
z[, 1] <- z_0
tau <- matrix(rep(0, iterations * d * d), nrow = iterations * d)
tau[1:3, ] <- 1 / d
gamma <- rep(0, iterations)
gamma[1] <- 0
sigma_squared <- matrix(rep(0, iterations * (d + 1)), nrow = iterations)
sigma_squared[1, ] <- 8
for (t in 2:(n + 1)) {
  I[1, t] <- mult_helper(tau[I[1, t - 1], ])
  z[1, t] <- rnorm(1, gamma[1] * z[1, t - 1], sqrt(sigma_squared[1, I[1, t]]))
}

# Progress bar
pb <- progress::progress_bar$new(
  format = "  Gibbs sampling [:bar] :percent eta: :eta", 
  total = iterations, 
  clear = FALSE, 
  width = 60
)

# Implement Gibbs sampler
for (k in 2:iterations) {
  I_gibbs <- I[k - 1, ]
  z_gibbs <- z[k - 1, ]
  tau_gibbs <- tau[((k - 1) * 3 - 2):((k - 1) * 3), ]
  gamma_gibbs <- gamma[k - 1]
  sigma_squared_gibbs <- sigma_squared[k - 1, ]
  
  # Draw I and z
  for (t in 2:(n + 1)) {
    p <- rep(0, d)
    for (i in 1:d) {
      p[i] <- tau_gibbs[I_gibbs[t - 1], i] * 
        ifelse(t + 1 > (n + 1), 1, tau_gibbs[i, I_gibbs[t + 1]]) / sqrt(sigma_squared_gibbs[i]) * 
        dnorm((z_gibbs[t] - gamma_gibbs * z_gibbs[t - 1]) / sqrt(sigma_squared_gibbs[i]))
    }
    I_gibbs[t] <- mult_helper(p / sum(p))
    if (t + 1 > (n + 1)) {
      s <- (1 / sigma_squared_gibbs[I_gibbs[t]] + 1 / sigma_squared_gibbs[d + 1])^{-1}
      u <- (gamma_gibbs * z_gibbs[t - 1] / sigma_squared_gibbs[I_gibbs[t]] + 
              y[t] / sigma_squared_gibbs[d + 1]) * s
    } else {
      s <- (1 / sigma_squared_gibbs[I_gibbs[t]] + (gamma_gibbs)^2 / 
              sigma_squared_gibbs[I_gibbs[t + 1]] + 1 / sigma_squared_gibbs[d + 1])^{-1}
      u <- (gamma_gibbs * z_gibbs[t - 1] / sigma_squared_gibbs[I_gibbs[t]] + 
              gamma_gibbs * z_gibbs[t + 1] / sigma_squared_gibbs[I_gibbs[t + 1]] + y[t] / 
              sigma_squared_gibbs[d + 1]) * s
    }
    z_gibbs[t] <- rnorm(1, u, sqrt(s))
  }
  
  # Draw gamma
  placeholder <- rep(0, n + 1)
  for (t in 2:(n + 1)) {
    placeholder[t] <- sigma_squared_gibbs[I_gibbs[t]]
  }
  o <- (sum(z_gibbs[1:n] ** 2 / placeholder[2:(n + 1)]))^{-1}
  l <- sum(z_gibbs[1:n] * z_gibbs[2:(n + 1)] / placeholder[2:(n+1)]) * o
  gamma_gibbs <- rtruncnorm(1, -1, 1, l, sqrt(o))
  
  # Draw tau
  for (i in 1:d) {
    c <- rep(0, d)
    for (j in 1:d) {
      c[j] <- sum((I_gibbs[1:n] == i) * (I_gibbs[2:(n + 1)] == j))
    }
    tau_gibbs[i, ] <- rdirichlet(1, c + 1)
  }
  
  # Draw sigma_squared
  while (TRUE) {
    for (j in 1:d) {
      shape <- (nu_0 + sum(I_gibbs[2:(n + 1)] == j)) / 2
      scale <- (nu_0 * (tau_0)^2 + 
                  sum((I_gibbs[2:(n + 1)] == j) * 
                        (z_gibbs[2:(n + 1)] - gamma_gibbs * z_gibbs[1:n]) ** 2)) / 2
      sigma_squared_gibbs[j] <- rinvgamma(1, shape, scale)
    }
    if ((sigma_squared_gibbs[1] <= sigma_squared_gibbs[2]) && 
        (sigma_squared_gibbs[2] <= sigma_squared_gibbs[3])) {
      break
    }
  }
  shape <- (nu_0 + n) / 2
  scale <- (nu_0 * (tau_0)^2 + sum((y[2:(n + 1)] - z_gibbs[2:(n + 1)]) ** 2)) / 2
  sigma_squared_gibbs[d + 1] <- rinvgamma(1, shape, scale) 
  
  # Update values
  I[k, ] <- I_gibbs
  z[k, ] <- z_gibbs
  tau[(k * 3 - 2):(k * 3), ] <- tau_gibbs
  gamma[k] <- gamma_gibbs
  sigma_squared[k, ] <- sigma_squared_gibbs
  
  # Update progress bar
  pb$tick()
}

# Compute posterior estimates
burnin <- 1000
gamma_mean <- mean(gamma[burnin:iterations])
sigma_mean <- colMeans(sqrt(sigma_squared[burnin:iterations, ]))
tau_mean <- matrix(0, nrow = d, ncol = d)
for (i in 1:d) {
  tau_mean[i, ] <- colMeans(tau[seq(i + (burnin-1)*3, nrow(tau), 3), ])
}

cat("\n=== Fitted Model Parameters ===\n")
cat("Autoregressive coefficient (gamma):", round(gamma_mean, 4), "\n")
cat("State standard deviations (sigma):\n")
cat("  State 1:", round(sigma_mean[1], 4), "\n")
cat("  State 2:", round(sigma_mean[2], 4), "\n")
cat("  State 3:", round(sigma_mean[3], 4), "\n")
cat("  Observation:", round(sigma_mean[4], 4), "\n")
cat("\nTransition matrix (tau):\n")
print(round(tau_mean, 4))

# Generate forecast
n_forecast <- 100  # Forecast 100 time periods ahead
n_sims <- 1000  # Number of simulation paths

cat("\n=== Generating Forecast ===\n")
cat("Simulating", n_sims, "paths for", n_forecast, "periods ahead...\n")

# Storage for forecasts
z_forecast <- matrix(0, nrow = n_sims, ncol = n_forecast)
I_forecast <- matrix(0, nrow = n_sims, ncol = n_forecast)
y_forecast <- matrix(0, nrow = n_sims, ncol = n_forecast)

# Get final state from posterior
z_final <- mean(z[burnin:iterations, n + 1])
I_final_probs <- table(I[burnin:iterations, n + 1]) / (iterations - burnin + 1)
I_final <- as.numeric(names(I_final_probs)[which.max(I_final_probs)])

# Simulate future paths
set.seed(2026)
for (sim in 1:n_sims) {
  z_current <- z_final
  I_current <- I_final
  
  for (t in 1:n_forecast) {
    # Draw next state
    I_next <- mult_helper(tau_mean[I_current, ])
    I_forecast[sim, t] <- I_next
    
    # Draw next latent value
    z_next <- rnorm(1, gamma_mean * z_current, sigma_mean[I_next])
    z_forecast[sim, t] <- z_next
    
    # Draw observation
    y_next <- rnorm(1, z_next, sigma_mean[4])
    y_forecast[sim, t] <- y_next
    
    # Update for next iteration
    z_current <- z_next
    I_current <- I_next
  }
}

# Compute forecast statistics
y_forecast_mean <- colMeans(y_forecast)
y_forecast_lower <- apply(y_forecast, 2, quantile, 0.025)
y_forecast_upper <- apply(y_forecast, 2, quantile, 0.975)
z_forecast_mean <- colMeans(z_forecast)

# Determine AGI emergence
# AGI emerges when the latent variable z crosses a positive threshold
# and stabilizes in state 3 (highest variance state)
agi_threshold <- 20  # Threshold for AGI emergence

# Find when each simulation path crosses threshold
agi_times <- apply(z_forecast, 1, function(path) {
  cross <- which(path > agi_threshold)
  if (length(cross) > 0) return(cross[1]) else return(NA)
})

# Remove NA values (paths that never cross)
agi_times_valid <- agi_times[!is.na(agi_times)]
prob_agi <- length(agi_times_valid) / n_sims

cat("\n=== AGI EMERGENCE FORECAST ===\n")
cat("Analysis based on", n, "historical time periods\n")
cat("Forecasting", n_forecast, "periods ahead\n\n")

if (prob_agi > 0) {
  cat("Probability of AGI emergence in next", n_forecast, "periods:", 
      round(prob_agi * 100, 1), "%\n")
  cat("\nExpected time to AGI (conditional on emergence):\n")
  cat("  Median:", round(median(agi_times_valid), 1), "periods from now\n")
  cat("  Mean:", round(mean(agi_times_valid), 1), "periods from now\n")
  cat("  25th percentile:", round(quantile(agi_times_valid, 0.25), 1), "periods\n")
  cat("  75th percentile:", round(quantile(agi_times_valid, 0.75), 1), "periods\n")
  
  # Assuming each period is approximately 1 year
  current_year <- 2026
  median_agi_year <- current_year + median(agi_times_valid)
  mean_agi_year <- current_year + mean(agi_times_valid)
  
  cat("\nInterpretation (assuming 1 period ≈ 1 year):\n")
  cat("  Most likely AGI emergence: ~", round(median_agi_year), "\n")
  cat("  Expected emergence year: ~", round(mean_agi_year), "\n")
  cat("  95% confidence interval: ", 
      round(current_year + quantile(agi_times_valid, 0.025)), "-",
      round(current_year + quantile(agi_times_valid, 0.975)), "\n")
} else {
  cat("AGI emergence not predicted within", n_forecast, "periods\n")
  cat("Consider extending forecast horizon or revising threshold\n")
}

# Create forecast visualization
cat("\nGenerating forecast visualization...\n")

forecast_df <- data.frame(
  time = (n + 1):(n + n_forecast),
  mean = y_forecast_mean,
  lower = y_forecast_lower,
  upper = y_forecast_upper,
  type = "Forecast"
)

historical_df <- data.frame(
  time = 1:n,
  mean = y[-1],  # Remove the prepended 0
  lower = y[-1],
  upper = y[-1],
  type = "Historical"
)

combined_df <- rbind(historical_df, forecast_df)

p <- ggplot(combined_df, aes(x = time, y = mean, color = type)) +
  geom_line(size = 1) +
  geom_ribbon(data = forecast_df, aes(ymin = lower, ymax = upper), 
              alpha = 0.2, color = NA, fill = "#FF8C00") +
  geom_hline(yintercept = agi_threshold, linetype = "dashed", 
             color = "red", size = 1) +
  annotate("text", x = n + n_forecast * 0.8, y = agi_threshold + 2, 
           label = "AGI Threshold", color = "red", size = 4) +
  labs(
    title = "AGI Emergence Forecast",
    subtitle = paste("Based on hierarchical state-space model with", iterations, "MCMC iterations"),
    x = "Time Period",
    y = "Capability Index",
    color = "Data Type"
  ) +
  scale_color_manual(values = c("Historical" = "#000080", 
                                 "Forecast" = "#FF8C00")) +
  theme_minimal() +
  theme(legend.position = "bottom")

ggsave("figures/agi_forecast.png", p, width = 12, height = 6, dpi = 300)
cat("Saved forecast plot to figures/agi_forecast.png\n")

# State distribution over time
state_probs <- data.frame(
  time = (n + 1):(n + n_forecast),
  state_1 = apply(I_forecast, 2, function(x) sum(x == 1) / n_sims),
  state_2 = apply(I_forecast, 2, function(x) sum(x == 2) / n_sims),
  state_3 = apply(I_forecast, 2, function(x) sum(x == 3) / n_sims)
)

library(reshape2)
state_probs_long <- melt(state_probs, id.vars = "time", 
                         variable.name = "state", value.name = "probability")

p2 <- ggplot(state_probs_long, aes(x = time, y = probability, fill = state)) +
  geom_area(alpha = 0.7) +
  labs(
    title = "Predicted State Distribution Over Time",
    subtitle = "Probability of being in each state",
    x = "Time Period",
    y = "Probability",
    fill = "State"
  ) +
  scale_fill_manual(
    values = c("state_1" = "#8B4513",
               "state_2" = "#FF8C00",
               "state_3" = "#800080"),
    labels = c("State 1 (Low)", "State 2 (Medium)", "State 3 (High)")
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

ggsave("figures/agi_state_forecast.png", p2, width = 12, height = 6, dpi = 300)
cat("Saved state distribution plot to figures/agi_state_forecast.png\n")

cat("\n=== Forecast Complete ===\n")
