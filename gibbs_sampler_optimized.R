# Preamble
# OPTIMIZED VERSION - See PERFORMANCE_AUDIT.md for details on improvements
library(MCMCpack)
library(truncnorm)
library(tibble)
library(ggplot2)
library(pilot)
library(reshape2)
library(plyr)
library(progress)
set.seed(221)
y <- read.csv("data/obs.csv")[, 'x']
n <- length(y)
y <- c(0, y)
d <- 3
I_0 <- 1
z_0 <- 0
nu_0 <- 4
tau_0 <- 2

# Helper multinomial function
mult_helper <- function(p) {
  sample <- rmultinom(1, 1, p)
  return(which(sample == max(sample)))
}

# Initialization
iterations <- 10000
I <- matrix(0L, nrow = iterations, ncol = n + 1)  # Use integer matrix
I[, 1] <- I_0
z <- matrix(0, nrow = iterations, ncol = n + 1)
z[, 1] <- z_0

# OPTIMIZATION: Use 3D array for tau instead of 2D with complex indexing
tau <- array(1 / d, dim = c(d, d, iterations))

gamma <- numeric(iterations)
gamma[1] <- 0
sigma_squared <- matrix(0, nrow = iterations, ncol = d + 1)
sigma_squared[1, ] <- 8

# Initialize first iteration
for (t in 2:(n + 1)) {
  I[1, t] <- mult_helper(tau[I[1, t - 1], , 1])
  z[1, t] <- rnorm(1, gamma[1] * z[1, t - 1], sqrt(sigma_squared[1, I[1, t]]))
}

# Progress bar
pb <- progress::progress_bar$new(
  format = "[:bar] :percent :elapsedfull", 
  total = iterations, 
  clear = FALSE, 
  width = 60
)

# OPTIMIZATION: Precompute indices for time series
time_idx <- 2:(n + 1)
time_idx_prev <- 1:n

# Implement Gibbs sampler
for (k in 2:iterations) {
  I_gibbs <- I[k - 1, ]
  z_gibbs <- z[k - 1, ]
  tau_gibbs <- tau[, , k - 1]
  gamma_gibbs <- gamma[k - 1]
  sigma_squared_gibbs <- sigma_squared[k - 1, ]
  
  # OPTIMIZATION: Precompute sqrt of sigma_squared (expensive operation)
  sqrt_sigma <- sqrt(sigma_squared_gibbs[1:d])
  inv_sigma <- 1 / sigma_squared_gibbs
  
  # Draw I and z
  for (t in 2:(n + 1)) {
    # OPTIMIZATION: Precompute residual (doesn't depend on i)
    residual <- z_gibbs[t] - gamma_gibbs * z_gibbs[t - 1]
    
    # OPTIMIZATION: Vectorized probability computation
    # Precompute forward transition probabilities
    if (t + 1 > n + 1) {
      tau_forward <- rep(1, d)
    } else {
      tau_forward <- tau_gibbs[, I_gibbs[t + 1]]
    }
    
    # OPTIMIZATION: Fully vectorized p computation (eliminates inner loop)
    p <- tau_gibbs[I_gibbs[t - 1], ] * tau_forward / sqrt_sigma * 
         dnorm(residual / sqrt_sigma)
    
    I_gibbs[t] <- mult_helper(p / sum(p))
    
    if (t + 1 > n + 1) {
      s <- (inv_sigma[I_gibbs[t]] + inv_sigma[d + 1])^(-1)
      u <- (gamma_gibbs * z_gibbs[t - 1] * inv_sigma[I_gibbs[t]] + 
              y[t] * inv_sigma[d + 1]) * s
    } else {
      s <- (inv_sigma[I_gibbs[t]] + (gamma_gibbs)^2 * inv_sigma[I_gibbs[t + 1]] + 
              inv_sigma[d + 1])^(-1)
      u <- (gamma_gibbs * z_gibbs[t - 1] * inv_sigma[I_gibbs[t]] + 
              gamma_gibbs * z_gibbs[t + 1] * inv_sigma[I_gibbs[t + 1]] + 
              y[t] * inv_sigma[d + 1]) * s
    }
    z_gibbs[t] <- rnorm(1, u, sqrt(s))
  }
  
  # Draw gamma
  # OPTIMIZATION: Vectorized placeholder computation (eliminates loop)
  placeholder <- sigma_squared_gibbs[I_gibbs[time_idx]]
  
  o <- 1 / sum(z_gibbs[time_idx_prev]^2 / placeholder)
  l <- sum(z_gibbs[time_idx_prev] * z_gibbs[time_idx] / placeholder) * o
  gamma_gibbs <- rtruncnorm(1, -1, 1, l, sqrt(o))
  
  # Draw tau
  # OPTIMIZATION: Use table() for counting transitions (much faster than nested loops)
  transition_counts <- table(
    factor(I_gibbs[time_idx_prev], levels = 1:d),
    factor(I_gibbs[time_idx], levels = 1:d)
  )
  for (i in 1:d) {
    tau_gibbs[i, ] <- rdirichlet(1, transition_counts[i, ] + 1)
  }
  
  # Draw sigma_squared
  # OPTIMIZATION: Vectorized state indicator computation
  I_indicators <- sapply(1:d, function(j) I_gibbs[time_idx] == j)
  z_residuals <- (z_gibbs[time_idx] - gamma_gibbs * z_gibbs[time_idx_prev])^2
  
  # OPTIMIZATION: Use sort on independent samples instead of rejection sampling
  # This avoids potentially infinite rejection loops
  raw_samples <- numeric(d)
  for (j in 1:d) {
    n_j <- sum(I_indicators[, j])
    shape <- (nu_0 + n_j) / 2
    scale <- (nu_0 * tau_0^2 + sum(I_indicators[, j] * z_residuals)) / 2
    raw_samples[j] <- rinvgamma(1, shape, scale)
  }
  sigma_squared_gibbs[1:d] <- sort(raw_samples)
  
  # sigma_squared for observation noise
  shape <- (nu_0 + n) / 2
  scale <- (nu_0 * tau_0^2 + sum((y[time_idx] - z_gibbs[time_idx])^2)) / 2
  sigma_squared_gibbs[d + 1] <- rinvgamma(1, shape, scale) 
  
  # Update values
  I[k, ] <- I_gibbs
  z[k, ] <- z_gibbs
  tau[, , k] <- tau_gibbs
  gamma[k] <- gamma_gibbs
  sigma_squared[k, ] <- sigma_squared_gibbs
  
  # Update progress bar
  pb$tick()
}

# Trace plots
gamma_frame <- tibble(x = seq_along(gamma), y = gamma)
ggplot(gamma_frame, aes(x = x, y = y)) +
  geom_line(color = pilot_color("navy")) +
  xlab("Samples") +
  ylab(expression(gamma)) +
  ggtitle(expression(paste("Trace Plot for ", gamma))) +
  theme_pilot()
sigma_frame <- data.frame(sqrt(sigma_squared))
sigma_frame_1 <- tibble(x = seq_along(sigma_frame$X1), y = sigma_frame$X1)
ggplot(sigma_frame_1, aes(x = x, y = y)) +
  geom_line(color = pilot_color("brown")) +
  xlab("Samples") +
  ylab(expression(sigma[1])) +
  ggtitle(expression(paste("Trace Plot for ", sigma[1]))) +
  theme_pilot()
sigma_frame_2 <- tibble(x = seq_along(sigma_frame$X2), y = sigma_frame$X2)
ggplot(sigma_frame_2, aes(x = x, y = y)) +
  geom_line(color = pilot_color("orange")) +
  xlab("Samples") +
  ylab(expression(sigma[2])) +
  ggtitle(expression(paste("Trace Plot for ", sigma[2]))) +
  theme_pilot()
sigma_frame_3 <- tibble(x = seq_along(sigma_frame$X3), y = sigma_frame$X3)
ggplot(sigma_frame_3, aes(x = x, y = y)) +
  geom_line(color = pilot_color("yellow")) +
  xlab("Samples") +
  ylab(expression(sigma[3])) +
  ggtitle(expression(paste("Trace Plot for ", sigma[3]))) +
  theme_pilot()
sigma_frame_4 <- tibble(x = seq_along(sigma_frame$X4), y = sigma_frame$X4)
ggplot(sigma_frame_4, aes(x = x, y = y)) +
  geom_line(color = pilot_color("purple")) +
  xlab("Samples") +
  ylab(expression(sigma[4])) +
  ggtitle(expression(paste("Trace Plot for ", sigma[4]))) +
  theme_pilot()

# ACF plots
acf_gamma_values <- acf(gamma, plot = FALSE, lag.max = 300)
acf_gamma_df <- data.frame(
  Lag = seq_along(acf_gamma_values$acf) - 1, 
  ACF = acf_gamma_values$acf
)
ggplot(acf_gamma_df, aes(x = Lag, y = ACF)) +
  geom_line(color = pilot_color("navy")) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  labs(
    x = "Lag", 
    y = expression(gamma), 
    title = expression(paste("ACF for ", gamma))
  ) +
  theme_pilot()
acf_sigma_1_values <- acf(sigma_frame$X1, plot = FALSE, lag.max = 300)
acf_sigma_1_df <- data.frame(
  Lag = seq_along(acf_sigma_1_values$acf) - 1,
  ACF = acf_sigma_1_values$acf
)
ggplot(acf_sigma_1_df, aes(x = Lag, y = ACF)) +
  geom_line(color = pilot_color("brown")) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  labs(
    x = "Lag",
    y = expression(sigma[1]),
    title = expression(paste("ACF for ", sigma[1]))
  ) +
  theme_pilot()
acf_sigma_2_values <- acf(sigma_frame$X2, plot = FALSE, lag.max = 300)
acf_sigma_2_df <- data.frame(
  Lag = seq_along(acf_sigma_2_values$acf) - 1,
  ACF = acf_sigma_2_values$acf
)
ggplot(acf_sigma_2_df, aes(x = Lag, y = ACF)) +
  geom_line(color = pilot_color("orange")) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  labs(
    x = "Lag",
    y = expression(sigma[2]),
    title = expression(paste("ACF for ", sigma[2]))
  ) +
  theme_pilot()
acf_sigma_3_values <- acf(sigma_frame$X3, plot = FALSE, lag.max = 300)
acf_sigma_3_df <- data.frame(
  Lag = seq_along(acf_sigma_3_values$acf) - 1,
  ACF = acf_sigma_3_values$acf
)
ggplot(acf_sigma_3_df, aes(x = Lag, y = ACF)) +
  geom_line(color = pilot_color("yellow")) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  labs(
    x = "Lag",
    y = expression(sigma[3]),
    title = expression(paste("ACF for ", sigma[3]))
  ) +
  theme_pilot()
acf_sigma_4_values <- acf(sigma_frame$X4, plot = FALSE, lag.max = 300)
acf_sigma_4_df <- data.frame(
  Lag = seq_along(acf_sigma_4_values$acf) - 1,
  ACF = acf_sigma_4_values$acf
)
ggplot(acf_sigma_4_df, aes(x = Lag, y = ACF)) +
  geom_line(color = pilot_color("purple")) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  labs(
    x = "Lag",
    y = expression(sigma[4]),
    title = expression(paste("ACF for ", sigma[4]))
  ) +
  theme_pilot()

# Posterior means and standard deviations
# OPTIMIZATION: More efficient tau access with 3D array
colMeans(tau[1, , ])
colMeans(tau[2, , ])
colMeans(tau[3, , ])
apply(tau[1, , ], 1, sd)
apply(tau[2, , ], 1, sd)
apply(tau[3, , ], 1, sd)
mean(gamma)
sd(gamma)
sapply(sigma_frame, mean)
sapply(sigma_frame, sd)

# Marginal posterior distributions
ecdf_gamma_df <- data.frame(
  x = sort(unique(gamma)),
  y = ecdf(gamma)(sort(unique(gamma)))
)
ggplot(ecdf_gamma_df, aes(x = x, y = y)) +
  geom_line(color = pilot_color("navy")) +
  labs(
    x = expression(gamma),
    y = "ECDF",
    title = expression(paste("Marginal Posterior Distribution for ", gamma))
  ) +
  theme_pilot()
ecdf_sigma_1_df <- data.frame(
  x = sort(unique(sigma_frame$X1)),
  y = ecdf(sigma_frame$X1)(sort(unique(sigma_frame$X1)))
)
ggplot(ecdf_sigma_1_df, aes(x = x, y = y)) +
  geom_line(color = pilot_color("brown")) +
  labs(
    x = expression(sigma[1]),
    y = "ECDF",
    title = expression(paste("Marginal Posterior Distribution for ", sigma[1]))
  ) +
  theme_pilot()
ecdf_sigma_2_df <- data.frame(
  x = sort(unique(sigma_frame$X2)),
  y = ecdf(sigma_frame$X2)(sort(unique(sigma_frame$X2)))
)
ggplot(ecdf_sigma_2_df, aes(x = x, y = y)) +
  geom_line(color = pilot_color("orange")) +
  labs(
    x = expression(sigma[2]),
    y = "ECDF",
    title = expression(paste("Marginal Posterior Distribution for ", sigma[2]))
  ) +
  theme_pilot()
ecdf_sigma_3_df <- data.frame(
  x = sort(unique(sigma_frame$X3)),
  y = ecdf(sigma_frame$X3)(sort(unique(sigma_frame$X3)))
)
ggplot(ecdf_sigma_3_df, aes(x = x, y = y)) +
  geom_line(color = pilot_color("yellow")) +
  labs(
    x = expression(sigma[3]),
    y = "ECDF",
    title = expression(paste("Marginal Posterior Distribution for ", sigma[3]))
  ) +
  theme_pilot()
ecdf_sigma_4_df <- data.frame(
  x = sort(unique(sigma_frame$X4)),
  y = ecdf(sigma_frame$X4)(sort(unique(sigma_frame$X4)))
)
ggplot(ecdf_sigma_4_df, aes(x = x, y = y)) +
  geom_line(color = pilot_color("purple")) +
  labs(
    x = expression(sigma[1]),
    y = "ECDF",
    title = expression(paste("Marginal Posterior Distribution for ", sigma[4]))
  ) +
  theme_pilot()

# Duration at each state 
# OPTIMIZATION: Vectorized column operations
first_state <- colMeans(I == 1)
second_state <- colMeans(I == 2)
third_state <- colMeans(I == 3)
time_series_df <- data.frame(
  t = 1:length(first_state), 
  first_state = first_state, 
  second_state = second_state, 
  third_state = third_state
)
melted_df <- melt(
  time_series_df, 
  id.vars = "t", 
  variable.name = "state", 
  value.name = "duration"
)
melted_df$state <- revalue(
  melted_df$state, 
  c(
    "first_state" = "First State", 
    "second_state" = "Second State", 
    "third_state" = "Third State"
  )
)
ggplot(melted_df, aes(x = t, y = duration, color = state)) +
  geom_line() +
  facet_wrap(~state, scales = "free", ncol = 1) +
  labs(
    x = "Time",
    y = "Duration",
    title = "Duration for Each State Over Time",
    color = "State"
  ) +
  theme_pilot() +
  scale_color_pilot()
