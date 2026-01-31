# Preamble
# OPTIMIZED VERSION - See PERFORMANCE_AUDIT.md for details on improvements
library(MCMCpack)
library(tibble)
library(ggplot2)
library(pilot)
library(progress)
set.seed(221)
y <- read.csv("data/obs.csv")[, 'x']
n <- length(y)
y <- c(0, y)
iterations <- 2000
B <- 200
d <- 3
I_0 <- 1
z_0 <- 0

# OPTIMIZATION: Remove y_matrix - we'll use vectorized operations instead
# y_matrix <- t(matrix(rep(y, iterations), nrow = length(y)))  # REMOVED

# Initialization
mult_helper <- function(p) {
  sample <- rmultinom(1, 1, p)
  return(which(sample == max(sample)))
}

# OPTIMIZATION: Preallocate all storage arrays instead of growing them
gamma <- numeric(B)
gamma[1] <- 0
sigma_squared <- matrix(0, nrow = B, ncol = d + 1)
sigma_squared[1, ] <- c(1, 6, 15, 2)
tau <- array(1 / d, dim = c(d, d, B))

# OPTIMIZATION: Precompute indices
time_idx <- 2:(n + 1)
time_idx_prev <- 1:n

# Progress bar
pb <- progress::progress_bar$new(
  format = "[:bar] :percent :elapsedfull", 
  total = B, 
  clear = FALSE, 
  width = 60
)

# Run Monte Carlo EM
for (l in 2:B) {
  gamma_EM <- gamma[l - 1]
  tau_EM <- tau[, , l - 1]
  sigma_squared_EM <- sigma_squared[l - 1, ]
  
  # Draw I and z
  I <- matrix(0L, nrow = iterations, ncol = n + 1)
  I[, 1] <- I_0
  z <- matrix(0, nrow = iterations, ncol = n + 1)
  z[, 1] <- z_0
  
  # Initialize first chain
  for (t in 2:(n + 1)) {
    I[1, t] <- mult_helper(tau_EM[I[1, t - 1], ])
    z[1, t] <- rnorm(1, gamma_EM * z[1, t - 1], sqrt(sigma_squared_EM[I[1, t]]))
  }
  
  # OPTIMIZATION: Precompute sqrt of sigma_squared
  sqrt_sigma_EM <- sqrt(sigma_squared_EM[1:d])
  inv_sigma_EM <- 1 / sigma_squared_EM
  
  for (k in 2:iterations) {
    I_EM <- I[k - 1, ]
    z_EM <- z[k - 1, ]
    
    # Draw new I and z
    for (t in 2:(n + 1)) { 
      # OPTIMIZATION: Precompute residual
      residual <- z_EM[t] - gamma_EM * z_EM[t - 1]
      
      # OPTIMIZATION: Vectorized probability computation
      if (t + 1 > n + 1) {
        tau_forward <- rep(1, d)
      } else {
        tau_forward <- tau_EM[, I_EM[t + 1]]
      }
      
      p <- tau_EM[I_EM[t - 1], ] * tau_forward / sqrt_sigma_EM * 
           dnorm(residual / sqrt_sigma_EM)
      
      I_EM[t] <- mult_helper(p / sum(p))
      
      if (t + 1 > n + 1) {
        s <- (inv_sigma_EM[I_EM[t]] + inv_sigma_EM[d + 1])^(-1)
        u <- (gamma_EM * z_EM[t - 1] * inv_sigma_EM[I_EM[t]] + 
                y[t] * inv_sigma_EM[d + 1]) * s
      } else {
        s <- (inv_sigma_EM[I_EM[t]] + gamma_EM^2 * inv_sigma_EM[I_EM[t + 1]] + 
                inv_sigma_EM[d + 1])^(-1)
        u <- (gamma_EM * z_EM[t - 1] * inv_sigma_EM[I_EM[t]] + 
                gamma_EM * z_EM[t + 1] * inv_sigma_EM[I_EM[t + 1]] + 
                y[t] * inv_sigma_EM[d + 1]) * s
      }
      z_EM[t] <- rnorm(1, u, sqrt(s))
    }
    I[k, ] <- I_EM
    z[k, ] <- z_EM
  }
  
  # Update tau
  # OPTIMIZATION: Use table() instead of nested loops
  transition_counts <- table(
    factor(as.vector(I[, time_idx_prev]), levels = 1:d),
    factor(as.vector(I[, time_idx]), levels = 1:d)
  )
  tau_EM <- transition_counts / rowSums(transition_counts)
  
  # OPTIMIZATION: Precompute values used in inner loop
  I_time <- I[, time_idx]
  z_time <- z[, time_idx]
  z_time_prev <- z[, time_idx_prev]
  y_time <- y[time_idx]
  
  # Iteratively update sigma_squared and gamma
  for (m in 1:B) {
    # OPTIMIZATION: Fully vectorized sigma_vector computation
    # This replaces the O(iterations * n) nested loop with O(1) vectorized operation
    sigma_vector <- matrix(sigma_squared_EM[I_time], nrow = iterations)
    
    # Update sigma
    # OPTIMIZATION: Vectorized computation for each state
    z_residuals <- (z_time - gamma_EM * z_time_prev)^2
    for (j in 1:d) {
      state_mask <- (I_time == j)
      sigma_squared_EM[j] <- sum(state_mask * z_residuals) / sum(state_mask)
    }
    sigma_squared_EM <- c(sort(sigma_squared_EM[1:d]), sigma_squared_EM[d + 1])
    
    # OPTIMIZATION: Vectorized observation noise update (no y_matrix needed)
    sigma_squared_EM[d + 1] <- sum((z_time - matrix(y_time, nrow = iterations, 
                                                     ncol = n, byrow = TRUE))^2) / 
                               (iterations * n)
    
    # Update gamma
    # OPTIMIZATION: Already vectorized, just use precomputed values
    gamma_EM <- sum(z_time * z_time_prev / sigma_vector) / 
                sum(z_time_prev^2 / sigma_vector)
  }
  
  # Save values (no rbind/c needed - direct assignment)
  gamma[l] <- gamma_EM
  sigma_squared[l, ] <- sigma_squared_EM
  tau[, , l] <- tau_EM
  
  # Update progress bar
  pb$tick()
}

# Output MLE
tau[, , B]
gamma[B]
sqrt(sigma_squared[B, ])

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
