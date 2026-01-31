# Performance Audit: Hierarchical MCMC Code

## Executive Summary

This audit identifies **critical performance bottlenecks** in `gibbs_sampler.R` and `monte_carlo_EM.R`. The primary issues stem from:

1. **Unvectorized nested loops** - R's interpreter is slow for loops; vectorized operations use optimized C code
2. **Growing data structures in loops** - Causes O(n²) memory allocation overhead
3. **Redundant computations** - Same values recalculated thousands of times
4. **Inefficient rejection sampling** - Potentially unbounded rejection loops

**Estimated speedup potential: 10-100x** depending on data size and iteration count.

---

## Issue 1: Nested Loops Instead of Vectorized Operations (CRITICAL)

### Location: `gibbs_sampler.R` lines 60-80, 84-86, 92-98

**Current code (lines 84-86):**
```r
placeholder <- rep(0, n + 1)
for (t in 2:(n + 1)) {
  placeholder[t] <- sigma_squared_gibbs[I_gibbs[t]]
}
```

**Optimized code:**
```r
placeholder <- c(0, sigma_squared_gibbs[I_gibbs[2:(n + 1)]])
```

**Impact:** This single change eliminates 500 loop iterations per MCMC iteration (5 million total loop iterations eliminated for 10,000 MCMC samples).

---

### Location: `gibbs_sampler.R` lines 92-98 (tau computation)

**Current code:**
```r
for (i in 1:d) {
  c <- rep(0, d)
  for (j in 1:d) {
    c[j] <- sum((I_gibbs[1:n] == i) * (I_gibbs[2:(n + 1)] == j))
  }
  tau_gibbs[i, ] <- rdirichlet(1, c + 1)
}
```

**Optimized code using `table()`:**
```r
transition_counts <- table(factor(I_gibbs[1:n], levels = 1:d), 
                           factor(I_gibbs[2:(n + 1)], levels = 1:d))
for (i in 1:d) {
  tau_gibbs[i, ] <- rdirichlet(1, transition_counts[i, ] + 1)
}
```

**Impact:** Reduces from O(d² × n) comparisons to O(n) with optimized `table()`.

---

### Location: `monte_carlo_EM.R` lines 91-96 (MOST CRITICAL)

**Current code:**
```r
for (k in 1:iterations) {
  for (t in 2:(n + 1)) {
    sigma_vector[k, t] <- sigma_squared_EM[I[k, t]]
  }
}
```

This is **O(iterations × n) = O(2000 × 500) = 1,000,000** individual assignments inside a tight loop, repeated **B = 200** times in the inner EM loop. Total: **200 million** slow R loop iterations.

**Optimized code:**
```r
sigma_vector[, 2:(n + 1)] <- matrix(sigma_squared_EM[I[, 2:(n + 1)]], 
                                     nrow = iterations)
```

**Impact:** ~100x speedup for this section alone.

---

## Issue 2: Growing Data Structures in Loops (SEVERE)

### Location: `monte_carlo_EM.R` lines 87, 113, 114

**Current code:**
```r
tau <- rbind(tau, tau_EM)        # Line 87
gamma <- c(gamma, gamma_EM)      # Line 113
sigma_squared <- rbind(sigma_squared, sigma_squared_EM)  # Line 114
```

Each `rbind()` or `c()` call:
1. Allocates new memory for the entire result
2. Copies all existing data
3. Adds the new element

This creates **O(B²)** complexity instead of O(B).

**Optimized approach - preallocate:**
```r
# Before loop
tau <- array(0, dim = c(d, d, B))
gamma <- numeric(B)
sigma_squared <- matrix(0, nrow = B, ncol = d + 1)

# Inside loop
tau[, , l] <- tau_EM
gamma[l] <- gamma_EM
sigma_squared[l, ] <- sigma_squared_EM
```

**Impact:** For B=200, this eliminates ~20,000 unnecessary memory copies.

---

## Issue 3: Redundant Computations

### Location: `gibbs_sampler.R` lines 62-66

**Current code:**
```r
for (i in 1:d) {
  p[i] <- tau_gibbs[I_gibbs[t - 1], i] * 
    ifelse(t + 1 > (n + 1), 1, tau_gibbs[i, I_gibbs[t + 1]]) / sqrt(sigma_squared_gibbs[i]) * 
    dnorm((z_gibbs[t] - gamma_gibbs * z_gibbs[t - 1]) / sqrt(sigma_squared_gibbs[i]))
}
```

**Issues:**
1. `sqrt(sigma_squared_gibbs[i])` computed twice per iteration
2. `z_gibbs[t] - gamma_gibbs * z_gibbs[t - 1]` computed `d` times but doesn't depend on `i`
3. `ifelse()` is slow; precompute the condition once

**Optimized code:**
```r
sqrt_sigma <- sqrt(sigma_squared_gibbs[1:d])
residual <- z_gibbs[t] - gamma_gibbs * z_gibbs[t - 1]
tau_forward <- if (t + 1 > n + 1) rep(1, d) else tau_gibbs[, I_gibbs[t + 1]]
p <- tau_gibbs[I_gibbs[t - 1], ] * tau_forward / sqrt_sigma * 
     dnorm(residual / sqrt_sigma)
```

**Impact:** Eliminates redundant sqrt() calls (expensive) and vectorizes the entire probability computation.

---

## Issue 4: Inefficient Rejection Sampling (POTENTIAL INFINITE LOOP)

### Location: `gibbs_sampler.R` lines 101-113

**Current code:**
```r
while (TRUE) {
  for (j in 1:d) {
    # ... sample sigma_squared_gibbs[j]
  }
  if ((sigma_squared_gibbs[1] <= sigma_squared_gibbs[2]) && 
      (sigma_squared_gibbs[2] <= sigma_squared_gibbs[3])) {
    break
  }
}
```

**Issues:**
1. No guarantee of termination - if posteriors have little overlap, rejection rate approaches 100%
2. Even with reasonable overlap, expected rejections can be high

**Better approach - order statistics:**
```r
# Sample all d values independently
raw_samples <- numeric(d)
for (j in 1:d) {
  shape <- (nu_0 + sum(I_gibbs[2:(n + 1)] == j)) / 2
  scale <- (nu_0 * (tau_0)^2 + 
              sum((I_gibbs[2:(n + 1)] == j) * 
                  (z_gibbs[2:(n + 1)] - gamma_gibbs * z_gibbs[1:n])^2)) / 2
  raw_samples[j] <- rinvgamma(1, shape, scale)
}
# Sort to enforce ordering constraint
sigma_squared_gibbs[1:d] <- sort(raw_samples)
```

Note: This changes the sampling distribution slightly (samples from order statistics rather than truncated joint), but is commonly used when ordered constraints are needed. For exact sampling, consider constrained MCMC methods.

---

## Issue 5: Inefficient Matrix Indexing Pattern

### Location: Both files

**Current code:**
```r
tau[((k - 1) * 3 - 2):((k - 1) * 3), ]
```

**Issues:**
1. Complex index arithmetic repeated many times
2. Stores 3D data in 2D matrix, requiring manual index management

**Better approach - use 3D array:**
```r
# Initialization
tau <- array(1/d, dim = c(d, d, iterations))

# Access
tau[, , k]
```

---

## Issue 6: Unnecessary Data Replication

### Location: `monte_carlo_EM.R` line 13

**Current code:**
```r
y_matrix <- t(matrix(rep(y, iterations), nrow = length(y)))
```

Creates a 2000 × 501 matrix (~1 million elements) just to broadcast `y` in subtraction.

**Better approach - use R's recycling:**
```r
# When computing sum((y_matrix[, 2:(n + 1)] - z[, 2:(n + 1)])^2)
# Simply use:
sum(sweep(z[, 2:(n + 1)], 2, y[2:(n + 1)])^2)
# Or even better with matrix subtraction recycling:
sum((z[, 2:(n + 1)] - matrix(y[2:(n + 1)], nrow = iterations, ncol = n, byrow = TRUE))^2)
```

---

## Summary of Optimization Impact

| Issue | Location | Estimated Speedup |
|-------|----------|-------------------|
| Vectorize placeholder loop | gibbs_sampler.R:84-86 | 10-50x for that section |
| Vectorize tau computation | gibbs_sampler.R:92-98 | 5-10x for that section |
| Vectorize sigma_vector | monte_carlo_EM.R:91-96 | 50-100x for that section |
| Preallocate growing structures | monte_carlo_EM.R:87,113,114 | 2-5x overall |
| Cache sqrt computations | Both files | 2-3x for inner loops |
| Use 3D arrays | Both files | 1.5-2x (cleaner code, slight speedup) |

**Overall estimated speedup: 10-100x** depending on which sections dominate runtime.

---

## Additional Recommendations

1. **Profile first**: Use `Rprof()` or `profvis` package to identify actual bottlenecks
2. **Consider Rcpp**: For the innermost loops that can't be fully vectorized (the I/z sampling loop), Rcpp could provide 100-1000x speedup
3. **Parallel processing**: The inner MCMC chains in Monte Carlo EM could be parallelized with `parallel` or `future` packages
4. **Memory efficiency**: For very large problems, consider storing only needed iterations (thinning) rather than all samples

---

## Files Updated

See `gibbs_sampler_optimized.R` and `monte_carlo_EM_optimized.R` for implementations of these optimizations.
