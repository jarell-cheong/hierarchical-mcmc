//! Monte Carlo EM Algorithm for Hierarchical Model
//!
//! Implements a Monte Carlo EM algorithm to compute maximum likelihood
//! estimates for the parameters of a three-level state-space hierarchical model.

use crate::distributions::{dnorm, sample_multinomial};
use indicatif::{ProgressBar, ProgressStyle};
use rand::Rng;
use rand_distr::{Distribution, Normal};

/// Configuration for Monte Carlo EM
#[derive(Clone, Debug)]
pub struct MCEMConfig {
    /// Number of Monte Carlo samples per E-step
    pub iterations: usize,
    /// Number of EM iterations
    pub em_iterations: usize,
    /// Number of hidden states (d)
    pub d: usize,
    /// Initial state
    pub i_0: usize,
    /// Initial latent value
    pub z_0: f64,
}

impl Default for MCEMConfig {
    fn default() -> Self {
        Self {
            iterations: 2000,
            em_iterations: 200,
            d: 3,
            i_0: 1,
            z_0: 0.0,
        }
    }
}

/// Results from Monte Carlo EM
#[derive(Clone, Debug)]
pub struct MCEMResults {
    /// Transition matrix MLE
    pub tau_mle: Vec<Vec<f64>>,
    /// Gamma MLE
    pub gamma_mle: f64,
    /// Sigma squared MLE
    pub sigma_squared_mle: Vec<f64>,
    /// Gamma trace over iterations
    pub gamma_trace: Vec<f64>,
    /// Sigma squared trace over iterations
    pub sigma_squared_trace: Vec<Vec<f64>>,
    /// Tau trace over iterations
    pub tau_trace: Vec<Vec<Vec<f64>>>,
}

/// Monte Carlo EM Algorithm
pub struct MCEM {
    config: MCEMConfig,
}

impl MCEM {
    pub fn new(config: MCEMConfig) -> Self {
        Self { config }
    }

    /// Run the Monte Carlo EM algorithm
    pub fn run<R: Rng>(&self, rng: &mut R, y: &[f64], show_progress: bool) -> MCEMResults {
        let n = y.len() - 1;
        let d = self.config.d;
        let iterations = self.config.iterations;
        let em_iterations = self.config.em_iterations;

        // Create y_matrix: iterations x (n+1)
        let y_matrix: Vec<Vec<f64>> = vec![y.to_vec(); iterations];

        // Initialize parameters
        let mut gamma_trace = vec![0.0];
        let mut sigma_squared_trace = vec![vec![1.0, 6.0, 15.0, 2.0]];
        let mut tau_trace: Vec<Vec<Vec<f64>>> = vec![vec![vec![1.0 / d as f64; d]; d]];

        // Progress bar
        let pb = if show_progress {
            let pb = ProgressBar::new((em_iterations - 1) as u64);
            pb.set_style(
                ProgressStyle::default_bar()
                    .template("[{bar:40}] {percent}% {elapsed_precise}")
                    .unwrap()
                    .progress_chars("=> "),
            );
            Some(pb)
        } else {
            None
        };

        // Main EM loop
        for l in 1..em_iterations {
            let gamma_em = gamma_trace[l - 1];
            let tau_em = tau_trace[l - 1].clone();
            let sigma_squared_em = sigma_squared_trace[l - 1].clone();

            // E-step: Draw I and z using Gibbs sampling
            let mut i_samples: Vec<Vec<usize>> = Vec::with_capacity(iterations);
            let mut z_samples: Vec<Vec<f64>> = Vec::with_capacity(iterations);

            // Initialize first sample
            let mut i_current = vec![0usize; n + 1];
            i_current[0] = self.config.i_0;
            let mut z_current = vec![0.0; n + 1];
            z_current[0] = self.config.z_0;

            // Forward sampling for initialization
            for t in 1..=n {
                let probs = tau_em[i_current[t - 1] - 1].clone();
                i_current[t] = sample_multinomial(rng, &probs);

                let sigma_val: f64 = sigma_squared_em[i_current[t] - 1];
                let normal = Normal::new(
                    gamma_em * z_current[t - 1],
                    sigma_val.sqrt(),
                )
                .unwrap();
                z_current[t] = normal.sample(rng);
            }

            i_samples.push(i_current.clone());
            z_samples.push(z_current.clone());

            // Gibbs sampling for remaining iterations
            for _ in 1..iterations {
                // Draw new I and z
                for t in 1..=n {
                    // Draw I[t]
                    let mut p = vec![0.0; d];
                    for i in 0..d {
                        let tau_prev = tau_em[i_current[t - 1] - 1][i];
                        let tau_next = if t + 1 > n {
                            1.0
                        } else {
                            tau_em[i][i_current[t + 1] - 1]
                        };
                        let sigma_i: f64 = sigma_squared_em[i];
                        let residual =
                            (z_current[t] - gamma_em * z_current[t - 1]) / sigma_i.sqrt();

                        p[i] = tau_prev * tau_next / sigma_i.sqrt() * dnorm(residual);
                    }
                    i_current[t] = sample_multinomial(rng, &p);

                    // Draw z[t]
                    let (s, u) = if t + 1 > n {
                        let s = 1.0
                            / (1.0 / sigma_squared_em[i_current[t] - 1]
                                + 1.0 / sigma_squared_em[d]);
                        let u = (gamma_em * z_current[t - 1] / sigma_squared_em[i_current[t] - 1]
                            + y[t] / sigma_squared_em[d])
                            * s;
                        (s, u)
                    } else {
                        let s = 1.0
                            / (1.0 / sigma_squared_em[i_current[t] - 1]
                                + gamma_em.powi(2) / sigma_squared_em[i_current[t + 1] - 1]
                                + 1.0 / sigma_squared_em[d]);
                        let u = (gamma_em * z_current[t - 1] / sigma_squared_em[i_current[t] - 1]
                            + gamma_em * z_current[t + 1]
                                / sigma_squared_em[i_current[t + 1] - 1]
                            + y[t] / sigma_squared_em[d])
                            * s;
                        (s, u)
                    };

                    let normal = Normal::new(u, s.sqrt()).unwrap();
                    z_current[t] = normal.sample(rng);
                }

                i_samples.push(i_current.clone());
                z_samples.push(z_current.clone());
            }

            // M-step: Update parameters

            // Update tau
            let mut tau_counter = vec![vec![0.0; d]; d];
            for i in 0..d {
                for j in 0..d {
                    for k in 0..iterations {
                        for t in 0..n {
                            if i_samples[k][t] == i + 1 && i_samples[k][t + 1] == j + 1 {
                                tau_counter[i][j] += 1.0;
                            }
                        }
                    }
                }
            }

            // Normalize rows
            let mut tau_new = tau_counter.clone();
            for i in 0..d {
                let row_sum: f64 = tau_new[i].iter().sum();
                if row_sum > 0.0 {
                    for j in 0..d {
                        tau_new[i][j] /= row_sum;
                    }
                }
            }
            tau_trace.push(tau_new.clone());

            // Iteratively update sigma_squared and gamma
            let mut sigma_squared_new = sigma_squared_em.clone();
            let mut gamma_new = gamma_em;

            for _ in 0..em_iterations {
                // Build sigma_vector for each sample
                let sigma_vector: Vec<Vec<f64>> = (0..iterations)
                    .map(|k| {
                        (0..=n)
                            .map(|t| {
                                if t == 0 {
                                    0.0
                                } else {
                                    sigma_squared_new[i_samples[k][t] - 1]
                                }
                            })
                            .collect()
                    })
                    .collect();

                // Update sigma
                for j in 0..d {
                    let mut numerator = 0.0;
                    let mut denominator = 0.0;

                    for k in 0..iterations {
                        for t in 1..=n {
                            if i_samples[k][t] == j + 1 {
                                let residual =
                                    z_samples[k][t] - gamma_new * z_samples[k][t - 1];
                                numerator += residual.powi(2);
                                denominator += 1.0;
                            }
                        }
                    }

                    if denominator > 0.0 {
                        sigma_squared_new[j] = numerator / denominator;
                    }
                }

                // Sort sigma_squared to maintain ordering constraint
                let mut sigmas_to_sort: Vec<f64> =
                    sigma_squared_new.iter().take(d).cloned().collect();
                sigmas_to_sort.sort_by(|a, b| a.partial_cmp(b).unwrap());
                for (j, &s) in sigmas_to_sort.iter().enumerate() {
                    sigma_squared_new[j] = s;
                }

                // Update sigma_squared[d] (observation noise)
                let mut sum_sq = 0.0;
                for k in 0..iterations {
                    for t in 1..=n {
                        sum_sq += (y_matrix[k][t] - z_samples[k][t]).powi(2);
                    }
                }
                sigma_squared_new[d] = sum_sq / (iterations * n) as f64;

                // Update gamma
                let mut numerator = 0.0;
                let mut denominator = 0.0;

                for k in 0..iterations {
                    for t in 1..=n {
                        if sigma_vector[k][t] > 0.0 {
                            numerator +=
                                z_samples[k][t] * z_samples[k][t - 1] / sigma_vector[k][t];
                            denominator += z_samples[k][t - 1].powi(2) / sigma_vector[k][t];
                        }
                    }
                }

                if denominator > 0.0 {
                    gamma_new = (numerator / denominator).clamp(-0.999, 0.999);
                }
            }

            gamma_trace.push(gamma_new);
            sigma_squared_trace.push(sigma_squared_new);

            if let Some(ref pb) = pb {
                pb.inc(1);
            }
        }

        if let Some(pb) = pb {
            pb.finish_with_message("done");
        }

        // Extract final MLEs
        let tau_mle = tau_trace.last().unwrap().clone();
        let gamma_mle = *gamma_trace.last().unwrap();
        let sigma_squared_mle = sigma_squared_trace.last().unwrap().clone();

        MCEMResults {
            tau_mle,
            gamma_mle,
            sigma_squared_mle,
            gamma_trace,
            sigma_squared_trace,
            tau_trace,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_mcem_runs() {
        let mut rng = ChaCha8Rng::seed_from_u64(221);
        let config = MCEMConfig {
            iterations: 100,
            em_iterations: 10,
            ..Default::default()
        };
        let mcem = MCEM::new(config);

        // Create simple test data
        let y: Vec<f64> = (0..50).map(|i| (i as f64).sin()).collect();
        let mut y_with_zero = vec![0.0];
        y_with_zero.extend(y);

        let results = mcem.run(&mut rng, &y_with_zero, false);

        assert_eq!(results.gamma_trace.len(), 10);
        assert!(results.gamma_mle >= -1.0 && results.gamma_mle <= 1.0);
    }
}
