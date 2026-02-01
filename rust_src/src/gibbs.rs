//! Gibbs Sampler for Hierarchical Model
//!
//! Implements a Gibbs sampler to sample from the posterior distribution
//! of a three-level state-space hierarchical model.

use crate::distributions::{dnorm, sample_multinomial, Dirichlet, InverseGamma, TruncatedNormal};
use indicatif::{ProgressBar, ProgressStyle};
use rand::Rng;
use rand_distr::{Distribution, Normal};

/// Configuration for the Gibbs sampler
#[derive(Clone, Debug)]
pub struct GibbsConfig {
    /// Number of MCMC iterations
    pub iterations: usize,
    /// Number of hidden states (d)
    pub d: usize,
    /// Initial state
    pub i_0: usize,
    /// Initial latent value
    pub z_0: f64,
    /// Prior degrees of freedom for sigma^2
    pub nu_0: f64,
    /// Prior scale for sigma^2
    pub tau_0: f64,
}

impl Default for GibbsConfig {
    fn default() -> Self {
        Self {
            iterations: 10000,
            d: 3,
            i_0: 1,
            z_0: 0.0,
            nu_0: 4.0,
            tau_0: 2.0,
        }
    }
}

/// Results from the Gibbs sampler
#[derive(Clone, Debug)]
pub struct GibbsResults {
    /// State sequence samples: iterations x (n+1)
    pub i_samples: Vec<Vec<usize>>,
    /// Latent variable samples: iterations x (n+1)
    pub z_samples: Vec<Vec<f64>>,
    /// Transition matrix samples: iterations x d x d
    pub tau_samples: Vec<Vec<Vec<f64>>>,
    /// Gamma samples: iterations
    pub gamma_samples: Vec<f64>,
    /// Sigma squared samples: iterations x (d+1)
    pub sigma_squared_samples: Vec<Vec<f64>>,
}

impl GibbsResults {
    /// Compute posterior mean of gamma
    pub fn gamma_mean(&self) -> f64 {
        self.gamma_samples.iter().sum::<f64>() / self.gamma_samples.len() as f64
    }

    /// Compute posterior standard deviation of gamma
    pub fn gamma_std(&self) -> f64 {
        let mean = self.gamma_mean();
        let var = self
            .gamma_samples
            .iter()
            .map(|&g| (g - mean).powi(2))
            .sum::<f64>()
            / (self.gamma_samples.len() - 1) as f64;
        var.sqrt()
    }

    /// Compute posterior means of sigma (as standard deviations)
    pub fn sigma_means(&self) -> Vec<f64> {
        let n = self.sigma_squared_samples.len();
        let d_plus_1 = self.sigma_squared_samples[0].len();
        let mut means = vec![0.0; d_plus_1];

        for sample in &self.sigma_squared_samples {
            for (i, &s) in sample.iter().enumerate() {
                means[i] += s.sqrt();
            }
        }

        for m in means.iter_mut() {
            *m /= n as f64;
        }
        means
    }

    /// Compute posterior standard deviations of sigma
    pub fn sigma_stds(&self) -> Vec<f64> {
        let means = self.sigma_means();
        let n = self.sigma_squared_samples.len();
        let d_plus_1 = self.sigma_squared_samples[0].len();
        let mut vars = vec![0.0; d_plus_1];

        for sample in &self.sigma_squared_samples {
            for (i, &s) in sample.iter().enumerate() {
                vars[i] += (s.sqrt() - means[i]).powi(2);
            }
        }

        vars.iter().map(|v| (v / (n - 1) as f64).sqrt()).collect()
    }

    /// Compute posterior mean of transition matrix
    pub fn tau_mean(&self) -> Vec<Vec<f64>> {
        let n = self.tau_samples.len();
        let d = self.tau_samples[0].len();
        let mut means = vec![vec![0.0; d]; d];

        for sample in &self.tau_samples {
            for (i, row) in sample.iter().enumerate() {
                for (j, &val) in row.iter().enumerate() {
                    means[i][j] += val;
                }
            }
        }

        for row in means.iter_mut() {
            for m in row.iter_mut() {
                *m /= n as f64;
            }
        }
        means
    }
}

/// Gibbs Sampler for the hierarchical model
pub struct GibbsSampler {
    config: GibbsConfig,
}

impl GibbsSampler {
    pub fn new(config: GibbsConfig) -> Self {
        Self { config }
    }

    /// Run the Gibbs sampler
    pub fn run<R: Rng>(&self, rng: &mut R, y: &[f64], show_progress: bool) -> GibbsResults {
        let n = y.len() - 1; // y[0] is prepended 0
        let d = self.config.d;
        let iterations = self.config.iterations;

        // Initialize storage
        let mut i_samples: Vec<Vec<usize>> = Vec::with_capacity(iterations);
        let mut z_samples: Vec<Vec<f64>> = Vec::with_capacity(iterations);
        let mut tau_samples: Vec<Vec<Vec<f64>>> = Vec::with_capacity(iterations);
        let mut gamma_samples: Vec<f64> = Vec::with_capacity(iterations);
        let mut sigma_squared_samples: Vec<Vec<f64>> = Vec::with_capacity(iterations);

        // Initialize first iteration
        let mut i_current = vec![0usize; n + 1];
        i_current[0] = self.config.i_0;

        let mut z_current = vec![0.0; n + 1];
        z_current[0] = self.config.z_0;

        let mut tau_current = vec![vec![1.0 / d as f64; d]; d];
        let mut gamma_current = 0.0;
        let mut sigma_squared_current = vec![8.0; d + 1];

        // Initialize I and z for first iteration using forward sampling
        for t in 1..=n {
            let probs: Vec<f64> = tau_current[i_current[t - 1] - 1].clone();
            i_current[t] = sample_multinomial(rng, &probs);

            let sigma_val: f64 = sigma_squared_current[i_current[t] - 1];
            let normal = Normal::new(
                gamma_current * z_current[t - 1],
                sigma_val.sqrt(),
            )
            .unwrap();
            z_current[t] = normal.sample(rng);
        }

        // Store first iteration
        i_samples.push(i_current.clone());
        z_samples.push(z_current.clone());
        tau_samples.push(tau_current.clone());
        gamma_samples.push(gamma_current);
        sigma_squared_samples.push(sigma_squared_current.clone());

        // Progress bar
        let pb = if show_progress {
            let pb = ProgressBar::new(iterations as u64 - 1);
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

        // Main Gibbs sampling loop
        for _ in 1..iterations {
            // Draw I and z
            for t in 1..=n {
                // Draw I[t]
                let mut p = vec![0.0; d];
                for i in 0..d {
                    let tau_prev = tau_current[i_current[t - 1] - 1][i];
                    let tau_next = if t + 1 > n {
                        1.0
                    } else {
                        tau_current[i][i_current[t + 1] - 1]
                    };
                    let sigma_i = sigma_squared_current[i];
                    let residual =
                        (z_current[t] - gamma_current * z_current[t - 1]) / sigma_i.sqrt();

                    p[i] = tau_prev * tau_next / sigma_i.sqrt() * dnorm(residual);
                }
                i_current[t] = sample_multinomial(rng, &p);

                // Draw z[t]
                let (s, u) = if t + 1 > n {
                    // Last time point
                    let s = 1.0
                        / (1.0 / sigma_squared_current[i_current[t] - 1]
                            + 1.0 / sigma_squared_current[d]);
                    let u = (gamma_current * z_current[t - 1]
                        / sigma_squared_current[i_current[t] - 1]
                        + y[t] / sigma_squared_current[d])
                        * s;
                    (s, u)
                } else {
                    let s = 1.0
                        / (1.0 / sigma_squared_current[i_current[t] - 1]
                            + gamma_current.powi(2) / sigma_squared_current[i_current[t + 1] - 1]
                            + 1.0 / sigma_squared_current[d]);
                    let u = (gamma_current * z_current[t - 1]
                        / sigma_squared_current[i_current[t] - 1]
                        + gamma_current * z_current[t + 1]
                            / sigma_squared_current[i_current[t + 1] - 1]
                        + y[t] / sigma_squared_current[d])
                        * s;
                    (s, u)
                };

                let normal = Normal::new(u, s.sqrt()).unwrap();
                z_current[t] = normal.sample(rng);
            }

            // Draw gamma
            let mut placeholder = vec![0.0; n + 1];
            for t in 1..=n {
                placeholder[t] = sigma_squared_current[i_current[t] - 1];
            }

            let o: f64 = (0..n)
                .map(|t| z_current[t].powi(2) / placeholder[t + 1])
                .sum::<f64>()
                .recip();

            let l: f64 = (0..n)
                .map(|t| z_current[t] * z_current[t + 1] / placeholder[t + 1])
                .sum::<f64>()
                * o;

            let truncated_normal = TruncatedNormal::new(l, o.sqrt(), -1.0, 1.0).unwrap();
            gamma_current = truncated_normal.sample(rng);

            // Draw tau
            for i in 0..d {
                let mut c = vec![0.0; d];
                for j in 0..d {
                    for t in 0..n {
                        if i_current[t] == i + 1 && i_current[t + 1] == j + 1 {
                            c[j] += 1.0;
                        }
                    }
                }
                // Add 1 for Dirichlet prior (symmetric with alpha=1)
                let alpha: Vec<f64> = c.iter().map(|&x| x + 1.0).collect();
                let dirichlet = Dirichlet::new(alpha).unwrap();
                tau_current[i] = dirichlet.sample(rng);
            }

            // Draw sigma_squared with ordering constraint
            loop {
                for j in 0..d {
                    let count: f64 = (1..=n).filter(|&t| i_current[t] == j + 1).count() as f64;

                    let sum_sq: f64 = (1..=n)
                        .filter(|&t| i_current[t] == j + 1)
                        .map(|t| (z_current[t] - gamma_current * z_current[t - 1]).powi(2))
                        .sum();

                    let shape = (self.config.nu_0 + count) / 2.0;
                    let scale =
                        (self.config.nu_0 * self.config.tau_0.powi(2) + sum_sq) / 2.0;

                    let inv_gamma = InverseGamma::new(shape, scale).unwrap();
                    sigma_squared_current[j] = inv_gamma.sample(rng);
                }

                // Check ordering constraint: sigma_1 <= sigma_2 <= sigma_3
                if sigma_squared_current[0] <= sigma_squared_current[1]
                    && sigma_squared_current[1] <= sigma_squared_current[2]
                {
                    break;
                }
            }

            // Draw sigma_squared[d] (observation noise)
            let shape = (self.config.nu_0 + n as f64) / 2.0;
            let sum_sq: f64 = (1..=n).map(|t| (y[t] - z_current[t]).powi(2)).sum();
            let scale = (self.config.nu_0 * self.config.tau_0.powi(2) + sum_sq) / 2.0;

            let inv_gamma = InverseGamma::new(shape, scale).unwrap();
            sigma_squared_current[d] = inv_gamma.sample(rng);

            // Store samples
            i_samples.push(i_current.clone());
            z_samples.push(z_current.clone());
            tau_samples.push(tau_current.clone());
            gamma_samples.push(gamma_current);
            sigma_squared_samples.push(sigma_squared_current.clone());

            if let Some(ref pb) = pb {
                pb.inc(1);
            }
        }

        if let Some(pb) = pb {
            pb.finish_with_message("done");
        }

        GibbsResults {
            i_samples,
            z_samples,
            tau_samples,
            gamma_samples,
            sigma_squared_samples,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_gibbs_sampler_runs() {
        let mut rng = ChaCha8Rng::seed_from_u64(221);
        let config = GibbsConfig {
            iterations: 100,
            ..Default::default()
        };
        let sampler = GibbsSampler::new(config);

        // Create simple test data
        let y: Vec<f64> = (0..50).map(|i| (i as f64).sin()).collect();
        let mut y_with_zero = vec![0.0];
        y_with_zero.extend(y);

        let results = sampler.run(&mut rng, &y_with_zero, false);

        assert_eq!(results.gamma_samples.len(), 100);
        assert_eq!(results.sigma_squared_samples.len(), 100);
        assert!(results.gamma_samples.iter().all(|&g| g >= -1.0 && g <= 1.0));
    }
}
