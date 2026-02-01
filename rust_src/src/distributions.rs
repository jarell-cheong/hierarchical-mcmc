//! Statistical distributions for MCMC sampling
//!
//! Implements the following distributions:
//! - Inverse Gamma
//! - Dirichlet
//! - Truncated Normal
//! - Multinomial (for state selection)

use rand::Rng;
use rand_distr::{Distribution, Gamma};
use std::f64::consts::PI;

/// Inverse Gamma distribution
///
/// If X ~ Gamma(α, β), then 1/X ~ InverseGamma(α, β)
#[derive(Clone, Debug)]
pub struct InverseGamma {
    shape: f64, // α (alpha)
    scale: f64, // β (beta)
}

impl InverseGamma {
    pub fn new(shape: f64, scale: f64) -> Result<Self, &'static str> {
        if shape <= 0.0 {
            return Err("Shape parameter must be positive");
        }
        if scale <= 0.0 {
            return Err("Scale parameter must be positive");
        }
        Ok(Self { shape, scale })
    }
}

impl Distribution<f64> for InverseGamma {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        // Sample from Gamma(shape, 1/scale) and take reciprocal
        let gamma = Gamma::new(self.shape, 1.0 / self.scale).unwrap();
        1.0 / gamma.sample(rng)
    }
}

/// Dirichlet distribution
///
/// Generates probability vectors that sum to 1
#[derive(Clone, Debug)]
pub struct Dirichlet {
    alpha: Vec<f64>,
}

impl Dirichlet {
    pub fn new(alpha: Vec<f64>) -> Result<Self, &'static str> {
        if alpha.iter().any(|&a| a <= 0.0) {
            return Err("All alpha parameters must be positive");
        }
        Ok(Self { alpha })
    }
}

impl Distribution<Vec<f64>> for Dirichlet {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Vec<f64> {
        // Sample from Gamma(α_i, 1) for each dimension
        let mut samples: Vec<f64> = self
            .alpha
            .iter()
            .map(|&a| {
                let gamma = Gamma::new(a, 1.0).unwrap();
                gamma.sample(rng)
            })
            .collect();

        // Normalize to sum to 1
        let sum: f64 = samples.iter().sum();
        for x in samples.iter_mut() {
            *x /= sum;
        }
        samples
    }
}

/// Truncated Normal distribution
///
/// Normal distribution restricted to interval [lower, upper]
#[derive(Clone, Debug)]
pub struct TruncatedNormal {
    mean: f64,
    std_dev: f64,
    lower: f64,
    upper: f64,
}

impl TruncatedNormal {
    pub fn new(mean: f64, std_dev: f64, lower: f64, upper: f64) -> Result<Self, &'static str> {
        if std_dev <= 0.0 {
            return Err("Standard deviation must be positive");
        }
        if lower >= upper {
            return Err("Lower bound must be less than upper bound");
        }
        Ok(Self {
            mean,
            std_dev,
            lower,
            upper,
        })
    }

    /// Standard normal CDF using error function approximation
    fn phi(x: f64) -> f64 {
        0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2))
    }

    /// Standard normal inverse CDF (quantile function)
    fn phi_inv(p: f64) -> f64 {
        std::f64::consts::SQRT_2 * erf_inv(2.0 * p - 1.0)
    }
}

impl Distribution<f64> for TruncatedNormal {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        // Standardize bounds
        let alpha = (self.lower - self.mean) / self.std_dev;
        let beta = (self.upper - self.mean) / self.std_dev;

        // CDF values at bounds
        let phi_alpha = Self::phi(alpha);
        let phi_beta = Self::phi(beta);

        // Sample uniform and inverse transform
        let u: f64 = rng.gen_range(0.0..1.0);
        let p = phi_alpha + u * (phi_beta - phi_alpha);

        // Transform back
        self.mean + self.std_dev * Self::phi_inv(p.clamp(1e-10, 1.0 - 1e-10))
    }
}

/// Error function implementation
fn erf(x: f64) -> f64 {
    // Approximation from Abramowitz and Stegun
    let a1 = 0.254829592;
    let a2 = -0.284496736;
    let a3 = 1.421413741;
    let a4 = -1.453152027;
    let a5 = 1.061405429;
    let p = 0.3275911;

    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();

    let t = 1.0 / (1.0 + p * x);
    let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-x * x).exp();

    sign * y
}

/// Inverse error function implementation
fn erf_inv(x: f64) -> f64 {
    // Approximation using Newton-Raphson iteration
    let a = 0.147;
    let two_over_pi_a = 2.0 / (PI * a);
    let half_ln_1_minus_x_sq = 0.5 * (1.0 - x * x).ln();

    let tmp = two_over_pi_a + half_ln_1_minus_x_sq;
    let sign = if x < 0.0 { -1.0 } else { 1.0 };

    sign * (((tmp * tmp - half_ln_1_minus_x_sq / a).sqrt() - tmp).sqrt())
}

/// Sample from multinomial with given probabilities and return the selected index (1-based)
pub fn sample_multinomial<R: Rng + ?Sized>(rng: &mut R, probs: &[f64]) -> usize {
    let sum: f64 = probs.iter().sum();
    let normalized: Vec<f64> = probs.iter().map(|p| p / sum).collect();

    let u: f64 = rng.gen();
    let mut cumsum = 0.0;

    for (i, &p) in normalized.iter().enumerate() {
        cumsum += p;
        if u <= cumsum {
            return i + 1; // 1-based index like R
        }
    }

    probs.len() // Return last index if numerical issues
}

/// Standard normal probability density function
pub fn dnorm(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_inverse_gamma() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let ig = InverseGamma::new(3.0, 2.0).unwrap();

        let samples: Vec<f64> = (0..10000).map(|_| ig.sample(&mut rng)).collect();
        let mean: f64 = samples.iter().sum::<f64>() / samples.len() as f64;

        // E[X] = β/(α-1) for α > 1
        let expected_mean = 2.0 / (3.0 - 1.0);
        assert!((mean - expected_mean).abs() < 0.1);
    }

    #[test]
    fn test_dirichlet() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let dir = Dirichlet::new(vec![1.0, 1.0, 1.0]).unwrap();

        let sample = dir.sample(&mut rng);
        let sum: f64 = sample.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_truncated_normal() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let tn = TruncatedNormal::new(0.0, 1.0, -1.0, 1.0).unwrap();

        for _ in 0..1000 {
            let x = tn.sample(&mut rng);
            assert!(x >= -1.0 && x <= 1.0);
        }
    }

    #[test]
    fn test_multinomial() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let probs = vec![0.5, 0.3, 0.2];

        let mut counts = vec![0; 3];
        for _ in 0..10000 {
            let idx = sample_multinomial(&mut rng, &probs);
            counts[idx - 1] += 1;
        }

        // Check proportions are roughly correct
        let n = 10000.0;
        assert!((counts[0] as f64 / n - 0.5).abs() < 0.05);
        assert!((counts[1] as f64 / n - 0.3).abs() < 0.05);
        assert!((counts[2] as f64 / n - 0.2).abs() < 0.05);
    }
}
