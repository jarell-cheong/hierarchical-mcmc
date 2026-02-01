//! Hierarchical MCMC Library
//!
//! This library implements sampling and point estimation for a three-level
//! state-space hierarchical model with:
//! - Observation y
//! - Hidden variables (z, I)
//! - Parameters θ = (T, γ, σ²)
//!
//! Two estimation methods are provided:
//! 1. Gibbs Sampler - for posterior sampling
//! 2. Monte Carlo EM - for maximum likelihood estimation

pub mod data;
pub mod distributions;
pub mod gibbs;
pub mod mcem;
pub mod stats;

pub use data::*;
pub use distributions::*;
pub use gibbs::*;
pub use mcem::*;
pub use stats::*;
