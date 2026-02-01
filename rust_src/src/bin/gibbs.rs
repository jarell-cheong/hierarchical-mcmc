//! Gibbs Sampler Binary
//!
//! Run the Gibbs sampler for the hierarchical model and output results.

use clap::Parser;
use hierarchical_mcmc::{
    data::{load_observations, save_state_proportions, save_tau_data, save_trace_data},
    gibbs::{GibbsConfig, GibbsSampler},
    stats::{acf, col_proportions, ecdf},
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::path::PathBuf;

/// Gibbs Sampler for Three-Level Hierarchical Model
#[derive(Parser, Debug)]
#[command(name = "gibbs")]
#[command(about = "Run Gibbs sampler for hierarchical MCMC model", long_about = None)]
struct Args {
    /// Path to observation data CSV file
    #[arg(short, long, default_value = "data/obs.csv")]
    data: PathBuf,

    /// Number of MCMC iterations
    #[arg(short, long, default_value_t = 10000)]
    iterations: usize,

    /// Random seed
    #[arg(short, long, default_value_t = 221)]
    seed: u64,

    /// Output directory for results
    #[arg(short, long, default_value = "output")]
    output: PathBuf,

    /// Prior degrees of freedom (nu_0)
    #[arg(long, default_value_t = 4.0)]
    nu0: f64,

    /// Prior scale (tau_0)
    #[arg(long, default_value_t = 2.0)]
    tau0: f64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    println!("=== Gibbs Sampler for Hierarchical MCMC ===\n");

    // Load data
    println!("Loading data from {:?}...", args.data);
    let y = load_observations(&args.data)?;
    let n = y.len() - 1;
    println!("Loaded {} observations\n", n);

    // Create output directory
    std::fs::create_dir_all(&args.output)?;

    // Initialize RNG
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);

    // Configure and run Gibbs sampler
    let config = GibbsConfig {
        iterations: args.iterations,
        d: 3,
        i_0: 1,
        z_0: 0.0,
        nu_0: args.nu0,
        tau_0: args.tau0,
    };

    println!("Running Gibbs sampler with {} iterations...", args.iterations);
    let sampler = GibbsSampler::new(config);
    let results = sampler.run(&mut rng, &y, true);
    println!();

    // Print posterior statistics
    println!("=== Posterior Statistics ===\n");

    // Gamma
    println!("Gamma:");
    println!("  Mean: {:.6}", results.gamma_mean());
    println!("  Std:  {:.6}", results.gamma_std());
    println!();

    // Sigma
    let sigma_means = results.sigma_means();
    let sigma_stds = results.sigma_stds();
    println!("Sigma (standard deviations):");
    for (i, (m, s)) in sigma_means.iter().zip(sigma_stds.iter()).enumerate() {
        println!("  sigma_{}: Mean = {:.6}, Std = {:.6}", i + 1, m, s);
    }
    println!();

    // Tau
    let tau_mean = results.tau_mean();
    println!("Transition Matrix (Tau) posterior mean:");
    for (i, row) in tau_mean.iter().enumerate() {
        println!(
            "  Row {}: [{:.6}, {:.6}, {:.6}]",
            i + 1,
            row[0],
            row[1],
            row[2]
        );
    }
    println!();

    // Save trace data
    let trace_path = args.output.join("gibbs_trace.csv");
    println!("Saving trace data to {:?}...", trace_path);
    save_trace_data(&trace_path, &results.gamma_samples, &results.sigma_squared_samples)?;

    // Save tau data
    let tau_path = args.output.join("gibbs_tau.csv");
    println!("Saving tau data to {:?}...", tau_path);
    save_tau_data(&tau_path, &results.tau_samples)?;

    // Calculate and print ACF for gamma
    let acf_gamma = acf(&results.gamma_samples, 50);
    println!("\nACF for gamma (first 10 lags):");
    for (i, &a) in acf_gamma.iter().take(11).enumerate() {
        println!("  Lag {}: {:.6}", i, a);
    }

    // Calculate and print ECDF summary for gamma
    let (ecdf_x, ecdf_y) = ecdf(&results.gamma_samples);
    println!("\nECDF summary for gamma:");
    let percentiles = [0.025, 0.25, 0.5, 0.75, 0.975];
    for &p in &percentiles {
        if let Some(idx) = ecdf_y.iter().position(|&y| y >= p) {
            println!("  {}th percentile: {:.6}", (p * 100.0) as i32, ecdf_x[idx]);
        }
    }

    // Calculate state durations
    let i_samples_usize: Vec<Vec<usize>> = results.i_samples.clone();
    let state_1 = col_proportions(&i_samples_usize, 1);
    let state_2 = col_proportions(&i_samples_usize, 2);
    let state_3 = col_proportions(&i_samples_usize, 3);

    let state_path = args.output.join("gibbs_state_proportions.csv");
    println!("\nSaving state proportions to {:?}...", state_path);
    save_state_proportions(&state_path, &state_1, &state_2, &state_3)?;

    println!("\n=== Done! ===");

    Ok(())
}
