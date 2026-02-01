//! Monte Carlo EM Binary
//!
//! Run the Monte Carlo EM algorithm for the hierarchical model and output results.

use clap::Parser;
use hierarchical_mcmc::{
    data::{load_observations, save_tau_data, save_trace_data},
    mcem::{MCEMConfig, MCEM},
    stats::acf,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::path::PathBuf;

/// Monte Carlo EM for Three-Level Hierarchical Model
#[derive(Parser, Debug)]
#[command(name = "mcem")]
#[command(about = "Run Monte Carlo EM for hierarchical MCMC model", long_about = None)]
struct Args {
    /// Path to observation data CSV file
    #[arg(short, long, default_value = "data/obs.csv")]
    data: PathBuf,

    /// Number of Monte Carlo samples per E-step
    #[arg(short, long, default_value_t = 2000)]
    iterations: usize,

    /// Number of EM iterations
    #[arg(short = 'B', long, default_value_t = 200)]
    em_iterations: usize,

    /// Random seed
    #[arg(short, long, default_value_t = 221)]
    seed: u64,

    /// Output directory for results
    #[arg(short, long, default_value = "output")]
    output: PathBuf,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    println!("=== Monte Carlo EM for Hierarchical MCMC ===\n");

    // Load data
    println!("Loading data from {:?}...", args.data);
    let y = load_observations(&args.data)?;
    let n = y.len() - 1;
    println!("Loaded {} observations\n", n);

    // Create output directory
    std::fs::create_dir_all(&args.output)?;

    // Initialize RNG
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);

    // Configure and run MCEM
    let config = MCEMConfig {
        iterations: args.iterations,
        em_iterations: args.em_iterations,
        d: 3,
        i_0: 1,
        z_0: 0.0,
    };

    println!(
        "Running Monte Carlo EM with {} MC samples and {} EM iterations...",
        args.iterations, args.em_iterations
    );
    let mcem = MCEM::new(config);
    let results = mcem.run(&mut rng, &y, true);
    println!();

    // Print MLE results
    println!("=== Maximum Likelihood Estimates ===\n");

    // Gamma
    println!("Gamma MLE: {:.6}", results.gamma_mle);
    println!();

    // Sigma
    println!("Sigma MLE (standard deviations):");
    for (i, &s) in results.sigma_squared_mle.iter().enumerate() {
        println!("  sigma_{}: {:.6}", i + 1, s.sqrt());
    }
    println!();

    // Tau
    println!("Transition Matrix (Tau) MLE:");
    for (i, row) in results.tau_mle.iter().enumerate() {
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
    let trace_path = args.output.join("mcem_trace.csv");
    println!("Saving trace data to {:?}...", trace_path);
    save_trace_data(
        &trace_path,
        &results.gamma_trace,
        &results.sigma_squared_trace,
    )?;

    // Save tau data
    let tau_path = args.output.join("mcem_tau.csv");
    println!("Saving tau data to {:?}...", tau_path);
    save_tau_data(&tau_path, &results.tau_trace)?;

    // Calculate and print ACF for gamma trace
    if results.gamma_trace.len() > 10 {
        let max_lag = (results.gamma_trace.len() / 2).min(50);
        let acf_gamma = acf(&results.gamma_trace, max_lag);
        println!("\nACF for gamma trace (first 10 lags):");
        for (i, &a) in acf_gamma.iter().take(11).enumerate() {
            println!("  Lag {}: {:.6}", i, a);
        }
    }

    // Print convergence information
    println!("\n=== Convergence Information ===");
    println!(
        "Initial gamma: {:.6}, Final gamma: {:.6}",
        results.gamma_trace[0], results.gamma_mle
    );

    let initial_sigma: Vec<f64> = results.sigma_squared_trace[0]
        .iter()
        .map(|s| s.sqrt())
        .collect();
    let final_sigma: Vec<f64> = results.sigma_squared_mle.iter().map(|s| s.sqrt()).collect();

    println!(
        "Initial sigma: [{:.4}, {:.4}, {:.4}, {:.4}]",
        initial_sigma[0], initial_sigma[1], initial_sigma[2], initial_sigma[3]
    );
    println!(
        "Final sigma:   [{:.4}, {:.4}, {:.4}, {:.4}]",
        final_sigma[0], final_sigma[1], final_sigma[2], final_sigma[3]
    );

    println!("\n=== Done! ===");

    Ok(())
}
