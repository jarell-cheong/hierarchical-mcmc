# Hierarchical MCMC - Rust Implementation

This is a Rust implementation of sampling and point estimation for a three-level hierarchical state-space model. The original R implementation can be found in the parent directory.

## Overview

This library implements:
- **Gibbs Sampler** - for posterior sampling from the hierarchical model
- **Monte Carlo EM** - for maximum likelihood estimation

The model consists of:
- Observation `y`
- Hidden variables `(z, I)` where `I` is a Markov chain state sequence
- Parameters `θ = (T, γ, σ²)` where:
  - `T` is the transition matrix for the Markov chain
  - `γ` is an AR(1) coefficient in `(-1, 1)`
  - `σ²` is a vector of variances

## Building

```bash
cargo build --release
```

## Usage

### Gibbs Sampler

```bash
# Run with default settings (10,000 iterations)
./target/release/gibbs --data ../data/obs.csv

# Run with custom settings
./target/release/gibbs \
    --data ../data/obs.csv \
    --iterations 10000 \
    --seed 221 \
    --output output \
    --nu0 4.0 \
    --tau0 2.0
```

Options:
- `-d, --data <PATH>` - Path to observation CSV file (default: `data/obs.csv`)
- `-i, --iterations <N>` - Number of MCMC iterations (default: 10000)
- `-s, --seed <N>` - Random seed (default: 221)
- `-o, --output <PATH>` - Output directory (default: `output`)
- `--nu0 <N>` - Prior degrees of freedom (default: 4.0)
- `--tau0 <N>` - Prior scale (default: 2.0)

### Monte Carlo EM

```bash
# Run with default settings
./target/release/mcem --data ../data/obs.csv

# Run with custom settings
./target/release/mcem \
    --data ../data/obs.csv \
    --iterations 2000 \
    --em-iterations 200 \
    --seed 221 \
    --output output
```

Options:
- `-d, --data <PATH>` - Path to observation CSV file (default: `data/obs.csv`)
- `-i, --iterations <N>` - Monte Carlo samples per E-step (default: 2000)
- `-B, --em-iterations <N>` - Number of EM iterations (default: 200)
- `-s, --seed <N>` - Random seed (default: 221)
- `-o, --output <PATH>` - Output directory (default: `output`)

## Output Files

The programs generate CSV files containing:
- `gibbs_trace.csv` / `mcem_trace.csv` - Trace of γ and σ parameters
- `gibbs_tau.csv` / `mcem_tau.csv` - Trace of transition matrix
- `gibbs_state_proportions.csv` - State duration proportions (Gibbs only)

## Library Usage

You can also use the library in your own Rust code:

```rust
use hierarchical_mcmc::{GibbsConfig, GibbsSampler, load_observations};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn main() {
    let y = load_observations("data/obs.csv").unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(221);
    
    let config = GibbsConfig::default();
    let sampler = GibbsSampler::new(config);
    let results = sampler.run(&mut rng, &y, true);
    
    println!("Posterior mean of gamma: {}", results.gamma_mean());
}
```

## Implemented Distributions

The library includes custom implementations of:
- Inverse Gamma distribution
- Dirichlet distribution
- Truncated Normal distribution
- Multinomial sampling

## Testing

```bash
cargo test
```

## Dependencies

- `rand` / `rand_distr` - Random number generation
- `ndarray` - N-dimensional arrays
- `csv` / `serde` - CSV parsing
- `clap` - Command line argument parsing
- `indicatif` - Progress bars
- `statrs` - Statistical functions

## License

MIT
