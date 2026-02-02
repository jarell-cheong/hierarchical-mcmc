# Hierarchical MCMC in Go

This is a Go implementation of the hierarchical Bayesian MCMC algorithms originally written in R. The project implements:

1. **Gibbs Sampler** - Samples from the posterior distribution for a three-level state-space hierarchical model
2. **Monte Carlo EM** - Computes maximum likelihood estimates for model parameters

## Project Structure

```
.
├── cmd/
│   ├── gibbs/          # Standalone Gibbs sampler executable
│   │   └── main.go
│   └── mcem/           # Standalone Monte Carlo EM executable
│       └── main.go
├── pkg/
│   ├── models/         # Core algorithms
│   │   ├── gibbs.go    # Gibbs sampler implementation
│   │   └── mcem.go     # Monte Carlo EM implementation
│   ├── stats/          # Statistical utilities
│   │   ├── distributions.go  # Random sampling functions
│   │   └── matrix.go         # Matrix operations
│   └── utils/          # Helper utilities
│       ├── csv.go      # CSV reading/writing
│       └── progress.go # Progress bar
├── data/
│   └── obs.csv         # Observation data
├── main.go             # Unified entry point
└── go.mod              # Go module file
```

## Installation

### Prerequisites

- Go 1.19 or higher
- Git

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Jarell-Cheong/hierarchical-mcmc.git
cd hierarchical-mcmc
```

2. Download dependencies:
```bash
go mod tidy
```

3. Build the project:
```bash
go build -o hierarchical-mcmc .
```

Or build specific executables:
```bash
go build -o gibbs-sampler ./cmd/gibbs
go build -o mcem ./cmd/mcem
```

## Usage

### Unified Entry Point

Run either algorithm using the main executable:

```bash
# Run Gibbs sampler
./hierarchical-mcmc -mode=gibbs -data=data/obs.csv -output=output -gibbs-iter=10000 -seed=221

# Run Monte Carlo EM
./hierarchical-mcmc -mode=mcem -data=data/obs.csv -output=output -outer=200 -inner=2000 -innerem=200 -seed=221
```

### Standalone Executables

#### Gibbs Sampler

```bash
go run cmd/gibbs/main.go -data=data/obs.csv -output=output -iterations=10000 -seed=221
```

Options:
- `-data`: Path to input CSV file (default: `data/obs.csv`)
- `-output`: Output directory for results (default: `output`)
- `-iterations`: Number of Gibbs sampling iterations (default: `10000`)
- `-seed`: Random seed (default: `221`)

#### Monte Carlo EM

```bash
go run cmd/mcem/main.go -data=data/obs.csv -output=output -outer=200 -inner=2000 -innerem=200 -seed=221
```

Options:
- `-data`: Path to input CSV file (default: `data/obs.csv`)
- `-output`: Output directory for results (default: `output`)
- `-outer`: Number of outer EM iterations (default: `200`)
- `-inner`: Number of inner Monte Carlo iterations (default: `2000`)
- `-innerem`: Number of inner EM iterations (default: `200`)
- `-seed`: Random seed (default: `221`)

## Output

Both algorithms generate CSV files in the output directory:

### Gibbs Sampler Output
- `gibbs_gamma.csv` - Gamma parameter samples
- `gibbs_sigma.csv` - Sigma parameter samples

Console output includes:
- Posterior means for tau (transition matrix)
- Posterior mean and standard deviation for gamma
- Posterior means and standard deviations for sigma

### Monte Carlo EM Output
- `mcem_gamma.csv` - Gamma parameter trace
- `mcem_sigma.csv` - Sigma parameter trace

Console output includes:
- Maximum likelihood estimates for tau
- Maximum likelihood estimate for gamma
- Maximum likelihood estimates for sigma

## Model Description

The code implements sampling and point estimation for a three-level hierarchical model:

- **Observations**: y
- **Hidden variables**: (z, I)
- **Parameters**: θ = (T, γ, σ²)
  - T: Transition matrix for the Markov chain (I)
  - γ: Scalar parameter in (-1, 1)
  - σ²: Vector of variances

The Gibbs sampler computes marginal posterior distributions and posterior statistics for the parameters. The Monte Carlo EM algorithm computes maximum likelihood estimates.

## Key Features

- **Pure Go Implementation**: No external statistical libraries for core algorithms
- **Efficient**: Uses gonum for mathematical operations
- **Modular**: Clean separation between models, statistics, and utilities
- **Progress Tracking**: Visual progress bars for long-running operations
- **Reproducible**: Seed control for random number generation

## Dependencies

- `gonum.org/v1/gonum` - Numerical computing library (for special functions and distributions)

## Comparison with R Implementation

This Go implementation maintains the same algorithms and logic as the original R scripts (`gibbs_sampler.R` and `monte_carlo_EM.R`) with the following differences:

1. **Performance**: Go's compiled nature provides faster execution
2. **Type Safety**: Strong typing catches errors at compile time
3. **Modularity**: Better code organization with packages
4. **Concurrency**: Can be extended with goroutines for parallel operations
5. **Visualization**: Output is CSV-based; visualization would require separate tools (R, Python, etc.)

## Running Tests

```bash
go test ./...
```

## Building for Production

```bash
# Build optimized binaries
go build -ldflags="-s -w" -o hierarchical-mcmc .
go build -ldflags="-s -w" -o gibbs-sampler ./cmd/gibbs
go build -ldflags="-s -w" -o mcem ./cmd/mcem
```

## License

See LICENSE file for details.

## Citation

If you use this code in your research, please cite the original paper (see `docs/hierarchical-mcmc.pdf`).
