package models

import (
	"fmt"
	"math"
	"math/rand"

	"hierarchical-mcmc/pkg/stats"
	"hierarchical-mcmc/pkg/utils"
)

// GibbsConfig holds configuration for Gibbs sampler
type GibbsConfig struct {
	Iterations int
	Seed       int64
	D          int // Number of states
	I0         int // Initial state
	Z0         float64
	Nu0        float64
	Tau0       float64
}

// GibbsResult holds the results of Gibbs sampling
type GibbsResult struct {
	I              *stats.IntMatrix2D
	Z              *stats.Matrix2D
	Tau            *stats.Matrix2D
	Gamma          []float64
	SigmaSquared   *stats.Matrix2D
}

// RunGibbs executes the Gibbs sampler
func RunGibbs(y []float64, config GibbsConfig) (*GibbsResult, error) {
	rng := rand.New(rand.NewSource(config.Seed))
	n := len(y)
	
	// Prepend 0 to y
	yData := make([]float64, n+1)
	yData[0] = 0
	copy(yData[1:], y)
	
	// Initialize matrices
	I := stats.NewIntMatrix2D(config.Iterations, n+1)
	z := stats.NewMatrix2D(config.Iterations, n+1)
	tau := stats.NewMatrix2D(config.Iterations*config.D, config.D)
	gamma := make([]float64, config.Iterations)
	sigmaSquared := stats.NewMatrix2D(config.Iterations, config.D+1)
	
	// Set initial values
	I.Data[0][0] = config.I0 - 1 // Convert to 0-indexed
	z.Data[0][0] = config.Z0
	
	// Initialize tau
	for i := 0; i < config.D; i++ {
		for j := 0; j < config.D; j++ {
			tau.Data[i][j] = 1.0 / float64(config.D)
		}
	}
	
	// Initialize gamma and sigma_squared
	gamma[0] = 0.0
	for j := 0; j <= config.D; j++ {
		sigmaSquared.Data[0][j] = 8.0
	}
	
	// Initialize first sequence
	for t := 1; t < n+1; t++ {
		prevState := I.Data[0][t-1]
		probRow := tau.Data[prevState]
		I.Data[0][t] = stats.Multinomial(probRow, rng)
		
		mean := gamma[0] * z.Data[0][t-1]
		sd := math.Sqrt(sigmaSquared.Data[0][I.Data[0][t]])
		z.Data[0][t] = rng.NormFloat64()*sd + mean
	}
	
	// Progress bar
	pb := utils.NewProgressBar(config.Iterations, 60)
	
	// Gibbs sampling
	for k := 1; k < config.Iterations; k++ {
		// Copy previous values
		IGibbs := make([]int, n+1)
		zGibbs := make([]float64, n+1)
		copy(IGibbs, I.Data[k-1])
		copy(zGibbs, z.Data[k-1])
		
		tauGibbs := make([][]float64, config.D)
		for i := 0; i < config.D; i++ {
			tauGibbs[i] = make([]float64, config.D)
			copy(tauGibbs[i], tau.Data[(k-1)*config.D+i])
		}
		
		gammaGibbs := gamma[k-1]
		sigmaSquaredGibbs := make([]float64, config.D+1)
		copy(sigmaSquaredGibbs, sigmaSquared.Data[k-1])
		
		// Draw I and z
		for t := 1; t < n+1; t++ {
			p := make([]float64, config.D)
			
			for i := 0; i < config.D; i++ {
				term1 := tauGibbs[IGibbs[t-1]][i]
				
				term2 := 1.0
				if t+1 <= n {
					term2 = tauGibbs[i][IGibbs[t+1]]
				}
				
				term3 := 1.0 / math.Sqrt(sigmaSquaredGibbs[i])
				
				diff := (zGibbs[t] - gammaGibbs*zGibbs[t-1]) / math.Sqrt(sigmaSquaredGibbs[i])
				term4 := stats.NormPDF(diff, 0, 1)
				
				p[i] = term1 * term2 * term3 * term4
			}
			
			// Normalize
			pSum := 0.0
			for i := 0; i < config.D; i++ {
				pSum += p[i]
			}
			for i := 0; i < config.D; i++ {
				p[i] /= pSum
			}
			
			IGibbs[t] = stats.Multinomial(p, rng)
			
			// Draw z
			var s, u float64
			if t+1 > n {
				s = math.Pow(1.0/sigmaSquaredGibbs[IGibbs[t]]+1.0/sigmaSquaredGibbs[config.D], -1)
				u = (gammaGibbs*zGibbs[t-1]/sigmaSquaredGibbs[IGibbs[t]] +
					yData[t]/sigmaSquaredGibbs[config.D]) * s
			} else {
				s = math.Pow(1.0/sigmaSquaredGibbs[IGibbs[t]]+
					gammaGibbs*gammaGibbs/sigmaSquaredGibbs[IGibbs[t+1]]+
					1.0/sigmaSquaredGibbs[config.D], -1)
				u = (gammaGibbs*zGibbs[t-1]/sigmaSquaredGibbs[IGibbs[t]] +
					gammaGibbs*zGibbs[t+1]/sigmaSquaredGibbs[IGibbs[t+1]] +
					yData[t]/sigmaSquaredGibbs[config.D]) * s
			}
			
			zGibbs[t] = rng.NormFloat64()*math.Sqrt(s) + u
		}
		
		// Draw gamma
		placeholder := make([]float64, n+1)
		for t := 1; t < n+1; t++ {
			placeholder[t] = sigmaSquaredGibbs[IGibbs[t]]
		}
		
		sumZ2 := 0.0
		for t := 0; t < n; t++ {
			sumZ2 += zGibbs[t] * zGibbs[t] / placeholder[t+1]
		}
		o := math.Pow(sumZ2, -1)
		
		sumZZ := 0.0
		for t := 0; t < n; t++ {
			sumZZ += zGibbs[t] * zGibbs[t+1] / placeholder[t+1]
		}
		l := sumZZ * o
		
		gammaGibbs = stats.TruncNorm(l, math.Sqrt(o), -1, 1, rng)
		
		// Draw tau
		for i := 0; i < config.D; i++ {
			c := make([]float64, config.D)
			for j := 0; j < config.D; j++ {
				count := 0.0
				for t := 0; t < n; t++ {
					if IGibbs[t] == i && IGibbs[t+1] == j {
						count++
					}
				}
				c[j] = count + 1
			}
			tauGibbs[i] = stats.Dirichlet(c, rng)
		}
		
		// Draw sigma_squared with constraint
		for {
			for j := 0; j < config.D; j++ {
				sumCount := 0.0
				sumSq := 0.0
				for t := 1; t < n+1; t++ {
					if IGibbs[t] == j {
						sumCount++
						diff := zGibbs[t] - gammaGibbs*zGibbs[t-1]
						sumSq += diff * diff
					}
				}
				
				shape := (config.Nu0 + sumCount) / 2.0
				scale := (config.Nu0*config.Tau0*config.Tau0 + sumSq) / 2.0
				sigmaSquaredGibbs[j] = stats.InvGamma(shape, scale, rng)
			}
			
			// Check constraint
			ordered := true
			for j := 0; j < config.D-1; j++ {
				if sigmaSquaredGibbs[j] > sigmaSquaredGibbs[j+1] {
					ordered = false
					break
				}
			}
			if ordered {
				break
			}
		}
		
		// Draw sigma_squared for observation noise
		shape := (config.Nu0 + float64(n)) / 2.0
		sumSq := 0.0
		for t := 1; t < n+1; t++ {
			diff := yData[t] - zGibbs[t]
			sumSq += diff * diff
		}
		scale := (config.Nu0*config.Tau0*config.Tau0 + sumSq) / 2.0
		sigmaSquaredGibbs[config.D] = stats.InvGamma(shape, scale, rng)
		
		// Update values
		copy(I.Data[k], IGibbs)
		copy(z.Data[k], zGibbs)
		for i := 0; i < config.D; i++ {
			copy(tau.Data[k*config.D+i], tauGibbs[i])
		}
		gamma[k] = gammaGibbs
		copy(sigmaSquared.Data[k], sigmaSquaredGibbs)
		
		pb.Tick()
	}
	
	return &GibbsResult{
		I:            I,
		Z:            z,
		Tau:          tau,
		Gamma:        gamma,
		SigmaSquared: sigmaSquared,
	}, nil
}

// SaveResults saves Gibbs results to CSV files
func (gr *GibbsResult) SaveResults(outputDir string, d int) error {
	// Save gamma
	gammaData := make([][]string, len(gr.Gamma))
	for i, g := range gr.Gamma {
		gammaData[i] = []string{fmt.Sprintf("%d", i+1), fmt.Sprintf("%f", g)}
	}
	if err := utils.WriteCSV(outputDir+"/gibbs_gamma.csv", []string{"iteration", "gamma"}, gammaData); err != nil {
		return err
	}
	
	// Save sigma
	sigmaData := make([][]string, gr.SigmaSquared.Rows)
	headers := []string{"iteration"}
	for j := 0; j <= d; j++ {
		headers = append(headers, fmt.Sprintf("sigma_%d", j+1))
	}
	
	for i := 0; i < gr.SigmaSquared.Rows; i++ {
		row := []string{fmt.Sprintf("%d", i+1)}
		for j := 0; j <= d; j++ {
			row = append(row, fmt.Sprintf("%f", math.Sqrt(gr.SigmaSquared.Data[i][j])))
		}
		sigmaData[i] = row
	}
	if err := utils.WriteCSV(outputDir+"/gibbs_sigma.csv", headers, sigmaData); err != nil {
		return err
	}
	
	return nil
}

// ComputeStatistics computes posterior statistics
func (gr *GibbsResult) ComputeStatistics(d int) {
	// Compute posterior means
	fmt.Println("\n=== Posterior Statistics ===")
	
	// Tau means
	fmt.Println("\nTau Row 1 Means:")
	tauRow1Means := stats.ColMeans(gr.Tau, 0, d)
	for j, mean := range tauRow1Means {
		fmt.Printf("  tau[1,%d]: %.6f\n", j+1, mean)
	}
	
	fmt.Println("\nTau Row 2 Means:")
	tauRow2Means := stats.ColMeans(gr.Tau, 1, d)
	for j, mean := range tauRow2Means {
		fmt.Printf("  tau[2,%d]: %.6f\n", j+1, mean)
	}
	
	fmt.Println("\nTau Row 3 Means:")
	tauRow3Means := stats.ColMeans(gr.Tau, 2, d)
	for j, mean := range tauRow3Means {
		fmt.Printf("  tau[3,%d]: %.6f\n", j+1, mean)
	}
	
	// Gamma statistics
	gammaMean := stats.Mean(gr.Gamma)
	gammaSD := stats.StdDev(gr.Gamma)
	fmt.Printf("\nGamma Mean: %.6f\n", gammaMean)
	fmt.Printf("Gamma SD: %.6f\n", gammaSD)
	
	// Sigma statistics
	fmt.Println("\nSigma Means:")
	sigmaMeans := stats.ColApply(gr.SigmaSquared, func(col []float64) float64 {
		sum := 0.0
		for _, val := range col {
			sum += math.Sqrt(val)
		}
		return sum / float64(len(col))
	})
	for j := 0; j <= d; j++ {
		fmt.Printf("  sigma[%d]: %.6f\n", j+1, sigmaMeans[j])
	}
	
	fmt.Println("\nSigma SDs:")
	sigmaSDs := stats.ColApply(gr.SigmaSquared, func(col []float64) float64 {
		sqrts := make([]float64, len(col))
		for i, val := range col {
			sqrts[i] = math.Sqrt(val)
		}
		return stats.StdDev(sqrts)
	})
	for j := 0; j <= d; j++ {
		fmt.Printf("  sigma[%d]: %.6f\n", j+1, sigmaSDs[j])
	}
}
