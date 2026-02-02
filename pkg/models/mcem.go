package models

import (
	"fmt"
	"math"
	"math/rand"

	"hierarchical-mcmc/pkg/stats"
	"hierarchical-mcmc/pkg/utils"
)

// MCEMConfig holds configuration for Monte Carlo EM
type MCEMConfig struct {
	OuterIterations int
	InnerIterations int
	InnerEM         int
	Seed            int64
	D               int // Number of states
	I0              int // Initial state
	Z0              float64
}

// MCEMResult holds the results of Monte Carlo EM
type MCEMResult struct {
	Tau          *stats.Matrix2D
	Gamma        []float64
	SigmaSquared *stats.Matrix2D
}

// RunMCEM executes the Monte Carlo EM algorithm
func RunMCEM(y []float64, config MCEMConfig) (*MCEMResult, error) {
	rng := rand.New(rand.NewSource(config.Seed))
	n := len(y)
	
	// Prepend 0 to y
	yData := make([]float64, n+1)
	yData[0] = 0
	copy(yData[1:], y)
	
	// Create y_matrix
	yMatrix := stats.NewMatrix2D(config.InnerIterations, n+1)
	for i := 0; i < config.InnerIterations; i++ {
		copy(yMatrix.Data[i], yData)
	}
	
	// Initialize parameters
	gamma := []float64{0.0}
	sigmaSquared := stats.NewMatrix2D(1, config.D+1)
	sigmaSquared.Data[0][0] = 1.0
	sigmaSquared.Data[0][1] = 6.0
	sigmaSquared.Data[0][2] = 15.0
	sigmaSquared.Data[0][3] = 2.0
	
	tau := stats.NewMatrix2D(config.D, config.D)
	for i := 0; i < config.D; i++ {
		for j := 0; j < config.D; j++ {
			tau.Data[i][j] = 1.0 / float64(config.D)
		}
	}
	
	// Progress bar
	pb := utils.NewProgressBar(config.OuterIterations, 60)
	
	// Monte Carlo EM
	for l := 1; l < config.OuterIterations; l++ {
		gammaEM := gamma[l-1]
		
		tauEM := make([][]float64, config.D)
		for i := 0; i < config.D; i++ {
			tauEM[i] = make([]float64, config.D)
			copy(tauEM[i], tau.Data[(l-1)*config.D+i])
		}
		
		sigmaSquaredEM := make([]float64, config.D+1)
		copy(sigmaSquaredEM, sigmaSquared.Data[l-1])
		
		// Draw I and z
		I := stats.NewIntMatrix2D(config.InnerIterations, n+1)
		z := stats.NewMatrix2D(config.InnerIterations, n+1)
		
		for i := 0; i < config.InnerIterations; i++ {
			I.Data[i][0] = config.I0 - 1 // Convert to 0-indexed
			z.Data[i][0] = config.Z0
		}
		
		// Initialize first sequence
		for t := 1; t < n+1; t++ {
			prevState := I.Data[0][t-1]
			probRow := tauEM[prevState]
			I.Data[0][t] = stats.Multinomial(probRow, rng)
			
			mean := gammaEM * z.Data[0][t-1]
			sd := math.Sqrt(sigmaSquaredEM[I.Data[0][t]])
			z.Data[0][t] = rng.NormFloat64()*sd + mean
		}
		
		// Inner iterations
		for k := 1; k < config.InnerIterations; k++ {
			IEM := make([]int, n+1)
			zEM := make([]float64, n+1)
			copy(IEM, I.Data[k-1])
			copy(zEM, z.Data[k-1])
			
			// Draw new I and z
			for t := 1; t < n+1; t++ {
				p := make([]float64, config.D)
				
				for i := 0; i < config.D; i++ {
					term1 := tauEM[IEM[t-1]][i]
					
					term2 := 1.0
					if t+1 <= n {
						term2 = tauEM[i][IEM[t+1]]
					}
					
					term3 := 1.0 / math.Sqrt(sigmaSquaredEM[i])
					
					diff := (zEM[t] - gammaEM*zEM[t-1]) / math.Sqrt(sigmaSquaredEM[i])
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
				
				IEM[t] = stats.Multinomial(p, rng)
				
				// Draw z
				var s, u float64
				if t+1 > n {
					s = math.Pow(1.0/sigmaSquaredEM[IEM[t]]+1.0/sigmaSquaredEM[config.D], -1)
					u = (gammaEM*zEM[t-1]/sigmaSquaredEM[IEM[t]] +
						yData[t]/sigmaSquaredEM[config.D]) * s
				} else {
					s = math.Pow(1.0/sigmaSquaredEM[IEM[t]]+
						gammaEM*gammaEM/sigmaSquaredEM[IEM[t+1]]+
						1.0/sigmaSquaredEM[config.D], -1)
					u = (gammaEM*zEM[t-1]/sigmaSquaredEM[IEM[t]] +
						gammaEM*zEM[t+1]/sigmaSquaredEM[IEM[t+1]] +
						yData[t]/sigmaSquaredEM[config.D]) * s
				}
				
				zEM[t] = rng.NormFloat64()*math.Sqrt(s) + u
			}
			
			copy(I.Data[k], IEM)
			copy(z.Data[k], zEM)
		}
		
		// Update tau
		tauCounter := stats.NewMatrix2D(config.D, config.D)
		for i := 0; i < config.D; i++ {
			for j := 0; j < config.D; j++ {
				count := 0.0
				for k := 0; k < config.InnerIterations; k++ {
					for t := 0; t < n; t++ {
						if I.Data[k][t] == i && I.Data[k][t+1] == j {
							count++
						}
					}
				}
				tauCounter.Data[i][j] = count
			}
		}
		
		rowSums := stats.RowSums(tauCounter)
		for i := 0; i < config.D; i++ {
			for j := 0; j < config.D; j++ {
				tauEM[i][j] = tauCounter.Data[i][j] / rowSums[i]
			}
		}
		
		// Iteratively update sigma_squared and gamma
		for m := 0; m < config.InnerEM; m++ {
			sigmaVector := stats.NewMatrix2D(config.InnerIterations, n+1)
			for k := 0; k < config.InnerIterations; k++ {
				for t := 1; t < n+1; t++ {
					sigmaVector.Data[k][t] = sigmaSquaredEM[I.Data[k][t]]
				}
			}
			
			// Update sigma
			for j := 0; j < config.D; j++ {
				numerator := 0.0
				denominator := 0.0
				for k := 0; k < config.InnerIterations; k++ {
					for t := 1; t < n+1; t++ {
						if I.Data[k][t] == j {
							diff := z.Data[k][t] - gammaEM*z.Data[k][t-1]
							numerator += diff * diff
							denominator++
						}
					}
				}
				if denominator > 0 {
					sigmaSquaredEM[j] = numerator / denominator
				}
			}
			
			// Sort first d elements
			for i := 0; i < config.D-1; i++ {
				for j := i + 1; j < config.D; j++ {
					if sigmaSquaredEM[i] > sigmaSquaredEM[j] {
						sigmaSquaredEM[i], sigmaSquaredEM[j] = sigmaSquaredEM[j], sigmaSquaredEM[i]
					}
				}
			}
			
			// Update observation noise variance
			sumSq := 0.0
			for k := 0; k < config.InnerIterations; k++ {
				for t := 1; t < n+1; t++ {
					diff := yMatrix.Data[k][t] - z.Data[k][t]
					sumSq += diff * diff
				}
			}
			sigmaSquaredEM[config.D] = sumSq / float64(config.InnerIterations*n)
			
			// Update gamma
			numerator := 0.0
			denominator := 0.0
			for k := 0; k < config.InnerIterations; k++ {
				for t := 1; t < n+1; t++ {
					numerator += z.Data[k][t] * z.Data[k][t-1] / sigmaVector.Data[k][t]
					denominator += z.Data[k][t-1] * z.Data[k][t-1] / sigmaVector.Data[k][t]
				}
			}
			gammaEM = numerator / denominator
		}
		
		// Save values
		gamma = append(gamma, gammaEM)
		
		newSigmaRow := make([]float64, config.D+1)
		copy(newSigmaRow, sigmaSquaredEM)
		sigmaSquared.Data = append(sigmaSquared.Data, newSigmaRow)
		sigmaSquared.Rows++
		
		for i := 0; i < config.D; i++ {
			tau.Data = append(tau.Data, make([]float64, config.D))
			copy(tau.Data[l*config.D+i], tauEM[i])
		}
		tau.Rows = len(tau.Data)
		
		pb.Tick()
	}
	
	return &MCEMResult{
		Tau:          tau,
		Gamma:        gamma,
		SigmaSquared: sigmaSquared,
	}, nil
}

// SaveResults saves MCEM results to CSV files
func (mr *MCEMResult) SaveResults(outputDir string, d int) error {
	// Save gamma
	gammaData := make([][]string, len(mr.Gamma))
	for i, g := range mr.Gamma {
		gammaData[i] = []string{fmt.Sprintf("%d", i+1), fmt.Sprintf("%f", g)}
	}
	if err := utils.WriteCSV(outputDir+"/mcem_gamma.csv", []string{"iteration", "gamma"}, gammaData); err != nil {
		return err
	}
	
	// Save sigma
	sigmaData := make([][]string, mr.SigmaSquared.Rows)
	headers := []string{"iteration"}
	for j := 0; j <= d; j++ {
		headers = append(headers, fmt.Sprintf("sigma_%d", j+1))
	}
	
	for i := 0; i < mr.SigmaSquared.Rows; i++ {
		row := []string{fmt.Sprintf("%d", i+1)}
		for j := 0; j <= d; j++ {
			row = append(row, fmt.Sprintf("%f", math.Sqrt(mr.SigmaSquared.Data[i][j])))
		}
		sigmaData[i] = row
	}
	if err := utils.WriteCSV(outputDir+"/mcem_sigma.csv", headers, sigmaData); err != nil {
		return err
	}
	
	return nil
}

// PrintMLE prints the maximum likelihood estimates
func (mr *MCEMResult) PrintMLE(d int) {
	fmt.Println("\n=== Maximum Likelihood Estimates ===")
	
	// Print tau
	fmt.Println("\nTau (Transition Matrix):")
	lastTauRows := mr.Tau.Rows - d
	for i := 0; i < d; i++ {
		fmt.Printf("Row %d: [", i+1)
		for j := 0; j < d; j++ {
			fmt.Printf("%.6f", mr.Tau.Data[lastTauRows+i][j])
			if j < d-1 {
				fmt.Print(", ")
			}
		}
		fmt.Println("]")
	}
	
	// Print gamma
	fmt.Printf("\nGamma: %.6f\n", mr.Gamma[len(mr.Gamma)-1])
	
	// Print sigma
	fmt.Println("\nSigma:")
	lastRow := mr.SigmaSquared.Rows - 1
	for j := 0; j <= d; j++ {
		fmt.Printf("  sigma[%d]: %.6f\n", j+1, math.Sqrt(mr.SigmaSquared.Data[lastRow][j]))
	}
}
