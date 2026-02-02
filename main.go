package main

import (
	"flag"
	"fmt"
	"log"
	"os"

	"hierarchical-mcmc/pkg/models"
	"hierarchical-mcmc/pkg/utils"
)

func main() {
	// Command-line flags
	mode := flag.String("mode", "gibbs", "Mode: 'gibbs' or 'mcem'")
	dataFile := flag.String("data", "data/obs.csv", "Path to input CSV file")
	outputDir := flag.String("output", "output", "Output directory for results")
	
	// Gibbs sampler flags
	gibbsIter := flag.Int("gibbs-iter", 10000, "Number of Gibbs sampling iterations")
	
	// MCEM flags
	outerIter := flag.Int("outer", 200, "Number of outer EM iterations (MCEM)")
	innerIter := flag.Int("inner", 2000, "Number of inner Monte Carlo iterations (MCEM)")
	innerEM := flag.Int("innerem", 200, "Number of inner EM iterations (MCEM)")
	
	seed := flag.Int64("seed", 221, "Random seed")
	
	flag.Parse()
	
	// Create output directory
	if err := os.MkdirAll(*outputDir, 0755); err != nil {
		log.Fatalf("Failed to create output directory: %v", err)
	}
	
	// Load data
	fmt.Println("Loading data from", *dataFile)
	y, err := utils.ReadCSV(*dataFile, "x")
	if err != nil {
		log.Fatalf("Failed to read CSV: %v", err)
	}
	fmt.Printf("Loaded %d observations\n", len(y))
	
	switch *mode {
	case "gibbs":
		runGibbs(y, *outputDir, *gibbsIter, *seed)
	case "mcem":
		runMCEM(y, *outputDir, *outerIter, *innerIter, *innerEM, *seed)
	default:
		log.Fatalf("Unknown mode: %s. Use 'gibbs' or 'mcem'", *mode)
	}
}

func runGibbs(y []float64, outputDir string, iterations int, seed int64) {
	config := models.GibbsConfig{
		Iterations: iterations,
		Seed:       seed,
		D:          3,
		I0:         1,
		Z0:         0,
		Nu0:        4,
		Tau0:       2,
	}
	
	fmt.Println("\nRunning Gibbs sampler...")
	result, err := models.RunGibbs(y, config)
	if err != nil {
		log.Fatalf("Gibbs sampler failed: %v", err)
	}
	
	result.ComputeStatistics(config.D)
	
	fmt.Println("\nSaving results to", outputDir)
	if err := result.SaveResults(outputDir, config.D); err != nil {
		log.Fatalf("Failed to save results: %v", err)
	}
	
	fmt.Println("\nGibbs sampler completed successfully!")
}

func runMCEM(y []float64, outputDir string, outer, inner, innerEM int, seed int64) {
	config := models.MCEMConfig{
		OuterIterations: outer,
		InnerIterations: inner,
		InnerEM:         innerEM,
		Seed:            seed,
		D:               3,
		I0:              1,
		Z0:              0,
	}
	
	fmt.Println("\nRunning Monte Carlo EM algorithm...")
	result, err := models.RunMCEM(y, config)
	if err != nil {
		log.Fatalf("Monte Carlo EM failed: %v", err)
	}
	
	result.PrintMLE(config.D)
	
	fmt.Println("\nSaving results to", outputDir)
	if err := result.SaveResults(outputDir, config.D); err != nil {
		log.Fatalf("Failed to save results: %v", err)
	}
	
	fmt.Println("\nMonte Carlo EM completed successfully!")
}
