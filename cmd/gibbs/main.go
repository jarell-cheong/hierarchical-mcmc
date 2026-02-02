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
	dataFile := flag.String("data", "data/obs.csv", "Path to input CSV file")
	outputDir := flag.String("output", "output", "Output directory for results")
	iterations := flag.Int("iterations", 10000, "Number of Gibbs sampling iterations")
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
	
	// Configure Gibbs sampler
	config := models.GibbsConfig{
		Iterations: *iterations,
		Seed:       *seed,
		D:          3,
		I0:         1,
		Z0:         0,
		Nu0:        4,
		Tau0:       2,
	}
	
	// Run Gibbs sampler
	fmt.Println("\nRunning Gibbs sampler...")
	result, err := models.RunGibbs(y, config)
	if err != nil {
		log.Fatalf("Gibbs sampler failed: %v", err)
	}
	
	// Compute and display statistics
	result.ComputeStatistics(config.D)
	
	// Save results
	fmt.Println("\nSaving results to", *outputDir)
	if err := result.SaveResults(*outputDir, config.D); err != nil {
		log.Fatalf("Failed to save results: %v", err)
	}
	
	fmt.Println("\nGibbs sampler completed successfully!")
	fmt.Println("Results saved to:", *outputDir)
}
