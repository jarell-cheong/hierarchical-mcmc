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
	outerIter := flag.Int("outer", 200, "Number of outer EM iterations")
	innerIter := flag.Int("inner", 2000, "Number of inner Monte Carlo iterations")
	innerEM := flag.Int("innerem", 200, "Number of inner EM iterations")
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
	
	// Configure Monte Carlo EM
	config := models.MCEMConfig{
		OuterIterations: *outerIter,
		InnerIterations: *innerIter,
		InnerEM:         *innerEM,
		Seed:            *seed,
		D:               3,
		I0:              1,
		Z0:              0,
	}
	
	// Run Monte Carlo EM
	fmt.Println("\nRunning Monte Carlo EM algorithm...")
	result, err := models.RunMCEM(y, config)
	if err != nil {
		log.Fatalf("Monte Carlo EM failed: %v", err)
	}
	
	// Display MLE
	result.PrintMLE(config.D)
	
	// Save results
	fmt.Println("\nSaving results to", *outputDir)
	if err := result.SaveResults(*outputDir, config.D); err != nil {
		log.Fatalf("Failed to save results: %v", err)
	}
	
	fmt.Println("\nMonte Carlo EM completed successfully!")
	fmt.Println("Results saved to:", *outputDir)
}
