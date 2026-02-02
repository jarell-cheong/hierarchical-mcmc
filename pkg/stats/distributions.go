package stats

import (
	"math"
	"math/rand"

	"gonum.org/v1/gonum/stat/distuv"
)

// TruncNorm generates a random sample from a truncated normal distribution
func TruncNorm(mean, sd, lower, upper float64, rng *rand.Rand) float64 {
	for {
		sample := rng.NormFloat64()*sd + mean
		if sample >= lower && sample <= upper {
			return sample
		}
	}
}

// InvGamma generates a random sample from an inverse gamma distribution
func InvGamma(shape, scale float64, rng *rand.Rand) float64 {
	// Inverse Gamma can be generated from Gamma distribution
	// If X ~ Gamma(shape, rate), then 1/X ~ InvGamma(shape, scale)
	// where rate = 1/scale for the Gamma parameterization
	gamma := distuv.Gamma{
		Alpha: shape,
		Beta:  1.0 / scale, // rate parameter
		Src:   rng,
	}
	return 1.0 / gamma.Rand()
}

// Dirichlet generates a random sample from a Dirichlet distribution
func Dirichlet(alpha []float64, rng *rand.Rand) []float64 {
	n := len(alpha)
	samples := make([]float64, n)
	sum := 0.0

	for i := 0; i < n; i++ {
		gamma := distuv.Gamma{
			Alpha: alpha[i],
			Beta:  1.0,
			Src:   rng,
		}
		samples[i] = gamma.Rand()
		sum += samples[i]
	}

	// Normalize
	for i := 0; i < n; i++ {
		samples[i] /= sum
	}

	return samples
}

// Multinomial samples from a multinomial distribution (single trial)
// Returns the index of the sampled category
func Multinomial(probs []float64, rng *rand.Rand) int {
	cumsum := 0.0
	u := rng.Float64()

	for i, p := range probs {
		cumsum += p
		if u <= cumsum {
			return i
		}
	}
	return len(probs) - 1
}

// NormPDF computes the PDF of a normal distribution
func NormPDF(x, mean, sd float64) float64 {
	variance := sd * sd
	coef := 1.0 / math.Sqrt(2.0*math.Pi*variance)
	exponent := -math.Pow(x-mean, 2) / (2.0 * variance)
	return coef * math.Exp(exponent)
}

// ACF computes the autocorrelation function
func ACF(data []float64, maxLag int) []float64 {
	n := len(data)
	mean := Mean(data)
	
	// Compute variance
	c0 := 0.0
	for _, x := range data {
		c0 += (x - mean) * (x - mean)
	}
	c0 /= float64(n)
	
	acf := make([]float64, maxLag+1)
	acf[0] = 1.0
	
	for lag := 1; lag <= maxLag; lag++ {
		ck := 0.0
		for i := 0; i < n-lag; i++ {
			ck += (data[i] - mean) * (data[i+lag] - mean)
		}
		ck /= float64(n)
		acf[lag] = ck / c0
	}
	
	return acf
}

// Mean computes the mean of a slice
func Mean(data []float64) float64 {
	sum := 0.0
	for _, x := range data {
		sum += x
	}
	return sum / float64(len(data))
}

// StdDev computes the standard deviation
func StdDev(data []float64) float64 {
	mean := Mean(data)
	sum := 0.0
	for _, x := range data {
		sum += (x - mean) * (x - mean)
	}
	return math.Sqrt(sum / float64(len(data)))
}

// ECDF computes the empirical cumulative distribution function
func ECDF(data []float64) ([]float64, []float64) {
	sorted := make([]float64, len(data))
	copy(sorted, data)
	
	// Simple bubble sort for small datasets
	for i := 0; i < len(sorted); i++ {
		for j := i + 1; j < len(sorted); j++ {
			if sorted[i] > sorted[j] {
				sorted[i], sorted[j] = sorted[j], sorted[i]
			}
		}
	}
	
	// Get unique values
	unique := []float64{sorted[0]}
	for i := 1; i < len(sorted); i++ {
		if sorted[i] != sorted[i-1] {
			unique = append(unique, sorted[i])
		}
	}
	
	// Compute ECDF
	n := float64(len(data))
	ecdf := make([]float64, len(unique))
	for i, val := range unique {
		count := 0.0
		for _, x := range data {
			if x <= val {
				count++
			}
		}
		ecdf[i] = count / n
	}
	
	return unique, ecdf
}

