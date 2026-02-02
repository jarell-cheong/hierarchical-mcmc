package stats

// Matrix2D represents a 2D matrix
type Matrix2D struct {
	Rows int
	Cols int
	Data [][]float64
}

// NewMatrix2D creates a new 2D matrix
func NewMatrix2D(rows, cols int) *Matrix2D {
	data := make([][]float64, rows)
	for i := range data {
		data[i] = make([]float64, cols)
	}
	return &Matrix2D{
		Rows: rows,
		Cols: cols,
		Data: data,
	}
}

// NewIntMatrix2D creates a new 2D integer matrix
type IntMatrix2D struct {
	Rows int
	Cols int
	Data [][]int
}

// NewIntMatrix2D creates a new 2D integer matrix
func NewIntMatrix2D(rows, cols int) *IntMatrix2D {
	data := make([][]int, rows)
	for i := range data {
		data[i] = make([]int, cols)
	}
	return &IntMatrix2D{
		Rows: rows,
		Cols: cols,
		Data: data,
	}
}

// ColMeans computes column means for specific rows (by stride)
func ColMeans(matrix *Matrix2D, startRow, stride int) []float64 {
	cols := matrix.Cols
	means := make([]float64, cols)
	count := 0
	
	for i := startRow; i < matrix.Rows; i += stride {
		for j := 0; j < cols; j++ {
			means[j] += matrix.Data[i][j]
		}
		count++
	}
	
	if count > 0 {
		for j := 0; j < cols; j++ {
			means[j] /= float64(count)
		}
	}
	
	return means
}

// RowSums computes the sum of each row
func RowSums(matrix *Matrix2D) []float64 {
	sums := make([]float64, matrix.Rows)
	for i := 0; i < matrix.Rows; i++ {
		for j := 0; j < matrix.Cols; j++ {
			sums[i] += matrix.Data[i][j]
		}
	}
	return sums
}

// ColApply applies a function to each column
func ColApply(matrix *Matrix2D, fn func([]float64) float64) []float64 {
	results := make([]float64, matrix.Cols)
	for j := 0; j < matrix.Cols; j++ {
		col := make([]float64, matrix.Rows)
		for i := 0; i < matrix.Rows; i++ {
			col[i] = matrix.Data[i][j]
		}
		results[j] = fn(col)
	}
	return results
}
