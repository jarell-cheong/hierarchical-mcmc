package utils

import (
	"encoding/csv"
	"fmt"
	"os"
	"strconv"
)

// ReadCSV reads a CSV file and returns the data column
func ReadCSV(filename string, columnName string) ([]float64, error) {
	file, err := os.Open(filename)
	if err != nil {
		return nil, fmt.Errorf("failed to open file: %w", err)
	}
	defer file.Close()

	reader := csv.NewReader(file)
	records, err := reader.ReadAll()
	if err != nil {
		return nil, fmt.Errorf("failed to read CSV: %w", err)
	}

	if len(records) == 0 {
		return nil, fmt.Errorf("CSV file is empty")
	}

	// Find column index
	header := records[0]
	colIndex := -1
	for i, h := range header {
		if h == columnName {
			colIndex = i
			break
		}
	}

	if colIndex == -1 {
		return nil, fmt.Errorf("column %s not found", columnName)
	}

	// Read data
	data := make([]float64, 0, len(records)-1)
	for i := 1; i < len(records); i++ {
		if colIndex < len(records[i]) {
			val, err := strconv.ParseFloat(records[i][colIndex], 64)
			if err != nil {
				return nil, fmt.Errorf("failed to parse value at row %d: %w", i, err)
			}
			data = append(data, val)
		}
	}

	return data, nil
}

// WriteCSV writes data to a CSV file
func WriteCSV(filename string, headers []string, data [][]string) error {
	file, err := os.Create(filename)
	if err != nil {
		return fmt.Errorf("failed to create file: %w", err)
	}
	defer file.Close()

	writer := csv.NewWriter(file)
	defer writer.Flush()

	// Write header
	if err := writer.Write(headers); err != nil {
		return fmt.Errorf("failed to write header: %w", err)
	}

	// Write data
	for _, row := range data {
		if err := writer.Write(row); err != nil {
			return fmt.Errorf("failed to write row: %w", err)
		}
	}

	return nil
}
