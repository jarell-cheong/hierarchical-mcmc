package utils

import (
	"fmt"
	"strings"
	"time"
)

// ProgressBar represents a simple progress bar
type ProgressBar struct {
	total     int
	current   int
	width     int
	startTime time.Time
}

// NewProgressBar creates a new progress bar
func NewProgressBar(total, width int) *ProgressBar {
	return &ProgressBar{
		total:     total,
		current:   0,
		width:     width,
		startTime: time.Now(),
	}
}

// Tick increments the progress bar
func (pb *ProgressBar) Tick() {
	pb.current++
	pb.Render()
}

// Render renders the progress bar
func (pb *ProgressBar) Render() {
	percent := float64(pb.current) / float64(pb.total)
	filled := int(percent * float64(pb.width))
	
	bar := strings.Repeat("=", filled) + strings.Repeat(" ", pb.width-filled)
	elapsed := time.Since(pb.startTime)
	
	fmt.Printf("\r[%s] %3d%% %s", bar, int(percent*100), elapsed.Round(time.Second))
	
	if pb.current == pb.total {
		fmt.Println()
	}
}
