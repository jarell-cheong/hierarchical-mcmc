//! Statistical utility functions

/// Compute mean of a slice
pub fn mean(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    data.iter().sum::<f64>() / data.len() as f64
}

/// Compute standard deviation of a slice
pub fn std_dev(data: &[f64]) -> f64 {
    if data.len() < 2 {
        return 0.0;
    }
    let m = mean(data);
    let variance = data.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (data.len() - 1) as f64;
    variance.sqrt()
}

/// Compute variance of a slice
pub fn variance(data: &[f64]) -> f64 {
    if data.len() < 2 {
        return 0.0;
    }
    let m = mean(data);
    data.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (data.len() - 1) as f64
}

/// Compute autocorrelation function
pub fn acf(data: &[f64], max_lag: usize) -> Vec<f64> {
    let n = data.len();
    let m = mean(data);
    let var = data.iter().map(|x| (x - m).powi(2)).sum::<f64>();

    let mut result = Vec::with_capacity(max_lag + 1);

    for lag in 0..=max_lag.min(n - 1) {
        let mut cov = 0.0;
        for i in 0..(n - lag) {
            cov += (data[i] - m) * (data[i + lag] - m);
        }
        result.push(cov / var);
    }

    result
}

/// Compute empirical CDF
pub fn ecdf(data: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut sorted: Vec<f64> = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // Remove duplicates and compute CDF
    let mut x_vals = Vec::new();
    let mut y_vals = Vec::new();

    let n = sorted.len() as f64;
    let mut last_val = f64::NEG_INFINITY;

    for (i, &val) in sorted.iter().enumerate() {
        if val != last_val {
            x_vals.push(val);
            y_vals.push((i + 1) as f64 / n);
            last_val = val;
        } else if let Some(last_y) = y_vals.last_mut() {
            *last_y = (i + 1) as f64 / n;
        }
    }

    (x_vals, y_vals)
}

/// Compute column means of a 2D matrix
pub fn col_means(data: &[Vec<f64>]) -> Vec<f64> {
    if data.is_empty() {
        return Vec::new();
    }

    let n_rows = data.len();
    let n_cols = data[0].len();
    let mut means = vec![0.0; n_cols];

    for row in data {
        for (j, &val) in row.iter().enumerate() {
            means[j] += val;
        }
    }

    for m in means.iter_mut() {
        *m /= n_rows as f64;
    }

    means
}

/// Compute column standard deviations of a 2D matrix
pub fn col_std_devs(data: &[Vec<f64>]) -> Vec<f64> {
    if data.is_empty() || data.len() < 2 {
        return Vec::new();
    }

    let means = col_means(data);
    let n_rows = data.len();
    let n_cols = data[0].len();
    let mut vars = vec![0.0; n_cols];

    for row in data {
        for (j, &val) in row.iter().enumerate() {
            vars[j] += (val - means[j]).powi(2);
        }
    }

    vars.iter()
        .map(|v| (v / (n_rows - 1) as f64).sqrt())
        .collect()
}

/// Compute proportion of times each value appears in columns
pub fn col_proportions(data: &[Vec<usize>], value: usize) -> Vec<f64> {
    if data.is_empty() {
        return Vec::new();
    }

    let n_rows = data.len();
    let n_cols = data[0].len();
    let mut counts = vec![0usize; n_cols];

    for row in data {
        for (j, &val) in row.iter().enumerate() {
            if val == value {
                counts[j] += 1;
            }
        }
    }

    counts.iter().map(|&c| c as f64 / n_rows as f64).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mean() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((mean(&data) - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_std_dev() {
        let data = vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert!((std_dev(&data) - 2.138089935299395).abs() < 1e-10);
    }

    #[test]
    fn test_acf() {
        let data = vec![1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0];
        let acf_vals = acf(&data, 3);
        assert!((acf_vals[0] - 1.0).abs() < 1e-10); // ACF at lag 0 is always 1
    }
}
