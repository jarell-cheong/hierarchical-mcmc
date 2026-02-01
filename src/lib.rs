use rand::distributions::WeightedIndex;
use rand::prelude::*;
use rand_distr::{Dirichlet, Gamma, Normal};
use std::error::Error;
use std::fs::File;
use std::path::Path;

const INV_SQRT_2PI: f64 = 0.3989422804014327;

pub fn read_observations<P: AsRef<Path>>(path: P) -> Result<Vec<f64>, Box<dyn Error>> {
    let mut rdr = csv::Reader::from_path(path)?;
    let headers = rdr.headers()?.clone();
    let x_idx = headers
        .iter()
        .position(|h| h == "x")
        .ok_or("missing column 'x' in obs.csv")?;

    let mut obs = Vec::new();
    for record in rdr.records() {
        let row = record?;
        let value: f64 = row
            .get(x_idx)
            .ok_or("missing x value")?
            .parse()?;
        obs.push(value);
    }

    let mut y = Vec::with_capacity(obs.len() + 1);
    y.push(0.0);
    y.extend(obs);
    Ok(y)
}

pub fn write_csv<P: AsRef<Path>>(
    path: P,
    header: &[&str],
    rows: &[Vec<String>],
) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(path)?;
    let mut wtr = csv::Writer::from_writer(file);
    wtr.write_record(header)?;
    for row in rows {
        wtr.write_record(row)?;
    }
    wtr.flush()?;
    Ok(())
}

pub fn normal_pdf_standard(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

pub fn sample_categorical<R: Rng + ?Sized>(weights: &[f64], rng: &mut R) -> usize {
    let dist = WeightedIndex::new(weights).expect("invalid categorical weights");
    dist.sample(rng)
}

pub fn sample_dirichlet<R: Rng + ?Sized>(alpha: &[f64], rng: &mut R) -> Vec<f64> {
    let dist = Dirichlet::new(alpha.to_vec()).expect("invalid dirichlet concentration");
    dist.sample(rng)
}

pub fn sample_truncated_normal<R: Rng + ?Sized>(
    mean: f64,
    sd: f64,
    lower: f64,
    upper: f64,
    rng: &mut R,
) -> f64 {
    let dist = Normal::new(mean, sd).expect("invalid normal parameters");
    loop {
        let value = dist.sample(rng);
        if value >= lower && value <= upper {
            return value;
        }
    }
}

pub fn sample_inverse_gamma<R: Rng + ?Sized>(shape: f64, scale: f64, rng: &mut R) -> f64 {
    let dist = Gamma::new(shape, 1.0 / scale).expect("invalid gamma parameters");
    1.0 / dist.sample(rng)
}

pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

pub fn sd(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return f64::NAN;
    }
    let avg = mean(values);
    let var = values
        .iter()
        .map(|v| {
            let diff = v - avg;
            diff * diff
        })
        .sum::<f64>()
        / (values.len() as f64 - 1.0);
    var.sqrt()
}

pub fn acf(values: &[f64], lag_max: usize) -> Vec<f64> {
    if values.is_empty() {
        return vec![];
    }
    let avg = mean(values);
    let n = values.len() as f64;
    let var = values
        .iter()
        .map(|v| {
            let diff = v - avg;
            diff * diff
        })
        .sum::<f64>()
        / n;
    if var == 0.0 {
        return vec![0.0; lag_max + 1];
    }
    let mut result = Vec::with_capacity(lag_max + 1);
    for lag in 0..=lag_max {
        let mut cov = 0.0;
        for t in 0..values.len().saturating_sub(lag) {
            cov += (values[t] - avg) * (values[t + lag] - avg);
        }
        cov /= n;
        result.push(cov / var);
    }
    result
}

pub fn ecdf(values: &[f64]) -> Vec<(f64, f64)> {
    if values.is_empty() {
        return vec![];
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let total = sorted.len() as f64;
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < sorted.len() {
        let val = sorted[i];
        let mut j = i + 1;
        while j < sorted.len() && sorted[j] == val {
            j += 1;
        }
        let prob = j as f64 / total;
        out.push((val, prob));
        i = j;
    }
    out
}
