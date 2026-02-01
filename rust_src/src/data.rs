//! Data loading utilities

use csv::ReaderBuilder;
use serde::Deserialize;
use std::error::Error;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// Record structure for reading observation data
#[derive(Debug, Deserialize)]
struct ObsRecord {
    #[serde(rename = "")]
    _index: String,
    x: f64,
}

/// Load observation data from CSV file
///
/// Prepends 0.0 to match the R code behavior: `y <- c(0, y)`
pub fn load_observations<P: AsRef<Path>>(path: P) -> Result<Vec<f64>, Box<dyn Error>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut csv_reader = ReaderBuilder::new().has_headers(true).from_reader(reader);

    let mut observations = vec![0.0]; // Prepend 0 like R code

    for result in csv_reader.deserialize() {
        let record: ObsRecord = result?;
        observations.push(record.x);
    }

    Ok(observations)
}

/// Save results to CSV file
pub fn save_trace_data<P: AsRef<Path>>(
    path: P,
    gamma: &[f64],
    sigma_squared: &[Vec<f64>],
) -> Result<(), Box<dyn Error>> {
    let file = File::create(path)?;
    let mut writer = csv::Writer::from_writer(file);

    // Write header
    writer.write_record(["iteration", "gamma", "sigma_1", "sigma_2", "sigma_3", "sigma_4"])?;

    // Write data
    for (i, (&g, s)) in gamma.iter().zip(sigma_squared.iter()).enumerate() {
        writer.write_record([
            (i + 1).to_string(),
            g.to_string(),
            s[0].sqrt().to_string(),
            s[1].sqrt().to_string(),
            s[2].sqrt().to_string(),
            s[3].sqrt().to_string(),
        ])?;
    }

    writer.flush()?;
    Ok(())
}

/// Save transition matrix to CSV
pub fn save_tau_data<P: AsRef<Path>>(
    path: P,
    tau: &[Vec<Vec<f64>>],
) -> Result<(), Box<dyn Error>> {
    let file = File::create(path)?;
    let mut writer = csv::Writer::from_writer(file);

    // Write header
    writer.write_record(["iteration", "from_state", "to_1", "to_2", "to_3"])?;

    // Write data
    for (iter, t) in tau.iter().enumerate() {
        for (from_state, row) in t.iter().enumerate() {
            writer.write_record([
                (iter + 1).to_string(),
                (from_state + 1).to_string(),
                row[0].to_string(),
                row[1].to_string(),
                row[2].to_string(),
            ])?;
        }
    }

    writer.flush()?;
    Ok(())
}

/// Save state proportions to CSV
pub fn save_state_proportions<P: AsRef<Path>>(
    path: P,
    state_1: &[f64],
    state_2: &[f64],
    state_3: &[f64],
) -> Result<(), Box<dyn Error>> {
    let file = File::create(path)?;
    let mut writer = csv::Writer::from_writer(file);

    writer.write_record(["t", "state_1", "state_2", "state_3"])?;

    for (i, ((&s1, &s2), &s3)) in state_1.iter().zip(state_2.iter()).zip(state_3.iter()).enumerate()
    {
        writer.write_record([
            (i + 1).to_string(),
            s1.to_string(),
            s2.to_string(),
            s3.to_string(),
        ])?;
    }

    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn test_load_observations() {
        let mut file = NamedTempFile::new().unwrap();
        writeln!(file, "\"\",\"x\"").unwrap();
        writeln!(file, "\"1\",1.5").unwrap();
        writeln!(file, "\"2\",-2.3").unwrap();
        writeln!(file, "\"3\",0.8").unwrap();

        let obs = load_observations(file.path()).unwrap();
        assert_eq!(obs.len(), 4); // 3 values + prepended 0
        assert_eq!(obs[0], 0.0);
        assert!((obs[1] - 1.5).abs() < 1e-10);
        assert!((obs[2] - (-2.3)).abs() < 1e-10);
        assert!((obs[3] - 0.8).abs() < 1e-10);
    }
}
