use hierarchical_mcmc::{
    acf, ecdf, mean, normal_pdf_standard, read_observations, sample_categorical,
    sample_dirichlet, sample_inverse_gamma, sample_truncated_normal, sd, write_csv,
};
use indicatif::{ProgressBar, ProgressStyle};
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::Normal;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let y = read_observations("data/obs.csv")?;
    let n = y.len() - 1;
    let d = 3usize;
    let iterations = 10_000usize;
    let i_0 = 0usize;
    let z_0 = 0.0_f64;
    let nu_0 = 4.0_f64;
    let tau_0 = 2.0_f64;

    let mut rng = StdRng::seed_from_u64(221);

    let mut i_samples = vec![vec![0usize; n + 1]; iterations];
    let mut z_samples = vec![vec![0.0_f64; n + 1]; iterations];
    let mut tau_samples = vec![[[0.0_f64; 3]; 3]; iterations];
    let mut gamma_samples = vec![0.0_f64; iterations];
    let mut sigma_samples = vec![[0.0_f64; 4]; iterations];

    i_samples[0][0] = i_0;
    z_samples[0][0] = z_0;
    for row in tau_samples[0].iter_mut() {
        for entry in row.iter_mut() {
            *entry = 1.0 / d as f64;
        }
    }
    gamma_samples[0] = 0.0;
    for entry in sigma_samples[0].iter_mut() {
        *entry = 8.0;
    }

    for t in 1..=n {
        let prev_state = i_samples[0][t - 1];
        let next_state = sample_categorical(&tau_samples[0][prev_state], &mut rng);
        i_samples[0][t] = next_state;
        let mean = gamma_samples[0] * z_samples[0][t - 1];
        let sd = sigma_samples[0][next_state].sqrt();
        let dist = Normal::new(mean, sd)?;
        z_samples[0][t] = dist.sample(&mut rng);
    }

    let pb = ProgressBar::new((iterations - 1) as u64);
    pb.set_style(
        ProgressStyle::with_template("[{bar:60}] {percent}% {elapsed_precise}")?
            .progress_chars("=>-"),
    );

    for k in 1..iterations {
        let mut i_gibbs = i_samples[k - 1].clone();
        let mut z_gibbs = z_samples[k - 1].clone();
        let mut tau_gibbs = tau_samples[k - 1];
        let mut gamma_gibbs = gamma_samples[k - 1];
        let mut sigma_gibbs = sigma_samples[k - 1];

        for t in 1..=n {
            let mut p = [0.0_f64; 3];
            for i in 0..d {
                let next_term = if t + 1 > n {
                    1.0
                } else {
                    tau_gibbs[i][i_gibbs[t + 1]]
                };
                let denom = sigma_gibbs[i].sqrt();
                let standardized = (z_gibbs[t] - gamma_gibbs * z_gibbs[t - 1]) / denom;
                p[i] = tau_gibbs[i_gibbs[t - 1]][i]
                    * next_term
                    / denom
                    * normal_pdf_standard(standardized);
            }

            let sum_p: f64 = p.iter().sum();
            if sum_p.is_finite() && sum_p > 0.0 {
                for i in 0..d {
                    p[i] /= sum_p;
                }
            } else {
                for i in 0..d {
                    p[i] = 1.0 / d as f64;
                }
            }

            i_gibbs[t] = sample_categorical(&p, &mut rng);
            let current_state = i_gibbs[t];

            if t + 1 > n {
                let s = 1.0
                    / (1.0 / sigma_gibbs[current_state] + 1.0 / sigma_gibbs[d]);
                let u = (gamma_gibbs * z_gibbs[t - 1] / sigma_gibbs[current_state]
                    + y[t] / sigma_gibbs[d])
                    * s;
                let dist = Normal::new(u, s.sqrt())?;
                z_gibbs[t] = dist.sample(&mut rng);
            } else {
                let next_state = i_gibbs[t + 1];
                let s = 1.0
                    / (1.0 / sigma_gibbs[current_state]
                        + gamma_gibbs * gamma_gibbs / sigma_gibbs[next_state]
                        + 1.0 / sigma_gibbs[d]);
                let u = (gamma_gibbs * z_gibbs[t - 1] / sigma_gibbs[current_state]
                    + gamma_gibbs * z_gibbs[t + 1] / sigma_gibbs[next_state]
                    + y[t] / sigma_gibbs[d])
                    * s;
                let dist = Normal::new(u, s.sqrt())?;
                z_gibbs[t] = dist.sample(&mut rng);
            }
        }

        let mut sum_den = 0.0;
        let mut sum_num = 0.0;
        for t in 1..=n {
            let sigma_t = sigma_gibbs[i_gibbs[t]];
            sum_den += z_gibbs[t - 1] * z_gibbs[t - 1] / sigma_t;
            sum_num += z_gibbs[t - 1] * z_gibbs[t] / sigma_t;
        }
        let o = 1.0 / sum_den;
        let l = sum_num * o;
        gamma_gibbs = sample_truncated_normal(l, o.sqrt(), -1.0, 1.0, &mut rng);

        for i in 0..d {
            let mut counts = [0.0_f64; 3];
            for t in 0..n {
                if i_gibbs[t] == i {
                    counts[i_gibbs[t + 1]] += 1.0;
                }
            }
            let alpha = [counts[0] + 1.0, counts[1] + 1.0, counts[2] + 1.0];
            let draw = sample_dirichlet(&alpha, &mut rng);
            tau_gibbs[i][0] = draw[0];
            tau_gibbs[i][1] = draw[1];
            tau_gibbs[i][2] = draw[2];
        }

        loop {
            for j in 0..d {
                let mut count = 0.0;
                let mut sum_sq = 0.0;
                for t in 1..=n {
                    if i_gibbs[t] == j {
                        count += 1.0;
                        let diff = z_gibbs[t] - gamma_gibbs * z_gibbs[t - 1];
                        sum_sq += diff * diff;
                    }
                }
                let shape = (nu_0 + count) / 2.0;
                let scale = (nu_0 * tau_0 * tau_0 + sum_sq) / 2.0;
                sigma_gibbs[j] = sample_inverse_gamma(shape, scale, &mut rng);
            }
            if sigma_gibbs[0] <= sigma_gibbs[1] && sigma_gibbs[1] <= sigma_gibbs[2] {
                break;
            }
        }

        let mut sum_obs = 0.0;
        for t in 1..=n {
            let diff = y[t] - z_gibbs[t];
            sum_obs += diff * diff;
        }
        let shape = (nu_0 + n as f64) / 2.0;
        let scale = (nu_0 * tau_0 * tau_0 + sum_obs) / 2.0;
        sigma_gibbs[d] = sample_inverse_gamma(shape, scale, &mut rng);

        i_samples[k] = i_gibbs;
        z_samples[k] = z_gibbs;
        tau_samples[k] = tau_gibbs;
        gamma_samples[k] = gamma_gibbs;
        sigma_samples[k] = sigma_gibbs;

        pb.inc(1);
    }
    pb.finish();

    let gamma_mean = mean(&gamma_samples);
    let gamma_sd = sd(&gamma_samples);
    println!("Posterior mean gamma: {gamma_mean}");
    println!("Posterior sd gamma: {gamma_sd}");

    let mut sqrt_sigma = vec![[0.0_f64; 4]; iterations];
    for (idx, sigma) in sigma_samples.iter().enumerate() {
        for j in 0..=d {
            sqrt_sigma[idx][j] = sigma[j].sqrt();
        }
    }

    let mut sigma_means = [0.0_f64; 4];
    let mut sigma_sds = [0.0_f64; 4];
    for j in 0..=d {
        let column: Vec<f64> = sqrt_sigma.iter().map(|row| row[j]).collect();
        sigma_means[j] = mean(&column);
        sigma_sds[j] = sd(&column);
    }
    println!("Posterior mean sigma: {:?}", sigma_means);
    println!("Posterior sd sigma: {:?}", sigma_sds);

    let mut tau_means = [[0.0_f64; 3]; 3];
    let mut tau_sds = [[0.0_f64; 3]; 3];
    for i in 0..d {
        for j in 0..d {
            let column: Vec<f64> = tau_samples.iter().map(|row| row[i][j]).collect();
            tau_means[i][j] = mean(&column);
            tau_sds[i][j] = sd(&column);
        }
    }
    println!("Posterior mean tau: {:?}", tau_means);
    println!("Posterior sd tau: {:?}", tau_sds);

    let output_dir = "output/gibbs";

    let gamma_rows: Vec<Vec<String>> = gamma_samples
        .iter()
        .enumerate()
        .map(|(idx, value)| vec![(idx + 1).to_string(), value.to_string()])
        .collect();
    write_csv(
        format!("{output_dir}/gamma_trace.csv"),
        &["iteration", "gamma"],
        &gamma_rows,
    )?;

    let sigma_rows: Vec<Vec<String>> = sqrt_sigma
        .iter()
        .enumerate()
        .map(|(idx, row)| {
            vec![
                (idx + 1).to_string(),
                row[0].to_string(),
                row[1].to_string(),
                row[2].to_string(),
                row[3].to_string(),
            ]
        })
        .collect();
    write_csv(
        format!("{output_dir}/sigma_trace.csv"),
        &["iteration", "sigma_1", "sigma_2", "sigma_3", "sigma_4"],
        &sigma_rows,
    )?;

    let tau_rows: Vec<Vec<String>> = (0..d)
        .map(|i| {
            vec![
                (i + 1).to_string(),
                tau_means[i][0].to_string(),
                tau_means[i][1].to_string(),
                tau_means[i][2].to_string(),
                tau_sds[i][0].to_string(),
                tau_sds[i][1].to_string(),
                tau_sds[i][2].to_string(),
            ]
        })
        .collect();
    write_csv(
        format!("{output_dir}/tau_summary.csv"),
        &[
            "state",
            "tau_1_mean",
            "tau_2_mean",
            "tau_3_mean",
            "tau_1_sd",
            "tau_2_sd",
            "tau_3_sd",
        ],
        &tau_rows,
    )?;

    let gamma_acf = acf(&gamma_samples, 300);
    let gamma_acf_rows: Vec<Vec<String>> = gamma_acf
        .iter()
        .enumerate()
        .map(|(lag, value)| vec![lag.to_string(), value.to_string()])
        .collect();
    write_csv(
        format!("{output_dir}/gamma_acf.csv"),
        &["lag", "acf"],
        &gamma_acf_rows,
    )?;

    for j in 0..=d {
        let series: Vec<f64> = sqrt_sigma.iter().map(|row| row[j]).collect();
        let acf_values = acf(&series, 300);
        let rows: Vec<Vec<String>> = acf_values
            .iter()
            .enumerate()
            .map(|(lag, value)| vec![lag.to_string(), value.to_string()])
            .collect();
        write_csv(
            format!("{output_dir}/sigma_{}_acf.csv", j + 1),
            &["lag", "acf"],
            &rows,
        )?;
    }

    let gamma_ecdf = ecdf(&gamma_samples);
    let gamma_ecdf_rows: Vec<Vec<String>> = gamma_ecdf
        .iter()
        .map(|(x, y)| vec![x.to_string(), y.to_string()])
        .collect();
    write_csv(
        format!("{output_dir}/gamma_ecdf.csv"),
        &["x", "ecdf"],
        &gamma_ecdf_rows,
    )?;

    for j in 0..=d {
        let series: Vec<f64> = sqrt_sigma.iter().map(|row| row[j]).collect();
        let ecdf_values = ecdf(&series);
        let rows: Vec<Vec<String>> = ecdf_values
            .iter()
            .map(|(x, y)| vec![x.to_string(), y.to_string()])
            .collect();
        write_csv(
            format!("{output_dir}/sigma_{}_ecdf.csv", j + 1),
            &["x", "ecdf"],
            &rows,
        )?;
    }

    let mut duration_rows = Vec::with_capacity(n + 1);
    for t in 0..=n {
        let mut counts = [0.0_f64; 3];
        for k in 0..iterations {
            counts[i_samples[k][t]] += 1.0;
        }
        duration_rows.push(vec![
            (t + 1).to_string(),
            (counts[0] / iterations as f64).to_string(),
            (counts[1] / iterations as f64).to_string(),
            (counts[2] / iterations as f64).to_string(),
        ]);
    }
    write_csv(
        format!("{output_dir}/state_duration.csv"),
        &["t", "state_1", "state_2", "state_3"],
        &duration_rows,
    )?;

    Ok(())
}
