use hierarchical_mcmc::{acf, mean, normal_pdf_standard, read_observations, sd, write_csv};
use hierarchical_mcmc::{sample_categorical};
use indicatif::{ProgressBar, ProgressStyle};
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::Normal;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let y = read_observations("data/obs.csv")?;
    let n = y.len() - 1;
    let d = 3usize;
    let iterations = 2000usize;
    let b_steps = 200usize;
    let i_0 = 0usize;
    let z_0 = 0.0_f64;

    let mut rng = StdRng::seed_from_u64(221);

    let mut gamma_trace = vec![0.0_f64];
    let mut sigma_trace = vec![[1.0_f64, 6.0_f64, 15.0_f64, 2.0_f64]];
    let mut tau_trace = vec![[[1.0_f64 / d as f64; 3]; 3]];

    let pb = ProgressBar::new((b_steps - 1) as u64);
    pb.set_style(
        ProgressStyle::with_template("[{bar:60}] {percent}% {elapsed_precise}")?
            .progress_chars("=>-"),
    );

    for step in 1..b_steps {
        let mut gamma_em = gamma_trace[step - 1];
        let mut sigma_em = sigma_trace[step - 1];
        let mut tau_em = tau_trace[step - 1];

        let mut i_samples = vec![vec![0usize; n + 1]; iterations];
        let mut z_samples = vec![vec![0.0_f64; n + 1]; iterations];
        i_samples[0][0] = i_0;
        z_samples[0][0] = z_0;

        for t in 1..=n {
            let prev_state = i_samples[0][t - 1];
            let next_state = sample_categorical(&tau_em[prev_state], &mut rng);
            i_samples[0][t] = next_state;
            let mean = gamma_em * z_samples[0][t - 1];
            let sd = sigma_em[next_state].sqrt();
            let dist = Normal::new(mean, sd)?;
            z_samples[0][t] = dist.sample(&mut rng);
        }

        for k in 1..iterations {
            let mut i_em = i_samples[k - 1].clone();
            let mut z_em = z_samples[k - 1].clone();

            for t in 1..=n {
                let mut p = [0.0_f64; 3];
                for i in 0..d {
                    let next_term = if t + 1 > n {
                        1.0
                    } else {
                        tau_em[i][i_em[t + 1]]
                    };
                    let denom = sigma_em[i].sqrt();
                    let standardized = (z_em[t] - gamma_em * z_em[t - 1]) / denom;
                    p[i] = tau_em[i_em[t - 1]][i]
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

                i_em[t] = sample_categorical(&p, &mut rng);
                let current_state = i_em[t];

                if t + 1 > n {
                    let s = 1.0 / (1.0 / sigma_em[current_state] + 1.0 / sigma_em[d]);
                    let u = (gamma_em * z_em[t - 1] / sigma_em[current_state]
                        + y[t] / sigma_em[d])
                        * s;
                    let dist = Normal::new(u, s.sqrt())?;
                    z_em[t] = dist.sample(&mut rng);
                } else {
                    let next_state = i_em[t + 1];
                    let s = 1.0
                        / (1.0 / sigma_em[current_state]
                            + gamma_em * gamma_em / sigma_em[next_state]
                            + 1.0 / sigma_em[d]);
                    let u = (gamma_em * z_em[t - 1] / sigma_em[current_state]
                        + gamma_em * z_em[t + 1] / sigma_em[next_state]
                        + y[t] / sigma_em[d])
                        * s;
                    let dist = Normal::new(u, s.sqrt())?;
                    z_em[t] = dist.sample(&mut rng);
                }
            }

            i_samples[k] = i_em;
            z_samples[k] = z_em;
        }

        let mut tau_counter = [[0.0_f64; 3]; 3];
        for k in 0..iterations {
            for t in 0..n {
                let i = i_samples[k][t];
                let j = i_samples[k][t + 1];
                tau_counter[i][j] += 1.0;
            }
        }
        for i in 0..d {
            let row_sum: f64 = tau_counter[i].iter().sum();
            if row_sum > 0.0 {
                for j in 0..d {
                    tau_em[i][j] = tau_counter[i][j] / row_sum;
                }
            } else {
                for j in 0..d {
                    tau_em[i][j] = 1.0 / d as f64;
                }
            }
        }
        tau_trace.push(tau_em);

        for _ in 0..b_steps {
            let sigma_for_gamma = sigma_em;

            for j in 0..d {
                let mut num = 0.0;
                let mut den = 0.0;
                for k in 0..iterations {
                    for t in 1..=n {
                        if i_samples[k][t] == j {
                            let diff = z_samples[k][t] - gamma_em * z_samples[k][t - 1];
                            num += diff * diff;
                            den += 1.0;
                        }
                    }
                }
                if den > 0.0 {
                    sigma_em[j] = num / den;
                }
            }

            let mut sorted = [sigma_em[0], sigma_em[1], sigma_em[2]];
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            sigma_em[0] = sorted[0];
            sigma_em[1] = sorted[1];
            sigma_em[2] = sorted[2];

            let mut sum_obs = 0.0;
            for k in 0..iterations {
                for t in 1..=n {
                    let diff = y[t] - z_samples[k][t];
                    sum_obs += diff * diff;
                }
            }
            sigma_em[d] = sum_obs / (iterations as f64 * n as f64);

            let mut num = 0.0;
            let mut den = 0.0;
            for k in 0..iterations {
                for t in 1..=n {
                    let sigma_t = sigma_for_gamma[i_samples[k][t]];
                    num += z_samples[k][t] * z_samples[k][t - 1] / sigma_t;
                    den += z_samples[k][t - 1] * z_samples[k][t - 1] / sigma_t;
                }
            }
            gamma_em = num / den;
        }

        gamma_trace.push(gamma_em);
        sigma_trace.push(sigma_em);
        pb.inc(1);
    }
    pb.finish();

    let last_tau = &tau_trace[tau_trace.len() - 1];
    let last_gamma = *gamma_trace.last().unwrap();
    let last_sigma = sigma_trace.last().unwrap();
    println!("MLE tau:");
    for row in last_tau {
        println!("{row:?}");
    }
    println!("MLE gamma: {last_gamma}");
    println!(
        "MLE sigma: [{:.6}, {:.6}, {:.6}, {:.6}]",
        last_sigma[0].sqrt(),
        last_sigma[1].sqrt(),
        last_sigma[2].sqrt(),
        last_sigma[3].sqrt()
    );

    let output_dir = "output/em";

    let gamma_rows: Vec<Vec<String>> = gamma_trace
        .iter()
        .enumerate()
        .map(|(idx, value)| vec![(idx + 1).to_string(), value.to_string()])
        .collect();
    write_csv(
        format!("{output_dir}/gamma_trace.csv"),
        &["iteration", "gamma"],
        &gamma_rows,
    )?;

    let sigma_rows: Vec<Vec<String>> = sigma_trace
        .iter()
        .enumerate()
        .map(|(idx, row)| {
            vec![
                (idx + 1).to_string(),
                row[0].sqrt().to_string(),
                row[1].sqrt().to_string(),
                row[2].sqrt().to_string(),
                row[3].sqrt().to_string(),
            ]
        })
        .collect();
    write_csv(
        format!("{output_dir}/sigma_trace.csv"),
        &["iteration", "sigma_1", "sigma_2", "sigma_3", "sigma_4"],
        &sigma_rows,
    )?;

    let gamma_acf = acf(&gamma_trace, 300);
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
        let series: Vec<f64> = sigma_trace.iter().map(|row| row[j].sqrt()).collect();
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

    let gamma_mean = mean(&gamma_trace);
    let gamma_sd = sd(&gamma_trace);
    println!("Trace mean gamma: {gamma_mean}");
    println!("Trace sd gamma: {gamma_sd}");

    Ok(())
}
