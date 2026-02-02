# AGI Emergence Forecast using Hierarchical Bayesian Modeling

## When Will AGI Happen?

**Answer: Most likely around 2081 (95% CI: 2038-2124)**

This repository contains a sophisticated three-level hierarchical state-space Bayesian model for forecasting Artificial General Intelligence (AGI) emergence based on 500 historical observations of AI capability metrics.

### Quick Results

- **Most Likely AGI Emergence:** ~2081 (55 years from 2026)
- **Probability within 100 years:** 29.5%
- **95% Confidence Interval:** 2038 - 2124

See [AGI_FORECAST_SUMMARY.md](AGI_FORECAST_SUMMARY.md) for detailed results and interpretation.

## Technical Approach

- We study a three-level state-space hierarchical model with observation $y$, hidden variables $(z,I)$, and parameter $\theta = (T,\gamma,\sigma^2)$, where $T$ is the transition matrix for the Markov chain corresponding to $I$, $\gamma$ is a scalar in $(-1,1)$, and $\sigma^2$ is a vector of variances.
- We find the complete-data loglikelihood and reasonable priors for $(T,\gamma,\sigma^2)$, and compute the full logposterior for $(z,I,\theta)$.
- We design and implement a Gibbs sampler to sample from the posterior for $(z,I,\theta)$, then use this to compute marginal posterior distributions as well as posterior means and variances for parameters in $\theta$; diagnostic plots show MCMC chain convergence.
- We design and implement a Monte Carlo EM algorithm to compute the maximum likelihood estimate for parameters in $\theta$; diagnostic (trace and autocorrelation) plots show that the proposed Monte Carlo EM algorithm runs to convergence.
- Finally, we extend the fitted model to generate probabilistic forecasts of AGI emergence over a 100-year horizon.

# Repository Details
- **AGI Forecast:** Run `Rscript forecast_agi.R` to generate AGI emergence predictions
- **Model Estimation:** The code for all model computations can be found in `gibbs_sampler.R` and `monte_carlo_EM.R`
- **Data:** The observed AI capability data can be accessed under the `data` folder (500 time periods)
- **Documentation:** The technical paper can be accessed under the `docs` folder
- **Visualizations:** All generated figures can be found in the `figures` folder, including:
  - `agi_forecast.png` - AGI emergence forecast with confidence intervals
  - `agi_state_forecast.png` - Predicted capability state distributions over time
  - Diagnostic plots from Gibbs sampling and Monte Carlo EM

# Installation
- Run `git clone https://github.com/Jarell-Cheong/hierarchical-mcmc.git`.
- Use `install.package()` to install packages in the preamble of each code file.
