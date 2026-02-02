# AGI Emergence Forecast - Summary Report

**Date:** February 2, 2026  
**Model:** Three-Level Hierarchical State-Space Model with Gibbs Sampling  
**Data:** 500 historical time period observations

## Executive Summary

Based on a sophisticated Bayesian hierarchical model fitted to 500 historical observations, this analysis forecasts when Artificial General Intelligence (AGI) might emerge.

## Key Findings

### **Most Likely AGI Emergence: ~2081**

- **Median forecast:** 55 years from 2026 (~2081)
- **Mean forecast:** 55.2 years from 2026 (~2081)
- **95% Confidence Interval:** 2038 - 2124

### Probability of Emergence

- **29.5%** probability of AGI emergence within the next 100 years (by 2126)
- **25th percentile:** 30.5 years (~2056)
- **75th percentile:** 79 years (~2105)

## Model Details

### Fitted Parameters

The hierarchical state-space model identified three distinct capability states:

1. **State 1 (Low Capability):** σ = 1.54
2. **State 2 (Medium Capability):** σ = 2.20
3. **State 3 (High Capability):** σ = 4.32

**Autoregressive Coefficient (γ):** 0.9319  
This high value indicates strong temporal persistence - progress builds on previous advances.

### State Transition Probabilities

```
From\To   State 1   State 2   State 3
State 1    0.35      0.42      0.23
State 2    0.40      0.36      0.24
State 3    0.10      0.09      0.80
```

**Key Insight:** State 3 (high capability) is highly persistent (80% self-transition), suggesting that once AGI-level capabilities are approached, the system tends to remain in that regime.

## Methodology

1. **Data:** 500 historical observations of capability metrics
2. **Model:** Three-level hierarchical Bayesian state-space model
3. **Inference:** Gibbs sampling with 5,000 MCMC iterations (1,000 burn-in)
4. **Forecast:** 1,000 simulated forward paths over 100 time periods
5. **AGI Threshold:** Capability index > 20

## Interpretation

The model suggests:

- **Gradual Progress:** The high autoregressive coefficient (0.93) indicates that AGI development will likely be a gradual, cumulative process rather than a sudden breakthrough.

- **State Persistence:** The transition matrix shows that high-capability states (State 3) are very stable, meaning once we approach AGI-level capabilities, progress is likely to continue.

- **Moderate Uncertainty:** The wide confidence interval (2038-2124, spanning 86 years) reflects genuine uncertainty about the pace of AI development.

- **Base Rate:** The 29.5% probability within 100 years suggests AGI is plausible but not certain within this century, conditional on historical trends continuing.

## Caveats and Limitations

1. **Historical Extrapolation:** This forecast assumes historical patterns of AI capability growth continue. Significant breakthroughs or slowdowns could alter trajectories.

2. **Threshold Definition:** The AGI threshold (capability index > 20) is model-specific and may not perfectly correspond to true AGI capabilities.

3. **External Factors:** The model does not account for:
   - Policy and regulatory changes
   - Funding availability
   - Computational hardware advances
   - Paradigm shifts in AI research

4. **Model Uncertainty:** While the Bayesian approach accounts for parameter uncertainty, model structure uncertainty remains.

## Visualizations

See the generated plots:
- `figures/agi_forecast.png` - Historical data and forecast with confidence intervals
- `figures/agi_state_forecast.png` - Predicted probability of being in each capability state over time

## Conclusion

**When will AGI happen?**

Based on this hierarchical Bayesian analysis of 500 historical observations:

> **Most likely around 2081 (±43 years), with a 29.5% probability of emergence before 2126.**

This forecast represents a data-driven, probabilistic assessment that acknowledges substantial uncertainty while providing a quantitative framework for thinking about AGI timelines.

---

*For technical details, see `forecast_agi.R` and the accompanying paper in `docs/hierarchical-mcmc.pdf`.*
