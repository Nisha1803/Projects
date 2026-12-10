**Subject:** Bayesian ABC calibration of the RCS model: results, a storm-schedule issue, and next steps

Hi Ethan,

I've been working on replacing the history-matching calibration in the RCS model with a Bayesian
method, ABC-SMC (Approximate Bayesian Computation with Sequential Monte Carlo). It ran your
actual code from `RCS Model 1.5`. Your `Functions/` files are called unchanged. Below is what I
did, what came out, and a few things I'd like your view on before we go further. The short
version is that the method works, but the current data can't pin down the 9 parameters, and the
model has two mismatches with the survey data that I don't think calibration can fix.

## 1. What I did

1. **Built the ABC-SMC sampler** (base R, no extra packages). It does the following:
   - draws parameter sets from the prior, runs the CA for each one, and keeps the sets whose
     output is close to the observations;
   - tightens the tolerance each generation;
   - returns a full posterior (credible intervals and correlations) instead of a non-implausible
     region and a single best fit.
2. **Tested it on synthetic data first.** I generated fake observations from known "true"
   parameters on a test landscape and checked that ABC recovered them. The truth was inside
   every 90% interval, so the sampler works. However, with area alone the posteriors were
   essentially the prior, and adding the east/west fronts only constrained `r_storm`.
3. **Connected it to your model.** `run_ca_two_layer()` is called as-is, with inputs built by your
   own `Initialize.R` + `PreProcessing.R` on the 1 km grid (354 x 1368 cells). Simulated and
   observed summaries come from the same grid and the same convex-hull-of-cell-corners area
   as `PostProcessing.R`.
4. **Sped up the storm-jump step about 3x, exactly.** `.manhattan_diamond_sum_grid` took about
   85% of the runtime. I replaced it with a rotated summed-area table that gives identical
   output: tested on 200 random grids and on a full same-seed simulation. One run went from
   about 40 s to about 13 s (start 2000), and about 6 s from 2016.
5. **Ran it on the real data.**
   - Start year: 2016, with Phragmites seeded from the 130 cells that have records up to 2016.
   - RCS introduced in 2017, as in your CONFIG.
   - Storm counts placed on their stated calendar years (see section 3).
   - Fitted to the cumulative RCS hull area and the west front for 2021, 2022 and 2023. I
     left out 2025 because it has only 2 records. I also left out the east front, because the
     surveys extended eastward over time, so the east front partly tracks survey effort.
   - Prior: the union of history-matching ranges R7-R10, truncated by
     `constraint_reasonable_logits` from `HMParameters.R`.
   - Run size: 200 particles, 5 generations, 9,800 simulations. I stopped it there because
     acceptance had dropped to 4.6% and the posterior had stopped changing. This is a
     **preliminary** run.

## 2. Results

**(a) The data don't identify any of the 9 parameters.** Each posterior 90% interval is almost
the same width as the prior's. Shrinkage is measured against the truncated prior: 0 = learned
nothing, 1 = pinned down.

| Parameter | Posterior median | Posterior 90% | Prior 90% | Shrinkage |
|---|---|---|---|---|
| PHRAG_INTERCEPT (b_ph0) | -4.82 | -6.07 to -3.27 | -6.15 to -3.23 | 0.04 |
| PHRAG_MAXENT_COEF (b_ph1) | 5.75 | 4.45 to 8.17 | 4.36 to 7.77 | -0.09 |
| PHRAG_SOURCE_COEF (b_ph2) | 1.08 | 0.13 to 2.55 | 0.09 to 2.83 | 0.12 |
| RCS_INTERCEPT (b_rcs0) | -5.35 | -6.63 to -3.36 | -6.88 to -3.49 | 0.03 |
| RCS_MAXENT_COEF (b_rcs1) | 7.02 | 5.16 to 9.82 | 5.14 to 9.34 | -0.11 |
| RCS_SOURCE_COEF (b_rcs2) | 1.08 | 0.09 to 3.48 | 0.12 to 3.69 | 0.05 |
| STORM_INTERCEPT (b_st0) | 3.27 | 0.70 to 5.69 | 0.54 to 5.72 | 0.04 |
| STORM_NRI_COEF (b_st1) | 1.92 | 0.14 to 3.07 | 0.17 to 3.09 | 0.00 |
| NEI_RADIUS (r_storm) | 31 | 22 to 38 | 21 to 39 | 0.11 |

The intercept and MaxEnt coefficient in each layer trade off against each other: the weighted
correlation is about -0.58 for both the PHRAG and RCS pairs. The data fix their combination,
not each coefficient.

My reading of this: almost any parameter set in the history-matching ranges fits three years of
hull area and west front equally well. So a single best-fit set (Table 3 in the manuscript) is
one point in a large, flat region, and it shouldn't be reported as *the* parameter values.

**(b) Two structural mismatches** appear in the posterior predictive check (figure 04). These
are things no parameter set in the prior can reproduce:

- **East front.** The model stays around 840 km, and its 90% band reaches only about 876 km by
  2025. The surveys record 906 km from 2022 onward.
- **Number of RCS-occupied cells.** The model predicts thousands of cells (median about 1,900 in
  2023). The data have 273 detected cells. The model fills the whole invaded area, while the
  survey is presence-only and only covers places someone visited, so the two numbers aren't
  measuring the same thing.

## 3. A storm-schedule issue in `CellularAutomata.R` (please check)

`resolve_storms_this_tick()` indexes `STORMS_PER_TICK` by tick, and with `START_YEAR = 2000`,
tick 1 is 2001. As far as I can tell, this means:

- `c(4, 7, 4, 5, 8, 4, 3, 2, 5, 1)` is applied to **2001-2010**;
- the last value (1 storm) is reused for **every year from 2011 on**, including the whole RCS
  period 2017-2025.

The manuscript says these counts describe 2016-2025. If I've read it correctly, the
history-matching runs used 1 storm per year during the RCS period. For the ABC run I put the
counts on their stated years (2016 = 4, 2017 = 7, ...) and started the model in 2016, so no
pre-2016 counts were needed. Please let me know if I've misread the intent.

## 4. Questions / suggested next steps

1. **East front at 906 km.** Is this a real spread limit in the model, or caused by the inputs?
   Two possibilities I can see:
   - The Phragmites host layer: by 2017 Phragmites covers about 190,000 of 251,000 valid cells
     when starting in 2000.
   - MaxEnt scaling: on land cells `MaxEnt_Phragmites` only spans 0.555-0.674 before min-max
     scaling stretches it to 0-1.
2. **Observation model.** Comparing simulated presence only in cells that were actually surveyed
   would let us use the cell-level survey data properly. I think this is the biggest single
   improvement available.
3. **Phragmites occurrence as a second target**, so the PHRAG coefficients get direct
   information instead of being informed only through RCS.
4. **Fix some parameters.** The two storm coefficients and the radius can't be separated with
   three years of fronts, so fixing them would make the rest better determined.

## 5. Where everything is

The code and results are in the private GitHub repo **nisha1803/projects**, branch
`claude/tender-sagan-0ugx5j`, folder `rcs_abc/` (I can add you as a collaborator):

- `rcs_abc/README.md`: method, synthetic test and real-data results
- `rcs_abc/R/ethan_adapter.R`: runs your model as the ABC simulator
- `rcs_abc/R/abc_smc.R`: the sampler
- `rcs_abc/R/fast_diamond.R` plus `tests/test_fast_diamond.R`: the speed-up and its exactness test
- `rcs_abc/scripts/run_abc_ethan.R` / `run_abc_ethan.slurm`: real-data run (works on a cluster)
- `rcs_abc/scripts/plot_real_abc.R`: table and figures
- `rcs_abc/results/ethan/`: posterior table (`abc_posterior.csv`), figures, run logs

I've attached four figures:
- `04_posterior_predictive.png`: model predictions vs observations, 2017-2025, with fitted and
  unfitted points marked. This is the most important one.
- `01_posterior_marginals.png`: prior vs posterior for each parameter.
- `02_shrinkage.png`: how much each parameter was learned.
- `05_parameter_ridges.png`: the intercept/MaxEnt trade-offs.

I'd appreciate your thoughts, especially on the storm indexing and the east front. Happy to
go through it on a call.

Best,
Nisha
