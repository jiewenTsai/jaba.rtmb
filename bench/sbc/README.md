# Simulation-based calibration of `jaba_mcmc(method = "mh")` and `jaba_elgm()`

Simulation-based calibration (SBC; Talts, Betancourt, Simpson, Vehtari & Gelman, 2018) of the two Bayesian outer
layers of jaba.rtmb. Run on 2026-12-24 with jaba.rtmb at commit `f3c98b6`.

| Study | Call | Model | Replications | Draws per replication | Smallest p-value | Verdict |
|---|---|---|---|---|---|---|
| `mh_2pl` | `jaba_mcmc(md, method = "mh", iter = 11000, warmup = 1000, chains = 4, seed = seed)` | 2PL, 100 persons, 5 items, `theta` by quadrature | 500 | 99 (thinned from 40000) | 0.3803 | no miscalibration found |
| `elgm_glmm` | `jaba_elgm(md)` (5 x 5 grid) | Poisson GLMM, 15 groups, `u` by Laplace | 1000, and 1000 more on new data | none (deterministic); the posterior probability below the truth is used | 0.01476, and 0.0001208 on the new data | approximation error in `tau`: the printed 95% interval covers 0.919 and 0.910 where the exact posterior covers 0.943 and 0.954. `b0` is close to exact |
| `elgm_glmm`, SIR | `jaba_draws(fit, n = 1000, method = "sir")`, first 99 draws | the same | 1000, and 1000 more | 99 | 0.16997, and 0.0698551 | close to exact; a small shift in `tau` |
| `mh_glmm` | `jaba_mcmc(md, method = "mh", iter = 3000, warmup = 1000, chains = 4, seed = seed)` | the same GLMM, `u` by Laplace | 1000 | 99 (thinned from 8000) | 0.04332 | small shift in `tau` from the Laplace layer |
| `mh_glmm_quad` | the same call | the same GLMM, `u` by quadrature | 1000 | 99 (thinned from 8000) | 0.05079 | agrees with the exact posterior |
| `exact_glmm` | none: a grid in base R | the same GLMM | 1000 (the same data), and 5000 on new data | none | 0.01899, and 0.6738 on the new data | the reference; see "The first 1000 data sets" |

`mh_2pl` and `elgm_glmm` are the two planned studies. The others were added to find where the error of the ELGM
grid comes from.

The first six replications of `mh_2pl` and `elgm_glmm` were run again with the current version (commit `7c224c1`) and
the same seeds: all 78 ranks are identical.

## What is tested

- **Random-walk Metropolis–Hastings**, `jaba_mcmc(method = "mh")` (`jaba_mh()` in `R/mcmc.R`). It draws the outer
  parameters on the unconstrained scale. The proposal covariance is the inverse Hessian at the mode, and the step
  size is tuned in the warmup. The inner layer is integrated inside the objective. In `mh_2pl` the inner layer is
  adaptive Gauss–Hermite quadrature with 10 points, which is close to exact, so the sampler should be calibrated.
  `a` has a lognormal prior and is sampled as `log(a)`, so the Jacobian of the transform is part of the test.
- **The ELGM grid**, `jaba_elgm()` (`jaba_aghq()` in `R/bayes.R`). This is a deterministic approximation, not a
  sampler: Laplace for the latent variables, adaptive Gauss–Hermite quadrature over the outer parameters (5 points
  per dimension for two parameters), and quantiles from the node moments with a skewness correction
  (Cornish–Fisher). SBC is expected to show the size of the approximation error. Nothing was tuned to make it pass.

Not covered: `method = "stan"` (NUTS through tmbstan), `method = "gibbs"` (discrete outer parameters), sparse
grids (7 or more outer parameters), `quantiles = "sir"` inside `jaba_elgm()`, `control = list(laplace_is = )`,
`jaba_vi()`, and `jaba_mhrm()`.

## Design

One replication: draw the parameters from the prior, simulate data, fit, and locate the true value in the
posterior. With draws, the rank is the number of the L = 99 thinned draws below the true value (0 to 99). If the
draws come from the posterior the rank is uniform.

**Models and priors.** All priors are proper.

```r
# mh_2pl: N = 100 persons, J = 5 items
a ~ lognormal(0, 0.5, dim = J)
b ~ normal(0, 1.5, dim = J)
theta ~ normal(0, 1, dim = N) |> quadrature()
y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)

# elgm_glmm, mh_glmm: G = 15 groups, 6 counts per group
b0 ~ normal(0, 1)
tau ~ half_normal(1)
u ~ normal(0, tau, dim = G) |> laplace()        # mh_glmm_quad: |> quadrature()
y ~ poisson(log = b0 + u[g], observed = TRUE)
```

**Quantities.**

- `mh_2pl`: `log(a[1])`, `log(a[2])`, `b[1]`, `b[2]`, `b_mean` (the mean difficulty) and `loglik`, the marginal
  log-likelihood `log p(y | a, b)`. It is computed in the script on a fixed grid of 201 points, not with the
  package's quadrature.
- GLMM: `b0`, `tau`, and for the draws `loglik`, a fixed function of `(b0, tau, y)` that approximates the
  marginal log-likelihood on a grid of 201 points. The grid is coarse when the counts are large, so read
  `loglik` as a pooled test quantity, not as the exact log-likelihood.

**Thinning (MH).** The integrated autocorrelation time tau of the parameters and of the log posterior is
estimated from the kept draws of the four chains (Geyer's initial monotone sequence; `sbc_tau()` in
`sbc_common.R`). Each chain is thinned with the same fixed spacing, counted back from its last draw, to 25 draws,
and one draw is dropped to leave 99. The spacing has to be at least 2 times the largest tau. If it is not, the
replication is run again with 4 times the kept iterations, once.

**ELGM.** There are no draws, so the posterior probability below the true value (the probability integral
transform, PIT) takes the place of the rank. It is turned into a pseudo-rank `floor(100 * PIT)` so that the same
histogram and test apply. Three versions:

- `skew_*`: the default summary. The quantile function is `m + s (z + (z^2 - 1) g / 6)` on the unconstrained
  scale, with the node mean `m`, SD `s` and skewness `g`. The script inverts it at the true value.
- `marg_*`: `jaba_elgm(md, quantiles = "marginal")`, the one-dimensional marginals of aghq.
- `sir_*`: ranks among the first 99 of `jaba_draws(fit, n = 1000, method = "sir", seed = seed)`. These draws are
  resampled with weights from the log posterior itself (with the Laplace layer), so they do not depend on the
  outer grid.

The printed intervals are checked directly as well: how often the truth is below `q025`, between `q025` and
`q500`, between `q500` and `q975`, and above `q975` (expected 0.025, 0.475, 0.475, 0.025; chi-square test with 3
degrees of freedom). `u1` is the first latent variable, from `jaba_latent(fit)`.

**The exact reference.** `sbc_exact_glmm.R` computes the posterior of `(b0, tau)` for the same data without the
package: a grid of 201 x 200 points, with the random intercept of each group integrated by Gauss–Hermite
quadrature with 25 nodes centred at the mode of the integrand. It gives the exact posterior probability below
the true value. `glmm_compare.R` then compares every method with it, replication by replication.

**Tests and figures.** The 100 possible ranks are put in 20 bins of 5. The tables give the chi-square test of
uniform bin counts (19 degrees of freedom). `mean_rank` is the mean rank divided by 99, `max_ecdf_diff` the
largest distance between the ECDF and the uniform ECDF, `cover50` and `cover90` the shares of ranks in the
central 50 and 90 of the 100 rank values. The histograms show the 99% binomial band of one bin. The ECDF plots
show the ECDF of the ranks minus the uniform ECDF with a 95% simultaneous band (found by simulation, as in
Säilynoja, Bürkner & Vehtari, 2022). The rule set before the runs: look for a cause when a p-value is below 0.05
divided by the number of quantities, or when an ECDF leaves its band.

**Seeds.** Replication `i` uses `set.seed(20261224 + i)` for the prior draw and the data, and `seed = 20261224 + i`
in the fit. `mh_2pl` has the same data as the MALA and ChEES-HMC studies in jaba.torch (`bench/sbc`). The GLMM
studies share their data. The second set of GLMM data (`_fresh`) uses `set.seed(50000000 + i)`.

## Results: random-walk MH on the 2PL

Printed by `sbc_mh.R` (`results/mh_2pl_table.csv`). 500 replications, none failed.

```
  quantity   n chisq df p_value mean_rank max_ecdf_diff outside_ecdf_band cover50 cover90
 log(a[1]) 500 17.84 19  0.5331    0.5117         0.044             FALSE   0.530   0.910
 log(a[2]) 500 13.20 19  0.8282    0.4902         0.026             FALSE   0.516   0.894
      b[1] 500 20.24 19  0.3803    0.4990         0.028             FALSE   0.490   0.894
      b[2] 500 19.28 19  0.4390    0.5042         0.032             FALSE   0.550   0.900
    b_mean 500  5.84 19  0.9983    0.4962         0.020             FALSE   0.502   0.890
    loglik 500 13.84 19  0.7929    0.5008         0.016             FALSE   0.502   0.892
```

![](fig/mh_2pl_hist.png)
![](fig/mh_2pl_ecdf.png)

- The spacing was at least 2 tau in all 500 replications (median spacing / tau 6.08, smallest 2.38). One
  replication needed the longer run. The largest tau per replication had a median of 65.8 iterations.
- The acceptance rate of a chain was between 0.089 and 0.384. The largest split R-hat of a replication had a
  median of 1.009 and a maximum of 1.032.
- `jaba_mcmc()` gave the warning "the batch-means error did not level off ... run more iterations" in all 500
  replications, with 10000 kept draws per chain. The ranks show no problem, so in this setting the warning
  fires where nothing is wrong.

## Results: the ELGM grid

### The planned run

Printed by `sbc_elgm.R` (`results/elgm_glmm_table.csv`, `results/elgm_glmm_intervals.csv`). 1000 replications,
none failed.

```
   quantity    n chisq df p_value mean_rank max_ecdf_diff outside_ecdf_band cover50 cover90
    skew_b0 1000 34.80 19 0.01476    0.4969         0.026              TRUE   0.490   0.881
   skew_tau 1000 32.52 19 0.02729    0.4946         0.030              TRUE   0.485   0.867
    marg_b0 1000 29.92 19 0.05283    0.4967         0.024              TRUE   0.484   0.880
   marg_tau 1000 25.20 19 0.15406    0.4981         0.013             FALSE   0.495   0.879
     sir_b0 1000 20.48 19 0.36623    0.4978         0.024              TRUE   0.487   0.876
    sir_tau 1000  6.96 19 0.99442    0.5008         0.013             FALSE   0.514   0.898
 sir_loglik 1000 24.72 19 0.16997    0.4947         0.020             FALSE   0.488   0.887

printed intervals (expected shares 0.025, 0.475, 0.475, 0.025):
 quantity    n below_q025 q025_q500 q500_q975 above_q975 cover95   chisq   p_value
       b0 1000         51       444       480         25   0.924 29.1158 2.117e-06
      tau 1000         49       448       471         32   0.919 26.5684 7.251e-06
  marg_b0 1000         44       454       477         25   0.931 15.3768 1.521e-03
 marg_tau 1000         39       457       471         33   0.928 11.1158 1.112e-02
       u1 1000         22       467       485         26   0.952  0.7453 8.625e-01
```

![](fig/elgm_glmm_hist.png)
![](fig/elgm_glmm_ecdf.png)

Both `b0` and `tau` miss on the low side: the truth is below `q025` about twice as often as it should be.

### The first 1000 data sets

For `b0` this is not an error of the method. The exact posterior, computed without the package for the same
1000 data sets, has the same excess (`sbc_exact_glmm.R`; `glmm_compare.R`):

```
            method    n below_q025 q025_q500 q500_q975 above_q975 cover95  chisq   p_value
          exact b0 1000         47       455       476         22   0.931 20.564 1.297e-04
     elgm k = 5 b0 1000         51       444       480         25   0.924 29.116 2.117e-06
         exact tau 1000         26       473       470         31   0.943  1.541 6.728e-01
    elgm k = 5 tau 1000         49       448       471         32   0.919 26.568 7.251e-06
```

In 47 of the 51 replications where the truth is below the printed `q025` of `b0`, it is also below the exact
2.5% point. The same excess shows in the MH draws, with either inner layer (ECDF outside the band for `b0` in
`mh_glmm` and `mh_glmm_quad`). An exact posterior is calibrated by construction, so this is a property of these
1000 draws of data. With 5000 new data sets the same script gives:

```
== exact posterior on a grid (base R), Poisson GLMM ==
replications kept 5000, failed 0, wall time 21.3 min
 quantity    n chisq df p_value mean_rank max_ecdf_diff outside_ecdf_band cover50 cover90
       b0 5000 13.40 19  0.8175    0.5005        0.0078             FALSE  0.5034   0.902
      tau 5000 15.75 19  0.6738    0.4940        0.0166             FALSE  0.5112   0.905

PIT tails of the exact posterior (expected 0.025, 0.05, 0.25, 0.25, 0.05, 0.025)
          below_0.025 below_0.05 below_0.25 above_0.75 above_0.95 above_0.975
exact_b0        0.024      0.051      0.251      0.245      0.047       0.022
exact_tau       0.027      0.050      0.250      0.239      0.045       0.024
```

The simulated values themselves look ordinary in the first set (19 of the 1000 `b0` below -1.96, 24 above 1.96;
the scaled mean of `u` above 1.96 in 30 and below -1.96 in 23). No cause other than chance was found. A
chi-square of 20.6 on 3 degrees of freedom is a rare draw, and it was found after looking, so it is reported
here as it is.

Because of this the ELGM study was run a second time on new data (the first 1000 of the 5000 above). Both runs
are reported. The comparison with the exact posterior, replication by replication, does not depend on which
data sets were drawn and is the cleaner measure.

### The second run, on new data

`Rscript bench/sbc/sbc_elgm.R 1000 1 elgm_glmm_fresh 50000000`. 1000 replications, none failed.

```
   quantity    n chisq df   p_value mean_rank max_ecdf_diff outside_ecdf_band cover50 cover90
    skew_b0 1000 18.20 19 0.5091179    0.5081         0.032             FALSE   0.530   0.906
   skew_tau 1000 50.24 19 0.0001208    0.4764         0.047              TRUE   0.482   0.859
    marg_b0 1000 13.24 19 0.8260612    0.5074         0.025             FALSE   0.514   0.903
   marg_tau 1000 29.32 19 0.0611155    0.4807         0.039              TRUE   0.494   0.872
     sir_b0 1000 12.40 19 0.8678232    0.5084         0.026             FALSE   0.507   0.895
    sir_tau 1000 28.76 19 0.0698551    0.4874         0.033             FALSE   0.501   0.889
 sir_loglik 1000 16.52 19 0.6223510    0.5075         0.033             FALSE   0.476   0.882

truth in the four intervals of the 95% interval and the median, 1000 replications
            method    n below_q025 q025_q500 q500_q975 above_q975 cover95   chisq   p_value
          exact b0 1000         24       465       488         23   0.953  0.7663 8.575e-01
   elgm default b0 1000         28       459       488         25   0.947  1.2547 7.399e-01
  elgm marginal b0 1000         24       463       487         26   0.950  0.6863 8.764e-01
         exact tau 1000         22       506       448         24   0.954  3.9579 2.660e-01
  elgm default tau 1000         65       460       450         25   0.910 65.7895 3.400e-14
 elgm marginal tau 1000         39       491       443         27   0.934 10.6947 1.350e-02
```

The latent `u[1]` interval covers 0.957 (25 below, 18 above).

![](fig/elgm_glmm_fresh_hist.png)
![](fig/elgm_glmm_fresh_ecdf.png)

### The size of the error, replication by replication

The ELGM posterior probability below the truth minus the exact one (`glmm_compare.R`):

```
first data                                             second data
         mean_diff mean_abs q90_abs max_abs                     mean_diff mean_abs q90_abs max_abs
skew_b0     0.0015   0.0044  0.0095  0.0276            skew_b0     0.0017   0.0045  0.0099  0.0282
skew_tau   -0.0042   0.0142  0.0344  0.1091            skew_tau   -0.0065   0.0158  0.0477  0.1050
marg_b0     0.0012   0.0028  0.0065  0.0264            marg_b0     0.0012   0.0029  0.0066  0.0243
marg_tau   -0.0007   0.0116  0.0239  0.1055            marg_tau   -0.0023   0.0124  0.0252  0.0714
```

By the true value of `tau` (second data; `results/glmm_compare_fresh_by_tau.csv`):

```
              n skew_b0_mean_abs skew_tau_mean_abs skew_tau_max_abs exact_tau_below_0.025 skew_tau_below_0.025
tau <= 0.25 211           0.0042            0.0420           0.1043                0.0332               0.2275
0.25 - 0.5  186           0.0057            0.0111           0.1050                0.0215               0.0323
0.5 - 1     295           0.0048            0.0073           0.0553                0.0237               0.0237
> 1         308           0.0037            0.0087           0.0224                0.0130               0.0130
```

- **`b0`.** The grid is close to exact: the posterior probability is off by 0.0045 on average and by 0.028 at
  most, and the 95% interval covers 0.947 where the exact one covers 0.953.
- **`tau`.** The printed 95% interval covers 0.910 (second data) and 0.919 (first data), where the exact
  posterior covers 0.954 and 0.943. The miss is on the low side and sits where the true `tau` is small: when it
  is at most 0.25, the truth is below the printed `q025` in 22.8% of the replications (exact: 3.3%). The posterior
  of `log(tau)` then has a long left tail that five nodes and three moments do not describe. The posterior
  probability is off by 0.016 on average and by 0.105 at most.
- **`quantiles = "marginal"`** is closer for `tau` (coverage 0.934, mean error 0.012), still short on the low
  side.
- The package says so itself. `print()` shows the note "the log posterior is not Gaussian 2-3 SDs from the mode"
  in 432 (first data) and 484 (second data) of the 1000 replications, and in 99.4% of those with a true `tau` of
  at most 0.25 (first data; `results/elgm_glmm_by_tau.csv`).

### The grid size

`sbc_elgm_k.R`, first data, with the exact row for comparison (`results/glmm_compare_intervals.csv`):

```
            method    n below_q025 q025_q500 q500_q975 above_q975 cover95  chisq   p_value
          exact b0 1000         47       455       476         22   0.931 20.564 1.297e-04
     elgm k = 3 b0 1000         56       423       496         25   0.919 45.061 8.980e-10
     elgm k = 5 b0 1000         51       444       480         25   0.924 29.116 2.117e-06
     elgm k = 9 b0 1000         48       450       476         26   0.926 22.518 5.089e-05
    elgm k = 15 b0 1000         48       455       471         26   0.926 22.076 6.290e-05
         exact tau 1000         26       473       470         31   0.943  1.541 6.728e-01
     elgm k = 3 tau 1000         65       439       457         39   0.896 75.251 3.202e-16
     elgm k = 5 tau 1000         49       448       471         32   0.919 26.568 7.251e-06
     elgm k = 9 tau 1000         39       453       476         32   0.929 10.821 1.273e-02
    elgm k = 15 tau 1000         32       461       475         32   0.936  4.333 2.277e-01
```

More grid points bring `tau` towards the exact counts (65, 49, 39, 32 below `q025`; exact 26). The k = 5 rows
are identical to the planned run, as they should be.

### The draws against the exact posterior

Given the data, the rank of the truth among 99 independent posterior draws is binomial(99, p), with p the exact
posterior probability. So `z = (rank - 99 p) / sqrt(99 p (1 - p))` has mean 0 and SD 1 when the draws are exact.
This test uses the exact posterior of every data set and is much sharper than the rank histogram
(`results/glmm_compare_draws.csv`, first data; replications with p outside (0.02, 0.98) are left out):

```
            draws   n  mean_z     se  sd_z mean_diff   cor
           sir b0 945  0.0774 0.0336 1.033  0.002519 0.990
          sir tau 953  0.0483 0.0343 1.057  0.002033 0.989
       mh_glmm b0 945 -0.0332 0.0326 1.001 -0.001582 0.990
      mh_glmm tau 953  0.1385 0.0319 0.985  0.005690 0.990
  mh_glmm_quad b0 945 -0.0283 0.0329 1.010 -0.001147 0.991
 mh_glmm_quad tau 953 -0.0077 0.0339 1.046 -0.000482 0.989
```

Second data, SIR only: `b0` mean_z 0.046 (se 0.0327, sd_z 1.01), `tau` mean_z 0.118 (se 0.0343, sd_z 1.06).

- **MH with the quadrature layer** agrees with the exact posterior in both parameters (mean_z -0.028 and
  -0.008, each within one standard error).
- **MH with the Laplace layer** agrees in `b0`. In `tau` the ranks are higher than they should be by 0.139 z
  units (4.3 standard errors), which is 0.006 on the probability scale. This is the error of the Laplace
  approximation of the 15 random intercepts: the posterior of `tau` sits slightly too low. It is small next to
  the error of the outer grid.
- **SIR draws** have the same Laplace target. Their shift in `tau` is 0.048 (first data) and 0.118 (second
  data) z units, about 0.002 to 0.004 on the probability scale. `jaba_draws(method = "sir")` warned of a Pareto
  k above 0.7 in 303 and 328 of the 1000 replications.

The rank tables of the two MH runs (`sbc_mh_glmm.R`):

```
== jaba.rtmb jaba_mcmc(method = "mh"), Poisson GLMM (u by laplace) ==
 quantity    n chisq df p_value mean_rank max_ecdf_diff outside_ecdf_band cover50 cover90
       b0 1000 23.00 19 0.23734    0.4937         0.024              TRUE   0.487   0.881
      tau 1000 24.96 19 0.16186    0.5045         0.017             FALSE   0.507   0.900
   loglik 1000 30.72 19 0.04332    0.4943         0.029             FALSE   0.478   0.887
thinning: spacing >= 2 tau in 1000 of 1000 replications; median spacing/tau 6.50, min 2.21

== jaba.rtmb jaba_mcmc(method = "mh"), Poisson GLMM (u by quadrature) ==
 quantity    n chisq df p_value mean_rank max_ecdf_diff outside_ecdf_band cover50 cover90
       b0 1000 30.08 19 0.05079    0.4942         0.026              TRUE   0.486   0.887
      tau 1000 25.12 19 0.15663    0.4983         0.019             FALSE   0.516   0.895
   loglik 1000 25.88 19 0.13357    0.4956         0.022             FALSE   0.484   0.888
thinning: spacing >= 2 tau in 1000 of 1000 replications; median spacing/tau 6.51, min 2.08
```

![](fig/mh_glmm_quad_ecdf.png)

The `b0` ECDF leaves the band in both, on the first data. The exact posterior does the same there
(`fig/exact_glmm_ecdf.png`), so this is the data and not the sampler.

## The test itself

`sbc_selftest.R` runs the same test on a model with a known posterior, 400 simulated studies of 500
replications per case (`results/selftest.csv`):

| Posterior draws | Share of studies with p < 0.05 | with p < 0.05 / 6 |
|---|---|---|
| exact | 0.0625 | 0.0050 |
| exact, autocorrelated chain thinned by the rule above (100 studies) | 0.0500 | 0.0000 |
| SD 5% too small | 0.1100 | 0.0200 |
| SD 10% too small | 0.4000 | 0.1900 |
| SD 20% too small | 0.9825 | 0.9525 |
| SD 10% too large | 0.2550 | 0.0675 |
| SD 20% too large | 0.8875 | 0.6475 |
| mean off by 0.1 posterior SD | 0.1725 | 0.0425 |
| mean off by 0.2 posterior SD | 0.7600 | 0.5500 |
| mean off by 0.3 posterior SD | 0.9950 | 0.9725 |

## What this shows and what it does not

- `jaba_mcmc(method = "mh")` draws from the posterior it is given, within what these tests can see. On the 2PL
  no quantity is near the limit. On the GLMM with the quadrature layer the ranks agree with an exact reference
  computed outside the package. This covers the proposal, the acceptance step, the warmup that stops adapting,
  the transforms with their Jacobians (log for a lognormal and for a half-normal parameter), and chains started
  from different points.
- The rank test with 500 replications finds a posterior SD that is wrong by 20% or a mean that is off by 0.3 SD
  almost surely, and can miss an SD that is wrong by 10% (table above). The comparison with the exact posterior
  on the GLMM is sharper: it would show a shift of about 0.1 z units, 0.004 on the probability scale.
- `jaba_elgm()` is an approximation and the study shows its size in one model. With two outer parameters and
  the default 5 x 5 grid, the location parameter is close to exact. The scale parameter of the random effect is
  not: its printed 95% interval covers about 0.91 to 0.92 instead of 0.95, and the lower limit is too high when
  the true scale is near zero. A larger `k` and `quantiles = "marginal"` both reduce this. The package's own
  tail flag is raised in these cases.
- The Laplace layer adds a small error of its own in the scale parameter (0.006 on the probability scale here,
  with 6 Poisson counts per group).
- One set of 1000 simulated data sets can be unusual by chance, as the first one was for `b0`. A rank histogram
  from one run cannot tell this from a small error of the method. An exact reference, where one can be computed,
  can.
- Not shown: other models, more than two outer parameters, sparse grids, binary data (where Laplace is weaker),
  and anything about the other inference routes listed under "Not covered".

## Files

| File | Content |
|---|---|
| `sbc_common.R` | helpers: tau, thinning, ranks, chi-square test, ECDF band, figures (base R only; the same file is in the other packages) |
| `sbc_mh.R` | random-walk MH on the 2PL |
| `sbc_elgm.R` | the ELGM grid on the Poisson GLMM: default summary, aghq marginals, SIR draws, printed intervals |
| `sbc_elgm_k.R` | the same replications with k = 3, 5, 9, 15 |
| `sbc_mh_glmm.R` | random-walk MH on the same GLMM, `u` by Laplace or by quadrature |
| `sbc_exact_glmm.R` | the exact posterior of the GLMM on a grid, base R only |
| `glmm_compare.R` | every GLMM method against the exact posterior (reads saved results) |
| `elgm_breakdown.R` | tail frequencies of the planned ELGM run (reads saved results) |
| `sbc_selftest.R` | the helpers on a model with a known posterior |
| `results/<study>.rds` | written by the scripts, not kept in the repository: the contents of the CSV files, the settings and the session information |
| `results/<study>_ranks.csv`, `_info.csv`, `_table.csv`, `_intervals.csv`, `.log` | the same as text, and the time of every replication |
| `results/glmm_compare*.csv`, `elgm_glmm_*tails.csv`, `elgm_glmm_by_tau.csv` | the comparison tables |
| `fig/<study>_hist.png`, `_ecdf.png` | the figures |

Studies: `mh_2pl`, `elgm_glmm`, `elgm_glmm_k`, `elgm_glmm_fresh`, `mh_glmm`, `mh_glmm_quad`, `exact_glmm`,
`exact_glmm_fresh`.

## Running it again

From the package root, with jaba.rtmb installed (the ELGM studies also need aghq and mvQuad):

```sh
Rscript bench/sbc/sbc_mh.R 500 5
Rscript bench/sbc/sbc_elgm.R 1000 1
Rscript bench/sbc/sbc_elgm_k.R 1000 1
Rscript bench/sbc/sbc_mh_glmm.R 1000 6 mh_glmm laplace
Rscript bench/sbc/sbc_mh_glmm.R 1000 6 mh_glmm_quad quadrature
Rscript bench/sbc/sbc_exact_glmm.R 1000 1
Rscript bench/sbc/sbc_exact_glmm.R 5000 1 exact_glmm_fresh 50000000
Rscript bench/sbc/sbc_elgm.R 1000 1 elgm_glmm_fresh 50000000
Rscript bench/sbc/glmm_compare.R
Rscript bench/sbc/glmm_compare.R _fresh
Rscript bench/sbc/elgm_breakdown.R
Rscript bench/sbc/sbc_selftest.R
```

The first two arguments are the number of replications and the number of cores (`parallel::mclapply`, so not on
Windows). Set `OMP_NUM_THREADS=1` so that each replication uses one thread. With `SBC_CACHE=<dir>` the scripts
that take it (`sbc_mh_glmm.R`, `sbc_exact_glmm.R`) save every finished replication and go on from there.

Wall time on a 10-core Apple M-series machine that was busy with other jobs (load 7 to 17):

| Study | Cores | Wall time | Median per replication |
|---|---|---|---|
| `mh_2pl` | 5 | 39.6 min | 23.0 s |
| `elgm_glmm` | 1 | 39.0 min | 2.2 s |
| `elgm_glmm_fresh` | 1 | 30.5 min | 1.8 s |
| `elgm_glmm_k` | 1 | 6.3 min | 0.36 s |
| `mh_glmm` | 1, then 6 | 31.6 min for the first 400, 7.5 min for the other 600 | 4.4 s |
| `mh_glmm_quad` | 6 | 6.5 min | 2.2 s |
| `exact_glmm` | 1 | 3.9 min | |
| `exact_glmm_fresh` | 1 | 21.3 min | |

`results/mh_glmm.log` holds the 600 replications of the second part only. The first 400 came from the cache,
and their times are in `results/mh_glmm_info.csv`.

`bench` is in `.Rbuildignore`, so this folder is not part of the built package.
