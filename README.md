# jaba.rtmb: Just Another Bayesian Approximation on RTMB

jaba.rtmb fits statistical models with RTMB. You write the model in an R-embedded syntax (`jaba_model()`). jaba.rtmb translates it into its own intermediate representation (IR), generates a vectorized RTMB objective function, and hands it to RTMB's automatic differentiation and Laplace approximation.

It is an engine, not a new estimator. Every integration method is an existing tool. jaba.rtmb does three things:

- It lets each unknown use its own integration method: adaptive quadrature, a fixed grid, an exact sum over classes, or Laplace.
- It puts these layers together. Persons go in the inner layer, effects with rich information (random items, groups, raters) in a Laplace layer, and means and variances in the outer layer, fitted by ML, ELGM or MCMC.
- It fits models in modules (`|> cut()`): a measurement module first, then the structural part with the measurement estimates fixed and the standard errors corrected.

Version: 0.9.3. See [NEWS.md](NEWS.md) for the changes in each version.

Status: under development. The interface may still change, the package is not on CRAN, and there is no paper describing it yet.

## Installation

R 4.4 or later. jaba.rtmb needs jaba.ir (the model language) and RTMB.

```r
# install.packages("remotes")
remotes::install_github("jiewenTsai/jaba.ir")
remotes::install_local("jaba.rtmb")     # the folder of this package
library(jaba.rtmb)
```

The functions are `jaba_model()` to write a model, `jaba()` to build it, and `jaba_ml()`, `jaba_elgm()`, `jaba_mcmc()` and `jaba_vi()` to estimate it. Messages start with `jaba.rtmb:` and the options with `jaba.rtmb.` (for example `options(jaba.rtmb.quad_tape = "expand")`).

## Related packages

| Package | What it does |
|---|---|
| jaba.ir | The model language `jaba_model()`, the graph intermediate representation, the transforms and the declaration-level graph plan. Every other package reads it |
| jaba.rtmb | This package. The RTMB engine: each unknown gets its own integration method (quadrature, grid, sum, Laplace); the outer layer is fitted by ML, ELGM or MCMC |
| jaba.torch | The R torch engine. Writes a model as a lumos functional model: MML, MAP, Laplace, variational inference and sampling |
| lumos | Float64 torch primitives, bijectors, quadrature and batched engines under jaba.torch |
| jaba | Conditional updates planned from the graph: Gibbs sampling and ECM, with a C++ core |
| jaba.code | Writes a jaba model's sampler or ECM as plain R code; the message graph and the rules can be edited |
| libjaba | Header-only C++ core (Polya-Gamma, truncated normal, ordinal responses, elementary symmetric functions) that jaba links to |

## Quick start

A 2PL on the LSAT7 data. The data are in long format, one row per response:

```r
library(jaba.rtmb)
y_wide <- as.matrix(mirt::expand.table(mirt::LSAT7))
n_person <- nrow(y_wide)
n_item <- ncol(y_wide)
lsat7 <- list(
  y = as.vector(y_wide),
  person = rep(seq_len(n_person), times = n_item),
  item = rep(seq_len(n_item), each = n_person),
  n_person = n_person,
  n_item = n_item
)

twopl <- jaba_model({
  log_a ~ normal(0, 1, dim = n_item)
  b ~ normal(0, 2, dim = n_item)
  theta ~ normal(0, 1, dim = n_person) |> quadrature()
  y ~ bernoulli(logit = exp(log_a[item]) * (theta[person] - b[item]), observed = TRUE)
})

fit <- jaba(twopl, data = lsat7, method = "bayes")
fit            # posterior means, SDs and quantiles of log_a and b; theta by adaptive quadrature with 10 points
```

`method = "map"` gives the mode of the same posterior, in under a second. `method = "ml"` gives maximum likelihood without the priors:

```r
fit_ml <- jaba(twopl, data = lsat7, method = "ml")
fit_ml            # -logLik 2658.806 (mirt: 2658.805)
summary(fit_ml)   # estimates and standard errors
```

## Writing a model

The statements are vectorized, in the style of PyMC and Stan. There are no `for` loops, and the order of the statements does not matter.

- `x ~ dist(..., dim = n)` declares a random variable. `x` is observed when it is in `data`, and its statement then has to say `observed = TRUE`; otherwise it is unknown. With `dim = n` the statement runs over `1:n`, and names of length `n` in it are indexed element by element: `b[item]` means `b[item[i]]`. `dim = c(n_item, 3)` gives a matrix, and `b[item, ]` takes its rows.
- `x <- expression` is deterministic.
- `x ~ dist(...) |> method()` is an unknown that is integrated out, and the pipe says how.
- An unknown without a pipe is an outer-layer parameter. Under ML only the range of its prior is used (`half_normal` keeps a SD positive). The Bayesian fits use the whole prior.

| Pipe | Integration |
|---|---|
| `\|> quadrature(points = )` | Adaptive Gauss–Hermite quadrature per unit, for any number of correlated elements per unit. Without `points`: 10 per dimension up to 3 dimensions, 7 for 4, 4 from 5 on |
| `\|> grid(nodes = )` | A fixed grid, summed directly (sequential reduction) |
| `\|> laplace()` | Laplace approximation |
| `\|> enumerate()` | Exact sum over the values of a discrete unknown (latent classes, attribute profiles) |
| `\|> variational(q = )` or `\|> vi(q = )` | Gaussian variational approximation |
| `\|> cut(se = )` | Estimated from the measurement module only, then fixed (see below) |
| `\|> fix(values)` | Some elements fixed at given values (`NA` leaves an element free). The values must lie in the range of the prior |

Distributions use the parameter names of PyMC and Stan: `normal(mu, sigma)`, `lognormal`, `half_normal`, `student_t(nu, mu, sigma)`, `logistic`, `exponential`, `gamma(alpha, beta)`, `weibull`, `beta`, `beta_proportion(mu, phi)`, `uniform(lower, upper)`, `bernoulli(p =, logit =, probit =)`, `binomial(n, ...)`, `poisson(mu =, log =)`, `negative_binomial`, `zero_inflated_poisson`, `categorical(p =, logit =)`, `ordered_logistic(eta, cutpoints)`, `ordered_probit`, `partial_credit(eta, steps, disc =)`, `shash`, `asymmetric_laplace`, `multi_normal(mu, cov =)`, `lkj_corr`, `dirichlet`, `wishart`, `inv_wishart`, `random_walk`, `ar1` and `loglik`. See `?jaba_model`.

Links that overflow in double precision (`logit`, `probit`, `exp`, softmax) are computed on the log scale.

## Fitting and results

`jaba(model, data, method = )` builds the model and fits it in one call:

| `method` | Outer layer |
|---|---|
| `"bayes"` | The posterior by ELGM: adaptive Gauss–Hermite quadrature over the outer parameters (`jaba_elgm()`, `k = ` points per dimension, sparse grids for many parameters) |
| `"mcmc"`, `"stan"` | The posterior by Metropolis–Hastings or by NUTS through tmbstan (`jaba_mcmc()`) |
| `"map"` | The mode of the posterior (empirical Bayes), on the scale that `coef()` shows |
| `"ml"` | Maximum likelihood (`jaba_ml()`) |
| `"vi"` or `"variational"` | Gaussian variational approximation of the latent variables, maximum likelihood for the outer parameters (`jaba_vi()`) |

Without `method`, `jaba()` returns the Bayesian model, and `jaba_elgm()`, `jaba_mcmc()` or `jaba_ml()` fits it. `jaba_ml()` leaves the priors out. `inits =` gives starting values, `control =` engine settings.

Results: `print()`, `summary()` (with `scale = "original"`), `coef()`, `vcov()`, `logLik()`, `anova()`, `AIC()`, `BIC()`, `jaba_values()`, `smooth_curve()`, `jaba_delta()` and `jaba_wald()` (delta-method SEs and Wald tests of functions of the estimates), `jaba_fit_indices()`, `jaba_casewise()` (per-unit log-likelihoods, scores, EAPs and posterior SDs), `jaba_ipcr()`, `post_class()`, `jaba_rotate()`, `fitted()`, `residuals()`, `predict()` and `simulate()`. For Bayesian fits: `jaba_draws()`, `jaba_moment()` and the log marginal likelihood.

jaba.rtmb also checks its own work and says so in `print()`:

- The number of quadrature points. `jaba_ml()` computes how many joint SEs the estimate would move with more points, and refits with twice the points when the shift exceeds 0.1 SE.
- The integral itself. With one latent variable per person, the log-likelihood at the estimate is compared with a fine grid. When `quadrature()` is off (steep curves, bends such as `min(theta, b)`, a posterior with two peaks, a slope running to infinity), the model is refitted on a fixed grid with a message. `laplace()` and `grid()` give a warning with the size of the error. With two latent variables per person, `quadrature()` also gives a warning only.
- Convergence, by the Newton decrement (distance to the optimum in joint SEs).
- Estimates on a bound, running off to infinity, or on a flat ridge. `summary()` gives their SEs as `NA` with a reason. The ridge check is numerical (the smallest eigenvalue of the scaled Hessian below 1e-3, then a step along that direction to see whether the likelihood really is flat), so it is a safeguard and not a proof that a model is identified.
- Wald intervals that are too narrow (`attr(, "wald_ratio")` in `summary()`).
- For ELGM, the tails of the outer posterior, the sensitivity of the grid, and the grid against importance sampling.

## A few models

Random intercepts and slopes (log-likelihood −875.9697, equal to `lme4::lmer(Reaction ~ Days + (Days | Subject), REML = FALSE)`):

```r
ss <- lme4::sleepstudy
sleep <- list(y = ss$Reaction, time = ss$Days, subj = as.integer(ss$Subject), n_subj = 18)
growth <- jaba_model({
  beta0 ~ normal(0, 1000)
  beta1 ~ normal(0, 1000)
  sigma ~ half_normal(100)
  Sigma ~ inv_wishart(3, diag(2))
  u ~ multi_normal(c(0, 0), cov = Sigma, dim = n_subj) |> laplace()
  y ~ normal(beta0 + u[subj, 1] + (beta1 + u[subj, 2]) * time, sigma, observed = TRUE)
})
fit <- jaba(growth, data = sleep, method = "ml",
  inits = list(beta0 = 250, beta1 = 10, sigma = 25, Sigma = diag(c(500, 30))))
```

A binomial GLMM with Bayesian fitting (Seeds):

```r
seeds <- list(
  r = c(10, 23, 23, 26, 17, 5, 53, 55, 32, 46, 10, 8, 10, 8, 23, 0, 3, 22, 15, 32, 3),
  n = c(39, 62, 81, 51, 39, 6, 74, 72, 51, 79, 13, 16, 30, 28, 45, 4, 12, 41, 30, 51, 7),
  x1 = c(rep(0, 11), rep(1, 10)),
  n_plate = 21
)
seeds_model <- jaba_model({
  alpha0 ~ normal(0, 10)
  alpha1 ~ normal(0, 10)
  sigma ~ half_normal(1)
  b ~ normal(0, sigma, dim = n_plate) |> laplace()
  r ~ binomial(n, logit = alpha0 + alpha1 * x1 + b, observed = TRUE)
})
fit <- jaba(seeds_model, data = seeds, method = "bayes", k = 5)
fit   # posterior means and quantiles, log p(y) -72.51, checked by importance sampling
```

Graded response model (equals `mirt(Science, 1, "graded")`):

```r
grm <- jaba_model({
  a ~ lognormal(0, 1, dim = n_item)
  kappa ~ normal(0, 5, dim = c(n_item, 3)) |> ordered(axis = 2)
  theta ~ normal(0, 1, dim = n) |> quadrature()
  y ~ ordered_logistic(a[item] * theta[person], kappa[item, ], observed = TRUE)
})
```

`partial_credit(theta[person], delta[item, ], disc = a[item])` gives the GPCM, and without `disc` the PCM.

A normal mixture with the class summed out:

```r
mix <- jaba_model({
  p ~ dirichlet(rep(1, n_class))
  mu ~ normal(0, 10, dim = n_class)
  sigma ~ half_normal(5)
  z ~ categorical(p, dim = n) |> enumerate()
  y ~ normal(mu[z], sigma, observed = TRUE)
})
```

DINA-type model with K binary attributes per person, summed over the 2^K profiles:

```r
dina <- jaba_model({
  pk ~ beta(1, 1, dim = K)
  alpha ~ bernoulli(p = pk, dim = c(n, K)) |> enumerate()
  g ~ normal(0, 3, dim = n_item)
  mastery <- prod(alpha[person, ]^Q[item, ])
  y ~ bernoulli(p = mastery * 0.9 + (1 - mastery) * plogis(g[item]), observed = TRUE)
})
```

An AR(1) process with measurement error (equals the ARMA(1, 1) of `arima()`):

```r
ar_model <- jaba_model({
  mu ~ normal(0, 10)
  rho ~ uniform(-1, 1)
  sigma ~ half_normal(5)
  sigma_y ~ half_normal(5)
  x ~ ar1(rho, sigma, dim = n_t) |> laplace()
  y ~ normal(mu + x, sigma_y, observed = TRUE)
})
```

## Three layers: random item parameters

The two-parameter partial credit model with random item parameters has three layers. `theta` is integrated out by quadrature per person, the item parameters by Laplace, and their means and SDs are estimated in the outer layer:

```r
tppcm_random <- jaba_model({
  mu_a ~ normal(0, 1)
  sigma_a ~ half_normal(1)
  mu_b ~ normal(0, 3, dim = 3)
  sigma_b ~ half_normal(2)
  log_a ~ normal(mu_a, sigma_a, dim = c(n_item, 3)) |> laplace()
  b ~ normal(mu_b, sigma_b, dim = c(n_item, 3)) |> laplace()
  theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 10)
  y ~ partial_credit(theta[person], b[item, ], disc = exp(log_a[item, ]), observed = TRUE)
})
```

Once `theta` is integrated out, every item parameter depends on every other through the persons, so the Laplace block is dense. TMB's sparse Hessian tape is then slow and large. jaba.rtmb 0.7.0 has a structured Laplace layer for this case (Louis' identity for the Hessian, adjoint gradient). `control = list(laplace_engine = "auto")` picks it when the block is dense and has at least 20 elements. Its value and gradient equal TMB's to rounding. With 400 persons and 10 items, `jaba(method = "ml")` takes about 43 s (TMB: 961 s), and `jaba(method = "bayes", k = 3)` finishes with 1.6 GB of memory (TMB stopped after 11.9 GB). The tutorial [tppcm-random-items](tutorials/tppcm-random-items.md) compares the two engines.

## Modular estimation: `cut()`

`|> cut()` marks parameters that the measurement module alone should determine. Below, the item difficulties come from the Rasch model alone, and the school model (`u`, `gamma`, `tau`, `sw`) cannot change them:

```r
rasch_schools <- jaba_model({
  b ~ normal(0, 5, dim = n_item) |> cut()
  gamma ~ normal(0, 5)
  tau ~ half_normal(2)
  sw ~ half_normal(2)
  u ~ normal(gamma * z, tau, dim = n_school) |> laplace()
  theta ~ normal(u[school], sw, dim = n_person) |> quadrature()
  y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
})
# schools: a list with y, person, item, school (of each person), z (a school covariate)
# and the sizes n_person, n_item, n_school
fit_cut <- jaba(rasch_schools, data = schools, method = "ml")
summary(fit_cut)
```

jaba.rtmb fits the measurement module first (here a Rasch model with a free SD of `theta`), moves the estimates of `b` into the data, and fits the rest. On simulated data (30 schools of 20 persons, 6 items) this takes 2.3 s. The estimates equal those of the full model when it is correctly specified (`gamma` 0.361, `tau` 0.402, `sw` 0.974). The second-step SEs without correction are too small (`sw` 0.067 against 0.071). `cut(se = )` chooses the standard errors:

| `se` | Method | When |
|---|---|---|
| `"auto"` (default) | Chosen by the number of independent units | `"sandwich"` with 100 or more, `"md"` with 20 to 99 (`"corrected"` if a unit's leverage is above 0.75), `"corrected"` with fewer than 20 |
| `"corrected"` | Two-step correction (Murphy and Topel 1985) | About 10 independent units, or with `jaba_pbmi()` |
| `"naive"` | Second step only, measurement estimates treated as known | For comparison |
| `"sandwich"` | Stacked M-estimator | Many independent units |
| `"md"` | Sandwich with the Mancl and DeRouen (2001) small-sample correction | About 20 to 40 clusters |

`method = "bayes"` gives the cut posterior, `jaba_pbmi()` a posterior bootstrap, and `cut(feedback = TRUE)` prints how far the full model would move the cut parameters. `|> fix()` before `|> cut()` keeps the units of a marker indicator.

## Choosing the integration method

- Give person abilities to `quadrature()`. Each one has information from only J items, so Laplace treats a skewed posterior as normal, and the error spills into outer parameters such as the variance of theta.
- Give effects with rich information (many observations per unit: schools, raters, items answered by many persons) to `laplace()`. A fixed grid has only one or two points inside a very narrow posterior.
- Sum discrete unknowns exactly with `enumerate()`.
- When the scale of a latent variable is estimated, `quadrature()` adapts to it. With `grid()`, write it non-centred (`z ~ normal(0, 1)` and `sigma * z` in the likelihood) so the grid does not get coarser as `sigma` changes.

[tutorials/details.md](tutorials/details.md) describes the layers, the grid checks, the standard errors and the Bayesian outer layer in detail.

## Tutorials and examples

[`tutorials/`](tutorials/README.md) compares jaba.rtmb with tppcm/TAM, birtRcpp, birt, kits, GDINA, mclust and lcmm, and with 25 examples of the Mplus User's Guide (regression, Tobit, multinomial and zero-inflated models, path analysis, CFA, IRT, growth models, survival, LCA and LPA). Each compares the estimates, the standard errors and the time. [tppcm-random-items](tutorials/tppcm-random-items.md) is the three-layer TPPCM.

## Other front ends

- `jaba_rtmb(f, parameters, sr = "theta", random = ...)` wraps a hand-written RTMB objective, so the same estimators work on it.
- BUGS code, as written for JAGS, WinBUGS and nimble, is read by the separate package [jabaBugs](https://github.com/jiewenTsai/jabaBugs). From 0.7.0 `jaba()` takes only models from `jaba_model()`.

## Theoretical basis

- ELGM: Stringer, Brown & Stafford (2023, *JCGS* 32(1), 84–98). Laplace in the inner layer, adaptive quadrature over low-dimensional hyperparameters in the outer layer.
- Sequential reduction inside RTMB: Cahill, Thorson & Kristensen (2026, arXiv:2609.13333, preprint). jaba.rtmb's grids and exact sums belong to this line. Statistical source: Ogden (2015).
- RTMB/TMB: Kristensen, Nielsen, Berg, Skaug & Bell (2016, *JSS* 70(5)), doi:10.18637/jss.v070.i05.
- Adaptive quadrature centred at the posterior moments: Naylor & Smith (1982, *Applied Statistics* 31(3), 214), doi:10.2307/2347995, and Rabe-Hesketh, Skrondal & Pickles (2005, *Journal of Econometrics*), doi:10.1016/j.jeconom.2004.08.017. Grid accuracy: Bilodeau, Stringer & Tang (2026, *Bernoulli*), doi:10.3150/25-bej1884.
- Two-step standard errors: Murphy & Topel (1985). Small-sample sandwich: Mancl & DeRouen (2001).
- More sources are listed in [tutorials/details.md](tutorials/details.md).

## Tests

`tests/testthat` is layered: structure, derivatives (AD against numerical), integration (grids and sums against closed forms), reference values (mirt, lavaan, lme4 and others, frozen in `testdata/`), and slow engine checks that run only with `JABA_TEST_LEVEL=5`. `bench/golden/` freezes the objective values of 813 models. It is a regression snapshot (jaba.rtmb against its own earlier results), not a comparison with other software.

```sh
Rscript -e 'testthat::test_local(".")'
JABA_TEST_LEVEL=5 Rscript -e 'testthat::test_local(".")'
```

## Known limitations

- A unit with many latent dimensions is costly: the quadrature grid has points^d nodes per unit.
- A Laplace variable inside a block summed by `enumerate()` gives a multimodal integrand. jaba.rtmb stops with an error. Use `quadrature()` for it, or integrate it analytically.
- Several `enumerate()` variables with the same unit are summed over all their combinations, so the number of terms grows fast. Variables with different units (classes of persons and of items) stop. A Markov chain of classes over many time points is not implemented.
- RTMB records one branch of a comparison. A model that compares or rounds a parameter or a latent variable (`step()`, `floor()`, `%%`, `ifelse(theta > 0, ...)`) stops, also when your own function does it. Comparisons of data and of classes work, and so do `max()`, `min()`, `pmax()`, `pmin()` and `abs()`, which have a bend but no jump.
- With three or more latent variables per person, or `quadrature()` on top of a Laplace layer, the integral is not compared with a fine grid; the comparison with fewer points still runs. A model with `max()`, `min()` or `abs()` of such a variable gives a warning.
- With a Laplace layer, the outer Hessian comes from differences of the AD gradient, which is slow when there are many outer parameters.
- WLSMV and other least-squares estimators are not likelihoods and are not in jaba.
- `asymmetric_laplace()` (quantile regression) and `double_exponential()` likelihoods have a kink at every observation. The estimates are exact (they match `quantreg::rq()` to 1e-7 in the tests), but there are no standard errors: the Hessian misses the kinks, so `summary()` gives `NA`. Use a bootstrap. With a Laplace layer (random effects integrated by Laplace) the nonsmooth method is not used, because that layer needs second derivatives; do not rely on such a fit.
- The default starting values of a mixture are the same for every class. When the fit stops where all or some of the classes have the same parameters, `jaba_ml()` tries four random starting points and says so. It does not detect other local maxima. Use a larger `n_starts` for a final analysis.
- `fitted()` and `predict()` give the mean of `y` at one point of the latent variables (conditional modes, posterior means, or the population mean), not an average over their distribution. They cover `jaba_fit` objects (ML and MAP), not `jaba_elgm()` and `jaba_mcmc()` results, and stop for `loglik()` outcomes and registered densities. `predict()` gives no standard errors.
- `jaba_elgm()` gives a too narrow interval for a standard deviation near zero (see `?jaba_elgm` for the measured coverage). Use `jaba_mcmc()` there.
- There is no REML. Mixed models are fitted by maximum likelihood, so compare with `lme4::lmer(..., REML = FALSE)`.
- `nobs()` is the number of units when the model has a latent variable per unit (persons, subjects), as in mirt and lavaan, and `BIC()` uses it. lme4 and glmmTMB count rows, so their BIC differs for the same log-likelihood (sleepstudy: 18 subjects here, 180 rows there).
- `summary(fit, scale = "original")` gives no z and p for standard deviations and variances: 0 is on the boundary of the parameter space, where the Wald test does not hold. Use a likelihood-ratio test with the boundary-aware reference.

## License

jaba.rtmb is free software under the GNU General Public License, version 3 or later (GPL (>= 3)); see [LICENSE.md](LICENSE.md). Copyright (C) 2026 Jie-Wen Tsai.

jaba.rtmb calls, but does not include, RTMB (GPL (>= 2)) and TMB (GPL-2).
