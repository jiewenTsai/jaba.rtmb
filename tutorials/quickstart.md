# jaba quick start

Write the model with `jaba_model({ ... })`, then fit it with one call to `jaba()`. jaba integrates the latent variables (abilities, random effects, latent classes) out of the likelihood instead of sampling them. The results equal those of `lm()`, `lmer()` or `mirt`, and are usually much faster than JAGS.

The statements are vectorized, in the style of PyMC and Stan. There are no `for` loops, and the order of the statements does not matter. The data are in long format, one row per observation.

A Chinese version is in [quickstart-zh.md](quickstart-zh.md).

## 0. Five terms

| Term | Meaning |
|---|---|
| Parameter | An unknown to estimate: a regression coefficient, an item difficulty, a variance. Its size does not grow with the sample |
| Latent variable | One unobserved value per person (or group): an IRT ability, a random intercept, a latent class. More persons, more of them |
| Integrate out | Instead of estimating each person's latent value, average over all its possible values, leaving only the parameters. `lmer()` and `mirt` do the same |
| ML | Maximum likelihood: the parameter values under which the data are most probable. `lm()`, `lmer(REML = FALSE)` and `mirt()` are ML |
| Prior | The distribution of a parameter, `b0 ~ normal(0, 100)`. Under ML only its range is used (`half_normal` keeps an SD positive). Bayesian fitting (section 4) uses the values too |

## 1. First example: regression

```r
library(jaba.rtmb)

cars <- list(mpg = mtcars$mpg, wt = mtcars$wt, hp = mtcars$hp)

reg <- jaba_model({
  b0 ~ normal(0, 100)
  b1 ~ normal(0, 100)
  b2 ~ normal(0, 100)
  sigma ~ half_normal(100)
  mpg ~ normal(b0 + b1 * wt + b2 * hp, sigma, observed = TRUE)
})

fit <- jaba(reg, data = cars, method = "ml")
fit
summary(fit)
```

```
jaba ML fit: -logLik 74.326169, convergence 0, max |gradient| 6.3e-07, 0.00 s
  parameters (estimated):            b0, b1, b2, sigma
  summary() for estimates and standard errors
```

−logLik 74.326 equals `logLik(lm(mpg ~ wt + hp, mtcars))`. A fit is good when `convergence` is 0 and `max |gradient|` is small (below 0.001). Otherwise `fit` prints a note.

Four rules:

1. `mpg` is in `data`, so it is observed, and its line says so with `observed = TRUE` (the model stops without it, so that a misspelled name in `data` cannot turn an observed variable into an unknown one without notice). `b0`, `b1`, `b2` and `sigma` are not in `data`, so they are unknowns. Each unknown needs its own `~` line. A name that is neither in `data` nor declared stops with "`b0` is used before it is defined".
2. One list for everything: data, covariates and sizes such as `n_subj`. A vector of the same length as `mpg` is used row by row.
3. No starting values are needed. If a fit fails, give some: `jaba(reg, data = cars, method = "ml", inits = list(b0 = 20))`.
4. `normal(mu, sigma)` takes the standard deviation, as in PyMC and Stan (not the precision of BUGS).

## 2. Models with latent variables

A latent variable is an unknown with one value per person or group. Declare it with `dim =` and say how to integrate it out with a pipe:

| Pipe | Integration |
|---|---|
| `\|> quadrature()` | Adaptive quadrature per person or group (10 points per dimension) |
| `\|> laplace()` | Laplace approximation (crossed designs, many dimensions per person) |
| `\|> enumerate()` | Exact sum over the values of a discrete unknown (latent classes) |

### Random intercept and slope (lmer)

`lmer(Reaction ~ Days + (1 | Subject) + (0 + Days | Subject), REML = FALSE)`:

```r
ss <- lme4::sleepstudy
sleep <- list(rt = ss$Reaction, days = ss$Days, subj = as.integer(ss$Subject), n_subj = 18)

sleep_model <- jaba_model({
  b0 ~ normal(0, 1000)
  b1 ~ normal(0, 1000)
  sigma ~ half_normal(100)
  tau0 ~ half_normal(100)
  tau1 ~ half_normal(100)
  u0 ~ normal(0, tau0, dim = n_subj) |> quadrature()
  u1 ~ normal(0, tau1, dim = n_subj) |> quadrature()
  rt ~ normal(b0 + u0[subj] + (b1 + u1[subj]) * days, sigma, observed = TRUE)
})

fit <- jaba(sleep_model, data = sleep, method = "ml")
fit
```

```
jaba ML fit: -logLik 876.001628, convergence 0, max |gradient| 0.00014, 1.22 s
  parameters (estimated):            b0, b1, sigma, tau0, tau1
  integrated out (quadrature, 10 pts): u0, u1
  summary() for estimates and standard errors
```

`u0` has one value per subject (`dim = n_subj`), and `u0[subj]` picks the value of each row's subject. The result equals lmer (−876.002).

### Factor predictors and a Poisson GLMM (glmer)

`glmer(TICKS ~ 0 + YEAR + (1 | BROOD), family = poisson)`. The simplest way to code a factor predictor is one intercept per level, `b[year]`. The factor goes into the list as it is, and jaba uses its codes 1, 2, 3:

```r
gt <- lme4::grouseticks
brood <- droplevels(gt$BROOD)
ticks <- list(ticks = gt$TICKS, year = gt$YEAR, brood = brood, n_brood = nlevels(brood))

ticks_model <- jaba_model({
  b ~ normal(0, 10, dim = 3)
  tau ~ half_normal(10)
  u ~ normal(0, tau, dim = n_brood) |> quadrature()
  ticks ~ poisson(log = b[year] + u[brood], observed = TRUE)
})

fit <- jaba(ticks_model, data = ticks, method = "ml")
```

For an intercept plus contrasts (as in `TICKS ~ YEAR`), fix the first level at 0 with `|> fix()`:

```r
  b0 ~ normal(0, 10)
  d ~ normal(0, 10, dim = 3) |> fix(c(0, NA, NA))
  ticks ~ poisson(log = b0 + d[year] + u[brood], observed = TRUE)
```

glmer's default (`nAGQ = 1`) is the Laplace approximation. jaba uses 10 quadrature points per group, which is more accurate, so the log-likelihoods can differ by a few tenths (−1014.89 here, glmer −1015.29). The estimates equal `glmer(..., nAGQ = 10)` (tau 1.2754 in both). glmer's log-likelihood with `nAGQ > 1` omits a constant (it prints −549.39), so do not compare with it.

### IRT: Rasch and 2PL

The responses go in long format: `y`, `person` and `item`, one row per response.

```r
y_wide <- as.matrix(mirt::expand.table(mirt::LSAT7))   # 1000 persons x 5 items
n_person <- nrow(y_wide)
n_item <- ncol(y_wide)
lsat7 <- list(
  y = as.vector(y_wide),
  person = rep(seq_len(n_person), times = n_item),
  item = rep(seq_len(n_item), each = n_person),
  n_person = n_person,
  n_item = n_item
)

# Rasch: all slopes 1, estimate the difficulties b and the SD of ability
rasch <- jaba_model({
  b ~ normal(0, 2, dim = n_item)
  s_theta ~ half_normal(2)
  theta ~ normal(0, s_theta, dim = n_person) |> quadrature()
  y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
})
fit <- jaba(rasch, data = lsat7, method = "ml")
```

−logLik 2664.901, as `mirt(..., "Rasch")`.

In the 2PL the slopes are estimated, so the SD of ability is fixed at 1 (otherwise the slopes and the SD cannot be told apart). The slopes are positive, so the model writes them as `exp(log_a)`:

```r
twopl <- jaba_model({
  log_a ~ normal(0, 1, dim = n_item)
  b ~ normal(0, 2, dim = n_item)
  theta ~ normal(0, 1, dim = n_person) |> quadrature()
  y ~ bernoulli(logit = exp(log_a[item]) * (theta[person] - b[item]), observed = TRUE)
})
fit <- jaba(twopl, data = lsat7, method = "ml")
```

−logLik 2658.806 (mirt 2658.805).

Without the pipe, `theta` would be 1000 parameters estimated one by one. jaba warns that `theta` has 1000 elements and will be estimated one by one. When in doubt, read the list that `fit` prints: per-person quantities belong under `integrated out` or `summed over classes`, not `parameters`.

### Latent class analysis

```r
lca <- jaba_model({
  pi ~ dirichlet(c(1, 1))                        # class proportions, summing to 1
  p ~ uniform(0, 1, dim = c(2, n_item))          # probability that class k answers item j correctly
  z ~ categorical(pi, dim = n_person) |> enumerate()
  y ~ bernoulli(p = p[z[person], item], observed = TRUE)
})
fit <- jaba(lca, data = lsat7, method = "ml", inits = list(p = matrix(c(0.3, 0.7), 2, n_item)))
post_class(fit)   # each person's class probabilities (1000 x 2)
```

`z` is discrete, so `enumerate()` sums over the two classes exactly. The starting values of `p` make the classes differ at the start. With identical starts the fit stays at "both classes equal". Class labels are arbitrary: read `p` to see which class is which.

`alr(pi)` in `summary(fit)` is log(pi[1] / pi[2]), the unconstrained scale used for fitting. `jaba_values(fit)$pi` gives the proportions (0.318 and 0.682 here).

With many classes or a small class, some probabilities often end at 0 or 1. `fit` then notes that the gradient is not near 0, and `summary()` names the parameters whose SEs are NA. The other SEs are usable. Fewer classes or Bayesian fitting (section 4) usually remove the problem.

## 3. Results

| Function | What it gives |
|---|---|
| `fit` | −logLik, convergence, and how each unknown was handled |
| `summary(fit)` | Estimates (`est`) and SEs (`se`). Parameters with a `lognormal` prior are fitted on the log scale and shown as `log(a[1])`. `est_orig` and `se_orig` are on the original scale |
| `jaba_values(fit)` | All parameters on the original scale, in the shapes of the model (`p` is a 2 x 5 matrix) |
| `logLik(fit)`, `AIC(fit)` | Model comparison |
| `jaba_fit_indices(fit, n = persons)` | AIC, BIC, sample-size adjusted BIC |
| `post_class(fit)` | Latent class models: class probabilities per person |
| `jaba_casewise(fit)$eap` | Each person's latent value (EAP). `$post_sd` is its posterior SD |

## 4. Bayesian fitting

ML gives each parameter one best value and an SE. Bayesian fitting gives each parameter a whole posterior distribution. Now the prior values matter, so write priors you believe (`normal(0, 1000)` means "almost no opinion"). The model stays the same. Change `method`:

| `method` | How | When |
|---|---|---|
| `"bayes"` (`jaba_elgm()`) | Quadrature: points placed around the posterior mode, no sampling | The default choice: fast and deterministic |
| `"mcmc"` (`jaba_mcmc()`) | Sampling: 4 chains of random-walk Metropolis over the parameters | To check `"bayes"`, or for very skewed posteriors |
| `"stan"` | NUTS by tmbstan | The same check with a better sampler |

ELGM is the name of the method (extended latent Gaussian model, Stringer et al. 2023). The output title reads `ELGM, AGHQ (k = 3)`, AGHQ being how the points are placed. Unlike JAGS, the latent variables stay integrated out. Settings of the estimator follow `method`, for example `jaba(model, data = dat, method = "mcmc", iter = 20000)`.

sleepstudy with a random intercept:

```r
sleep_ri <- jaba_model({
  b0 ~ normal(0, 1000)
  b1 ~ normal(0, 1000)
  sigma ~ half_normal(100)
  tau ~ half_normal(100)
  u ~ normal(0, tau, dim = n_subj) |> quadrature()
  rt ~ normal(b0 + u[subj] + b1 * days, sigma, observed = TRUE)
})
fit_b <- jaba(sleep_ri, data = sleep, method = "bayes")
fit_b
```

```
jaba ELGM, AGHQ (k = 3)
  parameters (posterior):            b0, b1, sigma, tau
  integrated out (quadrature, 10 pts, re-centred at each value): u
  log evidence log p(y) -914.3606 (includes the priors)
  0.23 s
   par   mean      sd   q025   q500   q975
    b0 251.38 10.0695 231.64 251.38 271.11
    b1  10.47  0.8053   8.89  10.47  12.05
 sigma  31.23  1.7378  27.96  31.18  34.77
   tau  39.65  7.2243  27.27  39.03  55.58
```

`mean` and `sd` are the posterior mean and SD. `q025` and `q975` bound the 95% credible interval. `log evidence` compares Bayesian models (larger is better). The output goes on with checks: the distance to the mode, and the grid against importance sampling.

- Parameters with a `lognormal` prior (such as a slope `a`) are fitted on the log scale and shown as `log(a[1])`. A second table gives them on the original scale. Report that table: `exp()` of the mean of `log(a[1])` is not the posterior mean of `a[1]`.
- Many parameters (more than 6, such as the 10 of a 5-item 2PL): a product grid would have 3^10 = 59,049 points, so jaba switches to a sparse grid (a few hundred points) with a message, and fills in the quantiles from SIR draws.
- MCMC convergence: `ess` (effective sample size over the 4 chains) should be at least 400 and `rhat` below 1.01. The output says so when they are not. Increase `iter`: `jaba(sleep_ri, data = sleep, method = "mcmc", iter = 20000)`. Trace plot: `plot(fit$draws[fit$chain == 1, 1], type = "l")`.

### One model, several fits

Every `jaba(model, data = , method = )` builds the model again (seconds for large models). Without `method`, `jaba()` builds it once and does not fit (its printout ends with `not fitted yet`):

```r
mod <- jaba(sleep_ri, data = sleep)
fit_ml <- jaba_ml(mod)
fit_b <- jaba_elgm(mod)   # rebuilds once with the priors added (it says so)
```

## 5. Choosing the integration method (advanced)

For each person-level unknown, `quadrature()` is the first choice when the persons (or groups) are independent and each has a few latent dimensions. `laplace()` is for crossed designs, many dimensions per person, or effects with much information each (random items, groups, raters). `enumerate()` sums a discrete unknown exactly. `grid(nodes = )`, `vi()`, `cut()` and `fix()` are described in the [README](../README.md#writing-a-model), together with the full list of distributions.

## Other front ends

`jaba_rtmb()` wraps a hand-written RTMB objective. BUGS code (`quote({ ... })` with `for` loops, `dnorm(mu, sd = )`) is read by the separate package [jabaBugs](https://github.com/jiewenTsai/jabaBugs), not by jaba. The estimators and their checks are described in [details.md](details.md).
