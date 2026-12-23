# jaba vs birt: a response-time model


birt fits item response models with one or two latent variables from
lavaan-style syntax, in RTMB. This tutorial fits the same model in
jaba’s embedded syntax and compares the maximum likelihood fits.

## Model and data

The van der Linden (2007) model in slope-intercept form:

$$\operatorname{logit} P(y_{ij} = 1) = d_i + \lambda_i\,\text{ability}_j, \qquad
t_{ij} \sim N(\xi_i - \text{speed}_j, \sigma_i^2),$$

where $t_{ij}$ is the log response time, ability $\sim N(0, 1)$, speed
has SD $s$ and correlation $r$ with ability. The data are simulated by
birt: 500 persons, 10 items.

``` r
library(jaba.rtmb)
library(birt)
d <- sim_rtirt(N = 500, K = 10, seed = 1)
model_syntax <- rtirt_syntax(paste0("y", 1:10), paste0("t", 1:10))
cat(model_syntax)
```

    ability =~ y1 + y2 + y3 + y4 + y5 + y6 +
             y7 + y8 + y9 + y10
    speed =~ -1*t1 + -1*t2 + -1*t3 + -1*t4 + -1*t5 + -1*t6 +
             -1*t7 + -1*t8 + -1*t9 + -1*t10
    ability ~~ speed

``` r
timed <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  value <- force(expr)
  list(value = value, sec = proc.time()[["elapsed"]] - t0)
}
```

## birt

birt integrates both latent variables per person by adaptive
Gauss-Hermite quadrature (k = 9 per dimension). Its default is ELGM
(approximate Bayes). `method = "ml"` gives maximum likelihood.

``` r
fit_birt <- timed(birt(model_syntax, d, control = rtmb_control(method = "ml")))
fit_birt$value
```

    birt 0.2.0, RTMB engine: marginal likelihood (persons integrated out)
      500 persons; latent variables: ability, speed
      Distributions: ability: normal; speed: normal; 10 continuous: normal (10); 10 binary: logit
      Maximum likelihood, AGHQ (k = 9), 3 rounds: 42 parameters; 28 s
      -2logL 13448.7, AIC 13532.7, BIC 13709.7
      Reliability: ability 0.761, speed 0.862
    Use summary() for the parameter table, scores() for the person scores and plot() for a plot of them.

## jaba

The model in jaba’s embedded syntax, with the data in long format (one
row per person and item). Speed is written given ability: with SD $s$
and correlation $r$, its conditional mean is $r s\,\text{ability}$ and
its conditional SD is $s\sqrt{1 - r^2}$.

``` r
items <- 1:10
n <- nrow(d)
n_item <- length(items)
long <- list(y = unlist(d[paste0("y", items)], use.names = FALSE),
  t = unlist(d[paste0("t", items)], use.names = FALSE),
  person = rep(seq_len(n), times = n_item), item = rep(items, each = n), n = n, n_item = n_item)
rt_model <- jaba_model({
  lam ~ lognormal(0, 1, dim = n_item)
  d_y ~ normal(0, 3, dim = n_item)
  xi ~ normal(0, 10, dim = n_item)
  sigma ~ half_normal(3, dim = n_item)
  sd_speed ~ half_normal(3)
  r ~ uniform(-1, 1)
  ability ~ normal(0, 1, dim = n) |> grid()
  speed ~ normal(r * sd_speed * ability, sd_speed * sqrt(1 - r^2), dim = n) |> laplace()
  y ~ bernoulli(logit = d_y[item] + lam[item] * ability[person], observed = TRUE)
  t ~ normal(xi[item] - speed[person], sigma[item], observed = TRUE)
})
```

The layers:

- The item parameters, `sd_speed` and `r` have no pipe, so they are
  estimated by ML. Under ML their priors only set their ranges. The
  loadings and SDs are positive, so jaba estimates them on the log
  scale.
- `ability` is summed over a fixed grid (`|> grid()`). `speed` is
  integrated by Laplace (`|> laplace()`), which is exact here because
  the log times are Gaussian in speed.

``` r
fit <- timed(jaba(rt_model, data = long, method = "ml",
  inits = list(lam = rep(1, 10), d_y = rep(0, 10), xi = colMeans(d[paste0("t", items)]),
    sigma = rep(0.5, 10), sd_speed = 0.3, r = 0)))
se <- timed(summary(fit$value))
```

## Comparison

birt reports in lavaan notation and gives variances where jaba has SDs,
so the jaba estimates are mapped to birt’s names first.

``` r
v <- jaba_values(fit$value)
jaba_on_birt_scale <- c(
  setNames(v$lam, paste0("ability=~y", items)),
  setNames(v$d_y, paste0("y", items, "~1")),
  setNames(v$xi, paste0("t", items, "~1")),
  setNames(v$sigma^2, paste0("t", items, "~~t", items)),
  "speed~~speed" = v$sd_speed^2,
  "ability~~speed" = v$r
)
par_birt <- unclass(coef(fit_birt$value))[names(jaba_on_birt_scale)]
diff_est <- abs(jaba_on_birt_scale - par_birt)
data.frame(
  quantity = c("logLik birt", "logLik jaba", "parameters compared", "max |estimate difference|"),
  value = c(sprintf("%.3f", as.numeric(logLik(fit_birt$value))), sprintf("%.3f", -fit$value$nll),
    length(diff_est), format(signif(max(diff_est), 2)))
) |> knitr::kable()
```

| quantity                    | value     |
|:----------------------------|:----------|
| logLik birt                 | -6724.326 |
| logLik jaba                 | -6724.327 |
| parameters compared         | 42        |
| max \|estimate difference\| | 0.00011   |

Time in seconds:

``` r
timing <- data.frame(
  step = c("build and estimate", "standard errors", "total"),
  birt_ml = c(fit_birt$sec, NA, fit_birt$sec),
  jaba = c(fit$sec, se$sec, fit$sec + se$sec)
)
knitr::kable(timing, digits = 1)
```

| step               | birt_ml | jaba |
|:-------------------|--------:|-----:|
| build and estimate |      28 | 22.2 |
| standard errors    |      NA |  4.4 |
| total              |      28 | 26.6 |

birt’s time includes its standard errors, scores and reliability.

## What to take away

- The ML fit has the same log-likelihood as birt’s own engine to 1e-3,
  and the 42 estimates differ by at most about 1e-4. The total time is
  28 seconds for birt and 26.6 for jaba in this render.
- The difference is the integration. birt uses per-person AGHQ (k = 9)
  for both latent variables. jaba uses a fixed grid for ability and
  Laplace for speed. Both are accurate here.
- birt can also write its model as JAGS code (`jags_code()`). jaba does
  not read BUGS or JAGS code; the separate package
  [jabaBugs](https://github.com/jiewenTsai/jabaBugs) does.
- What stays in birt. birt’s ordinal items, sinh-arcsinh residuals, quantile models, censoring
  and its ELGM summaries have no direct jaba counterpart. For a Bayesian
  fit in jaba, use `method = "elgm"` or `method = "mcmc"`. With 42 outer
  parameters, use a Gaussian at the mode or MCMC rather than a full
  product grid.
