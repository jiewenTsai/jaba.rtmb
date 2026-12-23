# Random item parameters in the TPPCM: a three-layer model


In [the TPPCM comparison](compare-tppcm.md) every slope and step
parameter is a fixed parameter. Here the item parameters are random:
each comes from a population distribution whose mean and SD are
estimated. That gives three layers:

- `theta`, one per person, integrated out by adaptive quadrature;
- `log_a` and `b`, one row of three steps per item, integrated out by
  Laplace;
- `mu_a`, `sigma_a`, `mu_b` and `sigma_b`, estimated (maximum
  likelihood) or given a posterior (ELGM).

Once `theta` is integrated out, every response of a person links all
items, so the Laplace layer is dense. TMB’s sparse Hessian tape grows
with the square of its size there. jaba has a second engine for this
case, the structured Laplace layer (“louis”). It uses the quadrature
structure: each row of the model reads one item, so the Hessian of the
Laplace variables comes from per-item blocks (Louis’ identity) and the
gradient from one adjoint pass.

## Data

400 persons answer 10 items with 4 categories. Slopes and step locations
vary across items.

``` r
library(jaba.rtmb)
set.seed(2026)
n_person <- 400
n_item <- 10
n_step <- 3
log_a0 <- matrix(rnorm(n_item * n_step, 0, 0.3), n_item, n_step)
b0 <- matrix(rnorm(n_item * n_step, rep(c(-1, 0, 1), each = n_item), 0.5), n_item, n_step)
theta0 <- rnorm(n_person)
person <- rep(seq_len(n_person), times = n_item)
item <- rep(seq_len(n_item), each = n_person)
y <- integer(length(person))
for (r in seq_along(y)) {
  eta <- exp(log_a0[item[r], ]) * (theta0[person[r]] - b0[item[r], ])
  logit <- c(0, cumsum(eta))
  y[r] <- sample.int(n_step + 1, 1, prob = exp(logit - max(logit)))
}
dat <- list(y = y, person = person, item = item, n_person = n_person, n_item = n_item)
table(y)
```

    y
       1    2    3    4 
     809 1169 1059  963 

A timing helper:

``` r
timed <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  value <- force(expr)
  list(value = value, sec = proc.time()[["elapsed"]] - t0)
}
```

## Model

`|> laplace()` and `|> quadrature()` choose the layer of each unknown.
`mu_b` has one mean per step, and
`normal(mu_b, sigma_b, dim = c(n_item, 3))` matches it to the columns.

``` r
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

## Maximum likelihood with both engines

`control = list(laplace_engine = )` picks the engine. The default
`"auto"` uses louis when the Laplace layer is dense after `theta` is
integrated out and has at least 20 elements (here 60).

Both fits start with 10 quadrature points. `jaba()` then checks the
estimate with 20 points and refits with 20 when the estimate would move.
In this run the louis fit would move by about 0.0001 joint standard
errors, so it keeps 10 points. The TMB fit ends with 20 points, so it
fits the model twice. It takes a long time to run (see the table below).

``` r
fit_louis <- timed(jaba(tppcm_random, data = dat, method = "ml"))
fit_tmb <- timed(jaba(tppcm_random, data = dat, method = "ml",
  control = list(laplace_engine = "tmb")))
fit_louis$value
```

    jaba ML fit: -logLik 4827.785126, convergence 0, max |gradient| 6.4e-05, 58.04 s
      parameters (estimated):            mu_a, sigma_a, mu_b, sigma_b
      integrated out (quadrature, 10 pts): theta
      integrated out (Laplace):          log_a, b
      Laplace layer: structured (Louis Hessian, adjoint gradient), 10 blocks of up to 6 elements; control = list(laplace_engine = "tmb") uses TMB
      summary() for estimates and standard errors

Both engines compute the same Laplace approximation. The two fits end
with different numbers of quadrature points, so the log-likelihoods
differ in the third decimal, and the estimates differ by about 0.0001:

``` r
comparison <- data.frame(
  engine = c("louis", "tmb"),
  logLik = c(logLik(fit_louis$value), logLik(fit_tmb$value)),
  seconds = c(fit_louis$sec, fit_tmb$sec)
)
knitr::kable(comparison, digits = c(0, 6, 1))
```

| engine |    logLik | seconds |
|:-------|----------:|--------:|
| louis  | -4827.785 |    60.0 |
| tmb    | -4827.788 |  1632.5 |

``` r
max(abs(coef(fit_louis$value) - coef(fit_tmb$value)))
```

    [1] 0.0001038062

The standard errors come from `summary()`. For the TMB fit it solves the
Laplace layer many more times: a Hessian by differences of the gradient,
then the likelihood 2 SEs either side of each estimate. With a dense
Laplace layer each of those solves is slow, so we show the standard
errors of the louis fit only.

``` r
knitr::kable(summary(fit_louis$value), digits = 4)
```

| par       |     est |     se | par_orig  | est_orig | se_orig |
|:----------|--------:|-------:|:----------|---------:|--------:|
| mu_a      |  0.0110 | 0.0722 | mu_a      |   0.0110 |  0.0722 |
| sigma_a   |  0.2827 | 0.0624 | sigma_a   |   0.2827 |  0.0624 |
| mu_b\[1\] | -1.0237 | 0.1429 | mu_b\[1\] |  -1.0237 |  0.1429 |
| mu_b\[2\] |  0.0230 | 0.1357 | mu_b\[2\] |   0.0230 |  0.1357 |
| mu_b\[3\] |  0.6600 | 0.1352 | mu_b\[3\] |   0.6600 |  0.1352 |
| sigma_b   |  0.3624 | 0.0565 | sigma_b   |   0.3624 |  0.0565 |

## Posterior by ELGM

`jaba_elgm()` puts an adaptive grid on the four outer parameters. At
each grid node the quadrature over `theta` is re-centred and the Laplace
layer is solved again. The louis object re-centres without retaping, and
`cores` spreads the nodes over processes (forks; use 1 on Windows).

``` r
post <- timed(jaba_elgm(tppcm_random, data = dat, k = 3, cores = 4))
post$value
```

    jaba ELGM, AGHQ (k = 3) 
      parameters (posterior):            mu_a, sigma_a, mu_b, sigma_b
      integrated out (quadrature, 10 pts, re-centred at each value): theta
      integrated out (Laplace):          log_a, b
      log evidence log p(y) -4844.5810 (includes the priors)
      319.71 s
         par     mean      sd    q025      q500    q975
        mu_a  0.00262 0.07415 -0.1426  0.002572  0.1481
     sigma_a  0.30472 0.06841  0.1920  0.297353  0.4595
     mu_b[1] -1.02839 0.15079 -1.3249 -1.028038 -0.7339
     mu_b[2]  0.02191 0.14366 -0.2596  0.021899  0.3035
     mu_b[3]  0.66064 0.14282  0.3811  0.660520  0.9409
     sigma_b  0.40005 0.06324  0.2876  0.395972  0.5358
      quantiles: u-scale moments with a skewness correction (Cornish-Fisher) 
      checks: distance to the mode 1.7e-06 joint SEs (Newton decrement; max |gradient| 1.2e-05); scaled Hessian eigenvalue ratio 1.69 (square root 1.3)
      importance sampling (200 draws at the mode): log p(y) -4844.5412 (SE 0.024), the grid differs by -0.0397 (-1.6 SE); Pareto k 0.10

``` r
post$sec
```

    [1] 366.591

## What to take away

- **Same estimate, less time.** The two engines evaluate the same
  Laplace approximation, so the estimates agree to about 0.0001 (the
  small gap in the log-likelihood comes from the number of quadrature
  points). The structured layer avoids TMB’s dense Hessian tape, which
  is what makes the TMB fit slow here. The gap grows with the number of
  items: with 1000 persons and 30 items (180 Laplace elements) one
  gradient takes 2.6 s against 83 s.
- **When louis applies.** Each row of the model must read the Laplace
  variables of one block (here one item), and an outer parameter of the
  response model may enter the rows of one block only (hyperparameters
  such as `mu_a` in the priors of the blocks are fine). A common slope
  for all items breaks this, and `"auto"` then uses TMB.
  `laplace_engine = "louis"` asks for it and stops with the reason when
  the structure does not qualify.
- **Check the skewed SDs.** With 10 items, `sigma_a` and `sigma_b` rest
  on 30 values each, and their posteriors are skewed. `print()` flags
  parameters whose tails are not Gaussian and suggests
  `quantiles = "sir"`.
