# jaba vs kits: the partial credit model by CML and by marginal ML


kits calibrates the KIT developmental scales with the partial credit
model (PCM) by conditional maximum likelihood (CML). CML conditions on
the raw scores, so it needs no assumption about the distribution of
ability. A conditional likelihood is not a density that jaba can write,
so jaba cannot reproduce CML. It fits the same PCM by marginal maximum
likelihood (MML) with a normal ability distribution. This tutorial shows
how close the two are, and what jaba adds: several cohorts with their
own ability distributions in one model.

## Model and data

Item $i$ has steps $l = 1, \dots, m_i$ with step parameters
$\beta_{il}$:

$$P(X_i = k \mid \theta) \propto \exp\Big(k\theta - \sum_{l \le k} \beta_{il}\Big), \qquad k = 0, \dots, m_i.$$

The data are simulated with kits: 500 children, 5 items, 7 steps in all.

``` r
library(jaba.rtmb)
library(kits)
set.seed(1)
betas <- list(i1 = -2, i2 = -1, i3 = c(-0.5, 0.5), i4 = 0, i5 = c(0.5, 1.5), i6 = 2, i7 = 3)
young <- kits_sim(rnorm(500, 0), betas[1:5], prefix = "y")
dim(young)
```

    [1] 500   5

``` r
timed <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  value <- force(expr)
  list(value = value, sec = proc.time()[["elapsed"]] - t0)
}
```

## kits (CML)

``` r
fit_kits <- timed(kits_item(young, scale = "young"))
beta_kits <- coef(fit_kits$value)
beta_kits
```

      item_id item_score  beta beta_se   thr thr_se
    1      i1          1 -2.04    0.13 -2.04   0.13
    2      i2          1 -0.78    0.10 -0.78   0.10
    3      i3          1 -0.50    0.12 -0.74   0.09
    4      i3          2  0.57    0.12  0.81   0.09
    5      i4          1  0.31    0.09  0.31   0.09
    6      i5          1  0.75    0.11  0.48   0.08
    7      i5          2  1.70    0.17  1.96   0.13

## jaba (MML)

Items have different numbers of steps. Items with one step are binary,
so jaba writes them with `bernoulli()`. Items with two steps use
`partial_credit()`, which takes the item’s row of step parameters. The
two kinds of items are two observed variables in long format, one row
per child and item, and both depend on the same ability.
`partial_credit()` numbers the categories from 1, so the two-step
responses get 1 added.

``` r
to_long <- function(resp, n_steps) {
  resp <- unclass(resp)
  pick <- function(cols) {
    r <- resp[, cols, drop = FALSE]
    ok <- !is.na(as.vector(r))
    list(y = as.vector(r)[ok], p = rep(seq_len(nrow(r)), times = ncol(r))[ok],
      m = rep(seq_along(cols), each = nrow(r))[ok])
  }
  a <- pick(which(n_steps == 1))
  b <- pick(which(n_steps == 2))
  list(y1 = a$y, p1 = a$p, m1 = a$m, y2 = b$y + 1, p2 = b$p, m2 = b$m,
    J1 = sum(n_steps == 1), J2 = sum(n_steps == 2), n = nrow(resp))
}
n_steps <- lengths(betas[1:5])
pcm <- jaba_model({
  b1 ~ normal(0, 3, dim = J1)
  b2 ~ normal(0, 3, dim = c(J2, 2))
  sigma ~ half_normal(10)
  z ~ normal(0, 1, dim = n) |> grid()
  y1 ~ bernoulli(logit = sigma * z[p1] - b1[m1], observed = TRUE)
  y2 ~ partial_credit(sigma * z[p2], b2[m2, ], observed = TRUE)
})
```

The layers:

- The steps and the ability SD `sigma` have no pipe, so they are
  estimated by ML. `sigma` is positive, so jaba estimates it on the log
  scale.
- Ability is written non-centered, $\theta_p = \sigma z_p$, and `z` is
  summed over a fixed grid (`|> grid()`). The grid stays on the standard
  normal scale whatever $\sigma$ is.
- The ability mean is 0, which identifies the location. CML instead
  identifies it through the step parameters, so the comparison centers
  both sets of $\beta$.

``` r
fit <- timed(jaba(pcm, data = to_long(young, n_steps), method = "ml", inits = list(sigma = 1)))
se <- timed(summary(fit$value))
se$value[, c("par_orig", "est_orig", "se_orig")]
```

      par_orig   est_orig    se_orig
    1    b1[1] -2.2774885 0.15528582
    2    b1[2] -0.9879272 0.11684766
    3    b1[3]  0.1045647 0.10849879
    4 b2[1, 1] -0.6831458 0.13439079
    5 b2[2, 1]  0.5613259 0.11793237
    6 b2[1, 2]  0.3635666 0.12568755
    7 b2[2, 2]  1.4343694 0.17437905
    8    sigma  1.0055156 0.07636982

## Comparison

The steps are put back in item order: item by item, its one step from
`b1` or its two steps from `b2`.

``` r
step_names <- function(n_steps) {
  one <- cumsum(n_steps == 1)
  two <- cumsum(n_steps == 2)
  unlist(lapply(seq_along(n_steps), \(i) {
    if (n_steps[i] == 1) sprintf("b1[%d]", one[i]) else sprintf("b2[%d, %d]", two[i], 1:2)
  }))
}
rows <- match(step_names(n_steps), se$value$par_orig)
beta_jaba <- se$value$est_orig[rows]
se_jaba <- se$value$se_orig[rows]
centered <- data.frame(
  step = beta_kits$item_id,
  score = beta_kits$item_score,
  true = unlist(betas[1:5]) - mean(unlist(betas[1:5])),
  kits_cml = beta_kits$beta - mean(beta_kits$beta),
  jaba_mml = beta_jaba - mean(beta_jaba),
  se_kits = beta_kits$beta_se,
  se_jaba = se_jaba
)
knitr::kable(centered, digits = 3, row.names = FALSE)
```

| step | score |   true | kits_cml | jaba_mml | se_kits | se_jaba |
|:-----|------:|-------:|---------:|---------:|--------:|--------:|
| i1   |     1 | -1.857 |   -2.040 |   -2.065 |   0.134 |   0.155 |
| i2   |     1 | -0.857 |   -0.780 |   -0.776 |   0.100 |   0.117 |
| i3   |     1 | -0.357 |   -0.498 |   -0.471 |   0.122 |   0.134 |
| i3   |     2 |  0.643 |    0.570 |    0.576 |   0.116 |   0.126 |
| i4   |     1 |  0.143 |    0.306 |    0.317 |   0.094 |   0.108 |
| i5   |     1 |  0.643 |    0.746 |    0.773 |   0.111 |   0.118 |
| i5   |     2 |  1.643 |    1.696 |    1.646 |   0.168 |   0.174 |

``` r
c(max_abs_diff = max(abs(centered$kits_cml - centered$jaba_mml)))
```

    max_abs_diff 
      0.04972168 

Time in seconds:

``` r
timing <- data.frame(
  step = c("build and estimate", "standard errors", "total"),
  kits_cml = c(fit_kits$sec, NA, fit_kits$sec),
  jaba_mml = c(fit$sec, se$sec, fit$sec + se$sec)
)
knitr::kable(timing, digits = 2)
```

| step               | kits_cml | jaba_mml |
|:-------------------|---------:|---------:|
| build and estimate |     0.24 |     0.26 |
| standard errors    |       NA |     0.23 |
| total              |     0.24 |     0.49 |

`kits_item()` also computes item fit and diagnostics in that time.

## Two cohorts in one jaba model

kits calibrates each cohort separately and then links the scales through
common items. With MML, jaba can fit both cohorts at once. The young
cohort answers items 1 to 5, the old cohort items 3 to 7, each cohort
has its own ability SD, and the old cohort has its own mean `mu2` (the
young mean is 0). Items a cohort did not take are `NA` and are left out
of the long data.

``` r
old <- kits_sim(rnorm(500, 2), betas[3:7], prefix = "o")
all_items <- names(betas)
stack <- matrix(NA_integer_, 1000, 7, dimnames = list(NULL, all_items))
stack[1:500, colnames(young)] <- unclass(young)
stack[501:1000, colnames(old)] <- unclass(old)
group <- rep(1:2, each = 500)
dat_2 <- c(to_long(stack, lengths(betas)), list(g2 = group - 1, grp = group))
pcm_2 <- jaba_model({
  b1 ~ normal(0, 3, dim = J1)
  b2 ~ normal(0, 3, dim = c(J2, 2))
  mu2 ~ normal(0, 5)
  sigma ~ half_normal(10, dim = 2)
  z ~ normal(0, 1, dim = n) |> grid()
  y1 ~ bernoulli(logit = mu2 * g2[p1] + sigma[grp[p1]] * z[p1] - b1[m1], observed = TRUE)
  y2 ~ partial_credit(mu2 * g2[p2] + sigma[grp[p2]] * z[p2], b2[m2, ], observed = TRUE)
})
fit_2 <- timed(jaba(pcm_2, data = dat_2, method = "ml", inits = list(mu2 = 0, sigma = c(1, 1))))
s_2 <- summary(fit_2$value)
s_2[s_2$par_orig %in% c("mu2", "sigma[1]", "sigma[2]"), c("par_orig", "est_orig", "se_orig")]
```

       par_orig  est_orig    se_orig
    10      mu2 1.8247147 0.10461098
    11 sigma[1] 1.0361242 0.07372828
    12 sigma[2] 0.9835417 0.07552789

``` r
c(build_and_estimate = fit_2$sec)
```

    build_and_estimate 
                 0.537 

The old cohort was simulated with ability mean 2 and SD 1 on the young
cohort’s scale.

## What to take away

- CML and MML are different estimators of the same PCM. Here the
  centered step parameters differ by at most about 0.05, less than half
  an SE, because the simulated abilities are normal. The two programs’
  SEs are not the same quantity (conditional versus marginal
  information) and differ by up to 16%. With a skewed or mixed ability
  distribution, CML stays consistent and MML with a normal distribution
  does not. kits uses CML for that reason. jaba cannot do CML.
- kits gives item fit, WLE scores, linking errors and norms, which jaba
  does not.
- What jaba adds is the marginal model itself: cohort means and SDs,
  covariates on ability, or a non-normal ability distribution (for
  example a mixture through `|> enumerate()`), each as a line of the
  model, with every cohort in one likelihood.
