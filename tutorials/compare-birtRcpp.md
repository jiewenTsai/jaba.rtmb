# jaba vs birtRcpp: joint model of responses and response times


This tutorial fits the hierarchical model of van der Linden (2007) for
item responses and response times twice: with birtRcpp (`ecm()`,
marginal ML by an ECM algorithm in C++) and with jaba (a model in jaba’s
embedded syntax on the RTMB engine).

## Model and data

For person $j$ and item $i$:

$$\operatorname{logit} P(y_{ij} = 1) = a_i(\theta_j - b_i), \qquad
\log t_{ij} = \lambda_i - \zeta_j + \varepsilon_{ij}, \quad \varepsilon_{ij} \sim N(0, \sigma_i^2),$$

with ability $\theta_j \sim N(0, 1)$ and speed
$\zeta_j = c\,\theta_j + e_j$, $e_j \sim N(0, v)$. birtRcpp calls this
model `"null"`. The data are simulated with birtRcpp: 500 persons, 10
items.

``` r
library(jaba.rtmb)
library(birtRcpp)
set.seed(1)
cond <- set_cond(n_subj = 500, n_item = 10)
sim <- sim_data(cond, sim_para(cond, "null"), "null")
raw <- data.frame(id = sprintf("P%03d", 1:500), sim$Y, sim$T)
names(raw) <- c("id", paste0("q", 1:10), paste0("q", 1:10, "_sec"))
timed <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  value <- force(expr)
  list(value = value, sec = proc.time()[["elapsed"]] - t0)
}
```

## birtRcpp

``` r
dat <- input_data(resp = paste0("q", 1:10), time = paste0("q", 1:10, "_sec"), id = "id", data = raw)
fit_ecm <- timed(ecm(dat, model = "null"))
s_ecm <- summary(fit_ecm$value)
s_ecm$items
```

    item parameters (ECM estimates) 
    item      a       b  lambda  sigma2t
    q1    1.113  -0.250   3.874    0.295
    q2    1.267  -0.063   3.929    0.339
    q3    0.624  -1.001   3.843    0.340
    q4    1.226  -0.576   3.974    0.330
    q5    0.915   0.043   4.187    0.321
    q6    0.590  -0.337   4.110    0.290
    q7    0.872  -0.331   3.960    0.237
    q8    0.616  -0.699   4.187    0.339
    q9    0.999  -0.418   4.352    0.223
    q10   1.325   0.860   3.976    0.374

``` r
c(logLik = logLik(fit_ecm$value))
```

       logLik 
    -7939.702 

## jaba

The same model in jaba’s embedded syntax. Speed is written given
ability, as in the equations above. The data are in long format, one row
per person and item.

``` r
y <- as.matrix(raw[, paste0("q", 1:10)])
log_t <- log(as.matrix(raw[, paste0("q", 1:10, "_sec")]))
n <- nrow(y)
n_item <- ncol(y)
long <- list(y = as.vector(y), log_t = as.vector(log_t), person = rep(seq_len(n), times = n_item),
  item = rep(seq_len(n_item), each = n), n = n, n_item = n_item)
rt_model <- jaba_model({
  a ~ lognormal(0, 1, dim = n_item)
  b ~ normal(0, 3, dim = n_item)
  lambda ~ normal(0, 10, dim = n_item)
  sigma2 ~ gamma(1, 1, dim = n_item)
  c_speed ~ normal(0, 1)
  v_speed ~ gamma(1, 1)
  theta ~ normal(0, 1, dim = n) |> grid()
  speed ~ normal(c_speed * theta, sqrt(v_speed), dim = n) |> laplace()
  y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
  log_t ~ normal(lambda[item] - speed[person], sqrt(sigma2[item]), observed = TRUE)
})
```

The layers:

- Item parameters, `c_speed` and `v_speed` have no pipe, so they are
  estimated by ML. `a`, `sigma2` and `v_speed` are positive, so jaba
  estimates them on the log scale.
- Ability `theta` is summed over a fixed grid (`|> grid()`). A person
  has only 10 binary responses, so a Laplace approximation of ability
  would be biased.
- Speed is integrated by Laplace (`|> laplace()`). Given ability, the
  log times are linear and Gaussian in speed, so Laplace is exact here.

``` r
fit <- timed(jaba(rt_model, data = long, method = "ml",
  inits = list(a = rep(1, 10), b = rep(0, 10), lambda = colMeans(log_t),
    sigma2 = rep(0.3, 10), c_speed = 0, v_speed = 0.1)))
se <- timed(summary(fit$value))
c(logLik = -fit$value$nll)
```

       logLik 
    -7939.702 

## Comparison

``` r
est <- se$value
pick <- function(prefix) est[startsWith(est$par_orig, prefix), ]
items_jaba <- data.frame(a = pick("a[")$est_orig, b = pick("b[")$est_orig,
  lambda = pick("lambda[")$est_orig, sigma2t = pick("sigma2[")$est_orig)
items_ecm <- as.data.frame(s_ecm$items[, c("a", "b", "lambda", "sigma2t")])
se_jaba <- data.frame(a = pick("a[")$se_orig, b = pick("b[")$se_orig,
  lambda = pick("lambda[")$se_orig, sigma2t = pick("sigma2[")$se_orig)
se_ecm <- as.data.frame(s_ecm$se[, c("a", "b", "lambda", "sigma2t")])
comparison <- data.frame(
  parameter = names(items_jaba),
  max_abs_diff_estimate = sapply(names(items_jaba), \(k) max(abs(items_jaba[[k]] - items_ecm[[k]]))),
  max_abs_diff_se = sapply(names(items_jaba), \(k) max(abs(se_jaba[[k]] - se_ecm[[k]])))
)
knitr::kable(comparison, digits = 4, row.names = FALSE)
```

| parameter | max_abs_diff_estimate | max_abs_diff_se |
|:----------|----------------------:|----------------:|
| a         |                     0 |               0 |
| b         |                     0 |               0 |
| lambda    |                     0 |               0 |
| sigma2t   |                     0 |               0 |

``` r
c(logLik_ecm = logLik(fit_ecm$value), logLik_jaba = -fit$value$nll)
```

     logLik_ecm logLik_jaba 
      -7939.702   -7939.702 

Time in seconds:

``` r
timing <- data.frame(
  step = c("build and estimate", "standard errors", "total"),
  birtRcpp_ecm = c(fit_ecm$sec, NA, fit_ecm$sec),
  jaba = c(fit$sec, se$sec, fit$sec + se$sec)
)
knitr::kable(timing, digits = 2)
```

| step               | birtRcpp_ecm |  jaba |
|:-------------------|-------------:|------:|
| build and estimate |         0.37 | 13.12 |
| standard errors    |           NA |  4.45 |
| total              |         0.37 | 17.56 |

`ecm()` computes its standard errors (Louis) inside the fit, so its time
includes them.

## What to take away

- Same likelihood. The two log-likelihoods agree to 1e-3, and the item
  estimates and SEs differ by less than 5e-5.
- birtRcpp is much faster (0.4 seconds against 17.6 in this render). Its
  ECM is written for this model family in C++, with closed-form updates.
  jaba is general: a grid over ability with a Laplace layer inside every
  grid point, and a numerical outer Hessian for the standard errors.
- Where jaba helps. Changing the model is a one-line edit: a
  cross-loading
  (`lambda[item] - speed[person] - rho[item] * theta[person]`), a
  covariate on speed, or a different response-time distribution
  (`lognormal()` or `gamma()` on $t$). The quantile models of birtRcpp
  (asymmetric Laplace) have no density in jaba and are not available.
