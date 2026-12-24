# jaba vs mclust and lcmm: latent profiles and growth mixtures


A finite mixture gives each unit one latent class,
`z ~ categorical(pr, dim = n)`. jaba sums the class out exactly with
`|> enumerate()`. This tutorial fits two mixtures twice:

- a latent profile analysis (LPA) with mclust,
- a growth mixture model (GMM) with lcmm.

The GMM also shows the one combination jaba refuses: a Laplace effect
inside the classes. The jaba models are written in jaba’s embedded
syntax.

``` r
library(jaba.rtmb)
library(mclust)
library(lcmm)
timed <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  value <- force(expr)
  list(value = value, sec = proc.time()[["elapsed"]] - t0)
}
```

## 1. Latent profile analysis

Four measurements of 150 iris flowers, three profiles. Each profile has
its own means and its own variances, and the measurements are
independent within a profile (mclust model `"VVI"`).

``` r
x <- as.matrix(iris[, 1:4])
n_class <- 3
fit_mc <- timed(Mclust(x, G = n_class, modelNames = "VVI", verbose = FALSE))
```

In jaba the class probabilities `pr` are free on the simplex and the
indicators are normal given the class. The data are in long format, one
row per flower and measurement. The start values come from k-means, as
mixture software usually does.

``` r
set.seed(1)
km <- kmeans(x, n_class, nstart = 20)
s0 <- t(sapply(1:n_class, \(k) apply(x[km$cluster == k, , drop = FALSE], 2, sd)))
n <- nrow(x)
n_var <- ncol(x)
lpa_dat <- list(x = as.vector(x), flower = rep(seq_len(n), times = n_var),
  var = rep(seq_len(n_var), each = n), n = n, n_var = n_var, n_class = n_class)
lpa <- jaba_model({
  pr ~ dirichlet(rep(1, n_class))
  mu ~ normal(0, 10, dim = c(n_class, n_var))
  s ~ half_normal(10, dim = c(n_class, n_var))
  z ~ categorical(pr, dim = n) |> enumerate()
  x ~ normal(mu[z[flower], var], s[z[flower], var], observed = TRUE)
})
fit_lpa <- timed(jaba(lpa, data = lpa_dat, method = "ml", inits = list(mu = km$centers, s = s0)))
```

Classes are only defined up to their order, so both solutions are sorted
by the mean of the third measurement before comparing.

``` r
v <- jaba_values(fit_lpa$value)
mu_m <- t(fit_mc$value$parameters$mean)
sd_m <- t(sqrt(apply(fit_mc$value$parameters$variance$sigma, 3, diag)))
ord_j <- order(v$mu[, 3])
ord_m <- order(mu_m[, 3])
data.frame(
  quantity = c("logLik", "max |diff| means", "max |diff| SDs", "seconds (fit)"),
  mclust = c(fit_mc$value$loglik, NA, NA, fit_mc$sec),
  jaba = c(-fit_lpa$value$nll, max(abs(v$mu[ord_j, ] - mu_m[ord_m, ])),
    max(abs(v$s[ord_j, ] - sd_m[ord_m, ])), fit_lpa$sec)
)
```

              quantity    mclust          jaba
    1           logLik -307.1808 -3.071776e+02
    2 max |diff| means        NA  4.069193e-03
    3   max |diff| SDs        NA  1.677165e-03
    4    seconds (fit)    0.0090  1.160000e-01

jaba’s log-likelihood is 0.003 higher. mclust’s EM stops at its
convergence tolerance, and the estimates differ by that much.
`post_class()` gives each flower’s posterior class probabilities:

``` r
round(head(post_class(fit_lpa$value)[, ord_j], 3), 3)
```

         [,1] [,2] [,3]
    [1,]    1    0    0
    [2,]    1    0    0
    [3,]    1    0    0

## 2. Growth mixture model

We simulate 300 people measured at 5 occasions, from two classes with
different linear growth. Within a class, each person has a random
intercept and slope:

$$y_{it} = \beta_{0z_i} + u_{0i} + (\beta_{1z_i} + u_{1i})\, t + \varepsilon_{it}.$$

``` r
set.seed(11)
n_sub <- 300
n_time <- 5
time <- 0:(n_time - 1)
cls <- rbinom(n_sub, 1, 0.4) + 1
mu_true <- rbind(c(0, 0.2), c(2, -0.5))
b <- cbind(rnorm(n_sub, 0, 0.8), rnorm(n_sub, 0, 0.3))
y <- t(sapply(seq_len(n_sub), \(i) mu_true[cls[i], 1] + b[i, 1] + (mu_true[cls[i], 2] + b[i, 2]) * time +
  rnorm(n_time, 0, 0.5)))
long <- data.frame(id = rep(seq_len(n_sub), each = n_time), time = rep(time, n_sub), y = as.vector(t(y)))
```

### lcmm

`hlme()` integrates the random effects analytically: given the class, a
person’s five measurements are multivariate normal. Mixtures have local
maxima, so lcmm’s `gridsearch()` tries 30 random starts.

``` r
m1 <- hlme(y ~ time, random = ~ time, subject = "id", ng = 1, data = long, verbose = FALSE)
set.seed(1)
fit_l <- timed(gridsearch(rep = 30, maxiter = 15, minit = m1,
  hlme(y ~ time, random = ~ time, subject = "id", ng = 2, mixture = ~ time, data = long, verbose = FALSE)))
```

### jaba

The analytic form writes the implied covariance of the five measurements
and uses a multivariate normal, so only the class is left to sum out.
The embedded syntax cannot yet build a covariance matrix from scalar
parameters ($s_{00}$, $s_{01}$, $s_{11}$, $\sigma^2$), so this tutorial
does not fit the analytic form in jaba. Up to 0.7.0 it was written in
BUGS and gave lcmm’s log-likelihood, −1869.639.

### Why not integrate the random effects by Laplace?

The textbook way is to write the person effects as unknowns,
`u0 ~ normal(0, 1, dim = n)` and `u1 ~ normal(0, 1, dim = n)`, and
integrate them with Laplace. Inside a mixture this fails: given the
data, the integrand of $(u_{0i}, u_{1i})$ is a two-component mixture
with several modes, and Laplace sees only one. In a test on these data,
it gave a log-likelihood 170 lower than the exact one and wrong
parameters, without any warning. jaba therefore refuses this
combination:

``` r
long_re <- list(y = long$y, id = long$id, time = long$time, n = n_sub)
gmm_laplace <- jaba_model({
  pr ~ dirichlet(c(1, 1))
  b0 ~ normal(0, 10, dim = 2)
  b1 ~ normal(0, 10, dim = 2)
  tau0 ~ half_normal(5)
  tau1 ~ half_normal(5)
  sigma ~ half_normal(5)
  z ~ categorical(pr, dim = n) |> enumerate()
  u0 ~ normal(0, 1, dim = n) |> laplace()
  u1 ~ normal(0, 1, dim = n) |> laplace()
  y ~ normal(b0[z[id]] + tau0 * u0[id] + (b1[z[id]] + tau1 * u1[id]) * time, sigma, observed = TRUE)
})
inits_re <- list(b0 = c(0, 2), b1 = c(0, -0.3), tau0 = 0.7, tau1 = 0.3, sigma = 0.5)
tryCatch(jaba(gmm_laplace, data = long_re, method = "ml", inits = inits_re),
  error = function(e) cat(conditionMessage(e), "\n"))
```

    marginalize: u0, u1 (in `random`) enter the declarations summed over z. Given the data, the integrand of a Laplace variable is then a mixture over the classes and can have several modes, so the Laplace approximation can be badly wrong. Put it in `sr` instead, or integrate it analytically (for Gaussian outcomes, a dmnorm with the implied covariance). 

A fixed grid is exact here, because a grid sum handles a mixture. With
`u0` and `u1` on `|> grid(nodes = seq(-6.9, 6.9, by = 0.2))`, a separate
run matched the analytic integral with $s_{01} = 0$ (logLik −1869.946 both
ways). It took about 2 minutes, because every person’s two-dimensional
grid is evaluated once per class. The adaptive `|> quadrature()` is not
exact here: it centres each person’s grid at one mode, and in the same
run it gave logLik −1882.553. For Gaussian outcomes the analytic form
(as in lcmm) is the better choice. The grid is for outcomes where no closed
form exists, for example binary or count growth mixtures with a random
intercept.

## What to take from this

- LCA, LPA and growth mixtures are `categorical()` plus
  `|> enumerate()`. jaba agrees with mclust and lcmm to the optimizer’s
  tolerance.
- Continuous person effects inside a mixture go on a fixed grid
  (`|> grid()`) or are integrated analytically, never by Laplace or
  adaptive quadrature.
- Mixtures have local maxima. jaba has no multi-start search, so compare
  a few starts.
