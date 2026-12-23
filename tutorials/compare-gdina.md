# jaba vs GDINA: DINA, higher-order DINA and LCDM


Cognitive diagnosis models (CDMs) give each examinee a profile of $K$
binary attributes
$\boldsymbol\alpha_i = (\alpha_{i1}, \dots, \alpha_{iK})$. The profile
is discrete, so it is not estimated. It is summed out exactly with
`|> enumerate()`, in two ways:

- profile form: one class per examinee, `z ~ categorical(pr, dim = n)`,
  over the $L = 2^K$ profiles.
- attribute form: $K$ binary unknowns per examinee,
  `alpha ~ bernoulli(..., dim = c(n, K))`, as in textbooks. jaba sums
  them jointly over the $2^K$ profiles.

This tutorial fits three models to the ECPE data (2922 examinees, 28
items, 3 attributes) with GDINA and with jaba, and compares the
log-likelihoods, the item parameters and the time. The jaba models are
written in jaba’s embedded syntax.

``` r
library(jaba.rtmb)
library(GDINA)
dat <- as.matrix(realdata_ECPE$dat)
q_mat <- as.matrix(realdata_ECPE$Q)
n_att <- ncol(q_mat)
att <- as.matrix(attributepattern(n_att))
n_prof <- nrow(att)
timed <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  value <- force(expr)
  list(value = value, sec = proc.time()[["elapsed"]] - t0)
}
```

jaba’s data are in long format, one row per response:

``` r
n <- nrow(dat)
n_item <- ncol(dat)
person <- rep(seq_len(n), times = n_item)
item <- rep(seq_len(n_item), each = n)
y <- as.vector(dat)
```

## 1. DINA with a saturated attribute distribution (profile form)

Item $j$ is answered correctly with probability $1 - s_j$ by examinees
who have all the attributes it requires ($\eta_{lj} = 1$), and with
probability $g_j$ otherwise. GDINA by default leaves the $2^K$ profile
probabilities free.

``` r
fit_dina_g <- timed(GDINA(dat, q_mat, model = "DINA", verbose = 0))
```

In jaba, the profile probabilities `pr` are free on the simplex
(`dirichlet()` only sets their range under ML), the ideal responses
$\eta_{lj}$ are a constant matrix, and the guessing and slipping
parameters are on the logit scale.

``` r
ideal <- 1 * ((att %*% t(q_mat)) == matrix(rowSums(q_mat), n_prof, nrow(q_mat), byrow = TRUE))
dina <- jaba_model({
  pr ~ dirichlet(rep(1, n_prof))
  guess ~ normal(0, 3, dim = n_item)
  one_minus_slip ~ normal(0, 3, dim = n_item)
  z ~ categorical(pr, dim = n) |> enumerate()
  y ~ bernoulli(p = ideal[z[person], item] * plogis(one_minus_slip[item]) +
    (1 - ideal[z[person], item]) * plogis(guess[item]), observed = TRUE)
})
dat_dina <- list(y = y, person = person, item = item, n = n, n_item = n_item, n_prof = n_prof,
  ideal = ideal)
fit_dina <- timed(jaba(dina, data = dat_dina, method = "ml",
  inits = list(guess = rep(-1, n_item), one_minus_slip = rep(1, n_item))))
```

``` r
gs <- coef(fit_dina_g$value, what = "gs")
est <- jaba_values(fit_dina$value)
g_jaba <- plogis(est$guess)
s_jaba <- 1 - plogis(est$one_minus_slip)
data.frame(
  quantity = c("logLik", "max |diff| guessing", "max |diff| slipping"),
  GDINA = c(as.numeric(logLik(fit_dina_g$value)), NA, NA),
  jaba = c(-fit_dina$value$nll, max(abs(g_jaba - gs[, "guessing"])), max(abs(s_jaba - gs[, "slip"])))
)
```

                 quantity     GDINA          jaba
    1              logLik -42841.59 -4.284149e+04
    2 max |diff| guessing        NA  5.405592e-03
    3 max |diff| slipping        NA  1.573981e-03

## 2. Higher-order DINA (attribute form)

In a higher-order model the attributes are independent given a
continuous ability $\theta_i$:

$$P(\alpha_{ik} = 1 \mid \theta_i) = \operatorname{logit}^{-1}(\lambda_k \theta_i - \delta_k), \qquad
\theta_i \sim N(0, 1).$$

GDINA’s `att.dist = "higher.order"` fixes the slopes $\lambda_k = 1$ by
default (a Rasch-type higher-order model), so we do the same. In jaba
this is the textbook form: the attributes are `bernoulli()` unknowns
summed out by `|> enumerate()`, and $\theta_i$ is summed over a fixed
grid of 70 nodes (`|> grid()`). In
`bernoulli(logit = theta - d, dim = c(n, K))`, `theta` has one value per
row and `d` one per column. The mastery indicator is the product of the
required attributes.

``` r
fit_ho_g <- timed(GDINA(dat, q_mat, model = "DINA", att.dist = "higher.order", verbose = 0))
ho <- jaba_model({
  d ~ normal(0, 3, dim = K)
  guess ~ normal(0, 3, dim = n_item)
  one_minus_slip ~ normal(0, 3, dim = n_item)
  theta ~ normal(0, 1, dim = n) |> grid(nodes = seq(-6.9, 6.9, by = 0.2))
  alpha ~ bernoulli(logit = theta - d, dim = c(n, K)) |> enumerate()
  eta <- prod(alpha[person, ]^Q[item, ])
  y ~ bernoulli(p = eta * plogis(one_minus_slip[item]) + (1 - eta) * plogis(guess[item]), observed = TRUE)
})
dat_ho <- list(y = y, person = person, item = item, n = n, n_item = n_item, K = n_att, Q = q_mat)
fit_ho <- timed(jaba(ho, data = dat_ho, method = "ml",
  inits = list(d = rep(0, n_att), guess = rep(-1, n_item), one_minus_slip = rep(1, n_item))))
```

GDINA reports the intercepts with the opposite sign ($-\delta_k$).

``` r
rbind(
  GDINA = c(logLik = as.numeric(logLik(fit_ho_g$value)), -fit_ho_g$value$struc.parm[, 2]),
  jaba = c(-fit_ho$value$nll, jaba_values(fit_ho$value)$d)
)
```

             logLik                                 
    GDINA -43064.40 -0.3528104 -0.6642260 -0.8829282
    jaba  -43064.39 -0.3516808 -0.6380926 -0.8821679

`post_class()` is not available here: the attribute probabilities depend
on $\theta_i$, so the profile posterior needs a sum over the $\theta$
grid, which jaba does not do yet. In the profile form without a grid
(sections 1 and 3), `post_class()` gives the $N \times 2^K$ matrix.

## 3. LCDM (saturated logit G-DINA)

The LCDM writes the logit of a correct response as an intercept, main
effects of the required attributes, and their interaction. Items with
one attribute have two parameters, items with two attributes have four.
GDINA calls this `model = "logitGDINA"`.

Items with one attribute and items with two have different numbers of
parameters, so jaba writes them as two observed variables. Both depend
on the same class `z` of each examinee.

``` r
fit_lcdm_g <- timed(GDINA(dat, q_mat, model = "logitGDINA", verbose = 0))
att_of <- apply(q_mat, 1, \(r) which(r == 1))
it1 <- which(rowSums(q_mat) == 1)
it2 <- which(rowSums(q_mat) == 2)
r1 <- item %in% it1
r2 <- item %in% it2
dat_lcdm <- list(y1 = y[r1], p1 = person[r1], m1 = match(item[r1], it1),
  y2 = y[r2], p2 = person[r2], m2 = match(item[r2], it2),
  n = n, n_prof = n_prof, att = att, J1 = length(it1), J2 = length(it2),
  a1 = sapply(att_of[it1], `[`, 1), b1 = sapply(att_of[it2], `[`, 1),
  b2 = sapply(att_of[it2], `[`, 2))
lcdm <- jaba_model({
  pr ~ dirichlet(rep(1, n_prof))
  lam1 ~ normal(0, 5, dim = c(J1, 2))
  lam2 ~ normal(0, 5, dim = c(J2, 4))
  z ~ categorical(pr, dim = n) |> enumerate()
  y1 ~ bernoulli(logit = lam1[m1, 1] + lam1[m1, 2] * att[z[p1], a1[m1]], observed = TRUE)
  y2 ~ bernoulli(logit = lam2[m2, 1] + lam2[m2, 2] * att[z[p2], b1[m2]] +
    lam2[m2, 3] * att[z[p2], b2[m2]] + lam2[m2, 4] * att[z[p2], b1[m2]] * att[z[p2], b2[m2]], observed = TRUE)
})
fit_lcdm <- timed(jaba(lcdm, data = dat_lcdm, method = "ml",
  inits = list(lam1 = cbind(rep(-1, length(it1)), 2), lam2 = cbind(rep(-1, length(it2)), 1, 1, 0))))
fit_lcdm$value
```

    jaba ML fit: -logLik 42738.559755, convergence 1, max |gradient| 0.00093, 1.45 s
      parameters (estimated):            pr, lam1, lam2
      summed over classes:               z
      note: the optimizer did not report convergence (singular convergence (7)); try other `inits`
      summary() for estimates and standard errors

``` r
pr_jaba <- jaba_values(fit_lcdm$value)$pr
rbind(
  GDINA = c(logLik = as.numeric(logLik(fit_lcdm_g$value)), as.numeric(extract(fit_lcdm_g$value, "posterior.prob"))),
  jaba = c(-fit_lcdm$value$nll, pr_jaba)
) |> round(4)
```

             logLik                                                        
    GDINA -42738.64 0.2997 0.0023 0.0148 0.1231 0.0138 0.0154 0.1816 0.3493
    jaba  -42738.56 0.3028 0.0000 0.0113 0.1237 0.0156 0.0138 0.1824 0.3504

jaba’s log-likelihood is slightly higher. The second profile (only the
first attribute) has probability near 0, and one interaction is near its
boundary. The optimizer reports singular convergence for this reason,
and `summary()` warns about these directions.

## Time

`jaba()` builds and fits the model in one call.

``` r
data.frame(
  model = c("DINA (profile)", "higher-order DINA (attributes, grid theta)", "LCDM (profile)"),
  GDINA_sec = round(c(fit_dina_g$sec, fit_ho_g$sec, fit_lcdm_g$sec), 2),
  jaba_sec = round(c(fit_dina$sec, fit_ho$sec, fit_lcdm$sec), 2)
)
```

                                           model GDINA_sec jaba_sec
    1                             DINA (profile)      0.26     5.78
    2 higher-order DINA (attributes, grid theta)      0.23    58.99
    3                             LCDM (profile)      3.43     4.44

The higher-order fit is the slowest because each examinee’s 8 profiles
are summed at each of the 70 grid nodes of $\theta$.

## What to take from this

- The profile form (`categorical()`) and the attribute form
  (`bernoulli()` with `dim = c(n, K)`) give the same likelihood when the
  profile probabilities factor as the attribute model says. The package
  tests check this to 1e-10.
- The attribute form lets the attribute distribution be a model:
  independent attributes, a higher-order $\theta$ on a grid, or
  covariates in the logit.
- Free higher-order slopes ($\lambda_k$ with a `lognormal()` prior) are
  one more line. With 3 attributes they are weakly identified, and on
  ECPE they run to 5 to 10.
