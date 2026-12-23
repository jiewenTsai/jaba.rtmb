# jaba vs tppcm (TAM): the two-parameter partial credit model


This tutorial fits the two-parameter partial credit model (TPPCM; Yu,
1991) twice: with tppcm, which builds a design for `TAM::tam.mml.3pl()`,
and with jaba, from a model written in jaba’s embedded syntax. It
compares the estimates, the standard errors and the time.

## Model and data

Item $i$ has categories $k = 0, \dots, K-1$. Every step $l$ has its own
slope $a_{il}$ and intercept $d_{il}$:

$$P(X_i = k \mid \theta) \propto \exp\Big(\sum_{l \le k} (a_{il}\theta + d_{il})\Big),
\qquad \theta \sim N(0, 1).$$

The data are the four mathematics self-concept items of
`CDM::data.Students` (2400 students, 4 categories, 229 missing
responses).

``` r
library(jaba.rtmb)
library(tppcm)
data(data.Students, package = "CDM")
sc <- data.Students[, c("sc1", "sc2", "sc3", "sc4")]
dim(sc)
```

    [1] 2400    4

A small timing helper:

``` r
timed <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  value <- force(expr)
  list(value = value, sec = proc.time()[["elapsed"]] - t0)
}
```

## tppcm and TAM

TAM integrates $\theta$ over fixed nodes, 21 on $[-6, 6]$ by default.
The log-likelihood depends a little on the nodes, so the comparison uses
61 nodes as well.

``` r
tam_21 <- timed(TAM::tam.mml.3pl(sc, E = tppcm(sc), est.variance = FALSE, verbose = FALSE))
nodes_61 <- seq(-6, 6, length.out = 61)
tam_61 <- timed(TAM::tam.mml.3pl(sc, E = tppcm(sc), est.variance = FALSE, verbose = FALSE,
  control = list(nodes = nodes_61)))
c(logLik_21 = -tam_21$value$ic$deviance / 2, logLik_61 = -tam_61$value$ic$deviance / 2)
```

    logLik_21 logLik_61 
    -9419.699 -9419.605 

``` r
pars_tam <- irt_pars(tam_61$value, se = TRUE, fit = FALSE)
pars_tam$items
```

           disc1    disc2     disc3       diff1     diff2    diff3
    sc1 2.939613 3.807975 1.2420137 -0.57194786 0.7801864 2.803988
    sc2 2.258540 1.626043 0.6793912 -0.26413452 0.9861472 2.870431
    sc3 2.562856 2.273872 1.0315676 -0.05488515 0.9105197 1.799362
    sc4 2.053635 2.619344 1.1773715 -1.01604474 0.3617924 1.815601

## jaba

jaba’s data are in long format, one row per response. Missing responses
are dropped. `partial_credit()` needs categories 1 to K, so the
responses are shifted by 1.

``` r
y_wide <- as.matrix(sc) + 1
n_person <- nrow(y_wide)
n_item <- ncol(y_wide)
person <- rep(seq_len(n_person), times = n_item)
item <- rep(seq_len(n_item), each = n_person)
y <- as.vector(y_wide)
keep <- !is.na(y)
dat <- list(y = y[keep], person = person[keep], item = item[keep], n_person = n_person,
  n_item = n_item)
length(dat$y)
```

    [1] 9371

`partial_credit(eta, steps, disc =)` gives step $l$ the logit
`disc[l] * (eta - steps[l])`. With one slope per step
(`disc = a[item, ]`) this is the TPPCM, written with step difficulties
$b_{il} = -d_{il} / a_{il}$ as TAM reports them. The two forms have the
same likelihood.

``` r
tppcm_model <- jaba_model({
  a ~ normal(1, 2, dim = c(n_item, 3))
  b ~ normal(0, 3, dim = c(n_item, 3))
  theta ~ normal(0, 1, dim = n_person) |> grid(nodes = seq(-6.9, 6.9, by = 0.2))
  y ~ partial_credit(theta[person], b[item, ], disc = a[item, ], observed = TRUE)
})
```

Each unknown goes in a layer:

- `a` and `b` have no pipe, so they are parameters estimated by maximum
  likelihood. Their priors only give their ranges under ML.
- `theta` is summed over a fixed grid (`|> grid()`), 70 nodes on
  $[-6.9, 6.9]$. This is the same idea as TAM’s nodes, with a finer
  grid. `|> quadrature()` would use an adaptive grid per person instead.

``` r
inits <- list(a = matrix(1, n_item, 3), b = matrix(0, n_item, 3))
fit <- timed(jaba(tppcm_model, data = dat, method = "ml", inits = inits))
se <- timed(summary(fit$value))
c(logLik = -fit$value$nll)
```

       logLik 
    -9419.604 

## Comparison

Both report the slopes $a_{il}$ and the step difficulties $b_{il}$.

``` r
est <- se$value
a_jaba <- matrix(est$est[1:12], 4, 3)
b_jaba <- matrix(est$est[13:24], 4, 3)
a_tam <- as.matrix(pars_tam$items[, c("disc1", "disc2", "disc3")])
b_tam <- as.matrix(pars_tam$items[, c("diff1", "diff2", "diff3")])
se_a_jaba <- matrix(est$se[1:12], 4, 3)
se_a_tam <- as.matrix(pars_tam$se[, c("disc1", "disc2", "disc3")])
comparison <- data.frame(
  quantity = c("logLik", "max |a difference|", "max |b difference|", "max |SE(a) difference|"),
  value = c(
    sprintf("TAM 61 nodes %.3f, jaba %.3f", -tam_61$value$ic$deviance / 2, -fit$value$nll),
    signif(max(abs(a_jaba - a_tam)), 2),
    signif(max(abs(b_jaba - b_tam)), 2),
    signif(max(abs(se_a_jaba - se_a_tam)), 2)
  )
)
knitr::kable(comparison)
```

| quantity                 | value                                  |
|:-------------------------|:---------------------------------------|
| logLik                   | TAM 61 nodes -9419.605, jaba -9419.604 |
| max \|a difference\|     | 0.0059                                 |
| max \|b difference\|     | 0.0013                                 |
| max \|SE(a) difference\| | 0.0011                                 |

Time in seconds:

``` r
timing <- data.frame(
  step = c("build and estimate", "standard errors", "total"),
  TAM_21_nodes = c(tam_21$sec, NA, tam_21$sec),
  TAM_61_nodes = c(tam_61$sec, NA, tam_61$sec),
  jaba = c(fit$sec, se$sec, fit$sec + se$sec)
)
knitr::kable(timing, digits = 2)
```

| step               | TAM_21_nodes | TAM_61_nodes | jaba |
|:-------------------|-------------:|-------------:|-----:|
| build and estimate |         0.44 |         1.16 | 2.51 |
| standard errors    |           NA |           NA | 1.86 |
| total              |         0.44 |         1.16 | 4.37 |

## What to take away

- Same model, same answer. jaba’s log-likelihood equals TAM’s with 61
  nodes to 1e-3. The slopes agree within 0.006, the difficulties within
  0.0013 and the SEs of the slopes within 0.0012. TAM’s default 21 nodes
  give a log-likelihood about 0.1 lower.
- TAM is faster. Building and fitting the model in jaba takes about
  twice as long as TAM with 61 nodes. The standard errors use the exact
  AD Hessian, because the model has no Laplace layer.
- jaba changes the model by changing one line. With one slope per item,
  `disc = alpha[item]`, the model is the GPCM. Without `disc` it is the
  PCM. Score tests, M2 and differential step functioning are tppcm’s own
  work and have no jaba counterpart.
