# 固定 sr 格點的格距對後驗 SD（sr_spacing.R；doc1 §3.4，E7）

test_that("a step of 0.5 warns for 40 items, not for 20", {
  code <- quote({
    for (j in 1:J) {
      a[j] ~ dlnorm(0, 1)
      b[j] ~ dnorm(0, sd = 2)
    }
    for (i in 1:N) {
      theta[i] ~ dnorm(0, 1)
      for (j in 1:J) {
        logit(p[i, j]) <- a[j] * (theta[i] - b[j])
        y[i, j] ~ dbern(p[i, j])
      }
    }
  })
  set.seed(1)
  n <- 200
  fit_one <- function(n_item) {
    a0 <- exp(rnorm(n_item, 0.3, 0.2))
    b0 <- rnorm(n_item)
    th <- rnorm(n)
    y <- matrix(rbinom(n * n_item, 1, plogis(outer(th, b0, "-") * rep(a0, each = n))), n)
    md <- jaba(code, data = list(y = y), constants = list(N = n, J = n_item),
      inits = list(a = rep(1, n_item), b = rep(0, n_item)), fixed = c("a", "b"), sr = "theta", log_par = "a",
      sr_grid = seq(-7, 7, 0.5))
    list(md = md, fit = jaba_ml(md, check_grid = FALSE))
  }
  # 20 題：後驗 SD 最小 0.35，上界 0.011；估計值只移動 6e-4 個 SE
  r20 <- expect_no_warning(fit_one(20))
  expect_lt(check_sr_spacing(r20$md, r20$fit$par)$err, 1)
  # 40 題：後驗 SD 最小 0.24，上界 2.0；估計值移動 0.05 個 SE
  # 和細格點的積分比較，說明差多少
  expect_warning(expect_warning(fit_one(40), "coarse relative to the posterior SD of `theta`"), "too coarse for the distribution of `theta`.*too (low|high)")
})
