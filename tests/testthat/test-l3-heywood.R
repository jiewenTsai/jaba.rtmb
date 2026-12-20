test_that("diverging adaptive rounds fall back to the fixed grid and name the running parameters", {
  # 2PL 4 題、150 人：第 1 題的斜率跑向無限大（mirt 500 個 EM 循環不收斂，-logLik 370.87）。
  # 適應性求積的中心跟著發散，-logLik 從第 2 輪的 380.7 變成 461.8；固定格點給 370.87
  set.seed(21)
  n <- 150
  n_item <- 4
  th <- rnorm(n)
  y_wide <- matrix(rbinom(n * n_item, 1, plogis(outer(th, seq(-1, 1, length.out = n_item), `-`))), n)
  dat <- list(y = as.vector(y_wide), person = rep(seq_len(n), n_item), item = rep(seq_len(n_item), each = n),
    n = n, n_item = n_item)
  m <- jaba_model({
    a ~ lognormal(0, 1, dim = n_item)
    b ~ normal(0, 5, dim = n_item)
    theta ~ normal(0, 1, dim = n) |> quadrature()
    y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE)
  })
  expect_warning(fit <- jaba(m, data = dat, method = "ml"), "b\\[1\\], log\\(a\\[1\\]\\) moved.*returning the fixed-grid fit")
  expect_null(fit$model$sr_adaptive)
  expect_equal(fit$nll, 370.8664, tolerance = 1e-4)
  expect_lt(fit$grid_fallback[["nll_grid"]], fit$grid_fallback[["nll_adaptive"]])
  expect_true(all(is.finite(fit$par)))
})
