# theta 的曲線很陡：求積點之間的變化會漏掉。對照值是手寫的細格點積分
sp_data <- function(seed, n, j, eta) {
  set.seed(seed)
  d <- list(person = rep(1:n, j), item = rep(1:j, each = n), N = n, J = j)
  d$y <- stats::rbinom(n * j, 1, stats::plogis(eta(stats::rnorm(n)[d$person], seq(-1, 1, length.out = j)[d$item])))
  d
}
sp_marg <- function(d, eta, g = seq(-8, 8, length.out = 6401)) {
  L <- vapply(g, \(t) rowsum(stats::plogis(ifelse(d$y == 1, 1, -1) * eta(t), log.p = TRUE), d$person)[, 1] +
    stats::dnorm(t, log = TRUE), numeric(d$N))
  m <- apply(L, 1, max)
  sum(m + log(rowSums(exp(L - m)))) + d$N * log(diff(g)[1])
}

test_that("steep curves of theta give the integral of a fine grid", {
  d <- sp_data(1, 30, 6, \(t, b) t - b)
  for (k in c(12, 60)) {
    m <- eval(parse(text = sprintf(paste("jaba.ir::jaba_model({ b ~ normal(0, 2, dim = J); theta ~ normal(0, 1, dim = N) |>",
      "quadrature(); y ~ bernoulli(logit = 2 * plogis(%g * (theta[person] - 0.6)) - b[item], observed = TRUE) })"), k)))
    expect_message(f <- jaba(m, data = d, method = "map"), "too far apart for the distribution of `theta`")
    b <- jaba_values(f)$b
    expect_equal(as.numeric(logLik(f)), sp_marg(d, \(t) 2 * stats::plogis(k * (t - 0.6)) - b[d$item]), tolerance = 1e-5)
  }
})

test_that("peaks that only the denser scan sees do not hide the error", {
  # 粗的掃描看不到第二個峰，加密後 30 人有 3 人：以前就不再比較，回報 -110.88
  d <- sp_data(1, 30, 6, \(t, b) t - b)
  for (k in c(18, 20, 22)) {
    m <- eval(parse(text = sprintf(paste("jaba.ir::jaba_model({ b ~ normal(0, 2, dim = J); theta ~ normal(0, 1, dim = N) |>",
      "quadrature(); y ~ bernoulli(logit = 2 * plogis(%g * (theta[person] - 0.6)) - b[item], observed = TRUE) })"), k)))
    f <- suppressWarnings(suppressMessages(jaba(m, data = d, method = "map")))
    b <- jaba_values(f)$b
    expect_lt(abs(as.numeric(logLik(f)) - sp_marg(d, \(t) 2 * stats::plogis(k * (t - 0.6)) - b[d$item])), 0.02)
  }
})

test_that("a steep curve with a free height is right under ML with many persons, also with 60 points", {
  d <- sp_data(12, 300, 8, \(t, b) 1.5 * tanh(3 * t) - b)
  for (q in c(10, 60)) {
    m <- eval(parse(text = sprintf(paste("jaba.ir::jaba_model({ a ~ lognormal(0, 0.5); b ~ normal(0, 2, dim = J);",
      "theta ~ normal(0, 1, dim = N) |> quadrature(points = %d);",
      "y ~ bernoulli(logit = a * tanh(3 * theta[person]) - b[item], observed = TRUE) })"), q)))
    f <- suppressWarnings(suppressMessages(jaba(m, data = d, method = "ml")))
    v <- jaba_values(f)
    expect_lt(abs(as.numeric(logLik(f)) - sp_marg(d, \(t) v$a * tanh(3 * t) - v$b[d$item])), 0.1)
  }
})

test_that("ordinary models keep the quadrature points and give no message", {
  d <- sp_data(3, 200, 8, \(t, b) t - b)
  m <- jaba.ir::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE)
  })
  expect_no_message(f <- jaba(m, data = d, method = "map"), message = "too far apart")
  expect_null(f$model$wide_grid)
})

test_that("an ML slope that runs to infinity has the right log-likelihood and is named", {
  set.seed(4)
  n <- 400L
  j <- 12L
  th <- rnorm(n)
  a <- runif(j, 0.3, 2.5)
  b <- seq(-3.5, 3.5, length.out = j)
  d <- list(y = rbinom(n * j, 1, plogis(outer(th, a) - rep(a * b, each = n))), person = rep(1:n, j), item = rep(1:j, each = n),
    N = n, J = j)
  m <- jaba.ir::jaba_model({
    a ~ normal(1, 0.5, lower = 0, dim = J)
    b ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE)
  })
  expect_warning(f <- suppressMessages(jaba(m, data = d, method = "ml")), "b\\[12\\].*runs to infinity")
  v <- jaba_values(f)
  expect_lt(abs(as.numeric(logLik(f)) - sp_marg(d, \(t) v$a[d$item] * t - v$b[d$item])), 0.1)
  # 直接最大化是 -2035.33；修之前回報 -2053.86
  expect_gt(as.numeric(logLik(f)), -2038)
  # 受試者換順序只改變捨入誤差，但斜率停在別處，固定格點到不了嚴的門檻
  set.seed(2)
  d$y <- as.vector(matrix(d$y, n, j)[sample(n), ])
  expect_warning(f <- suppressMessages(jaba(m, data = d, method = "ml")), "runs to infinity")
  v <- jaba_values(f)
  expect_lt(abs(as.numeric(logLik(f)) - sp_marg(d, \(t) v$a[d$item] * t - v$b[d$item])), 0.1)
  expect_gt(as.numeric(logLik(f)), -2038)
})

test_that("two steep dimensions warn with the size of the error", {
  d <- sp_data(5, 60, 8, \(t, b) 2 * tanh(4 * t) - b)
  d$k <- rep(1:2, length.out = 8)[d$item]
  m <- jaba.ir::jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = c(N, 2)) |> quadrature(points = 6)
    y ~ bernoulli(logit = 3 * tanh(8 * (theta[person, 1] + theta[person, 2] - 0.5)) - b[item], observed = TRUE)
  })
  expect_warning(suppressMessages(withCallingHandlers(jaba(m, data = d, method = "map"),
    warning = \(w) if (grepl("did not settle", conditionMessage(w))) invokeRestart("muffleWarning"))), "too far apart for the distribution of `theta`.*estimate is .* too low")
})

test_that("casewise results and SEs on a very fine grid equal those of a coarser one", {
  d <- sp_data(1, 30, 6, \(t, b) t - b)
  m <- jaba.ir::jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = 2 * plogis(5 * (theta[person] - 0.6)) - b[item], observed = TRUE)
  })
  f <- suppressMessages(jaba(m, data = d, method = "map"))
  at <- function(n) {
    g <- f
    g$model$wide_grid <- list(theta = seq(-8, 8, length.out = n))
    jaba_casewise(g)
  }
  few <- at(200)
  many <- at(900)
  for (k in c("loglik", "scores", "eap", "post_sd", "post_sd_total")) expect_equal(many[[k]], few[[k]], tolerance = 1e-5, label = k)
  # 二階導數：AD 與梯度差分
  obj <- jaba.rtmb:::fixed_grid_obj(f$model, f$par, list(theta = seq(-8, 8, length.out = 200)))
  h <- jaba.rtmb:::outer_hessian(obj, f$par)
  obj$jaba_grid_evals <- 1e7
  expect_equal(unname(jaba.rtmb:::outer_hessian(obj, f$par)), unname(h), tolerance = 1e-4)
})
