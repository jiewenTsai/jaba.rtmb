test_that("dshash matches gamlss.dist SHASHo (density, regression ML, censoring CDF)", {
  skip_if_not_installed("gamlss.dist")
  set.seed(8)
  n <- 400
  x <- runif(n)
  y <- gamlss.dist::rSHASHo(n, mu = 1 + 2 * x, sigma = 0.8, nu = 0.6, tau = 0.7)
  code <- quote({
    for (i in 1:N) {
      y[i] ~ dshash(b0 + b1 * x[i], sigma, nu, tau)
    }
  })
  md <- jaba(code, constants = list(N = n, x = x), data = list(y = y),
    inits = list(b0 = 0, b1 = 0, sigma = 1, nu = 0, tau = 1), fixed = c("b0", "b1", "sigma", "nu", "tau"),
    log_par = c("sigma", "tau"))
  p <- c(0.9, 2.1, log(0.7), 0.5, log(0.8))
  ref <- sum(gamlss.dist::dSHASHo(y, 0.9 + 2.1 * x, 0.7, 0.5, 0.8, log = TRUE))
  expect_equal(-md$obj$fn(p), ref, tolerance = 1e-10)
  fit <- jaba_ml(md)
  nll_ref <- function(q) -sum(gamlss.dist::dSHASHo(y, q[1] + q[2] * x, exp(q[3]), q[4], exp(q[5]), log = TRUE))
  opt <- optim(fit$par, nll_ref, method = "BFGS", control = list(reltol = 1e-14))
  expect_equal(fit$nll, opt$value, tolerance = 1e-6)
  # 右設限：log(1 - F(c))，F 是 pSHASHo
  yc <- ifelse(y > 2.5, NA, y)
  code_c <- quote({
    for (i in 1:N) {
      y[i] ~ dshash(b0 + b1 * x[i], sigma, nu, tau)
      cc[i] ~ dinterval(y[i], 2.5)
    }
  })
  mc <- jaba(code_c, constants = list(N = n, x = x), data = list(y = yc, cc = as.integer(y > 2.5)),
    inits = list(b0 = 0, b1 = 0, sigma = 1, nu = 0, tau = 1), fixed = c("b0", "b1", "sigma", "nu", "tau"),
    log_par = c("sigma", "tau"))
  obs <- !is.na(yc)
  mu <- 0.9 + 2.1 * x
  ref_c <- sum(gamlss.dist::dSHASHo(y[obs], mu[obs], 0.7, 0.5, 0.8, log = TRUE)) +
    sum(log(1 - gamlss.dist::pSHASHo(2.5, mu[!obs], 0.7, 0.5, 0.8)))
  expect_equal(-mc$obj$fn(p), ref_c, tolerance = 1e-8)
})

test_that("dald: ML location equals quantreg::rq, and the density integrates to 1", {
  skip_if_not_installed("quantreg")
  set.seed(4)
  n <- 300
  x <- runif(n)
  y <- 1 + 2 * x + rnorm(n) * (0.5 + x)
  code <- quote({
    for (i in 1:N) {
      y[i] ~ dald(b0 + b1 * x[i], sigma, 0.9)
    }
  })
  md <- jaba(code, constants = list(N = n, x = x), data = list(y = y), inits = list(b0 = 0, b1 = 0, sigma = 1),
    fixed = c("b0", "b1", "sigma"), log_par = "sigma")
  rq_fit <- quantreg::rq(y ~ x, tau = 0.9)
  # 檢查函數的最小值：jaba 的估計不比 rq 的解差（目標不可微，只比目標值）
  check_loss <- function(b) sum((y - b[1] - b[2] * x) * (0.9 - (y - b[1] - b[2] * x < 0)))
  fit <- jaba_ml(md)
  expect_lt(check_loss(fit$par[1:2]) - check_loss(coef(rq_fit)), 1e-3)
  f <- function(v) exp(jaba.rtmb:::vec_dist$dald(v, 0.3, 1.7, 0.25))
  expect_equal(integrate(f, -Inf, Inf)$value, 1, tolerance = 1e-6)
})
