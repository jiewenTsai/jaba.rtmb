test_that("jaba_register adds a deterministic function and a density", {
  # 函數：二次式；分配：內建 dlogis 的另一種寫法（覆蓋後再還原）
  old <- jaba.rtmb:::.jaba_reg$fun
  on.exit(assign("fun", old, envir = jaba.rtmb:::.jaba_reg), add = TRUE)
  jaba_register(fun = list(sq_plus = function(x, c) x^2 + c))
  code <- quote({
    m <- sq_plus(b, 1)
    for (i in 1:N) {
      y[i] ~ dnorm(m, sd = 1)
    }
  })
  y <- c(1.5, 2.5, 2, 3)
  md <- jaba(code, constants = list(N = 4), data = list(y = y), inits = list(b = 1), fixed = "b")
  expect_equal(-md$obj$fn(0.7), sum(dnorm(y, 0.7^2 + 1, 1, log = TRUE)), tolerance = 1e-10)
  expect_equal(as.vector(md$obj$gr(0.7)), numDeriv::grad(md$obj$fn, 0.7), tolerance = 1e-6)

  old_d <- jaba.rtmb:::.jaba_reg$dist
  on.exit(assign("dist", old_d, envir = jaba.rtmb:::.jaba_reg), add = TRUE)
  jaba_register(dist = list(dlogis = function(x, location, scale) {
    z <- (x - location) / scale
    -z - log(scale) - 2 * log(1 + exp(-z))
  }))
  code2 <- quote({
    for (i in 1:N) {
      y[i] ~ dlogis(mu, scale = 2)
    }
  })
  md2 <- jaba(code2, constants = list(N = 4), data = list(y = y), inits = list(mu = 0), fixed = "mu")
  expect_equal(-md2$obj$fn(0.3), sum(dlogis(y, 0.3, 2, log = TRUE)), tolerance = 1e-10)
})

test_that("SIR draws from jaba_elgm reproduce a skewed conjugate posterior", {
  code <- quote({
    lam ~ dgamma(2, 1)
    for (i in 1:N) {
      y[i] ~ dpois(lam)
    }
  })
  y <- c(0, 1, 0, 2, 1)
  md <- jaba(code, constants = list(N = 5), data = list(y = y), inits = list(lam = 1), fixed = "lam",
    log_par = "lam", bayes = TRUE)
  fit <- jaba_elgm(md, k = 7)
  dr <- jaba_draws(fit, n = 4000, method = "sir")
  lam <- exp(dr[, 1])
  shape <- 2 + sum(y)
  rate <- 1 + length(y)
  expect_lt(abs(mean(lam) - shape / rate) / sqrt(shape) * rate, 0.08)
  expect_lt(abs(sd(lam) / (sqrt(shape) / rate) - 1), 0.08)
  expect_lt(abs(mean(lam < qgamma(0.1, shape, rate)) - 0.1), 0.02)
})
