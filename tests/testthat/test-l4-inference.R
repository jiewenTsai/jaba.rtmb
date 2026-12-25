# 估計之後的推論：vcov()、delta method、Wald 檢定、單位權重、求積的記憶體粗估
# 參考值：lm()（迴歸的 ML 共變異 = lm 的乘上 (n - p) / n）、lme4::lmer(REML = FALSE)、複製群組的未加權配適

make_reg <- function() {
  set.seed(3)
  n <- 200
  x1 <- rnorm(n)
  x2 <- rnorm(n)
  y <- 1 + 0.5 * x1 + 0.3 * x2 + rnorm(n)
  list(y = y, x1 = x1, x2 = x2, n = n)
}

reg_code <- quote({
  for (i in 1:n) {
    y[i] ~ dnorm(b0 + b1 * x1[i] + b2 * x2[i], sd = s)
  }
})

test_that("vcov() equals the covariance attached to summary()", {
  dat <- make_reg()
  fit <- jaba_ml(reg_code, dat)
  v <- vcov(fit)
  expect_equal(attr(summary(fit), "cov"), v)
  expect_equal(rownames(v), names(coef(fit)))
  ref <- lm(y ~ x1 + x2, data = as.data.frame(dat[c("y", "x1", "x2")]))
  v_ml <- vcov(ref) * (dat$n - 3) / dat$n
  expect_equal(unname(v[1:3, 1:3]), unname(v_ml), tolerance = 1e-5)
})

test_that("jaba_delta() and jaba_wald() match the closed forms from lm", {
  dat <- make_reg()
  fit <- jaba_ml(reg_code, dat)
  ref <- lm(y ~ x1 + x2, data = as.data.frame(dat[c("y", "x1", "x2")]))
  v_ml <- (vcov(ref) * (dat$n - 3) / dat$n)[2:3, 2:3]
  b <- coef(ref)[2:3]
  d <- jaba_delta(fit, \(p) c(prod = p$b1 * p$b2, diff = p$b1 - p$b2))
  se_prod <- sqrt(as.numeric(c(b[2], b[1]) %*% v_ml %*% c(b[2], b[1])))
  se_diff <- sqrt(as.numeric(c(1, -1) %*% v_ml %*% c(1, -1)))
  expect_equal(d$term, c("prod", "diff"))
  expect_equal(d$se, c(se_prod, se_diff), tolerance = 1e-5)
  w <- jaba_wald(fit, \(p) c(p$b1, p$b2))
  w_ref <- as.numeric(b %*% solve(v_ml, b))
  expect_equal(unname(w$statistic), w_ref, tolerance = 1e-5)
  expect_equal(unname(w$parameter), 2)
  expect_error(jaba_wald(fit, \(p) c(p$b1, 2 * p$b1)), "singular")
})

make_two_level <- function() {
  set.seed(11)
  n_cl <- 25
  n_per <- 6
  cl <- rep(seq_len(n_cl), each = n_per)
  x <- rnorm(n_cl * n_per)
  u <- rnorm(n_cl, 0, 0.7)
  y <- 1 + 0.5 * x + u[cl] + rnorm(n_cl * n_per)
  list(y = y, x = x, cl = cl, N = length(y), J = n_cl)
}

ri_code <- quote({
  for (j in 1:J) {
    u[j] ~ dnorm(0, sd = s_u)
  }
  for (i in 1:N) {
    y[i] ~ dnorm(b0 + b1 * x[i] + u[cl[i]], sd = s)
  }
})

test_that("unit weights of 1 give the ML fit (lmer)", {
  skip_if_not_installed("lme4")
  dat <- make_two_level()
  fit <- jaba_ml(ri_code, dat, weights = rep(1, dat$J))
  ref <- lme4::lmer(y ~ x + (1 | cl), data = as.data.frame(dat[c("y", "x", "cl")]), REML = FALSE)
  expect_equal(fit$nll, -as.numeric(logLik(ref)), tolerance = 1e-6)
  est <- unlist(jaba_values(fit)[c("b0", "b1")])
  expect_equal(unname(est), unname(lme4::fixef(ref)), tolerance = 1e-5)
  expect_warning(logLik(fit), "pseudo")
})

test_that("integer unit weights equal duplicated clusters", {
  dat <- make_two_level()
  w <- rep(c(1, 2), length.out = dat$J)
  fit_w <- jaba_ml(ri_code, dat, weights = w)
  dup <- which(w == 2)
  rows <- c(seq_along(dat$y), which(dat$cl %in% dup))
  cl_dup <- c(dat$cl, dat$J + match(dat$cl[dat$cl %in% dup], dup))
  dat_d <- list(y = dat$y[rows], x = dat$x[rows], cl = cl_dup, N = length(rows), J = dat$J + length(dup))
  fit_d <- jaba_ml(ri_code, dat_d, weights = rep(1, dat_d$J))
  expect_equal(fit_w$nll, fit_d$nll, tolerance = 1e-6)
  expect_equal(unname(fit_w$par), unname(fit_d$par), tolerance = 1e-4)
  sm <- summary(fit_w)
  expect_true(all(is.finite(sm$se)))
  expect_equal(attr(sm, "cov"), vcov(fit_w))
  expect_error(jaba_ml(ri_code, dat, weights = rep(1, 3)), "one per unit")
})

test_that("the quadrature memory estimate counts grid evaluations and warns when it is large", {
  set.seed(4)
  n <- 50
  y <- matrix(rbinom(n * 5, 1, 0.5), n, 5)
  code <- quote({
    for (i in 1:N) {
      theta[i] ~ dnorm(0, sd = s)
      for (j in 1:J) {
        y[i, j] ~ dbern(ilogit(theta[i] - b[j]))
      }
    }
  })
  model <- jaba(code, list(y = y, N = n, J = 5))
  expect_equal(quad_memory_evals(model, 10), n * 5 * 10)
  expect_true(available_memory_gb() > 0)
  local_mocked_bindings(available_memory_gb = function() 1e-6)
  expect_warning(quad_memory_check(model, 10), "may need about")
})

fit_both_tapes <- function(code, dat, ...) {
  model <- jaba(code, dat, ...)
  withr::local_options(jaba.rtmb.quad_tape = "expand")
  fit_e <- jaba_ml(model)
  withr::local_options(jaba.rtmb.quad_tape = "atomic")
  fit_a <- jaba_ml(model)
  list(expand = fit_e, atomic = fit_a)
}

test_that("the memory-saving (atomic) quadrature tape gives the expanded tape's fit", {
  skip_if_not_installed("withr")
  set.seed(8)
  n <- 120
  th <- matrix(rnorm(n * 2), n, 2)
  load <- c(1, 1, 1, 0, 0, 0)
  eta <- outer(th[, 1], load) + outer(th[, 2], 1 - load)
  y <- matrix(findInterval(eta + rlogis(n * 6), c(-0.5, 0.5)) + 1, n, 6)
  code <- quote({
    for (i in 1:N) {
      z1[i] ~ dnorm(0, sd = 1)
      z2[i] ~ dnorm(r * z1[i], sd = 1)
      for (j in 1:3) {
        y[i, j] ~ dordlogit(a[j] * z1[i], cut[j, 1:2])
      }
      for (j in 4:6) {
        y[i, j] ~ dordlogit(a[j] * z2[i], cut[j, 1:2])
      }
    }
  })
  fits <- fit_both_tapes(code, list(y = y, N = n), latent = list(sr = c("z1", "z2")), sr_adaptive = 5)
  expect_equal(fits$atomic$quad_tape, "atomic")
  expect_equal(fits$atomic$nll, fits$expand$nll, tolerance = 1e-6)
  expect_equal(unname(fits$atomic$par), unname(fits$expand$par), tolerance = 1e-4)
})

test_that("the atomic tape is not used under a Laplace layer", {
  skip_if_not_installed("withr")
  set.seed(9)
  n_s <- 10
  n <- 60
  school <- rep(seq_len(n_s), length.out = n)
  y <- matrix(rbinom(n * 4, 1, 0.5), n, 4)
  code <- quote({
    for (k in 1:S) {
      v[k] ~ dnorm(0, sd = sv)
    }
    for (i in 1:N) {
      theta[i] ~ dnorm(v[school[i]], sd = 1)
      for (j in 1:J) {
        y[i, j] ~ dbern(ilogit(theta[i] - b[j]))
      }
    }
  })
  model <- jaba(code, list(y = y, N = n, J = 4, S = n_s, school = school),
    latent = list(sr = "theta", random = "v"), sr_adaptive = 5)
  withr::local_options(jaba.rtmb.quad_tape = "atomic")
  expect_warning(fit <- jaba_ml(model), "laplace\\(\\) layer")
  expect_equal(fit$quad_tape, "expand")
})

# 對抗測試找到的問題（2026-12-04）

test_that("weighted SEs include data that belong to no unit", {
  set.seed(5)
  n_cl <- 30
  cl <- rep(seq_len(n_cl), each = 4)
  y <- 1 + rnorm(n_cl, 0, 0.7)[cl] + rnorm(length(cl))
  z <- rnorm(80, 3, 2)
  dat <- list(y = y, cl = cl, N = length(cl), J = n_cl, z = z, K = 80)
  code <- quote({
    for (j in 1:J) {
      u[j] ~ dnorm(0, sd = s_u)
    }
    for (i in 1:N) {
      y[i] ~ dnorm(b0 + u[cl[i]], sd = s)
    }
    for (k in 1:K) {
      z[k] ~ dnorm(m2, sd = s2)
    }
  })
  fit_w <- jaba_ml(code, dat, latent = "u", weights = rep(1, n_cl))
  sm <- summary(fit_w)
  se_m2 <- sm$se[sm$par == "m2"]
  expect_equal(se_m2, sqrt(mean((z - mean(z))^2) / 80), tolerance = 1e-4)
  # 單位數字也接受單欄矩陣；全部為 0 不行；沒有名稱的 start 可以
  expect_error(jaba_ml(code, dat, latent = "u", weights = rep(0, n_cl)), "all `weights` are 0")
  fit_m <- jaba_ml(code, dat, latent = "u", weights = matrix(1, n_cl, 1), start = unname(fit_w$par))
  expect_equal(fit_m$nll, fit_w$nll, tolerance = 1e-6)
  expect_error(jaba_ml(code, dat, latent = "u", start = 1:3), "must have")
})

test_that("jaba_delta() and jaba_wald() refuse non-finite values and bad arguments", {
  dat <- make_reg()
  fit <- jaba_ml(reg_code, dat)
  expect_error(jaba_delta(fit, \(p) c(p$b1, NA)), "not finite")
  expect_error(jaba_delta(fit, \(p) numeric(0)), "no values")
  expect_error(jaba_delta(fit, \(p) p$b1, level = 95), "between 0 and 1")
  expect_error(jaba_delta(fit, \(p) log(p$b1 - p$b1)), "not finite")
  expect_error(jaba_wald(fit, \(p) c(p$b1, p$b2), null = c(0, 0, 99)), "one number or 2")
  d <- jaba_delta(fit, \(p) c(one = 1, b1 = p$b1))
  expect_true(is.na(d$z[1]))
  expect_equal(d$se[1], 0)
})

test_that("the memory estimate counts each element's own data (missing responses excluded)", {
  set.seed(4)
  n <- 40
  y <- matrix(rbinom(n * 5, 1, 0.5), n, 5)
  y[1, ] <- NA
  y[2, 1:3] <- NA
  code <- quote({
    for (i in 1:N) {
      theta[i] ~ dnorm(0, sd = 1)
      for (j in 1:J) {
        y[i, j] ~ dbern(ilogit(theta[i] - b[j]))
      }
    }
  })
  model <- jaba(code, list(y = y, N = n, J = 5), latent = list(sr = "theta"), sr_adaptive = 10)
  expect_equal(quad_memory_evals(model, 10), sum(!is.na(y)) * 10)
})

test_that("jaba_casewise() works after a fit with the atomic tape", {
  skip_if_not_installed("withr")
  set.seed(6)
  n <- 80
  y <- matrix(rbinom(n * 4, 1, plogis(outer(rnorm(n), c(-1, 0, 0.5, 1), "-"))), n, 4)
  code <- quote({
    for (i in 1:N) {
      theta[i] ~ dnorm(0, sd = s)
      for (j in 1:J) {
        y[i, j] ~ dbern(ilogit(theta[i] - b[j]))
      }
    }
  })
  model <- jaba(code, list(y = y, N = n, J = 4), latent = list(sr = "theta"), sr_adaptive = 7)
  withr::local_options(jaba.rtmb.quad_tape = "atomic")
  fit <- jaba_ml(model)
  expect_equal(fit$quad_tape, "atomic")
  cw <- jaba_casewise(fit, q = 15)
  expect_equal(cw$loglik_total, cw$loglik_fit, tolerance = 1e-4)
})
