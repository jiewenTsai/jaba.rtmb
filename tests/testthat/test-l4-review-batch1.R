# 套件審查（2026-12-04）找到的「靜靜給錯數字」與穩定性問題

test_that("a truncated latent variable is not integrated outside its support", {
  set.seed(1)
  n <- 30
  y <- 1 + 0.8 * abs(rnorm(n)) + rnorm(n, 0, 0.3)
  code <- quote({
    for (i in 1:N) {
      u[i] ~ T(dnorm(0, 1), 0, )
      y[i] ~ dnorm(mu + s * u[i], sd = se)
    }
    mu ~ dnorm(0, sd = 10)
    s ~ dnorm(0, sd = 10)
    se ~ dunif(0, 10)
  })
  build <- function(...) {
    jaba(code, list(y = y), constants = list(N = n), inits = list(mu = 0, s = 1, se = 1),
      fixed = c("mu", "s", "se"), ...)
  }
  expect_error(build(sr = "u"), "outside the support \\[0, Inf\\] .* with T\\(\\)")
  expect_error(build(random = "u"), "normal\\(\\) prior of `u` has the range \\[0, Inf\\]")
  md <- build(sr = "u", sr_grid = seq(0, 7, 0.01))
  # 正確值：每人 ∫_0^∞ 2 φ(u) φ(y | mu + s u, se) du
  par <- c(1, 0.8, 0.3)
  exact <- -sum(vapply(y, \(yi) {
    log(stats::integrate(\(u) 2 * dnorm(u) * dnorm(yi, par[1] + par[2] * u, par[3]), 0, Inf)$value)
  }, numeric(1)))
  expect_equal(md$obj$fn(par), exact, tolerance = 1e-4)
})

test_that("a partly defined deterministic variable and an unindexed pi are handled", {
  set.seed(2)
  g <- rep(1:2, each = 20)
  y <- c(5, 9)[g] + rnorm(40)
  code <- quote({
    mu[1] <- a
    for (i in 1:N) y[i] ~ dnorm(mu[g[i]], sd = s)
  })
  expect_error(jaba_ml(code, list(y = y, g = g, N = 40)), "mu\\[2\\] is used in the model but never defined")
  tt <- 1:48
  y3 <- 2 + 1.5 * cos(2 * pi * tt / 12) + rnorm(48, 0, 0.5)
  code_pi <- quote({
    for (i in 1:N) y[i] ~ dnorm(a + b * cos(2 * pi * t[i] / 12), sd = s)
  })
  fit <- jaba_ml(code_pi, list(y = y3, t = tt, N = 48))
  expect_equal(names(coef(fit)), c("a", "b", "log(s)"))
  ref <- stats::lm(y3 ~ cos(2 * pi * tt / 12))
  expect_equal(unname(coef(fit)[1:2]), unname(coef(ref)), tolerance = 1e-6)
})

test_that("named bounds apply to the named variable only, and prior bounds show in print()", {
  set.seed(4)
  x <- rnorm(100)
  y <- 1 + 0.6 * x + rnorm(100)
  code <- quote({
    for (i in 1:N) y[i] ~ dnorm(b0 + b1 * x[i], sd = s)
  })
  dat <- list(y = y, x = x, N = 100)
  fit <- jaba_ml(code, dat, lower = c(b1 = 0))
  expect_equal(fit$model$lower, c(-Inf, 0, -Inf))
  expect_equal(unname(coef(fit)[1:2]), unname(coef(stats::lm(y ~ x))), tolerance = 1e-6)
  expect_error(jaba_ml(code, dat, lower = c(bb = 0)), "unknown: bb")
  code_u <- quote({
    for (i in 1:N) y[i] ~ dnorm(b0 + b1 * x[i], sd = s)
    b0 ~ dnorm(0, sd = 10)
    b1 ~ dunif(-1, 1)
    s ~ dunif(0, 10)
  })
  y2 <- 1 + 2 * x + rnorm(100)
  fit_u <- jaba_ml(code_u, list(y = y2, x = x, N = 100))
  expect_output(print(fit_u), "b1 = 1 is at its upper bound 1 \\(prior `b1 ~ dunif\\((min = )?-1, (max = )?1\\)`\\)")
})

test_that("a variance estimated at 0 on the log scale is reported, and collinear SEs are kept", {
  set.seed(6)
  gg <- rep(1:30, each = 5)
  e <- rnorm(150)
  e <- e - ave(e, gg) + rnorm(150, 0, 0.001)
  code <- quote({
    for (j in 1:G) u[j] ~ dnorm(0, sd = tau)
    for (i in 1:N) y[i] ~ dnorm(b0 + u[g[i]], sd = s)
  })
  fit <- jaba_ml(code, list(y = 1 + e, g = gg, N = 150, G = 30), latent = list(random = "u"))
  expect_warning(sm <- summary(fit), "log\\(tau\\) = .* is at the edge of its range")
  expect_true(is.na(sm$se[1]))
  expect_equal(sm$se[2], sqrt(mean((e - mean(e))^2) / 150), tolerance = 1e-3)
  set.seed(7)
  t7 <- runif(400, 20, 30)
  y7 <- 3 + 0.1 * t7 - 0.005 * t7^2 + rnorm(400)
  code_q <- quote({
    for (i in 1:N) y[i] ~ dnorm(b0 + b1 * t[i] + b2 * t[i]^2, sd = s)
  })
  fit_q <- jaba_ml(code_q, list(y = y7, t = t7, N = 400))
  expect_warning(sm_q <- summary(fit_q), "almost perfectly correlated")
  se_lm <- summary(stats::lm(y7 ~ t7 + I(t7^2)))$coefficients[, 2] * sqrt(397 / 400)
  expect_equal(sm_q$se[1:3], unname(se_lm), tolerance = 1e-3)
})

test_that("a mixture stuck at the one-class saddle warns, and n_starts finds the two classes", {
  set.seed(3)
  n <- 500
  cls <- rbinom(n, 1, 0.4) + 1
  y <- matrix(rbinom(n * 6, 1, rbind(rep(0.2, 6), rep(0.8, 6))[cls, ]), n, 6)
  code <- quote({
    for (i in 1:N) {
      z[i] ~ dcat(pr[1:2])
      for (j in 1:J) {
        y[i, j] ~ dbern(p[z[i], j])
      }
    }
    pr[1:2] ~ ddirch(alpha[1:2])
    for (k in 1:2) {
      for (j in 1:J) {
        p[k, j] ~ dunif(0, 1)
      }
    }
  })
  dat <- list(y = y, N = n, J = 6, alpha = c(1, 1))
  # 自己給的起始值照用：從一類的解出發（兩類都是各題的答對率），梯度是 0，停在原地，要有警告
  p_one <- colMeans(y)
  expect_warning(fit <- jaba_ml(code, dat, inits = list(p = rbind(p_one, p_one), pr = c(0.5, 0.5))),
    "classes are not separated")
  expect_equal(fit$nll, 2057.2560, tolerance = 1e-6)
  expect_message(fit5 <- jaba_ml(code, dat, n_starts = 5), "reached from")
  expect_equal(fit5$nll, 1772.6931, tolerance = 1e-6)
  expect_equal(nrow(fit5$starts), 5)
  z <- rep(NA, n)
  z[1:3] <- 0
  expect_error(jaba_ml(code, c(dat, list(z = z))), "class numbers 1 to 2; found 0")
  # 預設起始值每一類都一樣。離不離得開鞍點看浮點誤差（Apple M4 上這組資料離得開，下面這組離不開；
  # x86 Linux 的舊版 R 兩組都離得開）。停在一類的解時自動換起點，所以兩種情形都要得到兩類的解
  expect_equal(suppressMessages(jaba_ml(code, dat))$nll, 1772.6931, tolerance = 1e-6)
  set.seed(1)
  cls <- rbinom(300, 1, 0.5) + 1
  y <- matrix(rbinom(1800, 1, rbind(rep(0.8, 6), rep(0.25, 6))[cls, ]), 300, 6)
  dat <- list(y = y, N = 300, J = 6, alpha = c(1, 1))
  msg <- character()
  fit_d <- withCallingHandlers(jaba_ml(code, dat), message = \(m) {
    msg <<- c(msg, conditionMessage(m))
    invokeRestart("muffleMessage")
  })
  expect_equal(fit_d$nll, 1121.1371, tolerance = 1e-6)
  if (any(grepl("trying 4 random starting points", msg))) expect_equal(nrow(fit_d$starts), 5) else expect_null(fit_d$starts)
})

test_that("a posterior mode on a bound does not break jaba_elgm(), MH or jaba_casewise()", {
  set.seed(6)
  gg <- rep(1:30, each = 5)
  e <- rnorm(150)
  e <- e - ave(e, gg)
  code <- quote({
    for (j in 1:G) u[j] ~ dnorm(0, sd = tau)
    for (i in 1:N) y[i] ~ dnorm(mu + u[g[i]], sd = s)
    mu ~ dnorm(0, sd = 10)
    tau ~ dunif(0, 10)
    s ~ dunif(0, 10)
  })
  dat <- list(y = e, g = gg, N = 150, G = 30)
  fit <- jaba_ml(code, dat, latent = list(random = "u"))
  expect_true(jaba.rtmb:::at_bound(fit$par, fit$model$lower, fit$model$upper)[2])
  cw <- suppressWarnings(jaba_casewise(fit))
  expect_true(all(is.finite(cw$ipc[, c(1, 3)])))
  expect_true(all(is.na(cw$ipc[, 2])))
  skip_if_not_installed("aghq")
  md <- jaba(code, dat, latent = list(random = "u"), bayes = TRUE)
  el <- jaba_elgm(md, k = 3)
  expect_true(all(is.finite(el$summary$mean)))
  mh <- jaba_mcmc(md, method = "mh", chains = 1, iter = 600, warmup = 300)
  # 之前接受率是 0、鏈完全不動
  expect_gt(mh$accept, 0)
  expect_gt(stats::sd(mh$draws[, 2]), 0)
  expect_equal(jaba.rtmb:::mh_step(0, -Inf, function(u) 0, matrix(1), 1)$accept, TRUE)
})

test_that("a Laplace SE survives data on a tiny scale, and one adaptive point means Laplace", {
  set.seed(10)
  g <- rep(1:40, each = 6)
  y <- 2 + rnorm(40, 0, 0.7)[g] + rnorm(240, 0, 0.47)
  code <- quote({
    for (j in 1:G) u[j] ~ dnorm(0, sd = tau)
    for (i in 1:N) y[i] ~ dnorm(mu + u[g[i]], sd = s)
    mu ~ dnorm(0, sd = 10)
    tau ~ dunif(0, 10)
    s ~ dunif(0, 10)
  })
  se_at <- function(sc) {
    fit <- jaba_ml(code, list(y = y * sc, g = g, N = 240, G = 40), latent = list(random = "u"))
    summary(fit)$se / sc
  }
  expect_equal(se_at(1e-4), se_at(1), tolerance = 1e-3)
  set.seed(11)
  g3 <- rep(1:150, each = 4)
  x <- rnorm(600)
  yb <- rbinom(600, 1, plogis(-0.5 + x + rnorm(150, 0, 2)[g3]))
  code_b <- quote({
    for (j in 1:G) u[j] ~ dnorm(0, sd = tau)
    for (i in 1:N) y[i] ~ dbern(ilogit(b0 + b1 * x[i] + u[g[i]]))
  })
  dat_b <- list(y = yb, x = x, g = g3, N = 600, G = 150)
  expect_message(f1 <- jaba_ml(code_b, dat_b, latent = "u", sr_adaptive = 1), "Laplace approximation")
  f_lap <- jaba_ml(code_b, dat_b, latent = list(random = "u"))
  expect_equal(f1$nll, f_lap$nll, tolerance = 1e-8)
})

test_that("classes that coincide are found, except when the model cannot tell them apart by design", {
  mix <- quote({
    for (i in 1:N) {
      z[i] ~ dcat(pr[1:C])
      for (j in 1:J) {
        y[i, j] ~ dbern(p[z[i], j])
      }
    }
    pr[1:C] ~ ddirch(alpha[1:C])
    for (k in 1:C) {
      for (j in 1:J) {
        p[k, j] ~ dunif(0, 1)
      }
    }
  })
  set.seed(1)
  p_true <- rbind(rep(0.15, 6), rep(c(0.85, 0.2), each = 3), rep(0.85, 6))
  y <- matrix(rbinom(2400, 1, p_true[sample(3, 400, TRUE), ]), 400, 6)
  dat <- \(n_class) list(y = y, N = 400, J = 6, C = n_class, alpha = rep(1, n_class))
  two <- suppressMessages(jaba_ml(mix, dat(2), n_starts = 5))
  est <- coef(two)
  p2 <- matrix(est[grep("^p\\[", names(est))], 2, 6)
  p2[] <- pmin(pmax(p2, 1e-3), 1 - 1e-3)
  w <- colMeans(post_class(two))
  # the two-class solution with one class split in two equal ones: the gradient is 0 there
  expect_warning(split <- jaba_ml(mix, dat(3), inits = list(p = p2[c(1, 1, 2), ], pr = c(w[1] / 2, w[1] / 2, w[2]))),
    "classes 1 and 2 have the same parameters")
  expect_equal(split$nll, two$nll, tolerance = 1e-6)
  expect_no_warning(three <- suppressMessages(jaba_ml(mix, dat(3))))
  expect_lt(three$nll, split$nll - 10)

  # items that need the first attribute only: profiles that differ in the second one are equal by design
  e_mat <- matrix(rep(c(0, 1, 0, 1), 6), 4, 6)
  y <- matrix(rbinom(2400, 1, 0.2 + 0.6 * e_mat[sample(4, 400, TRUE), ]), 400, 6)
  dina <- quote({
    for (i in 1:N) {
      z[i] ~ dcat(pr[1:4])
      for (j in 1:J) {
        y[i, j] ~ dbern(g[j] + s[j] * e_mat[z[i], j])
      }
    }
    pr[1:4] ~ ddirch(alpha[1:4])
    for (j in 1:J) {
      g[j] ~ dunif(0, 0.5)
      s[j] ~ dunif(0, 0.5)
    }
  })
  fit <- suppressWarnings(jaba_ml(dina, list(y = y, N = 400, J = 6, e_mat = e_mat, alpha = rep(1, 4))))
  expect_length(jaba.rtmb:::identical_classes(fit)$groups, 0)
})
