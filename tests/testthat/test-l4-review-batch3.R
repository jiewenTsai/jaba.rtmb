# 第三批：流程（ML 結果交給貝氏估計器、標準 generic、原尺度表、完整介面的起始值與錯誤訊息）

make_glmm <- function() {
  set.seed(1)
  n_group <- 40
  g <- rep(seq_len(n_group), each = 8)
  x <- rnorm(320)
  u <- rnorm(n_group, 0, 0.9)
  y <- rbinom(320, 1, plogis(-0.3 + 0.8 * x + u[g]))
  list(y = y, x = x, g = g, N = 320, G = n_group)
}

glmm_code <- quote({
  for (j in 1:G) u[j] ~ dnorm(0, sd = tau)
  for (i in 1:N) y[i] ~ dbern(ilogit(b0 + b1 * x[i] + u[g[i]]))
})

test_that("nobs counts independent units and BIC uses it", {
  dat <- make_glmm()
  fit <- jaba_ml(glmm_code, dat)
  expect_equal(nobs(fit), 40L)
  bic <- -2 * as.numeric(logLik(fit)) + log(40) * 3
  expect_equal(BIC(fit), bic)
})

test_that("anova gives the likelihood-ratio test of nested fits", {
  dat <- make_glmm()
  fit1 <- jaba_ml(glmm_code, dat)
  code0 <- quote({
    for (j in 1:G) u[j] ~ dnorm(0, sd = tau)
    for (i in 1:N) y[i] ~ dbern(ilogit(b0 + u[g[i]]))
  })
  fit0 <- jaba_ml(code0, dat)
  tab <- anova(fit1, fit0)
  expect_s3_class(tab, "anova")
  expect_equal(tab$npar, c(2, 3))
  expect_equal(tab$Chisq[2], 2 * (fit0$nll - fit1$nll))
  expect_equal(tab$Df[2], 1)
})

test_that("original-scale summary gives positive parameters log-scale intervals", {
  dat <- make_glmm()
  fit <- jaba_ml(glmm_code, dat)
  tab <- summary(fit, scale = "original")
  expect_equal(tab$par, c("tau", "b0", "b1"))
  est <- summary(fit)
  tau_se <- est$se_orig[est$par_orig == "tau"]
  expect_equal(tab$se[1], tau_se, tolerance = 1e-4)
  expect_true(is.na(tab$p[1]))
  expect_equal(log(tab$upper[1]) - log(tab$est[1]), log(tab$est[1]) - log(tab$lower[1]), tolerance = 1e-8)
})

test_that("a jaba_ml fit can be passed to jaba_elgm and jaba_mcmc", {
  dat <- make_glmm()
  fit <- jaba_ml(glmm_code, dat)
  el <- suppressMessages(jaba_elgm(fit, k = 3))
  expect_s3_class(el, "jaba_bayes")
  v <- vcov(el)
  expect_equal(dim(v), c(3L, 3L))
  expect_true(all(eigen(v, symmetric = TRUE)$values > 0))
  tau2 <- jaba_moment(el, \(v) v$tau^2, values = TRUE)
  tau2_log <- jaba_moment(el, \(p) exp(2 * p[["log(tau)"]]))
  expect_equal(tau2, tau2_log, tolerance = 1e-10)
  s_orig <- summary(el, scale = "original")
  expect_equal(s_orig$par, c("tau", "b0", "b1"))
  expect_error(suppressMessages(jaba_elgm(fit$model, start = 1:2)), "must have 3 numbers")
})

test_that("functions for posterior results refuse a jaba_ml fit with a hint", {
  dat <- make_glmm()
  fit <- jaba_ml(glmm_code, dat)
  expect_error(jaba_draws(fit), "pass it to jaba_elgm")
  expect_error(jaba_moment(fit, identity), "pass it to jaba_elgm")
  expect_true(all(fitted(fit) > 0 & fitted(fit) < 1))
})

test_that("explicit layers take starting values from the priors and loop sizes from data", {
  dat <- make_glmm()
  code_p <- quote({
    for (j in 1:G) u[j] ~ dnorm(0, sd = tau)
    for (i in 1:N) y[i] ~ dbern(ilogit(b0 + b1 * x[i] + u[g[i]]))
    b0 ~ dnorm(0, sd = 10)
    b1 ~ dnorm(0, sd = 10)
    tau ~ dunif(0, 10)
  })
  expect_message(md <- jaba(code_p, dat, fixed = c("b0", "b1", "tau"), random = "u"), "taken from the priors")
  fit <- jaba_ml(md)
  ref <- jaba_ml(glmm_code, dat, latent = list(laplace = "u"))
  expect_equal(fit$nll, ref$nll, tolerance = 1e-6)
})

test_that("latent accepts the printed method names", {
  dat <- make_glmm()
  md <- jaba(glmm_code, dat, latent = list(laplace = "u"))
  expect_equal(md$layers$random, "u")
  md_q <- jaba(glmm_code, dat, latent = list(quadrature = "u"))
  expect_equal(md_q$sr_adaptive, 10)
  expect_message(jaba(glmm_code, dat, latent = "u", sr_grid = seq(-5, 5, 0.1)), "`sr_grid` is not used")
})

test_that("clear errors for common slips", {
  dat <- make_glmm()
  expect_warning(jaba(glmm_code, dat, inits = list(tauu = 1)), "not in the code")
  expect_error(jaba(glmm_code, dat, random = "u"), "latent = list")
  fit <- jaba_ml(glmm_code, dat)
  expect_error(jaba_delta(fit, \(v) v$taau^2), "misspelled")
  expect_error(jaba_fit_indices(fit, y = matrix(dat$y)), "continuous")
})

test_that("derived symmetric matrices list their lower triangle", {
  set.seed(2)
  n_group <- 50
  gg <- rep(seq_len(n_group), each = 10)
  xx <- rnorm(500)
  uu <- MASS::mvrnorm(n_group, c(0, 0), matrix(c(0.64, 0.16, 0.16, 0.16), 2))
  yy <- 1 + uu[gg, 1] + (0.5 + uu[gg, 2]) * xx + rnorm(500, 0, 0.7)
  code_w <- quote({
    for (j in 1:J) b[j, 1:2] ~ dmnorm(mu[1:2], prec = Om[1:2, 1:2])
    for (i in 1:N) y[i] ~ dnorm(b[g[i], 1] + b[g[i], 2] * x[i], sd = s)
    Om[1:2, 1:2] ~ dwish(R[1:2, 1:2], 3)
    mu[1:2] ~ dmnorm(z0[1:2], prec = P0[1:2, 1:2])
    Sig[1:2, 1:2] <- inverse(Om[1:2, 1:2])
  })
  fw <- jaba_ml(code_w, list(y = yy, x = xx, g = gg, N = 500, J = n_group, R = diag(2), z0 = c(0, 0),
    P0 = diag(2) * 1e-4))
  tab <- summary(fw, scale = "original")
  expect_false("Sig[1, 2]" %in% tab$par)
  expect_false("Om[1, 2]" %in% tab$par)
  expect_true("Sig[2, 1]" %in% tab$par)
})

test_that("original-scale table keeps SEs of other parameters when a SD is at 0", {
  set.seed(1)
  g <- rep(1:200, each = 5)
  x <- rnorm(1000)
  u <- rnorm(200, 0, 0.5)
  y <- rbinom(1000, 1, plogis(-1 + 0.5 * x + u[g]))
  fit <- suppressWarnings(jaba_ml(glmm_code, list(y = y, x = x, g = g, N = 1000, G = 200),
    latent = list(laplace = "u")))
  tab <- suppressWarnings(summary(fit, scale = "original"))
  est <- suppressWarnings(summary(fit))
  expect_true(is.na(tab$se[tab$par == "tau"]))
  expect_equal(tab$se[tab$par == "b0"], est$se[est$par == "b0"], tolerance = 1e-6)
  expect_true(is.finite(tab$se[tab$par == "b1"]))
})
