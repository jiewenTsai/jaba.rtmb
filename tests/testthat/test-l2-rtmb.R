# jaba_rtmb()：手寫的 RTMB 目標函數直接用 jaba 的估計器

test_that("a hand-written RTMB 2PL gives the BUGS result through jaba's estimators", {
  y <- lsat7_y()
  nll_2pl <- function(pars) {
    a_pos <- exp(pars$a)
    n_p <- nrow(y)
    eta <- outer(pars$theta, rep(1, ncol(y))) - outer(rep(1, n_p), pars$b)
    eta <- eta * outer(rep(1, n_p), a_pos)
    ll <- sum(RTMB::dbinom(y, 1, plogis(eta), log = TRUE)) + sum(RTMB::dnorm(pars$theta, 0, 1, log = TRUE))
    -ll
  }
  par0 <- list(a = rep(0, 5), b = rep(0, 5), theta = rep(0, nrow(y)))
  mod <- jaba_rtmb(nll_2pl, par0, sr = "theta", sr_grid = seq(-7, 7, 0.1), log_par = "a")
  expect_output(print(mod), "integrated out \\(grid sum\\): +theta")
  fit <- jaba_ml(mod)
  # mirt 1.47 與 BUGS 版（同一個 0.1 格點）：2658.805
  expect_equal(fit$nll, 2658.805, tolerance = 1e-6)
  sm <- summary(fit)
  expect_equal(sm$par[1], "log(a[1])")
  expect_true(all(is.finite(sm$se)))
  expect_error(jaba_elgm(mod), "no priors")
  expect_error(jaba_casewise(fit), "jaba_model() code", fixed = TRUE)
})
