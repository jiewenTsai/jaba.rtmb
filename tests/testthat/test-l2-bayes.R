test_that("pd_par Jacobian matches the numerical Jacobian of theta -> vech(W)", {
  mod_b <- make_wish(TRUE)
  mod_l <- make_wish(FALSE)
  th <- c(0.3, -0.4, -0.2)
  w_mat <- matrix(0, 2, 2)
  w_low <- wish_vech(th)
  w_mat[lower.tri(w_mat, diag = TRUE)] <- w_low
  w_mat[upper.tri(w_mat)] <- t(w_mat)[upper.tri(w_mat)]
  # nimble 的 dwish(R, df)：R 是反尺度；R = I、df = 5、p = 2 時
  # log p(W) = (df − p − 1)/2 log|W| − tr(W)/2 − df p/2 log 2 − log Γ_2(df/2)，Γ_2(a) = √π Γ(a) Γ(a − 1/2)
  df <- 5
  log_gamma2 <- 0.5 * log(pi) + lgamma(df / 2) + lgamma(df / 2 - 0.5)
  log_prior <- (df - 3) / 2 * log(det(w_mat)) - sum(diag(w_mat)) / 2 - df * log(2) - log_gamma2
  log_jac <- log(abs(det(numDeriv::jacobian(wish_vech, th))))
  diff_obj <- mod_b$obj$fn(th) - mod_l$obj$fn(th)
  expect_equal(diff_obj, -(log_prior + log_jac), tolerance = 1e-8)
})

test_that("outer transform: inverse, derivative and log Jacobian", {
  tr <- jaba.rtmb:::outer_transform(c(-Inf, 0, -Inf, 1), c(Inf, Inf, 2, 3))
  u <- c(0.3, -1.2, 0.5, 0.7)
  expect_equal(tr$to_u(tr$to_x(u)), u, tolerance = 1e-12)
  jac_num <- numDeriv::jacobian(tr$to_x, u)
  expect_equal(tr$dx_du(u), diag(jac_num), tolerance = 1e-8)
  expect_equal(tr$log_jac(u), log(abs(det(jac_num))), tolerance = 1e-8)
  expect_equal(tr$dlog_jac(u), numDeriv::grad(tr$log_jac, u), tolerance = 1e-8)
})

test_that("bayes objective adds the priors of the fixed variables", {
  y <- conj_data()
  mod_b <- make_conj(y)
  mu <- 0.7
  expected <- -(sum(dnorm(y, mu, 1, log = TRUE)) + dnorm(mu, 0, 10, log = TRUE))
  expect_equal(mod_b$obj$fn(mu), expected, tolerance = 1e-10)
})

test_that("ELGM and MCMC rebuild a likelihood-only model with its priors", {
  y <- conj_data()
  mod_ml <- jaba(code_conj, data = list(y = y), constants = list(N = length(y)), inits = list(mu = 0),
    fixed = "mu")
  expect_false(mod_ml$bayes)
  expect_message(fit <- jaba_elgm(mod_ml, k = 1), "rebuilding the model with bayes = TRUE")
  expect_true(fit$model$bayes)
  fit_b <- jaba_elgm(make_conj(y), k = 1)
  expect_equal(fit$summary$mean, fit_b$summary$mean, tolerance = 1e-8)
})
