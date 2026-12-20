test_that("jaba_mhrm recovers 3D MIRT parameters without quadrature grid explosion", {
  set.seed(20261215)
  N <- 500L; D <- 3L; J_per <- 5L; J <- D * J_per
  theta_t <- matrix(stats::rnorm(N * D), N, D)
  a_t <- rep(c(0.7, 1.1, 1.5, 1.9, 2.3), D)
  b_t <- rep(c(-1.0, -0.5, 0.0, 0.5, 1.0), D)
  dim_of <- rep(seq_len(D), each = J_per)
  p_id <- rep(seq_len(N), each = J)
  j_id <- rep(seq_len(J), times = N)
  d_id <- dim_of[j_id]
  eta <- a_t[j_id] * theta_t[cbind(p_id, d_id)] + b_t[j_id]
  y <- stats::rbinom(N * J, 1L, stats::plogis(eta))

  m_mirt <- jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = c(N, D)) |> laplace()
    y ~ bernoulli(logit = a[j_id] * theta[p_id, d_id] + b[j_id], observed = TRUE)
  })
  bm <- jaba(m_mirt, data = list(N = N, D = D, J = J, p_id = p_id, j_id = j_id, d_id = d_id, y = y),
    bayes = FALSE)
  fit_mh <- jaba_mhrm(bm, n_burn = 50L, n_stage2 = 40L, n_iter = 120L,
    mh_steps = 4L, he_every = 5L, se = TRUE, se_draws = 40L, seed = 42L)
  expect_s3_class(fit_mh, "jaba_mhrm")
  expect_true(all(is.finite(fit_mh$par)))
  expect_true(all(is.finite(fit_mh$se)) && all(fit_mh$se > 0))
  v <- jaba_values(fit_mh)
  expect_gt(stats::cor(v$b, b_t), 0.95)
  expect_gt(stats::cor(v$a, a_t), 0.70)
  expect_lt(sqrt(mean((v$b - b_t)^2)), 0.35)
})

test_that("jaba_lca, jaba_lca_summary, and jaba_blrt work end-to-end", {
  set.seed(20261215)
  N <- 160L; J <- 5L
  cls_t <- sample(1:2, N, replace = TRUE, prob = c(0.6, 0.4))
  P_t <- cbind(c(0.85, 0.80, 0.75, 0.20, 0.15), c(0.15, 0.20, 0.25, 0.80, 0.85))
  p_id <- rep(seq_len(N), each = J)
  j_id <- rep(seq_len(J), times = N)
  y <- stats::rbinom(N * J, 1L, P_t[cbind(j_id, cls_t[p_id])])

  m_k1 <- jaba_model({
    p ~ beta(1, 1, dim = J)
    y ~ bernoulli(p = p[j_id], observed = TRUE)
  })
  m_k2 <- jaba_model({
    w ~ dirichlet(c(1, 1))
    p ~ beta(1, 1, dim = c(J, 2))
    cls ~ categorical(w, dim = N) |> enumerate()
    y ~ bernoulli(p = p[j_id, cls[p_id]], observed = TRUE)
  })

  dat <- list(N = N, J = J, p_id = p_id, j_id = j_id, y = y)
  bm1 <- jaba(m_k1, data = dat, bayes = FALSE)
  bm2 <- jaba(m_k2, data = dat, bayes = FALSE)
  fit1 <- jaba_ml(bm1)
  fit2 <- jaba_lca(bm2, starts = c(10L, 4L), init_iter = 15L, seed = 1L)

  expect_equal(fit2$convergence, 0L)
  expect_gte(fit2$replicated, 2L)
  expect_gt(as.numeric(logLik(fit2)), as.numeric(logLik(fit1)))

  lsum <- jaba_lca_summary(fit2)
  expect_s3_class(lsum, "jaba_lca_summary")
  expect_gt(lsum$entropy, 0.6)
  expect_true(all(lsum$classes$AvePP > 0.8))
  expect_true(all(lsum$classes$OCC > 5))

  # Quick BLRT (B = 8) confirming true 2-class beats 1-class
  blrt <- jaba_blrt(
    fit1, fit2,
    refit_k0 = function(sim) jaba_ml(jaba(m_k1, data = modifyList(dat, list(y = sim$y)), bayes = FALSE)),
    refit_k1 = function(sim) jaba_lca(jaba(m_k2, data = modifyList(dat, list(y = sim$y)), bayes = FALSE),
      starts = c(6L, 2L), init_iter = 12L),
    B = 8L, seed = 123L
  )
  expect_s3_class(blrt, "jaba_blrt")
  expect_equal(blrt$n_valid, 8L)
  expect_lt(blrt$p_value, 0.25)
})
