# Mplus coverage (M3 3PL, M5 multi-group CFA, M12 LGM, M13 LCGA),
# new densities, fit_indices edge cases, and anvl_cache/translator checks

test_that("new Mplus densities (dnegbin_log, dzipois_logit, dzinb, dbern_3pl) and overflow-safe tanh match references", {
  # 1) tanh at extreme values does not produce NaN
  expect_equal(vec_fun$tanh(500), 1)
  expect_equal(vec_fun$tanh(-500), -1)
  expect_equal(vec_fun$tanh(0), 0)

  # 2) dnegbin_log matches stats::dnbinom
  x_nb <- c(0, 1, 5, 20)
  eta_nb <- c(-2, 0, 1.5, 3.0)
  sz <- 2.5
  expect_equal(
    vec_dist$dnegbin_log(x_nb, eta_nb, sz),
    stats::dnbinom(x_nb, size = sz, mu = exp(eta_nb), log = TRUE),
    tolerance = 1e-12
  )

  # 3) dzipois_logit matches dzipois and stays finite at extreme logit_zi
  lam <- c(0.5, 2.0, 5.0, 10.0)
  lzi <- c(-2.0, 0.0, 1.5, -1.0)
  expect_equal(
    vec_dist$dzipois_logit(x_nb, log(lam), lzi),
    vec_dist$dzipois(x_nb, lam, stats::plogis(lzi)),
    tolerance = 1e-12
  )
  expect_true(all(is.finite(vec_dist$dzipois_logit(c(0, 3), c(1, 1), c(-40, 40)))))

  # 4) dzinb matches manual zero-inflated negative binomial
  pr <- sz / (sz + exp(eta_nb))
  zi <- 0.25
  ref_zinb <- ifelse(
    x_nb == 0,
    log(zi + (1 - zi) * pr^sz),
    log(1 - zi) + stats::dnbinom(x_nb, size = sz, prob = pr, log = TRUE)
  )
  expect_equal(vec_dist$dzinb(x_nb, pr, sz, zi), ref_zinb, tolerance = 1e-12)

  # 5) dbern_3pl matches log(g + (1 - g) * plogis(eta)) and stays finite at extreme eta
  x_b <- c(0, 1, 0, 1)
  eta_b <- c(-2, 1.5, 0, 3)
  g <- 0.2
  p1 <- g + (1 - g) * stats::plogis(eta_b)
  expect_equal(
    vec_dist$dbern_3pl(x_b, eta_b, g),
    ifelse(x_b == 1, log(p1), log(1 - p1)),
    tolerance = 1e-12
  )
  expect_true(all(is.finite(vec_dist$dbern_3pl(c(0, 1), c(-50, 50), 0.2))))
})

test_that("M12 Latent Growth Model (LGM) recovers growth means, variances, and residual SD", {
  set.seed(20261215)
  N <- 250L; T_pts <- 4L
  t_val <- 0:(T_pts - 1L)
  mu_i_t <- 2.0; mu_s_t <- 0.5
  sd_i_t <- 0.9; sd_s_t <- 0.3; sd_e_t <- 0.4
  eta_i <- stats::rnorm(N, mu_i_t, sd_i_t)
  eta_s <- stats::rnorm(N, mu_s_t, sd_s_t)
  person <- rep(seq_len(N), each = T_pts)
  time_v <- rep(t_val, times = N)
  y <- eta_i[person] + eta_s[person] * time_v + stats::rnorm(N * T_pts, 0, sd_e_t)

  m_lgm <- jaba_model({
    mu_i ~ normal(0, 10)
    mu_s ~ normal(0, 10)
    sd_i ~ half_normal(5)
    sd_s ~ half_normal(5)
    sd_e ~ half_normal(5)
    eta_i ~ normal(mu_i, sd_i, dim = N) |> laplace()
    eta_s ~ normal(mu_s, sd_s, dim = N) |> laplace()
    y ~ normal(eta_i[person] + eta_s[person] * time_v, sd_e, observed = TRUE)
  })
  mod <- jaba(m_lgm, data = list(N = N, person = person, time_v = time_v, y = y))
  # Verify anvl_cache is initialized on jaba_model
  expect_true(is.environment(mod$anvl_cache))

  fit <- jaba_ml(mod)
  expect_equal(fit$convergence, 0L)
  v <- jaba_values(fit)
  expect_lt(abs(v$mu_i - mu_i_t), 0.15)
  expect_lt(abs(v$mu_s - mu_s_t), 0.08)
  expect_lt(abs(v$sd_i - sd_i_t), 0.15)
  expect_lt(abs(v$sd_s - sd_s_t), 0.08)
  expect_lt(abs(v$sd_e - sd_e_t), 0.06)
})

test_that("M13 2-class Latent Class Growth Analysis (LCGA) recovers class proportions and slopes", {
  set.seed(20261216)
  N <- 300L; T_pts <- 4L
  t_val <- 0:(T_pts - 1L)
  pi_t <- 0.35
  cls <- stats::rbinom(N, 1L, pi_t) + 1L
  mu_i <- c(1.0, 3.0); mu_s <- c(0.1, 0.9); sd_e_t <- 0.5
  person <- rep(seq_len(N), each = T_pts)
  time_v <- rep(t_val, times = N)
  y <- mu_i[cls[person]] + mu_s[cls[person]] * time_v + stats::rnorm(N * T_pts, 0, sd_e_t)

  m_lcga <- jaba_model({
    pi_c ~ dirichlet(c(2, 2))
    b0 ~ normal(2, 3, dim = 2)
    b1 ~ normal(0.5, 3, dim = 2)
    sd_e ~ half_normal(5)
    c ~ categorical(pi_c, dim = N) |> enumerate()
    mu_c <- b0[c[person]] + b1[c[person]] * time_v
    y ~ normal(mu_c, sd_e, observed = TRUE)
  })
  fit <- jaba(m_lcga, data = list(N = N, person = person, time_v = time_v, y = y), method = "ml")
  expect_equal(fit$convergence, 0L)
  v <- jaba_values(fit)
  expect_lt(abs(min(v$pi_c) - pi_t), 0.08)
  expect_lt(abs(v$sd_e - sd_e_t), 0.06)
  expect_lt(abs(max(v$b1) - 0.9), 0.12)
})

test_that("M5 multi-group CFA recovers group-specific factor means and shared loadings", {
  set.seed(20261217)
  N1 <- 150L; N2 <- 150L; N <- N1 + N2; J <- 4L
  grp <- c(rep(1L, N1), rep(2L, N2))
  lam_t <- c(1.0, 0.8, 1.1, 0.9)
  mu_f2_t <- 0.7
  f_true <- c(stats::rnorm(N1, 0, 1), stats::rnorm(N2, mu_f2_t, 1))
  person <- rep(seq_len(N), each = J)
  item <- rep(seq_len(J), times = N)
  y <- lam_t[item] * f_true[person] + stats::rnorm(N * J, 0, 0.6)

  is_g2 <- as.numeric(grp == 2L)
  m_mg <- jaba_model({
    lam ~ lognormal(0, 1, dim = J)
    mu_f2 ~ normal(0, 3)
    sd_e ~ half_normal(3, dim = J)
    f ~ normal(mu_f2 * is_g2, 1, dim = N) |> laplace()
    y ~ normal(lam[item] * f[person], sd_e[item], observed = TRUE)
  })
  fit <- jaba(m_mg, data = list(N = N, J = J, is_g2 = is_g2, person = person, item = item, y = y), method = "ml")
  expect_equal(fit$convergence, 0L)
  v <- jaba_values(fit)
  expect_lt(abs(v$mu_f2 - mu_f2_t), 0.25)
  expect_lt(abs(v$lam[2] - 0.8), 0.15)
  expect_lt(abs(v$lam[3] - 1.1), 0.15)
})

test_that("anvl translator recognizes newly added Mplus densities (dpois_log, dordlogit_cols, dpc_prec)", {
  set.seed(20261218)
  P <- 30L; I <- 6L
  p_id <- rep(seq_len(P), each = I)
  i_id <- rep(seq_len(I), times = P)
  y_p <- stats::rpois(P * I, exp(-0.2 + stats::rnorm(P, 0, 0.4)[p_id] + stats::rnorm(I, 0, 0.3)[i_id]))
  m_pois_ccrem <- jaba_model({
    mu ~ normal(0, 5)
    sp ~ pc_sd(1, 0.01)
    si ~ pc_sd(1, 0.01)
    u_p ~ normal(0, sp, dim = P) |> laplace()
    u_i ~ normal(0, si, dim = I) |> laplace()
    y ~ poisson(log = mu + u_p[p_id] + u_i[i_id], observed = TRUE)
  })
  mod <- jaba(m_pois_ccrem, data = list(P = P, I = I, p_id = p_id, i_id = i_id, y = y_p))
  prep <- anvl_schur_prepare(mod)
  expect_equal(unname(prep$P), P)
  expect_equal(unname(prep$I), I)

  # Single-block pure Laplace (1-level Poisson GLMM, I = 0)
  m_1blk <- jaba_model({
    mu ~ normal(0, 5)
    sp ~ pc_sd(1, 0.01)
    u_p ~ normal(0, sp, dim = P) |> laplace()
    y ~ poisson(log = mu + u_p[p_id], observed = TRUE)
  })
  mod1 <- jaba(m_1blk, data = list(P = P, p_id = p_id, y = y_p))
  prep1 <- anvl_schur_prepare(mod1)
  expect_equal(unname(prep1$P), P)
  expect_equal(prep1$I, 0L)
})

test_that("M17 latent interaction (XWITH / LMS) recovers interaction slope beta_int", {
  set.seed(20261219)
  N <- 250L; J <- 3L
  f1 <- stats::rnorm(N)
  f2 <- stats::rnorm(N)
  p_id <- rep(seq_len(N), each = J)
  j_id <- rep(seq_len(J), times = N)
  y1 <- f1[p_id] + stats::rnorm(N * J, 0, 0.5)
  y2 <- f2[p_id] + stats::rnorm(N * J, 0, 0.5)
  b0_t <- 0.5; b1_t <- 0.7; b2_t <- -0.4; bint_t <- 0.6; sd_z_t <- 0.5
  z <- b0_t + b1_t * f1 + b2_t * f2 + bint_t * f1 * f2 + stats::rnorm(N, 0, sd_z_t)

  m_lms <- jaba_model({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    b2 ~ normal(0, 5)
    bint ~ normal(0, 5)
    sd_y ~ half_normal(3)
    sd_z ~ half_normal(3)
    f1 ~ normal(0, 1, dim = N) |> laplace()
    f2 ~ normal(0, 1, dim = N) |> laplace()
    y1 ~ normal(f1[p_id], sd_y, observed = TRUE)
    y2 ~ normal(f2[p_id], sd_y, observed = TRUE)
    z ~ normal(b0 + b1 * f1 + b2 * f2 + bint * f1 * f2, sd_z, observed = TRUE)
  })
  fit <- jaba(m_lms, data = list(N = N, p_id = p_id, y1 = y1, y2 = y2, z = z), method = "ml")
  expect_equal(fit$convergence, 0L)
  v <- jaba_values(fit)
  expect_lt(abs(v$b1 - b1_t), 0.18)
  expect_lt(abs(v$b2 - b2_t), 0.18)
  expect_lt(abs(v$bint - bint_t), 0.18)
})

test_that("M12 RI-CLPM (Random-Intercept Cross-Lagged Panel Model) recovers cross-lagged effects", {
  set.seed(20261220)
  N <- 300L
  ri_x <- stats::rnorm(N, 0, 0.8)
  ri_y <- stats::rnorm(N, 0, 0.8)
  ar_x_t <- 0.4; ar_y_t <- 0.45; cl_xy_t <- 0.3; cl_yx_t <- -0.25; sd_w_t <- 0.6
  wx1 <- stats::rnorm(N, 0, 0.8); wy1 <- stats::rnorm(N, 0, 0.8)
  wx2 <- ar_x_t * wx1 + cl_yx_t * wy1 + stats::rnorm(N, 0, sd_w_t)
  wy2 <- ar_y_t * wy1 + cl_xy_t * wx1 + stats::rnorm(N, 0, sd_w_t)
  wx3 <- ar_x_t * wx2 + cl_yx_t * wy2 + stats::rnorm(N, 0, sd_w_t)
  wy3 <- ar_y_t * wy2 + cl_xy_t * wx2 + stats::rnorm(N, 0, sd_w_t)
  x1 <- ri_x + wx1; x2 <- ri_x + wx2; x3 <- ri_x + wx3
  y1 <- ri_y + wy1; y2 <- ri_y + wy2; y3 <- ri_y + wy3

  m_riclpm <- jaba_model({
    ar_x ~ normal(0, 2)
    ar_y ~ normal(0, 2)
    cl_xy ~ normal(0, 2)
    cl_yx ~ normal(0, 2)
    sd_rix ~ half_normal(3)
    sd_riy ~ half_normal(3)
    sd_w1 ~ half_normal(3)
    sd_w ~ half_normal(3)
    ri_x ~ normal(0, sd_rix, dim = N) |> laplace()
    ri_y ~ normal(0, sd_riy, dim = N) |> laplace()
    wx1 <- x1 - ri_x; wy1 <- y1 - ri_y
    wx2 <- x2 - ri_x; wy2 <- y2 - ri_y
    x1 ~ normal(ri_x, sd_w1, observed = TRUE)
    y1 ~ normal(ri_y, sd_w1, observed = TRUE)
    x2 ~ normal(ri_x + ar_x * wx1 + cl_yx * wy1, sd_w, observed = TRUE)
    y2 ~ normal(ri_y + ar_y * wy1 + cl_xy * wx1, sd_w, observed = TRUE)
    x3 ~ normal(ri_x + ar_x * wx2 + cl_yx * wy2, sd_w, observed = TRUE)
    y3 ~ normal(ri_y + ar_y * wy2 + cl_xy * wx2, sd_w, observed = TRUE)
  })
  fit <- jaba(m_riclpm, data = list(N = N, x1 = x1, x2 = x2, x3 = x3, y1 = y1, y2 = y2, y3 = y3), method = "ml")
  expect_equal(fit$convergence, 0L)
  v <- jaba_values(fit)
  expect_lt(abs(v$ar_x - ar_x_t), 0.15)
  expect_lt(abs(v$cl_xy - cl_xy_t), 0.15)
  expect_lt(abs(v$cl_yx - cl_yx_t), 0.15)
})

test_that("jaba_fit_indices computes SRMR and MLR Yuan-Bentler scaled indices", {
  set.seed(1215)
  N <- 150L; J <- 4L
  eta <- rnorm(N)
  lam_t <- c(1.0, 0.85, 0.75, 0.65)
  y_mat <- outer(eta, lam_t) + matrix(rnorm(N * J, 0, 0.6), N, J)
  p_id <- rep(seq_len(N), each = J)
  j_id <- rep(seq_len(J), times = N)
  y_vec <- as.vector(t(y_mat))
  m_cfa <- jaba_model({
    lam ~ lognormal(0, 1, dim = J)
    mu ~ normal(0, 5, dim = J)
    sd_e ~ half_normal(3, dim = J)
    f ~ normal(0, 1, dim = N) |> laplace()
    y ~ normal(mu[j_id] + lam[j_id] * f[p_id], sd_e[j_id], observed = TRUE)
  })
  fit <- jaba(m_cfa, data = list(N = N, J = J, p_id = p_id, j_id = j_id, y = y_vec), method = "ml")
  expect_equal(fit$convergence, 0L)
  v <- jaba_values(fit)
  S_obs <- cov(y_mat) * (N - 1) / N
  S_hat <- tcrossprod(v$lam) + diag(v$sd_e^2)

  # Saturated sigma_hat -> SRMR == 0
  fi_sat <- jaba_fit_indices(fit, y = y_mat, sigma_hat = S_obs)
  expect_true(is.finite(fi_sat[["SRMR"]]))
  expect_lt(fi_sat[["SRMR"]], 1e-12)

  # Model-implied sigma_hat -> small positive SRMR; MLR scaling c = 1.25
  fi_mlr <- jaba_fit_indices(fit, y = y_mat, sigma_hat = S_hat, scaling = c(1.25, 1.10))
  expect_true(is.finite(fi_mlr[["SRMR"]]) && fi_mlr[["SRMR"]] >= 0 && fi_mlr[["SRMR"]] < 0.1)
  expect_equal(fi_mlr[["chisq_MLR"]], fi_mlr[["chisq"]] / 1.25, tolerance = 1e-10)
  expect_true(all(is.finite(fi_mlr[c("pvalue_MLR", "CFI_MLR", "TLI_MLR", "RMSEA_MLR", "RMSEA_MLR_lower", "RMSEA_MLR_upper")])))
})

test_that("anvl translator accepts simplex and pd transforms plus dmnorm/ddirch densities", {
  expect_true(all(c("simplex", "pd") %in% .anvl_known_transforms))
  expect_true(all(c("dmnorm", "ddirch") %in% .anvl_known_densities))

  # Pure Laplace model with a simplex hyperparameter (dirichlet prior)
  set.seed(1215)
  N <- 25L
  y <- rpois(N, lambda = 3)
  m_simp <- jaba_model({
    w ~ dirichlet(c(2, 2))
    mu ~ normal(0, 2)
    sd_u ~ half_normal(2)
    u ~ normal(mu + w[1], sd_u, dim = N) |> laplace()
    y ~ poisson(log = u, observed = TRUE)
  })
  bm <- jaba(m_simp, data = list(N = N, y = y), bayes = FALSE)
  prep <- anvl_schur_prepare(bm)
  expect_equal(prep$fixed_tr[["w"]], "simplex")
  expect_equal(prep$fixed_val_len[["w"]], 2L)
  expect_equal(prep$I, 0L)
  expect_true(all(c("dbern_3pl", "dnegbin", "dnegbin_log", "dzipois", "dzipois_logit", "dzinb") %in% .anvl_known_densities))
})

test_that("jaba_sandwich and automatic MLR / TYPE=COMPLEX fit indices work on CFA", {
  set.seed(20261215)
  G <- 30L; m <- 6L; N <- G * m; J <- 4L
  grp <- rep(seq_len(G), each = m)
  # Clustered factor scores -> positive ICC inflates cluster-robust SEs and MLR scaling
  f_cl <- rnorm(G, 0, 0.8)[grp] + rnorm(N, 0, 0.6)
  lam_t <- c(1.0, 0.9, 0.8, 0.7)
  y_mat <- outer(f_cl, lam_t) + matrix(rnorm(N * J, 0, 0.5), N, J)
  p_id <- rep(seq_len(N), each = J)
  j_id <- rep(seq_len(J), times = N)
  y_vec <- as.vector(t(y_mat))

  m_cfa <- jaba_model({
    lam ~ lognormal(0, 1, dim = J)
    mu ~ normal(0, 5, dim = J)
    sd_e ~ half_normal(3, dim = J)
    f ~ normal(0, 1, dim = N) |> laplace()
    y ~ normal(mu[j_id] + lam[j_id] * f[p_id], sd_e[j_id], observed = TRUE)
  })
  fit <- jaba(m_cfa, data = list(N = N, J = J, p_id = p_id, j_id = j_id, y = y_vec), method = "ml")
  expect_equal(fit$convergence, 0L)

  sw_ind <- jaba_sandwich(fit)
  sw_cl <- jaba_sandwich(fit, cluster = grp)
  expect_s3_class(sw_ind, "jaba_sandwich")
  expect_equal(sw_ind$n_units, N)
  expect_equal(sw_cl$n_clusters, G)
  expect_true(all(is.finite(sw_ind$se)) && all(sw_ind$se > 0))
  expect_true(all(is.finite(sw_cl$se)) && all(sw_cl$se > 0))
  # Cluster-robust scaling should exceed independent scaling under positive ICC
  expect_gt(sw_cl$scaling, sw_ind$scaling)

  # Automatic MLR & TYPE = COMPLEX in jaba_fit_indices()
  fi_mlr <- jaba_fit_indices(fit, y = y_mat, robust = TRUE)
  fi_cpx <- jaba_fit_indices(fit, y = y_mat, cluster = grp)
  expect_true(all(is.finite(fi_mlr[c("scaling", "chisq_MLR", "pvalue_MLR", "CFI_MLR", "TLI_MLR", "RMSEA_MLR")])))
  expect_true(all(is.finite(fi_cpx[c("scaling", "chisq_MLR", "pvalue_MLR", "CFI_MLR", "TLI_MLR", "RMSEA_MLR")])))
  expect_gt(fi_mlr[["scaling"]], 0.5)
  expect_lt(fi_mlr[["scaling"]], 2.0)
  expect_gt(fi_cpx[["scaling"]], 0.5)

  # Verify ir_rdist handles all 4 newly added Mplus densities
  expect_true(all(c("dbern_3pl", "dnegbin_log", "dzipois_logit", "dzinb") %in% names(ir_rdist)))
  expect_length(ir_rdist$dbern_3pl(10L, list(eta = 0, g = 0.2)), 10L)
  expect_length(ir_rdist$dnegbin_log(10L, list(log_mu = 1, size = 2)), 10L)
  expect_length(ir_rdist$dzipois_logit(10L, list(log_lambda = 1, logit_zi = -1)), 10L)
  expect_length(ir_rdist$dzinb(10L, list(prob = 0.5, size = 2, zi = 0.2)), 10L)
})
