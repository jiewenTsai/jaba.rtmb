test_that("AGHQ is exact for a Gaussian posterior (conjugate normal mean)", {
  y <- conj_data()
  n <- length(y)
  post_var <- 1 / (n + 1 / 100)
  post_mean <- post_var * sum(y)
  log_ml <- mvtnorm_free_logml(y)
  fit <- jaba_elgm(make_conj(y), k = 3)
  expect_equal(fit$summary$mean, post_mean, tolerance = 1e-6)
  expect_equal(fit$summary$sd, sqrt(post_var), tolerance = 1e-6)
  expect_equal(fit$log_ml, log_ml, tolerance = 1e-6)
  fit_eb <- jaba_elgm(make_conj(y), k = 1)
  expect_equal(fit_eb$summary$sd, sqrt(post_var), tolerance = 1e-6)
  expect_equal(fit_eb$log_ml, log_ml, tolerance = 1e-6)
})

test_that("sparse-grid AGHQ is exact for a Gaussian posterior in 3 dimensions", {
  skip_if_not_installed("mvQuad")
  code_reg <- quote({
    for (j in 1:3) {
      beta[j] ~ dnorm(0, sd = 10)
    }
    for (i in 1:N) {
      mu[i] <- beta[1] + beta[2] * x1[i] + beta[3] * x2[i]
      y[i] ~ dnorm(mu[i], sd = 1)
    }
  })
  set.seed(5)
  n_obs <- 30
  x1 <- rnorm(n_obs)
  x2 <- rnorm(n_obs)
  y <- 1 + 0.5 * x1 - 0.3 * x2 + rnorm(n_obs)
  md <- jaba(code_reg, data = list(y = y), constants = list(N = n_obs, x1 = x1, x2 = x2),
    inits = list(beta = c(0, 0, 0)), fixed = "beta", bayes = TRUE)
  x_mat <- cbind(1, x1, x2)
  prec_post <- crossprod(x_mat) + diag(1 / 100, 3)
  cov_post <- solve(prec_post)
  mean_post <- as.vector(cov_post %*% crossprod(x_mat, y))
  sd_post <- unname(sqrt(diag(cov_post)))
  cov_y <- x_mat %*% (100 * diag(3)) %*% t(x_mat) + diag(n_obs)
  chol_y <- chol(cov_y)
  resid_std <- backsolve(chol_y, y, transpose = TRUE)
  log_ml <- -0.5 * n_obs * log(2 * pi) - sum(log(diag(chol_y))) - 0.5 * sum(resid_std^2)
  fit <- jaba_elgm(md, k = 3, grid = "sparse")
  expect_match(fit$method, "sparse grid, level 3")
  expect_equal(fit$summary$mean, mean_post, tolerance = 1e-6)
  expect_equal(fit$summary$sd, sd_post, tolerance = 1e-6)
  expect_equal(fit$log_ml, log_ml, tolerance = 1e-6)
  second_moment <- jaba_moment(fit, \(par) par^2)
  expect_equal(second_moment, sd_post^2 + mean_post^2, tolerance = 1e-6)
  # f 回傳純量（曾經回錯值）：線性組合與單一元素
  contrast <- jaba_moment(fit, \(par) par[[2]] - par[[3]])
  expect_equal(contrast, mean_post[2] - mean_post[3], tolerance = 1e-6)
  third_sq <- jaba_moment(fit, \(par) par[[3]]^2)
  expect_equal(third_sq, sd_post[3]^2 + mean_post[3]^2, tolerance = 1e-6)
  fit_prod <- jaba_elgm(md, k = 3)
  contrast_prod <- jaba_moment(fit_prod, \(par) par[[2]] - par[[3]])
  expect_equal(contrast_prod, mean_post[2] - mean_post[3], tolerance = 1e-6)
})

test_that("sparse grid size bounds mvQuad's count and large product grids are refused", {
  skip_if_not_installed("mvQuad")
  for (d in c(2, 5)) {
    for (lev in 2:4) {
      n_mvquad <- nrow(mvQuad::getNodes(mvQuad::createNIGrid(d, "GHe", lev, "sparse")))
      expect_gte(jaba.rtmb:::sparse_size(d, lev), n_mvquad)
      if (d == 5) expect_equal(jaba.rtmb:::sparse_size(d, lev), n_mvquad)
      # nHe（巢狀，E55）：聯集的點數就是 mvQuad 的列數（含理論權重 0 的點）
      n_nhe <- nrow(mvQuad::getNodes(mvQuad::createNIGrid(d, "nHe", lev, "sparse")))
      expect_gte(jaba.rtmb:::sparse_size(d, lev, "nHe"), n_nhe)
    }
  }
  y <- conj_data()
  expect_error(jaba_elgm(make_conj(y), k = 3, max_points = 2), "max_points")
  # 預設（E5、E55）：d ≤ 3 用 k = 5 的乘積格點；稀疏格點預設 level 4，點數超過 1e4 時退回 3
  expect_match(jaba_elgm(make_conj(y))$method, "k = 5")
  expect_lte(jaba.rtmb:::sparse_size(19, 4, "nHe"), 1e4)
  expect_gt(jaba.rtmb:::sparse_size(20, 4, "nHe"), 1e4)
})

test_that("AGHQ is accurate on transformed scales (Poisson-gamma: log; binomial-uniform: logit)", {
  y_cnt <- c(2, 5, 3, 0, 4, 6, 1, 3)
  code_pg <- quote({
    lambda ~ dgamma(2, 1)
    for (i in 1:N) {
      y[i] ~ dpois(lambda)
    }
  })
  md_pg <- jaba(code_pg, data = list(y = y_cnt), constants = list(N = length(y_cnt)),
    inits = list(lambda = 3), fixed = "lambda", bayes = TRUE)
  s_sum <- sum(y_cnt)
  n_obs <- length(y_cnt)
  log_ml_pg <- 2 * log(1) - lgamma(2) + lgamma(2 + s_sum) - (2 + s_sum) * log(1 + n_obs) - sum(lgamma(y_cnt + 1))
  fit_pg <- jaba_elgm(md_pg, k = 7)
  expect_equal(fit_pg$log_ml, log_ml_pg, tolerance = 1e-4)
  expect_equal(fit_pg$summary$mean, (2 + s_sum) / (1 + n_obs), tolerance = 1e-4)
  code_bu <- quote({
    p ~ dunif(0, 1)
    y ~ dbin(p, n)
  })
  md_bu <- jaba(code_bu, data = list(y = 3), constants = list(n = 12), inits = list(p = 0.3), fixed = "p",
    bayes = TRUE)
  expect_gt(md_bu$lower, 0)
  expect_lt(md_bu$upper, 1)
  fit_bu <- jaba_elgm(md_bu, k = 7)
  expect_equal(fit_bu$log_ml, lchoose(12, 3) + lbeta(4, 10), tolerance = 1e-4)
  # logit 尺度上 Beta(4, 10) 偏斜，k = 7 的平均相對誤差約 1e-4
  expect_equal(fit_bu$summary$mean, 4 / 14, tolerance = 1e-3)
})
