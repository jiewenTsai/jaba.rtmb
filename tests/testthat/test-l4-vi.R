# jaba_vi()：每個單位一個完整共變異的高斯 q。常態模式時 q 是精確後驗，
# 所以 ELBO = logLik、估計值與 SE 都等於 ML（參考值是 jaba_ml，它對常態模式是精確的）

make_lmm <- function(slope = FALSE) {
  set.seed(2)
  n_group <- 30
  g <- rep(seq_len(n_group), each = 6)
  x <- rnorm(n_group * 6)
  u <- rnorm(n_group, 0, 0.8)
  v <- if (slope) rnorm(n_group, 0, 0.5) else rep(0, n_group)
  y <- 1 + (0.5 + v[g]) * x + u[g] + rnorm(n_group * 6, 0, 0.6)
  list(y = y, x = x, g = g, N = n_group * 6, G = n_group)
}

lmm_code <- quote({
  for (j in 1:G) u[j] ~ dnorm(0, sd = tau)
  for (i in 1:N) y[i] ~ dnorm(b0 + b1 * x[i] + u[g[i]], sd = sigma)
})

test_that("for a Gaussian model the ELBO, estimates and SEs equal ML", {
  dat <- make_lmm()
  ml <- jaba_ml(lmm_code, dat)
  vi <- jaba_vi(ml, q = 3)
  expect_s3_class(vi, "jaba_vi")
  expect_equal(vi$elbo, -ml$nll, tolerance = 1e-8)
  expect_equal(vi$par, ml$par, tolerance = 1e-5)
  expect_equal(summary(vi)$se, summary(ml)$se, tolerance = 1e-4)
  # 每個密度項只用到一個潛在元素：一維 GH，q 次模式計算
  expect_equal(vi$vi$n_nodes, 3)
  lat <- vi$vi$latent
  expect_equal(nrow(lat), 30L)
  expect_equal(lat$unit, 1:30)
  expect_true(all(lat$sd > 0))
})

test_that("Newton, L-BFGS-B and nlminb reach the same ELBO and SEs", {
  # 兩個潛在變數、有非對角項（vi_off）：Newton 的 SE 來自 TMBad 的稀疏 Hessian，其他兩個來自差分
  dat <- make_lmm(slope = TRUE)
  code <- quote({
    for (j in 1:G) {
      u[j] ~ dnorm(0, sd = tau1)
      v[j] ~ dnorm(0, sd = tau2)
    }
    for (i in 1:N) y[i] ~ dbern(ilogit(b0 + u[g[i]] + (b1 + v[g[i]]) * x[i] - y_cut[i]))
  })
  dat$y_cut <- 1 + 0.5 * dat$x
  dat$y <- as.integer(dat$y > dat$y_cut)
  ml <- jaba_ml(code, dat)
  fits <- lapply(c(newton = "newton", lbfgs = "lbfgs", nlminb = "nlminb"), \(o) jaba_vi(ml, q = 7, optimizer = o))
  expect_equal(fits$newton$vi$optimizer, "newton")
  expect_equal(fits$newton$convergence, 0L)
  expect_lt(fits$newton$max_grad, 1e-5)
  expect_equal(fits$lbfgs$elbo, fits$newton$elbo, tolerance = 1e-7)
  expect_equal(fits$nlminb$elbo, fits$newton$elbo, tolerance = 1e-7)
  expect_equal(fits$nlminb$par, fits$newton$par, tolerance = 1e-4)
  expect_equal(summary(fits$newton)$se, summary(fits$nlminb)$se, tolerance = 1e-4)
})

test_that("two latent variables per unit use the within-unit covariance of q", {
  dat <- make_lmm(slope = TRUE)
  code <- quote({
    for (j in 1:G) {
      u[j] ~ dnorm(0, sd = tau1)
      v[j] ~ dnorm(0, sd = tau2)
    }
    for (i in 1:N) y[i] ~ dnorm(b0 + u[g[i]] + (b1 + v[g[i]]) * x[i], sd = sigma)
  })
  ml <- jaba_ml(code, dat)
  vi <- jaba_vi(ml, q = 3)
  expect_equal(vi$vi$d_max, 2L)
  expect_equal(vi$elbo, -ml$nll, tolerance = 1e-8)
  expect_equal(vi$par, ml$par, tolerance = 1e-5)
  expect_equal(summary(vi)$se, summary(ml)$se, tolerance = 1e-4)
  # 固定抽樣（DADVI）：常態模式時估計值幾乎不受抽樣影響
  vd <- jaba_vi(ml, method = "draws", S = 400)
  expect_equal(vd$par, ml$par, tolerance = 1e-3)
  # atomic 磁帶（模式錄一次、每個節點呼叫一次）：結果和展開的磁帶相同
  old <- options(jaba.rtmb.vi_tape = "atomic")
  on.exit(options(old))
  va <- jaba_vi(ml, q = 3)
  expect_equal(va$vi$tape, "atomic")
  expect_equal(va$elbo, vi$elbo, tolerance = 1e-10)
  expect_equal(summary(va)$se, summary(vi)$se, tolerance = 1e-6)
})

test_that("for a logit GLMM the ELBO is below the log-likelihood", {
  set.seed(1)
  g <- rep(1:40, each = 8)
  x <- rnorm(320)
  u <- rnorm(40, 0, 0.9)
  y <- rbinom(320, 1, plogis(-0.3 + 0.8 * x + u[g]))
  dat <- list(y = y, x = x, g = g, N = 320, G = 40)
  code <- quote({
    for (j in 1:G) u[j] ~ dnorm(0, sd = tau)
    for (i in 1:N) y[i] ~ dbern(ilogit(b0 + b1 * x[i] + u[g[i]]))
  })
  ml <- jaba_ml(code, dat, latent = list(quadrature = "u"), sr_adaptive = 15)
  vi <- jaba_vi(code, dat, q = 15)
  expect_lt(vi$elbo, -ml$nll)
  expect_gt(vi$elbo, -ml$nll - 0.1)
  expect_equal(vi$par, ml$par, tolerance = 0.02)
  tab <- summary(vi, scale = "original")
  expect_equal(tab$par, c("tau", "b0", "b1"))
  expect_error(logLik(vi), "ELBO")
  expect_error(anova(vi, ml), "ELBO")
})

test_that("jaba_vi refuses models without continuous latent variables and too many nodes", {
  set.seed(1)
  dat <- list(y = rnorm(20), N = 20)
  code <- quote({
    for (i in 1:N) y[i] ~ dnorm(mu, sd = s)
  })
  expect_error(jaba_vi(code, dat), "no continuous latent")
  slope_code <- quote({
    for (j in 1:G) {
      u[j] ~ dnorm(0, sd = tau1)
      v[j] ~ dnorm(0, sd = tau2)
    }
    for (i in 1:N) y[i] ~ dnorm(b0 + u[g[i]] + (b1 + v[g[i]]) * x[i], sd = sigma)
  })
  expect_error(jaba_vi(slope_code, make_lmm(slope = TRUE), q = 7, max_nodes = 5), "nodes")
})

test_that("between-item factors use 1-D marginal nodes and sigma points for the dmnorm prior", {
  set.seed(3)
  n <- 150
  zz <- MASS::mvrnorm(n, c(0, 0), matrix(c(1, 0.5, 0.5, 1), 2))
  lam <- c(1, 0.8, 1.2, 1, 0.9, 1.1)
  y <- cbind(zz[, c(1, 1, 1, 2, 2, 2)] %*% diag(lam)) + matrix(rnorm(n * 6, 0, 0.7), n, 6)
  code <- quote({
    S[1, 1] <- 1
    S[2, 2] <- 1
    S[1, 2] <- r
    S[2, 1] <- r
    for (i in 1:N) {
      z[i, 1:2] ~ dmnorm(mu0[1:2], cov = S[1:2, 1:2])
      for (j in 1:3) y[i, j] ~ dnorm(lam[j] * z[i, 1], sd = s[j])
      for (j in 4:6) y[i, j] ~ dnorm(lam[j] * z[i, 2], sd = s[j])
    }
  })
  ml <- jaba_ml(code, list(y = y, N = n, mu0 = c(0, 0)), inits = list(lam = rep(1, 6), s = rep(1, 6), r = 0))
  vi <- jaba_vi(ml, q = 3)
  # 3 個一維節點（資料）+ 4 個 sigma 點（二維常態先驗），沒有 3^2 的乘積格點
  expect_equal(vi$vi$n_nodes, 7)
  expect_equal(vi$elbo, -ml$nll, tolerance = 1e-8)
  expect_equal(vi$par, ml$par, tolerance = 1e-5)
  expect_equal(summary(vi)$se, summary(ml)$se, tolerance = 1e-4)
})

test_that("jaba(method = \"vi\") equals jaba_vi()", {
  set.seed(11)
  n <- 60
  x <- rnorm(n)
  g <- rep(1:12, each = 5)
  u <- rnorm(12, 0, 0.7)
  yv <- 1 + 0.5 * x + u[g] + rnorm(n, 0, 0.6)
  code <- quote({
    for (i in 1:N) {
      y[i] ~ dnorm(b0 + b1 * x[i] + v[grp[i]], sd = s)
    }
    for (k in 1:G) {
      v[k] ~ dnorm(0, sd = tau)
    }
  })
  dat <- list(y = yv, x = x, grp = g, N = n, G = 12)
  v1 <- jaba(code, dat, method = "vi", q = 5)
  v2 <- jaba_vi(jaba(code, dat), q = 5)
  expect_equal(v1$elbo, v2$elbo, tolerance = 1e-10)
  expect_equal(summary(v1)$est, summary(v2)$est, tolerance = 1e-8)
  vd <- jaba(code, dat, method = "vi", vi_method = "draws", S = 50)
  expect_equal(vd$vi$method, "draws")
  expect_error(jaba(code, dat, method = "vb"), "must be one of")
})
