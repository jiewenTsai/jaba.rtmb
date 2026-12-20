# simulate()：觀測值在產生的目標函數裡標成 RTMB::OBS()，RTMB 依各列的密度重抽，隨機效果也從先驗重抽

sim_data <- function() {
  set.seed(2)
  n_person <- 200
  n_item <- 4
  theta <- rnorm(n_person)
  y <- matrix(rbinom(n_person * n_item, 1, plogis(outer(theta, c(-1, 0, 0.5, 1), "-"))), n_person, n_item)
  n <- 300
  list(y = y, P = n_person, J = n_item, z = rnorm(n, 0.3, 0.7), k = rpois(n, exp(0.4)), N = n)
}

sim_code <- quote({
  for (j in 1:J) {
    b[j] ~ dnorm(0, sd = 2)
  }
  for (p in 1:P) {
    theta[p] ~ dnorm(0, 1)
    for (j in 1:J) {
      y[p, j] ~ dbern(ilogit(theta[p] - b[j]))
    }
  }
  sig ~ dexp(1)
  m ~ dnorm(0, sd = 10)
  l ~ dnorm(0, sd = 10)
  for (i in 1:N) {
    z[i] ~ dnorm(m, sd = sig)
    k[i] ~ dpois(exp(l))
  }
})

test_that("simulate() redraws the data and the random effects at the estimate", {
  dat <- sim_data()
  mod <- jaba(sim_code, data = dat, latent = list(laplace = "theta"))
  # OBS() 不改變目標函數：和估計時同一個值
  expect_true(any(grepl("RTMB::OBS(y)", mod$code_text, fixed = TRUE)))
  fit <- jaba_ml(mod)
  nll <- fit$nll
  rng <- .Random.seed
  sims <- simulate(fit, nsim = 100, seed = 7)
  # 種子：結果可重現，亂數狀態還原
  expect_identical(.Random.seed, rng)
  expect_identical(simulate(fit, nsim = 2, seed = 7)[1:2], sims[1:2])
  expect_length(sims, 100)
  expect_setequal(names(sims[[1]]), c("y", "z", "k"))
  expect_equal(dim(sims[[1]]$y), dim(dat$y))
  # 模擬的平均接近資料（各項估計值下的期望）
  item_means <- rowMeans(sapply(sims, \(s) colMeans(s$y)))
  expect_lt(max(abs(item_means - colMeans(dat$y))), 0.02)
  expect_lt(abs(mean(sapply(sims, \(s) mean(s$z))) - mean(dat$z)), 0.02)
  expect_lt(abs(mean(sapply(sims, \(s) sd(s$z))) - sd(dat$z)), 0.03)
  expect_lt(abs(mean(sapply(sims, \(s) mean(s$k))) - mean(dat$k)), 0.05)
  # random = TRUE：θ 從先驗 N(0, 1) 重抽
  s_re <- simulate(fit, nsim = 20, seed = 1, random = TRUE)
  expect_true("theta" %in% names(s_re[[1]]))
  expect_lt(abs(mean(sapply(s_re, \(s) sd(s$theta))) - 1), 0.05)
  # 模擬後目標函數照舊
  expect_equal(mod$obj$fn(fit$par), nll, tolerance = 1e-10, ignore_attr = TRUE)
})

test_that("checkConsistency() works on a jaba model", {
  skip_on_cran()
  dat <- sim_data()
  mod <- jaba(sim_code, data = dat, latent = list(laplace = "theta"))
  fit <- jaba_ml(mod)
  set.seed(3)
  cc <- RTMB::checkConsistency(mod$obj, n = 50)
  expect_gt(summary(cc)$marginal$p.value, 0.01)
})

test_that("jaba's own densities simulate: ordinal, SHASH, asymmetric Laplace, probit", {
  set.seed(4)
  n <- 3000
  # 序位 logit：類別比例接近模式的機率
  y_ord <- sample(1:3, n, TRUE, prob = c(0.2, 0.5, 0.3))
  ord <- jaba(quote({
    for (k in 1:2) {
      cut0[k] ~ dnorm(0, sd = 5)
    }
    for (i in 1:N) {
      y[i] ~ dordlogit(0, cut0[1:2])
    }
  }), data = list(y = y_ord, N = n), inits = list(cut0 = c(-1, 1)))
  s_ord <- simulate(jaba_ml(ord), nsim = 20, seed = 1)
  prop <- rowMeans(sapply(s_ord, \(s) tabulate(s$y, 3) / n))
  expect_lt(max(abs(prop - tabulate(y_ord, 3) / n)), 0.01)
  # SHASH、非對稱 Laplace、probit 的抽樣和定義一致：抽樣的分位數對密度積分出的分位數
  draws <- function(dist, args) {
    x <- RTMB:::simref(n)
    do.call(vec_dist[[dist]], c(list(x), args))
    x$value
  }
  set.seed(5)
  x_sh <- draws("dshash", list(mu = 1, sigma = 2, nu = 0.5, tau = 0.8))
  dens_sh <- \(v) exp(vec_dist$dshash(v, 1, 2, 0.5, 0.8))
  expect_equal(mean(x_sh <= 2), integrate(dens_sh, -Inf, 2)$value, tolerance = 0.03)
  x_ald <- draws("dald", list(mu = 0, sigma = 1, tau = 0.25))
  expect_equal(mean(x_ald <= 0), 0.25, tolerance = 0.03)
  x_pr <- draws("dbern_probit", list(eta = 0.5))
  expect_equal(mean(x_pr), pnorm(0.5), tolerance = 0.03)
  # 不是模擬時照常算密度
  expect_equal(vec_dist$dordlogit(2, 0, c(-1, 1)), log(plogis(1) - plogis(-1)))
})

test_that("models simulate() cannot draw from give a clear error", {
  set.seed(4)
  # 自訂對數概似：沒有抽樣的方法
  ll_mod <- jaba(jaba_model({
    mu ~ normal(0, 10)
    y ~ loglik(-(y - mu)^2 / 2, dim = n, observed = TRUE)
  }), data = list(y = rnorm(30), n = 30))
  expect_error(simulate(jaba_ml(ll_mod)), "cannot be simulated")
})

test_that("simulate() draws grid-integrated latent variables (sr, adaptive) from their prior", {
  dat <- sim_data()
  for (lat in list(list(sr = "theta"), list(quadrature = "theta"))) {
    mod <- jaba(sim_code, data = dat, latent = lat)
    fit <- jaba_ml(mod)
    sims <- simulate(fit, nsim = 60, seed = 2, random = TRUE)
    item_means <- rowMeans(sapply(sims, \(s) colMeans(s$y)))
    expect_lt(max(abs(item_means - colMeans(dat$y))), 0.02)
    expect_lt(abs(mean(sapply(sims, \(s) sd(s$theta))) - 1), 0.05)
    # 估計用的目標函數（適應性求積時是求積版）在模擬後照舊
    expect_equal(fit$model$obj$fn(fit$par), fit$nll, tolerance = 1e-6, ignore_attr = TRUE)
  }
})

# ---- jaba 自己的順向抽樣（engine = "ir"）----

test_that("the IR engine draws the same distribution as RTMB's simulate()", {
  dat <- sim_data()
  fit <- jaba_ml(jaba(sim_code, data = dat, latent = list(laplace = "theta")))
  s_ir <- simulate(fit, nsim = 150, seed = 1, random = TRUE, engine = "ir")
  s_rt <- simulate(fit, nsim = 150, seed = 1, random = TRUE, engine = "rtmb")
  expect_identical(attr(s_ir, "engine"), "ir")
  expect_identical(attr(s_rt, "engine"), "rtmb")
  # 形狀和資料相同
  expect_identical(dim(s_ir[[1]]$y), dim(dat$y))
  expect_identical(names(s_ir[[1]]), names(s_rt[[1]]))
  item_ir <- rowMeans(sapply(s_ir, \(s) colMeans(s$y)))
  item_rt <- rowMeans(sapply(s_rt, \(s) colMeans(s$y)))
  expect_lt(max(abs(item_ir - item_rt)), 0.01)
  expect_equal(mean(sapply(s_ir, \(s) sd(s$z))), mean(sapply(s_rt, \(s) sd(s$z))), tolerance = 0.02)
  expect_equal(mean(sapply(s_ir, \(s) mean(s$k))), mean(sapply(s_rt, \(s) mean(s$k))), tolerance = 0.02)
  expect_equal(mean(sapply(s_ir, \(s) sd(s$theta))), 1, tolerance = 0.03)
  # 同一個種子重現；種子還原
  expect_identical(simulate(fit, nsim = 3, seed = 1, engine = "ir")[1:3],
    lapply(s_ir[1:3], \(s) s[c("y", "z", "k")]))
})

test_that("latent classes that are summed out are drawn by the IR engine (LCA)", {
  set.seed(3)
  n <- 600
  cls_true <- sample(1:2, n, TRUE, prob = c(0.35, 0.65))
  p_true <- rbind(c(0.2, 0.3, 0.25, 0.1), c(0.8, 0.7, 0.85, 0.75))
  y <- matrix(rbinom(n * 4, 1, p_true[cls_true, ]), n)
  code_lca <- quote({
    for (k in 1:2) {
      for (j in 1:J) {
        lp[k, j] ~ dnorm(0, sd = 3)
      }
    }
    a_logit ~ dnorm(0, sd = 3)
    alpha[1] <- ilogit(a_logit)
    alpha[2] <- 1 - alpha[1]
    for (i in 1:N) {
      cls[i] ~ dcat(alpha[1:2])
      for (j in 1:J) {
        y[i, j] ~ dbern(ilogit(lp[cls[i], j]))
      }
    }
  })
  md <- jaba(code_lca, data = list(y = y), constants = list(N = n, J = 4),
    inits = list(lp = rbind(rep(-1, 4), rep(1, 4)), a_logit = 0, cls = rep(1, n)),
    fixed = c("lp", "a_logit"), marginalize = "cls")
  fit <- jaba_ml(md)
  sims <- simulate(fit, nsim = 200, seed = 2, random = TRUE)
  expect_identical(attr(sims, "engine"), "ir")
  # 類別的比例是估計的 alpha；項目平均與項目間的相關（只有類別混合才有）都和資料相近
  class_share <- mean(sapply(sims, \(s) mean(s$cls == 1)))
  expect_equal(class_share, plogis(fit$par[["a_logit"]]), tolerance = 0.03, ignore_attr = TRUE)
  item_means <- rowMeans(sapply(sims, \(s) colMeans(s$y)))
  expect_lt(max(abs(item_means - colMeans(y))), 0.01)
  cor_sim <- mean(sapply(sims, \(s) cor(s$y[, 1], s$y[, 2])))
  expect_lt(abs(cor_sim - cor(y[, 1], y[, 2])), 0.05)
  # RTMB 抽不到加總掉的類別：明說
  expect_error(simulate(fit, engine = "rtmb"), "engine = \"ir\"")
})

test_that("the IR engine draws multivariate normal rows with the model's covariance", {
  set.seed(6)
  n <- 400
  sig <- matrix(c(1, 0.6, 0.6, 2), 2)
  y <- t(t(chol(sig)) %*% matrix(rnorm(2 * n), 2)) + rep(c(1, -1), each = n)
  code_mv <- quote({
    for (k in 1:2) {
      mu[k] ~ dnorm(0, sd = 10)
    }
    S[1:2, 1:2] ~ dwish(R[1:2, 1:2], 3)
    for (i in 1:N) {
      y[i, 1:2] ~ dmnorm(mu[1:2], cov = S[1:2, 1:2])
    }
  })
  fit <- jaba_ml(jaba(code_mv, data = list(y = y), constants = list(N = n, R = diag(2)),
    inits = list(mu = c(0, 0), S = diag(2))))
  sims <- simulate(fit, nsim = 100, seed = 3, engine = "ir")
  s_hat <- jaba_values(fit)$S
  cov_sim <- Reduce(`+`, lapply(sims, \(s) cov(s$y))) / length(sims)
  expect_equal(cov_sim, s_hat, tolerance = 0.03, ignore_attr = TRUE)
  expect_equal(colMeans(do.call(rbind, lapply(sims, \(s) s$y))), jaba_values(fit)$mu, tolerance = 0.02)
})

test_that("RTMB returning the data unchanged is caught, not passed off as a draw", {
  # 註冊的密度只讀 x 的值、不寫進 simref：obj$simulate() 原封不動傳回 y，不報錯
  old <- .jaba_reg$dist
  on.exit(.jaba_reg$dist <- old)
  jaba_register(dist = list(dreadonly = function(x, mu) {
    v <- if (inherits(x, "simref")) x$value else x
    RTMB::dnorm(v, mu, 1, log = TRUE)
  }))
  set.seed(8)
  md <- jaba(quote({
    mu ~ dnorm(0, sd = 10)
    for (i in 1:N) {
      y[i] ~ dreadonly(mu)
    }
  }), data = list(y = rnorm(40, 1)), constants = list(N = 40), inits = list(mu = 0))
  fit <- jaba_ml(md)
  expect_error(simulate_rtmb(fit, 2, "y"), "did not draw `y`")
  expect_error(simulate(fit, engine = "rtmb"), "engine = \"ir\"")
  # IR 也沒有這個分配的抽樣：auto 改用 IR 之後明說
  expect_error(simulate(fit), "no way to draw from dreadonly")
  # 一個二項計數：單抽一組常和資料相同，不能因此判定沒有抽
  md_bin <- jaba(quote({
    p ~ dunif(0, 1)
    y ~ dbin(p, n)
  }), data = list(y = 3), constants = list(n = 12), inits = list(p = 0.25))
  fit_bin <- jaba_ml(md_bin)
  draws <- unlist(simulate(fit_bin, nsim = 300, seed = 1, engine = "rtmb"))
  expect_equal(mean(draws), 3, tolerance = 0.1)
})

test_that("simulate() draws at the fit's parameters even after the same obj was fitted elsewhere", {
  # last.par.best stays at the best value seen; simulate() must use object$par
  set.seed(5)
  x <- rnorm(80)
  y <- rpois(80, exp(0.3 + 0.6 * x))
  md <- jaba(quote({
    b0 ~ dnorm(0, sd = 10)
    b1 ~ dnorm(0, sd = 10)
    for (i in 1:N) {
      y[i] ~ dpois(exp(b0 + b1 * x[i]))
    }
  }), data = list(y = y, x = x, N = 80), inits = list(b0 = 0, b1 = 0))
  jaba_ml(md)
  at_zero <- structure(list(model = md, par = c(b0 = 0, b1 = 0)), class = "jaba_fit")
  for (eng in c("rtmb", "ir")) {
    sims <- simulate(at_zero, nsim = 100, seed = 1, engine = eng)
    expect_equal(mean(sapply(sims, \(s) mean(s$y))), 1, tolerance = 0.05)
  }
})

test_that("truncated data are drawn inside the bounds (IR engine; RTMB would ignore them)", {
  set.seed(6)
  y <- abs(rnorm(200, 0.5, 1))
  fit <- jaba(jaba_model({
    mu ~ normal(0, 10)
    sigma ~ half_normal(5)
    y ~ normal(mu, sigma, lower = 0, observed = TRUE)
  }), data = list(y = y), method = "ml")
  sims <- simulate(fit, nsim = 200, seed = 1)
  expect_identical(attr(sims, "engine"), "ir")
  draws <- unlist(sims)
  expect_gte(min(draws), 0)
  v <- jaba_values(fit)
  # 截斷常態的平均：mu + sigma * phi(a) / (1 - Phi(a))，a = -mu / sigma
  a <- -v$mu / v$sigma
  expect_equal(mean(draws), v$mu + v$sigma * dnorm(a) / pnorm(a, lower.tail = FALSE), tolerance = 0.01)
  expect_error(simulate(fit, engine = "rtmb"), "truncated variable")
})

test_that("the IR engine uses the estimated default cut points (jaba_c1_cut, gaps)", {
  set.seed(9)
  n <- 400
  x <- rnorm(n)
  y <- findInterval(0.8 * x + rlogis(n), c(-1, 0.5, 2)) + 1
  # cut 沒有先驗：jaba 用 jaba_c1_cut 與正的間距重新參數化
  fit <- suppressMessages(jaba(quote({
    for (i in 1:N) {
      y[i] ~ dordlogit(b * x[i], cut[1:3])
    }
  }), data = list(y = y, x = x, N = n), method = "ml"))
  s_ir <- simulate(fit, nsim = 200, seed = 1, engine = "ir")
  s_rt <- simulate(fit, nsim = 200, seed = 1, engine = "rtmb")
  prop <- \(s) as.numeric(table(factor(unlist(s), levels = 1:4))) / (200 * n)
  expect_lt(max(abs(prop(s_ir) - prop(s_rt))), 0.01)
  expect_lt(max(abs(prop(s_ir) - as.numeric(table(y)) / n)), 0.02)
})
