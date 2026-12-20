sim_2pl <- function(n, a, d, seed, shift = NULL, group = NULL) {
  set.seed(seed)
  theta <- rnorm(n)
  dd <- matrix(d, n, length(d), byrow = TRUE)
  if (!is.null(shift)) dd[group == 2, 1] <- dd[group == 2, 1] + shift
  matrix(rbinom(n * length(d), 1, plogis(outer(theta, a) + dd)), n, length(d))
}
code_2pl <- quote({
  for (i in 1:N) {
    th[i] ~ dnorm(0, sd = 1)
    for (k in 1:J) {
      y[i, k] ~ dbern(ilogit(a[k] * th[i] + d[k]))
    }
  }
})

test_that("2PL (sr): case-wise scores and EAP equal mirt", {
  skip_if_not_installed("mirt")
  y <- sim_2pl(300, c(1, 1.5, 0.8, 1.2, 2), c(0, -0.5, 0.5, 1, -1), seed = 1)
  md <- jaba(code_2pl, constants = list(N = nrow(y), J = 5), data = list(y = y),
    inits = list(a = rep(1, 5), d = rep(0, 5)), fixed = c("a", "d"), sr = "th")
  fit <- jaba_ml(md)
  cw <- jaba_casewise(fit, q = 21)
  expect_equal(cw$loglik_total, cw$loglik_fit, tolerance = 1e-8)
  expect_lt(max(abs(colSums(cw$scores))), 1e-3)
  mm <- mirt::mirt(as.data.frame(y), 1, itemtype = "2PL", verbose = FALSE, TOL = 1e-6, quadpts = 61)
  ef <- mirt::estfun.AllModelClass(mm)
  expect_lt(max(abs(cw$scores[, c(rbind(1:5, 5 + 1:5))] - ef)), 1e-4)
  eap <- mirt::fscores(mm, method = "EAP", quadpts = 61)[, 1]
  expect_lt(max(abs(cw$eap - eap)), 1e-4)
  # q = 1 是 Laplace：每人的近似比 21 點差
  cw1 <- jaba_casewise(fit, q = 1)
  expect_gt(abs(cw1$loglik_total - cw$loglik_total), 1)
})

test_that("random intercept (random): per-cluster log-likelihoods and scores equal the closed form", {
  set.seed(2)
  n_cl <- 30
  m_cl <- 4
  cl <- rep(seq_len(n_cl), each = m_cl)
  y <- 1 + rnorm(n_cl, 0, 0.8)[cl] + rnorm(n_cl * m_cl)
  code <- quote({
    for (j in 1:J) {
      u[j] ~ dnorm(0, sd = su)
    }
    for (i in 1:N) {
      y[i] ~ dnorm(b + u[cl[i]], sd = se)
    }
  })
  md <- jaba(code, constants = list(N = length(y), J = n_cl, cl = cl), data = list(y = y),
    inits = list(b = 0, su = 1, se = 1), fixed = c("b", "su", "se"), log_par = c("su", "se"), random = "u")
  fit <- jaba_ml(md)
  cw <- jaba_casewise(fit, q = 3)
  ll_cl <- function(p) {
    v <- exp(2 * p[2]) * matrix(1, m_cl, m_cl) + diag(exp(2 * p[3]), m_cl)
    ch <- chol(v)
    vapply(seq_len(n_cl), \(j) {
      r <- backsolve(ch, y[cl == j] - p[1], transpose = TRUE)
      -sum(log(diag(ch))) - m_cl / 2 * log(2 * pi) - sum(r^2) / 2
    }, numeric(1))
  }
  expect_equal(cw$loglik, ll_cl(fit$par), tolerance = 1e-8)
  expect_equal(unname(cw$scores), numDeriv::jacobian(ll_cl, fit$par), tolerance = 1e-6)
  # IPC 的平均是估計值
  expect_equal(unname(colMeans(cw$ipc)), unname(fit$par), tolerance = 1e-4)
})

test_that("latent classes (marginalize): per-person log-likelihoods and scores equal the closed form", {
  set.seed(3)
  n <- 400
  cls <- rbinom(n, 1, 0.4) + 1
  pr <- rbind(c(0.2, 0.3, 0.2, 0.25), c(0.8, 0.7, 0.9, 0.75))
  y <- matrix(rbinom(n * 4, 1, pr[cls, ]), n, 4)
  code <- quote({
    pc[1] <- ilogit(lp)
    pc[2] <- 1 - ilogit(lp)
    for (i in 1:N) {
      z[i] ~ dcat(pc[1:2])
      for (k in 1:4) {
        y[i, k] ~ dbern(ilogit(b[z[i], k]))
      }
    }
  })
  md <- jaba(code, constants = list(N = n), data = list(y = y),
    inits = list(lp = 0, b = rbind(rep(-1, 4), rep(1, 4))), fixed = c("lp", "b"), marginalize = "z")
  fit <- jaba_ml(md)
  cw <- jaba_casewise(fit)
  expect_equal(nrow(cw$scores), n)
  ll_i <- function(p) {
    pl <- md$obj$env$parList(p)
    pc <- c(plogis(pl$lp), 1 - plogis(pl$lp))
    b <- matrix(pl$b, 2, 4)
    lik <- vapply(1:2, \(k) pc[k] * apply(y, 1, \(r) prod(stats::dbinom(r, 1, stats::plogis(b[k, ])))), numeric(n))
    log(rowSums(lik))
  }
  expect_equal(cw$loglik, ll_i(fit$par), tolerance = 1e-8)
  expect_equal(unname(cw$scores), numDeriv::jacobian(ll_i, fit$par), tolerance = 1e-5)
})

test_that("nested latent variables: the units are the upper level", {
  set.seed(4)
  n_s <- 20
  n_p <- 3
  sch <- rep(seq_len(n_s), each = n_p)
  th <- rnorm(n_s, 0, 0.7)[sch] + rnorm(n_s * n_p, 0, 0.5)
  y <- matrix(th + rnorm(length(th) * 2, 0, 0.6), ncol = 2)
  code <- quote({
    for (s in 1:S) {
      u[s] ~ dnorm(mu, sd = su)
    }
    for (i in 1:N) {
      t[i] ~ dnorm(u[sch[i]], sd = st)
      for (k in 1:2) {
        y[i, k] ~ dnorm(t[i], sd = se)
      }
    }
  })
  md <- jaba(code, constants = list(N = nrow(y), S = n_s, sch = sch), data = list(y = y),
    inits = list(mu = 0, su = 1, st = 1, se = 1), fixed = c("mu", "su", "st", "se"),
    log_par = c("su", "st", "se"), random = c("u", "t"))
  fit <- jaba_ml(md)
  cw <- jaba_casewise(fit, q = 3)
  expect_equal(nrow(cw$units), n_s)
  expect_match(cw$units$nodes[1], "u[1]", fixed = TRUE)
  expect_match(cw$units$nodes[1], "t[3]", fixed = TRUE)
  # 全常態：Laplace 與求積都精確
  expect_equal(cw$loglik_total, cw$loglik_fit, tolerance = 1e-8)
})

test_that("IPCR finds a group difference in one item's intercept", {
  group <- rep(1:2, each = 400)
  y <- sim_2pl(800, c(1, 1.2, 0.9, 1.1, 1.3), c(0, 0.3, -0.3, 0.5, -0.5), seed = 5, shift = 1.2, group = group)
  md <- jaba(code_2pl, constants = list(N = nrow(y), J = 5), data = list(y = y),
    inits = list(a = rep(1, 5), d = rep(0, 5)), fixed = c("a", "d"), sr = "th")
  fit <- jaba_ml(md)
  res <- jaba_ipcr(fit, data.frame(g2 = as.numeric(group == 2)), parameters = paste0("d[", 1:5, "]"), q = 15)
  eff <- res[res$term == "g2", ]
  expect_lt(eff$p_value[eff$parameter == "d[1]"], 1e-6)
  expect_equal(eff$parameter[which.max(abs(eff$estimate))], "d[1]")
})

test_that("sr_adaptive: adaptive Gauss-Hermite equals the fine fixed grid", {
  set.seed(6)
  n <- 150
  z <- matrix(rnorm(2 * n), n)
  gi <- 0.2 + 0.6 * z[, 1]
  gs <- 0.05 + 0.3 * z[, 2]
  u <- matrix(rpois(4 * n, exp(gi + outer(gs, 0:3))), n, 4)
  code <- quote({
    for (i in 1:N) {
      z1[i] ~ dnorm(0, sd = 1)
      z2[i] ~ dnorm(0, sd = 1)
      for (t in 1:4) {
        u[i, t] ~ dpois(exp(mi + c11 * z1[i] + (ms + c21 * z1[i] + c22 * z2[i]) * (t - 1)))
      }
    }
  })
  args <- list(code, constants = list(N = n), data = list(u = u),
    inits = list(mi = 0, ms = 0, c11 = 0.5, c21 = 0, c22 = 0.3),
    fixed = c("mi", "ms", "c11", "c21", "c22"), log_par = c("c11", "c22"), sr = c("z1", "z2"))
  fit_grid <- jaba_ml(do.call(jaba, c(args, list(sr_grid = seq(-6, 6, 0.15))), quote = TRUE))
  fit_agh <- jaba_ml(do.call(jaba, c(args, list(sr_adaptive = 10)), quote = TRUE))
  expect_equal(fit_agh$nll, fit_grid$nll, tolerance = 1e-6)
  expect_equal(fit_agh$par, fit_grid$par, tolerance = 1e-3)
  expect_equal(fit_agh$convergence, 0)
  # 參數幾乎不動就停（par_tol）和等 log-lik 不再改變（par_tol = 0）的估計值相同
  expect_true(fit_agh$rounds_settled)
  fit_ll <- adaptive_ml(do.call(jaba, c(args, list(sr_adaptive = 10)), quote = TRUE), par_tol = 0)
  expect_lte(length(fit_agh$adaptive_path), length(fit_ll$adaptive_path))
  expect_equal(fit_agh$par, fit_ll$par, tolerance = 1e-5)
  expect_equal(fit_agh$nll, fit_ll$nll, tolerance = 1e-8)
  cw <- jaba_casewise(fit_agh, q = 10)
  expect_equal(cw$loglik_total, cw$loglik_fit, tolerance = 1e-6)
})

test_that("jaba_casewise() adds the Kass-Steffey term for the uncertainty of the estimates", {
  # 隨機截距線性模式：Laplace 精確。doc2 E8：凍結格點下 δ = ∂EAP/∂ψ 用 AD，V₂ = δ' vcov δ
  set.seed(4)
  n_g <- 30
  grp <- rep(seq_len(n_g), each = 5)
  u0 <- rnorm(n_g, 0, 1)
  dat <- list(y = 2 + u0[grp] + rnorm(n_g * 5), grp = grp, n_g = n_g)
  m <- jaba_model({
    beta ~ normal(0, 10)
    tau ~ half_normal(5)
    sigma ~ half_normal(5)
    u ~ normal(0, tau, dim = n_g) |> laplace()
    y ~ normal(beta + u[grp], sigma, observed = TRUE)
  })
  fit <- suppressMessages(jaba(m, data = dat, method = "ml"))
  cw <- jaba_casewise(fit, q = 5)
  v2 <- cw$post_sd_total^2 - cw$post_sd^2
  expect_true(all(cw$outer_share > 0 & cw$outer_share < 1))
  # 對照：每個 ψ 重新置中格點、數值微分 EAP
  eap_at <- function(par) {
    g <- unit_grid(fit$model, par, 5, 2000, "test")
    pt <- unit_post(g, par)
    rowSums(pt$post[g$ul$elem_unit, , drop = FALSE] * g$u_mat)
  }
  d_num <- numDeriv::jacobian(eap_at, fit$par)
  expect_equal(unname(v2), rowSums((d_num %*% fit_cov(fit)$cov) * d_num), tolerance = 1e-6)
  # 只看 beta 的部分有閉式 λ² Var(β̂)，λ = τ² / (τ² + σ²/5)；EAP 最接近 0 的單位幾乎只有這一部分
  lambda <- fit$par[["tau"]]^2 / (fit$par[["tau"]]^2 + fit$par[["sigma"]]^2 / 5)
  j <- which.min(abs(cw$eap))
  expect_equal(unname(v2[j]), lambda^2 * vcov(fit)["beta", "beta"], tolerance = 0.02)
  # ELGM 的後驗 SD（外層積分）：EB 低 7%，加上 V₂ 後差 2%（2026-12-06 實測 0.978；8 校時 0.84，EB 0.61）
  lat <- jaba_latent(suppressMessages(jaba_elgm(m, data = dat)))
  expect_equal(mean(cw$post_sd / lat$sd), 0.93, tolerance = 0.02)
  expect_equal(mean(cw$post_sd_total / lat$sd), 0.98, tolerance = 0.02)
})

test_that("jaba_casewise() uses the points of an adaptive fit by default, so the scores sum to zero", {
  # 預設點數 7 對 10 點的配適時，1 維 Rasch 的 score 和是 7e-3（2026-12-06 稽核）
  set.seed(21)
  n <- 150
  n_item <- 4
  th <- rnorm(n)
  y_wide <- matrix(rbinom(n * n_item, 1, plogis(outer(th, seq(-1, 1, length.out = n_item), `-`))), n)
  dat <- list(y = as.vector(y_wide), person = rep(seq_len(n), n_item), item = rep(seq_len(n_item), each = n),
    n = n, n_item = n_item)
  m <- jaba_model({
    b ~ normal(0, 5, dim = n_item)
    sigma ~ half_normal(3)
    theta ~ normal(0, sigma, dim = n) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  fit <- suppressMessages(jaba(m, data = dat, method = "ml"))
  expect_equal(fit$model$sr_adaptive, 10)
  cw <- jaba_casewise(fit)
  cw7 <- jaba_casewise(fit, q = 7)
  expect_lt(max(abs(colSums(cw$scores))), 1e-3)
  expect_gt(max(abs(colSums(cw7$scores))), max(abs(colSums(cw$scores))))
  expect_equal(cw$loglik_total, cw$loglik_fit, tolerance = 1e-6)
})
