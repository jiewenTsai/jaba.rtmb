# MCMC 的 Monte Carlo 誤差（mcse.R；doc1 §6.3）

ar1_chain <- function(n, rho) {
  x <- numeric(n)
  e <- stats::rnorm(n, sd = sqrt(1 - rho^2))
  for (t in 2:n) x[t] <- rho * x[t - 1] + e[t]
  x
}

test_that("binning finds tau_int of an AR(1) chain and of an iid chain", {
  set.seed(11)
  rho <- 0.9
  tau_theory <- (1 + rho) / (2 * (1 - rho))
  # 平均數的理論 MCSE：sqrt(2 τ_int / N)（邊際變異數 1）
  n <- 40000
  taus <- replicate(5, binning_one(ar1_chain(n, rho))$tau)
  expect_lt(abs(mean(taus) / tau_theory - 1), 0.15)
  b <- binning_one(ar1_chain(n, rho))
  expect_true(b$plateau)
  expect_lt(abs(b$mcse / sqrt(2 * tau_theory / n) - 1), 0.15)
  iid <- binning_one(stats::rnorm(n))
  expect_lt(abs(iid$tau - 0.5), 0.1)
  expect_true(iid$plateau)
  # 鏈比自相關長度短：掃不到平台
  short <- binning_one(ar1_chain(400, 0.995))
  expect_false(short$plateau)
  expect_gt(short$short, 0.4)
})

test_that("the short-chain warning follows the effective draws, not the plateau", {
  warned <- function(rho, n) {
    draws <- cbind(a = c(replicate(4, ar1_chain(n, rho))))
    mt <- mcse_table(draws, rep(1:4, each = n))
    w <- capture_warnings(mcmc_warnings(list(draws = draws, chain = rep(1:4, each = n),
      summary = structure(list(), mcse = mt), lp_check = list(z = 0))))
    c(warn = length(w) > 0, plateau = mt$plateau, ratio = mt$mcse / sqrt((1 + rho) / (1 - rho) / (4 * n)))
  }
  set.seed(14)
  # 111 effective draws per chain: hardly ever a plateau, but the MCSE is within a few percent and nothing is said
  ok <- replicate(40, warned(0.8, 1000))
  expect_lt(mean(ok["plateau", ]), 0.5)
  expect_equal(sum(ok["warn", ]), 0)
  expect_lt(abs(mean(ok["ratio", ]) - 1), 0.06)
  # 5 effective draws per chain: the MCSE is far too small and every run says so
  bad <- replicate(40, warned(0.99, 1000))
  expect_equal(mean(bad["warn", ]), 1)
  expect_lt(mean(bad["ratio", ]), 0.6)
})

test_that("mcse_table() pools chains and gives jackknife SEs for SD and quantiles", {
  set.seed(12)
  draws <- cbind(a = c(ar1_chain(5000, 0.5), ar1_chain(5000, 0.5)), b = stats::rnorm(10000))
  mt <- mcse_table(draws, rep(1:2, each = 5000))
  expect_equal(mt$par, c("a", "b"))
  # iid 的平均數 MCSE = 1 / sqrt(N)
  expect_lt(abs(mt$mcse[2] * sqrt(10000) - 1), 0.15)
  # 常態樣本 SD 的 SE ≈ σ / sqrt(2N)；2.5% 分位數的 SE ≈ sqrt(p (1 − p) / N) / φ(q)
  expect_lt(abs(mt$mcse_sd[2] / (1 / sqrt(2 * 10000)) - 1), 0.4)
  se_q <- sqrt(0.025 * 0.975 / 10000) / stats::dnorm(stats::qnorm(0.025))
  expect_lt(abs(mt$mcse_q025[2] / se_q - 1), 0.4)
  expect_gt(mt$tau[1], mt$tau[2])
})

test_that("lp_check() flags a chain that was still moving after warmup", {
  set.seed(13)
  settled <- ar1_chain(4000, 0.8)
  expect_lt(abs(lp_check(settled)$z), 3)
  drifting <- settled - 8 * exp(-seq_len(4000) / 150)
  expect_lt(lp_check(drifting)$z, -3)
  # 常態後驗：lp_mode − mean(lp) ≈ d / 2
  d <- 4
  lp_draws <- -stats::rchisq(20000, d) / 2
  lc <- lp_check(lp_draws, lp_mode = 0, d = d)
  expect_lt(abs(lc$gap - d / 2), 3 * sqrt(d / 2) / sqrt(20000))
})

test_that("jaba_mcmc() reports MCSE, tau and the log-posterior check", {
  code_pg <- quote({
    lambda ~ dgamma(2, 1)
    for (i in 1:N) {
      y[i] ~ dpois(lambda)
    }
  })
  y_cnt <- c(2, 5, 3, 0, 4, 6, 1, 3)
  md <- jaba(code_pg, data = list(y = y_cnt), constants = list(N = length(y_cnt)),
    inits = list(lambda = 3), fixed = "lambda", log_par = "lambda", bayes = TRUE)
  fit <- jaba_mcmc(md, iter = 4000, warmup = 500, chains = 2)
  expect_true(all(c("mcse", "tau") %in% names(fit$summary)))
  expect_true(is.finite(fit$summary$mcse))
  expect_length(fit$step, 2)
  expect_length(fit$lp, nrow(fit$draws))
  expect_length(fit$lp_check$z, 2)
  # d = 1：眾數減樣本平均約 0.5
  expect_lt(abs(fit$lp_check$gap - 0.5), 0.15)
  out <- paste(utils::capture.output(print(fit)), collapse = "\n")
  expect_match(out, "the mode is .* above the mean of the draws")
})

test_that("tmbstan chains start apart (chain 1 at the mode)", {
  skip_if_not_installed("tmbstan")
  code_pg <- quote({
    lambda ~ dgamma(2, 1)
    mu ~ dnorm(0, 1)
    for (i in 1:N) {
      y[i] ~ dpois(lambda * exp(mu * x[i]))
    }
  })
  md <- jaba(code_pg, data = list(y = c(2, 5, 3, 0, 4, 6, 1, 3), x = c(-1, 0, 1, -1, 0, 1, 2, -2)),
    constants = list(N = 8), inits = list(lambda = 3, mu = 0), fixed = c("lambda", "mu"), log_par = "lambda",
    bayes = TRUE)
  ini <- stan_inits(md, 4, laplace = FALSE, seed = 1)
  expect_length(ini, 4)
  starts <- do.call(rbind, ini)
  expect_equal(nrow(unique(round(starts, 8))), 4)
})
