test_that("MH matches the closed-form Poisson-gamma posterior", {
  y_cnt <- c(2, 5, 3, 0, 4, 6, 1, 3)
  code_pg <- quote({
    lambda ~ dgamma(2, 1)
    for (i in 1:N) {
      y[i] ~ dpois(lambda)
    }
  })
  md <- jaba(code_pg, data = list(y = y_cnt), constants = list(N = length(y_cnt)),
    inits = list(lambda = 3), fixed = "lambda", log_par = "lambda", bayes = TRUE)
  fit <- jaba_mcmc(md, iter = 9000, warmup = 1000, chains = 1)
  shape_post <- 2 + sum(y_cnt)
  rate_post <- 1 + length(y_cnt)
  # log λ 的事後平均與 SD（Gamma 的 log 矩）
  mean_log <- digamma(shape_post) - log(rate_post)
  sd_log <- sqrt(trigamma(shape_post))
  mcse <- sd_log / sqrt(fit$summary$ess)
  expect_lt(abs(fit$summary$mean - mean_log), 4 * mcse)
  expect_equal(fit$summary$sd, sd_log, tolerance = 0.1)
  expect_gt(fit$accept, 0.15)
  expect_lt(fit$accept, 0.5)
  expect_equal(dim(jaba_draws(fit)), c(8000, 1))
})

test_that("Gibbs over a change point matches the closed-form posterior", {
  code_cp <- quote({
    cp ~ dcat(pi[1:K])
    l1 ~ dgamma(2, 1)
    l2 ~ dgamma(2, 1)
    for (t in 1:T) {
      lambda[t] <- l1 + (l2 - l1) * step(t - cp - 1)
      y[t] ~ dpois(lambda[t])
    }
  })
  y <- c(1, 3, 2, 1, 2, 0, 6, 4, 7, 5, 6, 4)
  n_t <- length(y)
  n_k <- n_t - 1
  seg_log_ml <- function(s, n) lgamma(2 + s) - lgamma(2) - (2 + s) * log(1 + n)
  log_ml <- vapply(1:n_k, \(k) seg_log_ml(sum(y[1:k]), k) + seg_log_ml(sum(y[-(1:k)]), n_t - k), numeric(1))
  post_cp <- exp(log_ml - max(log_ml))
  post_cp <- post_cp / sum(post_cp)
  md <- jaba(code_cp, data = list(y = y, cp = 3), constants = list(T = n_t, K = n_k, pi = rep(1 / n_k, n_k)),
    inits = list(l1 = 2, l2 = 2), fixed = c("l1", "l2"), log_par = c("l1", "l2"))
  fit <- jaba_mcmc(md, gibbs = list(cp = 1:n_k), iter = 7000, warmup = 1000)
  tv <- 0.5 * sum(abs(fit$discrete$cp$prob - post_cp))
  expect_lt(tv, 0.03)
  expect_equal(colnames(fit$draws), c("log(l1)", "log(l2)", "cp"))
  expect_match(fit$method, "Gibbs")
  expect_error(jaba_mcmc(md, gibbs = list(cp = 1:n_k), max_models = 5), "max_models")
  expect_error(jaba_mcmc(md, method = "gibbs"), "needs `gibbs`")
  # cp 是未知數時 step() 的導數不對：建模時就停
  no_start <- \(code) jaba(code, data = list(y = y), constants = list(T = n_t, K = n_k, pi = rep(1 / n_k, n_k)),
    inits = list(l1 = 2, l2 = 2, cp = 3), fixed = c("l1", "l2", "cp"))
  expect_error(suppressMessages(no_start(code_cp)), "compares unknowns, in step\\(\\)")
  md_no_start <- no_start(do.call(substitute, list(code_cp, list(step = quote(ilogit)))))
  expect_error(jaba_mcmc(md_no_start, gibbs = list(cp = 1:n_k)), "starting value of cp in `data`")
})
