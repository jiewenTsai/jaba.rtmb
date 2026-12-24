# 不可識別的模型要被 summary() 標出來（山脊判定的門檻，見 R/jaba.R 的 ill_conditioned() 與 flat_scaled()）

summary_warnings <- function(fit) {
  w <- character()
  s <- withCallingHandlers(summary(fit), warning = function(x) {
    w <<- c(w, conditionMessage(x))
    invokeRestart("muffleWarning")
  })
  list(table = s, warnings = w)
}

sim_2pl_free_scale <- function(seed, N = 300, J = 5) {
  set.seed(seed)
  th <- stats::rnorm(N)
  person <- rep(seq_len(N), J)
  item <- rep(seq_len(J), each = N)
  y <- stats::rbinom(N * J, 1, stats::plogis(th[person] - c(-1, -0.5, 0, 0.5, 1)[item]))
  list(y = y, person = person, item = item, N = N, J = J)
}

test_that("free slopes with a free latent SD are reported as not identified", {
  not_identified <- jaba_model({
    a ~ lognormal(0, 1, dim = J)
    b ~ normal(0, 5, dim = J)
    s ~ half_normal(5)
    theta ~ normal(0, s, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
  })
  # 種子 2 與 4：門檻是 1e-4 時收斂碼 0、SE 有限、沒有警告（條件數 1.7e5 與 8.5e4）
  for (seed in c(2, 4)) {
    fit <- suppressWarnings(jaba(not_identified, data = sim_2pl_free_scale(seed), method = "ml"))
    r <- summary_warnings(fit)
    expect_true(any(grepl("not identified by the data", r$warnings, fixed = TRUE)), info = paste("seed", seed))
    expect_true(anyNA(r$table$se), info = paste("seed", seed))
    expect_true(is.na(r$table$se[r$table$par == "s" | r$table$par == "log(s)"]), info = paste("seed", seed))
  }
})

test_that("the same model with the SD fixed at 1 gets no identification warning", {
  identified <- jaba_model({
    a ~ lognormal(0, 1, dim = J)
    b ~ normal(0, 5, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
  })
  for (seed in c(2, 4)) {
    fit <- suppressWarnings(jaba(identified, data = sim_2pl_free_scale(seed), method = "ml"))
    r <- summary_warnings(fit)
    expect_false(any(grepl("not identified|almost perfectly correlated|singular", r$warnings)), info = paste("seed", seed))
    expect_true(all(is.finite(r$table$se)), info = paste("seed", seed))
  }
})

test_that("variances on the original scale get no Wald z or p, covariances do", {
  set.seed(7)
  n_subj <- 30
  time <- rep(0:5, n_subj)
  subj <- rep(seq_len(n_subj), each = 6)
  u <- cbind(stats::rnorm(n_subj, 0, 2), stats::rnorm(n_subj, 0, 0.6))
  y <- 10 + u[subj, 1] + (1 + u[subj, 2]) * time + stats::rnorm(length(time), 0, 1)
  growth <- jaba_model({
    beta0 ~ normal(0, 100)
    beta1 ~ normal(0, 100)
    sigma ~ half_normal(10)
    Sigma ~ inv_wishart(3, diag(2))
    u ~ multi_normal(c(0, 0), cov = Sigma, dim = n_subj) |> laplace()
    y ~ normal(beta0 + u[subj, 1] + (beta1 + u[subj, 2]) * time, sigma, observed = TRUE)
  })
  fit <- suppressWarnings(jaba(growth, data = list(y = y, time = time, subj = subj, n_subj = n_subj), method = "ml",
    inits = list(beta0 = 10, beta1 = 1, sigma = 1, Sigma = diag(c(4, 0.4)))))
  s <- suppressWarnings(summary(fit, scale = "original"))
  row <- function(nm) s[s$par == nm, ]
  expect_true(all(is.na(c(row("Sigma[1, 1]")$z, row("Sigma[1, 1]")$p, row("Sigma[2, 2]")$z, row("Sigma[2, 2]")$p))))
  expect_true(is.finite(row("Sigma[2, 1]")$z) && is.finite(row("Sigma[2, 1]")$p))
  expect_true(all(is.finite(c(row("Sigma[1, 1]")$est, row("Sigma[1, 1]")$se, row("Sigma[1, 1]")$lower))))
  expect_true(is.finite(row("beta1")$p))
})

test_that("NA in an observed variable is announced and the rows are left out", {
  set.seed(1)
  n <- 200
  x <- stats::rnorm(n)
  y <- 1 + 2 * x + stats::rnorm(n)
  y_na <- y
  y_na[1:20] <- NA
  m <- jaba.ir::jaba_model({
    b0 ~ flat()
    b1 ~ flat()
    s ~ half_normal(5)
    y ~ normal(b0 + b1 * x[i], s, observed = TRUE)
  })
  expect_no_message(jaba(m, list(y = y, x = x, i = seq_len(n))), message = "are NA")
  expect_message(mod <- jaba(m, list(y = y_na, x = x, i = seq_len(n))), "20 of the 200 values of `y` are NA")
  fit <- suppressMessages(jaba_ml(mod))
  expect_equal(stats::nobs(fit), 180)
  ref <- stats::lm(y_na ~ x)
  expect_equal(unname(stats::coef(fit)[c("b0", "b1")]), unname(stats::coef(ref)), tolerance = 1e-4)
  expect_equal(as.numeric(stats::logLik(fit)), as.numeric(stats::logLik(ref)), tolerance = 1e-5)
})
