test_that("2PL objective is finite at the start and has one parameter per item", {
  mod <- make_2pl(lsat7_y())
  nll_start <- mod$obj$fn(mod$obj$par)
  expect_true(is.finite(nll_start))
  par_names <- names(mod$obj$par)
  expect_equal(sum(par_names == "a"), 5)
  expect_equal(sum(par_names == "b"), 5)
})

test_that("SR layer sums theta out inside the objective (not an outer or random parameter)", {
  # sr 交給 RTMB 的 integrate = SR()；TMB 處理後 theta 不在外層，也不在 env$random
  mod <- make_2pl(lsat7_y())
  expect_false("theta" %in% names(mod$obj$par))
  expect_length(mod$obj$env$random, 0)
})

test_that("a missing loop size is named in the error", {
  expect_error(jaba(code_2pl, data = list(y = lsat7_y())), "loop size .*J")
})

test_that("marginalized model reports class probabilities that sum to one", {
  dat <- lca_data()
  mod <- make_lca(dat)
  rep <- mod$obj$report(mod$obj$par)
  expect_equal(dim(rep$post_class), c(nrow(dat$y), 3))
  expect_equal(rowSums(rep$post_class), rep(1, nrow(dat$y)), tolerance = 1e-12)
})

test_that("jaba_code prints the generated objective", {
  mod <- make_2pl(lsat7_y())
  code_txt <- capture.output(jaba_code(mod))
  expect_true(any(grepl("-.ll", code_txt, fixed = TRUE)))
})

test_that("dcat_sum_one gives the same objective when probabilities sum to one", {
  ord_code <- quote({
    c1 ~ dnorm(0, sd = 10)
    gap ~ dexp(1)
    b ~ dnorm(0, sd = 10)
    for (i in 1:N) {
      eta[i] <- b * x[i]
      p[i, 1] <- phi(c1 - eta[i])
      p[i, 2] <- phi(c1 + gap - eta[i]) - phi(c1 - eta[i])
      p[i, 3] <- 1 - phi(c1 + gap - eta[i])
      y[i] ~ dcat(p[i, 1:3])
    }
  })
  set.seed(11)
  n_obs <- 60
  x <- rnorm(n_obs)
  y <- findInterval(0.8 * x + rnorm(n_obs), c(-0.5, 0.5)) + 1
  ini <- list(c1 = -0.5, gap = 1, b = 0)
  build <- function(sum_one) {
    jaba(ord_code, data = list(y = y), constants = list(N = n_obs, x = x), inits = ini,
      fixed = c("c1", "gap", "b"), log_par = "gap", dcat_sum_one = sum_one)
  }
  md_norm <- build(FALSE)
  md_one <- build(TRUE)
  test_par <- md_norm$obj$par + 0.1
  expect_equal(md_one$obj$fn(test_par), md_norm$obj$fn(test_par), tolerance = 1e-10)
  expect_equal(md_one$obj$gr(test_par), md_norm$obj$gr(test_par), tolerance = 1e-8)
  norm_term <- "- log(p[cbind("
  expect_true(any(grepl(norm_term, md_norm$code_text, fixed = TRUE)))
  expect_false(any(grepl(norm_term, md_one$code_text, fixed = TRUE)))
})

test_that("unplaced, duplicated, misspelled and unstarted variables are refused with a clear message", {
  y <- lsat7_y()[1:50, ]
  build <- function(...) {
    jaba(code_2pl, data = list(y = y), constants = list(P = nrow(y), J = ncol(y)), ...)
  }
  inits <- list(a = rep(1, 5), b = rep(0, 5))
  expect_error(build(inits = inits, fixed = c("a", "b"), log_par = "a"), "theta .*in no layer")
  expect_error(build(inits = inits, fixed = c("a", "b", "theta"), sr = "theta"), "both `fixed` and `sr`")
  expect_error(build(inits = inits, fixed = c("a", "b"), sr = "theta", log_par = "A"), "`log_par` names A")
  expect_error(build(inits = inits, fixed = c("a", "bb"), sr = "theta"), "`fixed` names bb")
  expect_error(build(inits = inits, fixed = c("a", "b"), sr = "theta", log_par = c("a", "theta")), "subset of `fixed`")
  # 沒給 inits：從先驗補起始值（之前是錯誤）
  expect_message(build(fixed = c("a", "b"), sr = "theta", log_par = "a"), "taken from the priors")
  expect_error(build(inits = inits, fixed = c("a", "b"), sr = "theta", lower = c(0, 0)), "`lower` has length 2")
  mod <- build(inits = inits, fixed = c("a", "b"), sr = "theta", log_par = "a")
  expect_true(all(is.finite(mod$obj$fn(mod$obj$par))))
})

test_that("coef() and summary() label the scale of the estimate", {
  # 前 200 人時第 1 題退化（a → 0、b → 5e4，a·b 固定在 1.88 附近），summary 應該警告；
  # 只動 b[1] 時概似仍是二次式，平的是 log(a[1]) 與 b[1] 一起走的山脊，所以報成不可識別
  fit_200 <- jaba_ml(make_2pl(lsat7_y()[1:200, ]))
  expect_warning(sm_200 <- summary(fit_200), "log\\(a\\[1\\]\\), b\\[1\\] are not identified")
  expect_true(all(is.na(sm_200$se[c(1, 6)])))
  # 用全部 1000 人測標籤
  y <- lsat7_y()
  fit <- jaba_ml(make_2pl(y))
  est <- coef(fit)
  expect_equal(names(est)[1:2], c("log(a[1])", "log(a[2])"))
  smry <- summary(fit)
  expect_equal(smry$est_orig[1:5], as.vector(jaba_values(fit)$a), tolerance = 1e-10)
  expect_equal(smry$par[1], "log(a[1])")
  expect_equal(smry$par_orig[1], "a[1]")
  expect_equal(smry$par_orig[6], smry$par[6])
  expect_true(all(smry$se > 0))
  expect_error(jaba_values(list()), "needs a jaba_fit")
})

test_that("model objects are garbage-collected (nothing keeps the build frame alive)", {
  freed <- FALSE
  local({
    md <- make_2pl(lsat7_y()[1:100, ], layer = "random")
    md$obj$fn(md$obj$par)
    reg.finalizer(md$obj$env, function(e) freed <<- TRUE)
  })
  invisible(gc())
  invisible(gc())
  expect_true(freed)
})

test_that("seeded samplers leave the global RNG state unchanged", {
  set.seed(42)
  before <- .Random.seed
  f <- function() {
    local_seed(1)
    stats::runif(3)
  }
  x1 <- f()
  expect_identical(.Random.seed, before)
  x2 <- f()
  expect_identical(x1, x2)
})

test_that("MH and Gibbs reject inconsistent iteration settings", {
  expect_error(check_iter(1000, 1000, 1, "jaba_mh"), "iter - warmup")
  expect_error(check_iter(2000, -1, 1, "jaba_mh"), "warmup >= 0")
  expect_silent(check_iter(2000, 1000, 1, "jaba_mh"))
})

test_that("summary names boundary estimates and keeps the other SEs", {
  code_sep <- quote({
    for (g in 1:2) b[g] ~ dnorm(0, sd = 10)
    for (i in 1:N) y[i] ~ dbern(ilogit(b[grp[i]]))
  })
  grp <- rep(1:2, each = 40)
  y <- c(rep(1, 40), rep(c(1, 0, 0, 1), 10))
  md <- jaba(code_sep, data = list(y = y), constants = list(N = 80, grp = grp), inits = list(b = c(0, 0)),
    fixed = "b")
  fit <- jaba_ml(md)
  expect_warning(sm <- summary(fit), "b\\[1\\]")
  expect_true(is.na(sm$se[1]))
  # 第二組 p = 0.5、n = 40：SE = 1 / sqrt(40 * 0.25)
  expect_equal(sm$se[2], 1 / sqrt(10), tolerance = 1e-3)
})

test_that("sr memory estimate counts data per unit and random elements touched", {
  code <- quote({
    mu ~ dnorm(0, sd = 10)
    for (j in 1:J) b[j] ~ dnorm(mu, sd = 1)
    for (p in 1:P) {
      theta[p] ~ dnorm(0, sd = 1)
      for (j in 1:J) y[p, j] ~ dbern(ilogit(theta[p] - b[j]))
    }
  })
  y <- matrix(rbinom(20 * 5, 1, 0.5), 20)
  md <- jaba(code, data = list(y = y), constants = list(P = 20, J = 5),
    inits = list(mu = 0, b = rep(0, 5), theta = rep(0, 20)), fixed = "mu", random = "b", sr = "theta",
    sr_grid = seq(-6, 6, 0.2))
  est_gb <- jaba.rtmb:::sr_memory_gb(md$ir, "theta", "b", seq(-6, 6, 0.2))
  # 20 個 θ × 60 個格點 × (5 筆資料 + 5²) × 280 bytes
  expect_equal(est_gb, 20 * 60 * (5 + 25) * 280 / 1024^3)
  expect_equal(jaba.rtmb:::sr_memory_gb(md$ir, "theta", character(), seq(-6, 6, 0.2)), 0)
})

test_that("an SD estimated at 0 gets NA SE and a boundary warning, not an error", {
  group <- rep(1:30, each = 20)
  y0 <- rep(rep(0:1, each = 10), 30)
  code <- quote({
    beta0 ~ dnorm(0, sd = 10)
    sigma ~ dunif(0, 10)
    for (g in 1:G) u[g] ~ dnorm(0, sd = sigma)
    for (i in 1:N) y[i] ~ dbern(ilogit(beta0 + u[group[i]]))
  })
  md <- jaba(code, data = list(y = y0), constants = list(N = 600, G = 30, group = group),
    inits = list(beta0 = 0, sigma = 1, u = rep(0, 30)), fixed = c("beta0", "sigma"), random = "u")
  fit <- jaba_ml(md)
  expect_equal(fit$convergence, 0)
  expect_warning(sm <- summary(fit), "sigma = .* is at its lower bound")
  expect_true(is.na(sm$se[2]))
  # 群間沒有變異時，beta0 的 SE 就是 600 筆、p = 0.5 的 logit SE
  expect_equal(sm$se[1], 1 / sqrt(600 * 0.25), tolerance = 1e-5)
})

test_that("a coarse sr grid on a centered effect with a small SD is flagged", {
  group <- rep(1:30, each = 20)
  y0 <- rep(rep(0:1, each = 10), 30)
  code <- quote({
    beta0 ~ dnorm(0, sd = 10)
    sigma ~ dunif(0, 10)
    for (g in 1:G) u[g] ~ dnorm(0, sd = sigma)
    for (i in 1:N) y[i] ~ dbern(ilogit(beta0 + u[group[i]]))
  })
  md <- jaba(code, data = list(y = y0), constants = list(N = 600, G = 30, group = group),
    inits = list(beta0 = 0, sigma = 1, u = rep(0, 30)), fixed = c("beta0", "sigma"), sr = "u")
  expect_warning(jaba_ml(md), "sr grid is coarse relative to the prior SD of `u`")
})

test_that("a likelihood ridge (one item: b and sigma) is reported as not identified", {
  set.seed(7)
  y <- matrix(rbinom(300, 1, plogis(rnorm(300) + 0.8)), 300)
  code <- quote({
    for (j in 1:J) b[j] ~ dnorm(0, sd = 2)
    for (p in 1:P) {
      theta[p] ~ dnorm(0, sd = sigma)
      for (j in 1:J) y[p, j] ~ dbern(ilogit(theta[p] - b[j]))
    }
    sigma ~ dunif(0, 10)
  })
  md <- jaba(code, data = list(y = y), constants = list(P = 300, J = 1),
    inits = list(b = 0, sigma = 1, theta = rep(0, 300)), fixed = c("b", "sigma"), sr = "theta")
  fit <- jaba_ml(md)
  expect_warning(sm <- summary(fit), "not identified by the data")
  expect_true(all(is.na(sm$se)))
})

test_that("a large-scale covariate is not mistaken for a runaway estimate", {
  # x 的 SD 是 1e5：Hessian 特徵值比遠小於 1e-7，但概似沿每個方向都是二次式
  set.seed(7)
  x <- rnorm(500, 0, 1e5)
  y <- rnorm(500, 1 + 2 * x / 1e5, 1)
  code <- quote({
    b0 ~ dnorm(0, sd = 10)
    b1 ~ dnorm(0, sd = 10)
    s ~ dunif(0, 10)
    for (i in 1:N) y[i] ~ dnorm(b0 + b1 * x[i], sd = s)
  })
  md <- jaba(code, data = list(y = y, x = x), constants = list(N = 500), inits = list(b0 = 0, b1 = 0, s = 1),
    fixed = c("b0", "b1", "s"))
  fit <- jaba_ml(md)
  expect_no_warning(sm <- summary(fit))
  # 和 lm 的 SE 比（lm 的 σ 用 n - 2，ML 用 n）
  fit_lm <- summary(lm(y ~ x))
  se_lm <- fit_lm$coefficients[, 2] * sqrt(498 / 500)
  expect_equal(sm$se[1:2], unname(se_lm), tolerance = 1e-4)
})

test_that("SEs with a Laplace layer do not depend on the scale of a covariate", {
  # x 乘 1e5 時 beta1 約 1e-5：optimHess 的固定步長 1e-3（sdreport 預設）讓 SE 多 6 倍，
  # numDeriv 對 |x| < 1.8e-5 的固定步長 1e-4 讓 SE 少 6%（實測）
  set.seed(3)
  n_group <- 30
  group <- rep(seq_len(n_group), each = 20)
  x <- rnorm(600)
  u <- rnorm(n_group, 0, 0.8)
  y <- rbinom(600, 1, plogis(-0.5 + x + u[group]))
  code <- quote({
    beta0 ~ dnorm(0, sd = 10)
    beta1 ~ dnorm(0, sd = 10)
    sigma ~ dunif(0, 10)
    for (g in 1:G) u[g] ~ dnorm(0, sd = sigma)
    for (i in 1:N) y[i] ~ dbern(ilogit(beta0 + beta1 * x[i] + u[group[i]]))
  })
  fit_se <- function(scale) {
    md <- jaba(code, data = list(y = y, x = x * scale), constants = list(N = 600, G = n_group, group = group),
      inits = list(beta0 = 0, beta1 = 0, sigma = 1, u = rep(0, n_group)), fixed = c("beta0", "beta1", "sigma"),
      random = "u")
    summary(jaba_ml(md))$se
  }
  se_1 <- fit_se(1)
  se_big <- fit_se(1e5)
  expect_equal(se_big * c(1, 1e5, 1), se_1, tolerance = 1e-4)
})

test_that("separation in reference coding is reported for both coefficients", {
  grp <- rep(1:2, each = 40)
  y <- c(rep(1, 40), rep(c(1, 0, 0, 1), 10))
  d <- as.numeric(grp == 2)
  code <- quote({
    b0 ~ dnorm(0, sd = 10)
    b1 ~ dnorm(0, sd = 10)
    for (i in 1:N) y[i] ~ dbern(ilogit(b0 + b1 * d[i]))
  })
  md <- jaba(code, data = list(y = y, d = d), constants = list(N = 80), inits = list(b0 = 0, b1 = 0),
    fixed = c("b0", "b1"))
  fit <- jaba_ml(md)
  expect_warning(sm <- summary(fit), "singular in the direction of b0, b1")
  expect_true(all(is.na(sm$se)))
})

test_that("an sr grid range that is narrow for the estimated prior SD is reported", {
  set.seed(11)
  theta <- rnorm(300, 0, 4)
  b <- seq(-2, 2, length.out = 10)
  y <- matrix(rbinom(3000, 1, plogis(outer(theta, b, "-"))), 300)
  code <- quote({
    for (j in 1:J) b[j] ~ dnorm(0, sd = 5)
    sigma ~ dunif(0, 20)
    for (p in 1:P) {
      theta[p] ~ dnorm(0, sd = sigma)
      for (j in 1:J) y[p, j] ~ dbern(ilogit(theta[p] - b[j]))
    }
  })
  md <- jaba(code, data = list(y = y), constants = list(P = 300, J = 10),
    inits = list(b = rep(0, 10), sigma = 1, theta = rep(0, 300)), fixed = c("b", "sigma"), sr = "theta")
  # 預設：先驗在格點外的機率 > 1e-10，建模也快，所以加寬重算
  expect_warning(jaba_ml(md), "sr grid range is too narrow: at the estimate, -logLik changes by")
  # 不重算時退回只看先驗的檢查
  expect_warning(jaba_ml(md, check_grid = FALSE), "sr grid range is too narrow for `theta`")
})

test_that("an sr grid range that the posterior outgrows is reported", {
  # 題目很簡單，約一半的人全對；格點 ±4 時先驗在格點外只有 6e-5，但後驗被推到格點邊緣
  set.seed(5)
  theta <- rnorm(1000, 0, 1.5)
  b <- seq(-4, -2, length.out = 10)
  y <- matrix(rbinom(10000, 1, plogis(outer(theta, b, "-"))), 1000)
  code <- quote({
    for (j in 1:J) b[j] ~ dnorm(0, sd = 5)
    sigma ~ dunif(0, 20)
    for (p in 1:P) {
      z[p] ~ dnorm(0, sd = 1)
      for (j in 1:J) y[p, j] ~ dbern(ilogit(sigma * z[p] - b[j]))
    }
  })
  build <- function(grid) {
    jaba(code, data = list(y = y), constants = list(P = 1000, J = 10),
      inits = list(b = rep(0, 10), sigma = 1, z = rep(0, 1000)), fixed = c("b", "sigma"), sr = "z", sr_grid = grid)
  }
  expect_warning(jaba_ml(build(seq(-4, 4, 0.2))), "-logLik changes by 0.049")
  expect_no_warning(jaba_ml(build(seq(-7, 7, 0.2))))
})

test_that("dpois(exp(eta)) and softmax dcat are computed on the log scale", {
  set.seed(1)
  P <- 20
  build <- function(code, y) {
    jaba(code, data = list(y = y), constants = list(P = P, J = 2),
      inits = list(a = c(1, 1), theta = rep(0, P)), fixed = "a", sr = "theta", log_par = "a")
  }
  # Poisson：log(lam) <- eta 改存 lam__log；1 * exp(eta) 不會被改寫，當參考值
  y_pois <- matrix(rpois(40, 2), P)
  md_log <- build(quote({
    for (j in 1:J) a[j] ~ dlnorm(0, sdlog = 1)
    for (p in 1:P) {
      theta[p] ~ dnorm(0, sd = 1)
      for (j in 1:J) {
        log(lam[p, j]) <- a[j] * theta[p]
        y[p, j] ~ dpois(lam[p, j])
      }
    }
  }), y_pois)
  md_plain <- build(quote({
    for (j in 1:J) a[j] ~ dlnorm(0, sdlog = 1)
    for (p in 1:P) {
      theta[p] ~ dnorm(0, sd = 1)
      for (j in 1:J) y[p, j] ~ dpois(1 * exp(a[j] * theta[p]))
    }
  }), y_pois)
  expect_true(any(grepl("dpois_log", md_log$code_text)))
  expect_equal(md_log$obj$fn(c(0.3, -0.2)), md_plain$obj$fn(c(0.3, -0.2)), tolerance = 1e-10)
  # a = exp(5)：eta 到 ±1000，一般寫法的 nll 是 NaN（實測）
  expect_true(is.finite(md_log$obj$fn(c(5, 5))))
  expect_true(all(is.finite(md_log$obj$gr(c(5, 5)))))
  # dcat：pc = e / sum(e) 改存 log 尺度；寫成 e / (e1 + e2 + e3) 不會被改寫，當參考值
  y_cat <- matrix(sample(1:3, 40, TRUE), P)
  code_cat <- function(softmax) {
    pc_line <- if (softmax) {
      quote(pc[p, j, k] <- e[p, j, k] / sum(e[p, j, 1:3]))
    } else {
      quote(pc[p, j, k] <- e[p, j, k] / (e[p, j, 1] + e[p, j, 2] + e[p, j, 3]))
    }
    body <- substitute(quote({
      for (j in 1:J) a[j] ~ dlnorm(0, sdlog = 1)
      for (p in 1:P) {
        theta[p] ~ dnorm(0, sd = 1)
        for (j in 1:J) {
          e[p, j, 1] <- exp(a[j] * theta[p])
          e[p, j, 2] <- exp(-a[j] * theta[p])
          e[p, j, 3] <- 1
          for (k in 1:3) PC_LINE
          y[p, j] ~ dcat(pc[p, j, 1:3])
        }
      }
    }), list(PC_LINE = pc_line))
    eval(body)
  }
  md_soft <- build(code_cat(TRUE), y_cat)
  md_ratio <- build(code_cat(FALSE), y_cat)
  expect_true(any(grepl("pc__log", md_soft$code_text)))
  expect_equal(md_soft$obj$fn(c(0.3, -0.2)), md_ratio$obj$fn(c(0.3, -0.2)), tolerance = 1e-10)
  expect_true(is.finite(md_soft$obj$fn(c(7, 7))))
  expect_true(all(is.finite(md_soft$obj$gr(c(7, 7)))))
})

test_that("a softmax class-probability vector works inside marginalize", {
  set.seed(2)
  n <- 200
  cls <- sample(1:2, n, TRUE)
  y <- matrix(rbinom(n * 4, 1, plogis(c(-1.5, 1.5)[cls])), n)
  code_lca <- function(softmax) {
    alpha_line <- if (softmax) {
      quote(alpha[k] <- ea[k] / sum(ea[1:2]))
    } else {
      quote(alpha[k] <- ea[k] / (ea[1] + ea[2]))
    }
    eval(substitute(quote({
      for (k in 1:2) {
        for (j in 1:J) lp[k, j] ~ dnorm(0, sd = 10)
      }
      a_logit ~ dnorm(0, sd = 10)
      ea[1] <- exp(a_logit)
      ea[2] <- 1
      for (k in 1:2) ALPHA_LINE
      for (i in 1:N) {
        cls[i] ~ dcat(alpha[1:2])
        for (j in 1:J) y[i, j] ~ dbern(ilogit(lp[cls[i], j]))
      }
    }), list(ALPHA_LINE = alpha_line)))
  }
  build <- function(code) {
    jaba(code, data = list(y = y), constants = list(N = n, J = 4),
      inits = list(lp = rbind(rep(-1, 4), rep(1, 4)), a_logit = 0, cls = rep(1, n)),
      fixed = c("lp", "a_logit"), marginalize = "cls")
  }
  md_soft <- build(code_lca(TRUE))
  md_ratio <- build(code_lca(FALSE))
  expect_true(any(grepl("alpha__log", md_soft$code_text)))
  par <- md_soft$obj$par + 0.1
  expect_equal(md_soft$obj$fn(par), md_ratio$obj$fn(par), tolerance = 1e-10)
})

test_that("dbern(ilogit(eta)) is computed on the logit scale and stays finite for large eta", {
  set.seed(1)
  y <- matrix(rbinom(40, 1, 0.5), 20)
  code_ilogit <- quote({
    for (j in 1:J) a[j] ~ dlnorm(0, sdlog = 1)
    for (p in 1:P) {
      theta[p] ~ dnorm(0, sd = 1)
      for (j in 1:J) y[p, j] ~ dbern(ilogit(a[j] * theta[p]))
    }
  })
  # 同一個模式，但乘上 1，不會被改寫成 logit 尺度：當參考值
  code_plain <- quote({
    for (j in 1:J) a[j] ~ dlnorm(0, sdlog = 1)
    for (p in 1:P) {
      theta[p] ~ dnorm(0, sd = 1)
      for (j in 1:J) y[p, j] ~ dbern(1 * ilogit(a[j] * theta[p]))
    }
  })
  build <- function(code) {
    jaba(code, data = list(y = y), constants = list(P = 20, J = 2),
      inits = list(a = c(1, 1), theta = rep(0, 20)), fixed = "a", sr = "theta", log_par = "a")
  }
  md_ilogit <- build(code_ilogit)
  md_plain <- build(code_plain)
  expect_true(any(grepl("dbern_logit", md_ilogit$code_text)))
  # 中等的 a：兩種寫法相同
  nll_ilogit <- md_ilogit$obj$fn(c(0.3, -0.2))
  nll_plain <- md_plain$obj$fn(c(0.3, -0.2))
  expect_equal(nll_ilogit, nll_plain, tolerance = 1e-10)
  # a = exp(10)：機率在雙精度下等於 1，一般寫法的 nll 與梯度是 NaN（實測）；
  # logit 尺度的寫法仍然有限
  nll_big <- md_ilogit$obj$fn(c(10, 10))
  grad_big <- md_ilogit$obj$gr(c(10, 10))
  expect_true(is.finite(nll_big))
  expect_true(all(is.finite(grad_big)))
})

test_that("probit, cloglog and hand-written logistic links are computed on the eta scale", {
  set.seed(3)
  n <- 200
  x <- rnorm(n)
  y <- rbinom(n, 1, pnorm(0.3 + 0.8 * x))
  build <- function(rhs) {
    code <- eval(parse(text = sprintf("quote({
      for (i in 1:n) {
        y[i] ~ dbern(%s)
      }
      b0 ~ dnorm(0, sd = 10)
      b1 ~ dnorm(0, sd = 10)
    })", rhs)))
    jaba(code, constants = list(n = n, x = x), data = list(y = y), inits = list(b0 = 0.3, b1 = 0.8),
      fixed = c("b0", "b1"))
  }
  # 改寫的寫法 vs 乘上 1（照字面算）的參考寫法
  pairs <- list(
    probit = c("phi(b0 + b1 * x[i])", "1 * phi(b0 + b1 * x[i])", "dbern_probit"),
    cloglog = c("icloglog(b0 + b1 * x[i])", "1 * icloglog(b0 + b1 * x[i])", "dbern_cloglog"),
    logistic = c("1 / (1 + exp(-(b0 + b1 * x[i])))", "1 * ilogit(b0 + b1 * x[i])", "dbern_logit"),
    logistic_ratio = c("exp(b0 + b1 * x[i]) / (1 + exp(b0 + b1 * x[i]))", "1 * ilogit(b0 + b1 * x[i])",
      "dbern_logit")
  )
  for (pr in pairs) {
    md_new <- build(pr[1])
    md_ref <- build(pr[2])
    expect_true(any(grepl(pr[3], md_new$code_text)))
    expect_equal(md_new$obj$fn(c(0.3, 0.8)), md_ref$obj$fn(c(0.3, 0.8)), tolerance = 1e-10)
    # b1 = 30：照字面算的機率是 0 或 1，nll 是 Inf；改寫後有限
    expect_false(is.finite(md_ref$obj$fn(c(0.3, 30))))
    expect_true(is.finite(md_new$obj$fn(c(0.3, 30))))
    expect_true(all(is.finite(md_new$obj$gr(c(0.3, 30)))))
  }
  # p[i] <- icloglog(eta) 的決定性節點也改寫；估計值等於 glm
  code <- quote({
    for (i in 1:n) {
      p[i] <- icloglog(b0 + b1 * x[i])
      y[i] ~ dbern(p[i])
    }
    b0 ~ dnorm(0, sd = 10)
    b1 ~ dnorm(0, sd = 10)
  })
  md <- jaba(code, constants = list(n = n, x = x), data = list(y = y), inits = list(b0 = 0.3, b1 = 0.8),
    fixed = c("b0", "b1"))
  expect_true(any(grepl("p__cloglog", md$code_text)))
  fit <- jaba_ml(md)
  ref <- glm(y ~ x, family = binomial("cloglog"))
  expect_equal(unname(fit$par), unname(coef(ref)), tolerance = 1e-5)
})

test_that("the outer Hessian is exact AD for sr-only models and matches numerical differences", {
  set.seed(2)
  y <- matrix(rbinom(200 * 5, 1, 0.6), 200)
  code <- quote({
    for (j in 1:J) b[j] ~ dnorm(0, sd = 3)
    for (p in 1:P) {
      theta[p] ~ dnorm(0, sd = 1)
      for (j in 1:J) y[p, j] ~ dbern(ilogit(theta[p] - b[j]))
    }
  })
  md <- jaba(code, data = list(y = y), constants = list(P = 200, J = 5),
    inits = list(b = rep(0, 5), theta = rep(0, 200)), fixed = "b", sr = "theta")
  par <- rep(-0.4, 5)
  h_ad <- jaba.rtmb:::ad_hessian(md$obj, par)
  expect_false(is.null(h_ad))
  h_num <- jaba.rtmb:::scaled_hessian(md$obj$gr, par)
  expect_equal(h_ad, h_num, tolerance = 1e-6)
})

test_that("BUGS/JAGS model text with T() truncation gives the same model as quote()", {
  set.seed(4)
  y <- rnorm(50, 1, 2)
  txt <- c(
    "# JAGS style",
    "model {",
    "  for (i in 1:N) {",
    "    y[i] ~ dnorm(mu, 1 / pow(s, 2))  # precision",
    "  }",
    "  mu ~ dnorm(0, 0.01)",
    "  s ~ dt(0, 1, 3) T(0,)",
    "}"
  )
  code <- quote({
    for (i in 1:N) {
      y[i] ~ dnorm(mu, 1 / pow(s, 2))
    }
    mu ~ dnorm(0, 0.01)
    s ~ T(dt(0, 1, 3), 0, )
  })
  expect_equal(jaba.rtmb:::bugs_text_to_code(txt)[[4]], code[[4]])
  args <- list(constants = list(N = 50), data = list(y = y), inits = list(mu = 0, s = 1),
    fixed = c("mu", "s"), log_par = "s")
  md_text <- do.call(jaba, c(list(code = paste(txt, collapse = "\n")), args), quote = TRUE)
  md_code <- do.call(jaba, c(list(code = code), args), quote = TRUE)
  expect_equal(md_text$obj$fn(c(0.5, 0.2)), md_code$obj$fn(c(0.5, 0.2)))
  path <- tempfile(fileext = ".bug")
  writeLines(txt, path)
  md_file <- do.call(jaba, c(list(code = path), args), quote = TRUE)
  expect_equal(md_file$obj$fn(c(0.5, 0.2)), md_code$obj$fn(c(0.5, 0.2)))
})
