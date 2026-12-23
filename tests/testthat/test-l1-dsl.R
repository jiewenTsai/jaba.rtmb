# R 內嵌語法（R/dsl.R，實驗中）：翻成的 BUGS 和手寫的相同，估計結果和 BUGS 寫法相同

# 中介表示裡的 cache 是環境，每次建都是新的物件；其他欄位要完全相同
# 比 IR 的內容：快取不算，code（原敘述，只用在錯誤訊息）也不算——內嵌語法寫的是具名的標準參數
ir_without_cache <- function(ir) {
  ir$cache <- NULL
  ir$decls <- lapply(ir$decls, \(d) {
    d$code <- NULL
    d
  })
  ir
}

model_2pl_dsl <- jaba_model({
  a ~ lognormal(0, 1, dim = n_item)
  b ~ normal(0, 2, dim = n_item)
  theta ~ normal(0, 1, dim = n_person) |> quadrature()
  eta <- a[item] * (theta[person] - b[item])
  y ~ bernoulli(logit = eta, observed = TRUE)
})

long_2pl_data <- function(y_wide) {
  list(y = as.vector(y_wide), person = rep(seq_len(nrow(y_wide)), ncol(y_wide)),
    item = rep(seq_len(ncol(y_wide)), each = nrow(y_wide)), n_person = nrow(y_wide), n_item = ncol(y_wide))
}

test_that("2PL in the embedded syntax gives the same IR as hand-written long-format BUGS", {
  dat <- list(y = rep(0:1, 10), person = rep(1:4, 5), item = rep(1:5, each = 4), n_person = 4, n_item = 5)
  tr <- dsl_translate(model_2pl_dsl, dat)
  expect_equal(tr$latent, list(quadrature = "theta"))
  ref <- quote({
    for (i in 1:5) a[i] ~ dlnorm(0, sdlog = 1)
    for (i in 1:5) b[i] ~ dnorm(0, sd = 2)
    for (i in 1:4) theta[i] ~ dnorm(0, sd = 1)
    for (i in 1:20) eta[i] <- a[item[i]] * (theta[person[i]] - b[item[i]])
    for (i in 1:20) y[i] ~ dbern(ilogit(eta[i]))
  })
  expect_identical(ir_without_cache(bugs_ir(tr$code, dat)), ir_without_cache(bugs_ir(ref, dat)))
})

test_that("2PL in the embedded syntax gives the same fit as the wide BUGS model (LSAT7)", {
  skip_if_not_installed("mirt")
  y_wide <- lsat7_y()
  fit_dsl <- jaba(model_2pl_dsl, data = long_2pl_data(y_wide), method = "ml")
  fit_bugs <- jaba(code_2pl, data = list(y = y_wide, P = nrow(y_wide), J = ncol(y_wide)),
    latent = list(quadrature = "theta"), method = "ml")
  expect_equal(as.numeric(logLik(fit_dsl)), as.numeric(logLik(fit_bugs)), tolerance = 1e-8)
  # 長格式與寬格式的帶子加總順序不同，最佳化停點差 1e-6 量級
  expect_equal(coef(fit_dsl), coef(fit_bugs), tolerance = 1e-5)
  # mirt 的 2PL：-logLik 2658.805
  expect_equal(-as.numeric(logLik(fit_dsl)), 2658.805, tolerance = 1e-6)
  expect_identical(fit_dsl$model$source$type, "dsl")
})

test_that("Seeds in the embedded syntax gives the same fit as BUGS", {
  seeds <- list(r = c(10, 23, 23, 26, 17, 5, 53, 55, 32, 46, 10, 8, 10, 8, 23, 0, 3, 22, 15, 32, 3),
    n = c(39, 62, 81, 51, 39, 6, 74, 72, 51, 79, 13, 16, 30, 28, 45, 4, 12, 41, 30, 51, 7),
    x1 = c(rep(0, 11), rep(1, 10)), x2 = c(0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1),
    n_plate = 21)
  model_seeds <- jaba_model({
    alpha0 ~ normal(0, 10)
    alpha1 ~ normal(0, 10)
    alpha2 ~ normal(0, 10)
    alpha12 ~ normal(0, 10)
    sigma ~ half_normal(1)
    b ~ normal(0, sigma, dim = n_plate) |> laplace()
    r ~ binomial(n, logit = alpha0 + alpha1 * x1 + alpha2 * x2 + alpha12 * x1 * x2 + b, observed = TRUE)
  })
  code_seeds <- quote({
    alpha0 ~ dnorm(0, sd = 10)
    alpha1 ~ dnorm(0, sd = 10)
    alpha2 ~ dnorm(0, sd = 10)
    alpha12 ~ dnorm(0, sd = 10)
    sigma ~ T(dnorm(0, sd = 1), 0, Inf)
    for (i in 1:N) {
      b[i] ~ dnorm(0, sd = sigma)
      r[i] ~ dbin(ilogit(alpha0 + alpha1 * x1[i] + alpha2 * x2[i] + alpha12 * x1[i] * x2[i] + b[i]), n[i])
    }
  })
  fit_dsl <- jaba(model_seeds, data = seeds, method = "ml")
  fit_bugs <- jaba(code_seeds, data = c(seeds, N = 21), latent = list(laplace = "b"), method = "ml")
  expect_equal(as.numeric(logLik(fit_dsl)), as.numeric(logLik(fit_bugs)), tolerance = 1e-8)
  expect_equal(coef(fit_dsl), coef(fit_bugs), tolerance = 1e-6)
  expect_identical(fit_dsl$model$layers$random, "b")
})

test_that("the embedded syntax gives clear errors", {
  dat <- list(y = c(0, 1, 1), g = c(1, 2, 2), n_g = 2)
  expect_error(dsl_translate(jaba_model({
    for (i in 1:3) y[i] ~ bernoulli(p = 0.5)
  }), dat), "for loops are not allowed")
  expect_error(dsl_translate(jaba_model({
    u ~ normal(0, 1, dim = n_g)
    y ~ bernoulli(logit = u, observed = TRUE)
  }), dat), "argument logit of bernoulli\\(\\) for `y` has length 2; it must have length 1 or 3")
  expect_error(dsl_translate(jaba_model({
    y ~ bernoulli(logit = u[g], observed = TRUE)
  }), dat), "`u` is used before it is defined")
  expect_error(dsl_translate(jaba_model({
    z ~ bernoulli(p = 0.5)
  }), dat), "`z ~ ...` is not in `data` and nothing in the model uses it")
  expect_error(dsl_translate(jaba_model({
    u <- normal(0, 1)
  }), dat), "is written with `~`: u ~ normal\\(0, 1\\)")
  expect_error(dsl_translate(jaba_model({
    y ~ bernoulli(p = 0.5, observed = TRUE) |> laplace()
  }), dat), "`y` is in `data` \\(observed\\), so it cannot be integrated out")
  expect_error(dsl_translate(jaba_model({
    u ~ normal(0, 1, dim = n_g) |> quadrature(15)
  }), dat), "quadrature\\(\\) takes points =")
  expect_error(dsl_translate(jaba_model({
    u ~ normal(0, 1, dim = n_g) |> laplace(points = 3)
  }), dat), "laplace\\(\\) takes no arguments")
  expect_error(dsl_translate(jaba_model({
    u ~ normal(0, 1, dim = n_g) |> integrate("mcmc")
  }), dat), "integrate\\(")
  expect_error(dsl_translate(jaba_model({
    u ~ normal(0, scale = 1)
  }), dat), "normal\\(\\) has no argument scale")
  expect_error(dsl_translate(jaba_model({
    y ~ bernoulli(p = 0.5, logit = 0, observed = TRUE)
  }), dat), "exactly one of p = and logit =")
  expect_error(dsl_translate(jaba_model({
    u ~ normal(0, 1)
    u ~ normal(0, 2)
  }), dat), "defined more than once: u")
})

test_that("a discrete latent class (categorical |> enumerate()) gives the same fit as BUGS", {
  set.seed(1)
  y <- c(rnorm(120, -1.5, 1), rnorm(80, 2, 1))
  mix <- jaba_model({
    p ~ dirichlet(rep(1, n_class))
    mu ~ normal(0, 10, dim = n_class)
    sigma ~ half_normal(5)
    z ~ categorical(p, dim = n) |> enumerate()
    y ~ normal(mu[z], sigma, observed = TRUE)
  })
  tr <- dsl_translate(mix, list(y = y, n = 200, n_class = 2))
  # rep(1, n_class) 只用到資料：先算成常數
  expect_equal(tr$constants, list(p_alpha = c(1, 1)))
  mix_bugs <- quote({
    p[1:2] ~ ddirch(alpha[1:2])
    for (k in 1:2) mu[k] ~ dnorm(0, sd = 10)
    sigma ~ T(dnorm(0, sd = 5), 0, Inf)
    for (i in 1:N) {
      z[i] ~ dcat(p[1:2])
      y[i] ~ dnorm(mu[z[i]], sd = sigma)
    }
  })
  fit_dsl <- jaba(mix, data = list(y = y, n = 200, n_class = 2), inits = list(mu = c(-1, 1)), method = "ml")
  fit_bugs <- jaba(mix_bugs, data = list(y = y, N = 200, alpha = c(1, 1)), inits = list(mu = c(-1, 1)),
    latent = list(sum = "z"), method = "ml")
  expect_identical(fit_dsl$model$layers$marginalize, "z")
  expect_equal(as.numeric(logLik(fit_dsl)), as.numeric(logLik(fit_bugs)), tolerance = 1e-8)
})

test_that("a matrix of latent variables (dim = c(n, 2)) gives the same fit as BUGS and mirt", {
  set.seed(2)
  n_person <- 400
  dimension <- rep(1:2, each = 4)
  a <- c(1.2, 1, 0.8, 1.5, 1.1, 0.9, 1.3, 0.7)
  d <- c(-1, 0, 0.5, 1, -0.5, 0.3, 0, 0.8)
  th <- matrix(rnorm(n_person * 2), n_person, 2)
  pr <- plogis(sweep(th[, dimension] * rep(a, each = n_person), 2, d, "+"))
  yw <- matrix(rbinom(length(pr), 1, pr), n_person)
  n_item <- ncol(yw)
  dat <- list(y = as.vector(yw), person = rep(seq_len(n_person), n_item), item = rep(seq_len(n_item), each = n_person),
    dimension = dimension, n_person = n_person, n_item = n_item)
  model <- jaba_model({
    a ~ lognormal(0, 1, dim = n_item)
    d ~ normal(0, 2, dim = n_item)
    theta ~ normal(0, 1, dim = c(n_person, 2)) |> quadrature()
    y ~ bernoulli(logit = a[item] * theta[person, dimension[item]] + d[item], observed = TRUE)
  })
  code <- quote({
    for (j in 1:J) {
      a[j] ~ dlnorm(0, sdlog = 1)
      d[j] ~ dnorm(0, sd = 2)
    }
    for (p in 1:P) for (k in 1:2) theta[p, k] ~ dnorm(0, sd = 1)
    for (p in 1:P) for (j in 1:J) y[p, j] ~ dbern(ilogit(a[j] * theta[p, dimension[j]] + d[j]))
  })
  fit_dsl <- jaba(model, data = dat, method = "ml")
  fit_bugs <- jaba(code, data = list(y = yw, P = n_person, J = n_item, dimension = dimension),
    latent = list(quadrature = "theta"), method = "ml")
  expect_equal(as.numeric(logLik(fit_dsl)), as.numeric(logLik(fit_bugs)), tolerance = 1e-6)
  skip_if_not_installed("mirt")
  fit_mirt <- mirt::mirt(as.data.frame(yw), mirt::mirt.model("F1 = 1-4\nF2 = 5-8"), verbose = FALSE, TOL = 1e-6)
  expect_equal(as.numeric(logLik(fit_dsl)), mirt::extract.mirt(fit_mirt, "logLik"), tolerance = 1e-5)
})

test_that("multi_normal random intercepts and slopes match lme4 (sleepstudy)", {
  skip_if_not_installed("lme4")
  ss <- lme4::sleepstudy
  dat <- list(y = ss$Reaction, time = ss$Days, subj = as.integer(ss$Subject), n_subj = 18)
  model <- jaba_model({
    beta0 ~ normal(0, 1000)
    beta1 ~ normal(0, 1000)
    sigma ~ half_normal(100)
    Sigma ~ inv_wishart(3, diag(2))
    u ~ multi_normal(c(0, 0), cov = Sigma, dim = n_subj) |> laplace()
    y ~ normal(beta0 + u[subj, 1] + (beta1 + u[subj, 2]) * time, sigma, observed = TRUE)
  })
  tr <- dsl_translate(model, dat)
  expect_equal(deparse1(tr$code[[6]]), "for (i in 1L:18L) u[i, 1L:2L] ~ dmnorm(mean = u_mu[1L:2L], cov = Sigma[1L:2L, 1L:2L])")
  fit <- jaba(model, data = dat, inits = list(beta0 = 250, beta1 = 10, sigma = 25, Sigma = diag(c(500, 30))),
    method = "ml")
  expect_identical(fit$model$layers$pd_par, "Sigma")
  ref <- lme4::lmer(Reaction ~ Days + (Days | Subject), lme4::sleepstudy, REML = FALSE)
  expect_equal(as.numeric(logLik(fit)), as.numeric(logLik(ref)), tolerance = 1e-6)
  expect_equal(unname(coef(fit)[c("beta0", "beta1")]), unname(lme4::fixef(ref)), tolerance = 1e-4)
})

test_that("ar1() with measurement error matches arima's ARMA(1, 1)", {
  set.seed(3)
  n_t <- 150
  x <- as.numeric(arima.sim(list(ar = 0.7), n_t, sd = 1))
  y <- 2 + x + rnorm(n_t, 0, 0.7)
  model <- jaba_model({
    mu ~ normal(0, 10)
    rho ~ uniform(-1, 1)
    sigma ~ half_normal(5)
    sigma_y ~ half_normal(5)
    x ~ ar1(rho, sigma, dim = n_t) |> laplace()
    y ~ normal(mu + x, sigma_y, observed = TRUE)
  })
  tr <- dsl_translate(model, list(y = y, n_t = n_t))
  expect_equal(deparse1(tr$code[[6]]), "x[1L] ~ dnorm(mean = 0, sd = sigma/sqrt(1 - rho^2))")
  expect_equal(deparse1(tr$code[[7]]), "for (t in 2L:150L) x[t] ~ dnorm(mean = rho * x[t - 1L], sd = sigma)")
  fit <- jaba(model, data = list(y = y, n_t = n_t), inits = list(mu = 2, rho = 0.5, sigma = 1, sigma_y = 0.5),
    method = "ml")
  # AR(1) 加白雜訊就是 ARMA(1, 1)：高斯模式的 Laplace 是精確的，最大概似值相同
  ref <- arima(y, order = c(1, 0, 1), method = "ML")
  expect_equal(as.numeric(logLik(fit)), as.numeric(logLik(ref)), tolerance = 1e-6)
})

test_that("vector and matrix arguments give clear errors", {
  dat <- list(y = matrix(0, 3, 2), g = c(1, 2, 2), n_g = 2, M = matrix(1, 2, 3))
  expect_error(dsl_translate(jaba_model({
    u ~ normal(0, 1, dim = c(n_g, 2))
    v <- u + 1
  }), dat), "`u` is an array; index it")
  expect_error(dsl_translate(jaba_model({
    S ~ inv_wishart(3, M)
  }), dat), "must be a square matrix")
  expect_error(dsl_translate(jaba_model({
    mu ~ normal(0, 1, dim = 3)
    y ~ multi_normal(mu, cov = diag(2), observed = TRUE)
  }), dat), "different sizes \\(3, 2\\)")
  expect_error(dsl_translate(jaba_model({
    x ~ ar1(0.5, 1)
  }), dat), "needs dim = the length of the series")
  expect_error(dsl_translate(jaba_model({
    y ~ multi_normal(c(0, 0), cov = diag(2), prec = diag(2), observed = TRUE)
  }), dat), "exactly one of cov =, prec =")
})

test_that("method pipes carry their settings: quadrature(points =), grid(nodes =), integrate() alias", {
  dat <- list(y = rep(0:1, 10), person = rep(1:4, 5), item = rep(1:5, each = 4), n_person = 4, n_item = 5)
  m_q <- jaba_model({
    b ~ normal(0, 2, dim = n_item)
    theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 15)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  tr <- dsl_translate(m_q, dat)
  expect_equal(tr$latent, list(quadrature = "theta"))
  expect_equal(tr$sr_adaptive, 15)
  md <- jaba(m_q, data = dat)
  expect_equal(md$sr_adaptive, 15)
  m_g <- jaba_model({
    b ~ normal(0, 2, dim = n_item)
    theta ~ normal(0, 1, dim = n_person) |> grid(nodes = seq(-5, 5, 0.5))
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  tr <- dsl_translate(m_g, dat)
  expect_equal(tr$latent, list(grid = "theta"))
  expect_equal(tr$sr_grid, list(theta = seq(-5, 5, 0.5)))
  m_alias <- jaba_model({
    b ~ normal(0, 2, dim = n_item)
    theta ~ normal(0, 1, dim = n_person) |> integrate("sum")
    y ~ bernoulli(logit = theta[person] - b[item])
  })
  # jaba.ir 0.2.0 起 strict 預設開：integrate() 已移除，只在 strict = FALSE 時當別名
  expect_error(dsl_translate(m_alias, dat), "integrate\\(\\)` is removed")
  expect_equal(dsl_translate(m_alias, dat, strict = FALSE)$latent, list(sum = "theta"))
})

test_that("vi() runs jaba_vi() with its settings, as jaba(method = \"vi\") on BUGS", {
  seeds <- list(r = c(10, 23, 23, 26, 17, 5, 53, 55, 32, 46, 10, 8, 10, 8, 23, 0, 3, 22, 15, 32, 3),
    n = c(39, 62, 81, 51, 39, 6, 74, 72, 51, 79, 13, 16, 30, 28, 45, 4, 12, 41, 30, 51, 7),
    x1 = c(rep(0, 11), rep(1, 10)), n_plate = 21)
  model <- jaba_model({
    alpha0 ~ normal(0, 10)
    alpha1 ~ normal(0, 10)
    sigma ~ half_normal(1)
    b ~ normal(0, sigma, dim = n_plate) |> vi(q = 9)
    r ~ binomial(n, logit = alpha0 + alpha1 * x1 + b, observed = TRUE)
  })
  expect_equal(dsl_translate(model, seeds)$vi, list(q = 9))
  fit_dsl <- jaba(model, data = seeds)
  code <- quote({
    alpha0 ~ dnorm(0, sd = 10)
    alpha1 ~ dnorm(0, sd = 10)
    sigma ~ T(dnorm(0, sd = 1), 0, Inf)
    for (i in 1:N) {
      b[i] ~ dnorm(0, sd = sigma)
      r[i] ~ dbin(ilogit(alpha0 + alpha1 * x1[i] + b[i]), n[i])
    }
  })
  fit_bugs <- jaba(code, data = c(seeds, N = 21), latent = list(laplace = "b"), method = "vi", q = 9)
  expect_s3_class(fit_dsl, "jaba_vi")
  expect_equal(coef(fit_dsl), coef(fit_bugs), tolerance = 1e-8)
  expect_error(jaba(model, data = seeds, method = "ml"), "the model uses vi\\(\\)")
})

test_that("loglik() gives the same fit as the built-in distribution (Poisson)", {
  set.seed(5)
  x <- rnorm(80)
  y <- rpois(80, exp(0.3 + 0.6 * x))
  m_ll <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    eta <- b0 + b1 * x
    y ~ loglik(y * eta - exp(eta) - lgamma(y + 1), observed = TRUE)
  })
  m_p <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    y ~ poisson(log = b0 + b1 * x, observed = TRUE)
  })
  # 式子裡的 y 指資料：換成常數 y_value，宣告不引用自己
  tr <- dsl_translate(m_ll, list(y = y, x = x))
  expect_identical(tr$constants$y_value, y)
  fit_ll <- jaba(m_ll, data = list(y = y, x = x), method = "ml")
  fit_p <- jaba(m_p, data = list(y = y, x = x), method = "ml")
  expect_equal(as.numeric(logLik(fit_ll)), as.numeric(logLik(fit_p)), tolerance = 1e-10)
  expect_equal(coef(fit_ll), coef(fit_p), tolerance = 1e-6)
})

test_that("lower = truncates data and parameters", {
  set.seed(6)
  y <- abs(rnorm(60, 0.5, 1))
  model <- jaba_model({
    mu ~ normal(0, 10)
    sigma ~ half_normal(5)
    y ~ normal(mu, sigma, lower = 0, observed = TRUE)
  })
  tr <- dsl_translate(model, list(y = y))
  expect_equal(deparse1(tr$code[[4]]), "for (i in 1L:60L) y[i] ~ T(dnorm(mean = mu, sd = sigma), 0, Inf)")
  fit <- jaba(model, data = list(y = y), method = "ml")
  nll <- function(p) {
    -sum(dnorm(y, p[1], exp(p[2]), log = TRUE) - pnorm(0, p[1], exp(p[2]), lower.tail = FALSE, log.p = TRUE))
  }
  ref <- optim(c(0.5, 0), nll, method = "BFGS", control = list(reltol = 1e-12))
  expect_equal(as.numeric(logLik(fit)), -ref$value, tolerance = 1e-6)
  # 參數：normal(0, 1, lower = 0) 就是半常態
  m_par <- jaba_model({
    s ~ normal(0, 1, lower = 0)
    y ~ normal(0, s, observed = TRUE)
  })
  expect_equal(deparse1(dsl_translate(m_par, list(y = y))$code[[2]]), "s ~ T(dnorm(mean = 0, sd = 1), 0, Inf)")
  expect_error(dsl_translate(jaba_model({
    y ~ poisson(mu = 2, lower = 0)
  }), list(y = 1:3)), "lower = and upper = are available for")
})

test_that("fix() and a three-factor CFA match lavaan (Holzinger-Swineford)", {
  skip_if_not_installed("lavaan")
  hs <- lavaan::HolzingerSwineford1939
  y_wide <- as.matrix(hs[, paste0("x", 1:9)])
  n <- nrow(y_wide)
  dat <- list(y = as.vector(y_wide), person = rep(seq_len(n), 9), ind = rep(1:9, each = n), factor = rep(1:3, each = 3),
    n = n, n_ind = 9, lambda_fix = c(1, NA, NA, 1, NA, NA, 1, NA, NA))
  cfa <- jaba_model({
    nu ~ normal(0, 10, dim = n_ind)
    lambda ~ normal(0, 10, dim = n_ind) |> fix(lambda_fix)
    sigma ~ half_normal(10, dim = n_ind)
    Phi ~ inv_wishart(4, diag(3))
    eta ~ multi_normal(c(0, 0, 0), cov = Phi, dim = n) |> laplace()
    y ~ normal(nu[ind] + lambda[ind] * eta[person, factor[ind]], sigma[ind], observed = TRUE)
  })
  tr <- dsl_translate(cfa, dat)
  expect_equal(tr$map$lambda, factor(c(NA, 1, 2, NA, 3, 4, NA, 5, 6)))
  fit <- jaba(cfa, data = dat, inits = list(nu = colMeans(y_wide), sigma = rep(0.7, 9), Phi = diag(3) * 0.5),
    method = "ml")
  expect_false(any(c("lambda[1]", "lambda[4]", "lambda[7]") %in% names(coef(fit))))
  ref <- lavaan::cfa("visual =~ x1 + x2 + x3\ntextual =~ x4 + x5 + x6\nspeed =~ x7 + x8 + x9", hs, meanstructure = TRUE)
  expect_equal(as.numeric(logLik(fit)), unname(lavaan::fitMeasures(ref, "logl")), tolerance = 1e-6)
  pe <- lavaan::parameterEstimates(ref)
  loadings <- pe$est[pe$op == "=~"][-c(1, 4, 7)]
  expect_equal(unname(coef(fit)[paste0("lambda[", c(2, 3, 5, 6, 8, 9), "]")]), loadings, tolerance = 1e-3)
})

test_that("fix() gives clear errors", {
  dat <- list(y = c(0.1, 0.5, 0.2), n_g = 2, v3 = c(1, NA, NA))
  expect_error(dsl_translate(jaba_model({
    u ~ normal(0, 1, dim = n_g) |> fix(v3)
    y ~ normal(u[1] + u[2], 1)
  }), dat), "fix\\(\\) for `u` needs 2 values")
  expect_error(dsl_translate(jaba_model({
    y ~ normal(0, 1, observed = TRUE) |> fix(1)
  }), dat), "`y` is in `data`, so fix\\(\\) does not apply")
})

test_that("statement order, design matrices, unused data and badly scaled data (stress-test findings)", {
  set.seed(1)
  n <- 120
  x <- rnorm(n)
  y <- 1 + 0.5 * x + rnorm(n, 0, 0.5)
  ref <- as.numeric(logLik(lm(y ~ x)))
  # 敘述順序不影響意思（BUGS 是宣告式的）
  rev_mod <- jaba_model({
    y ~ normal(mu, s, observed = TRUE)
    mu <- b0 + b1 * x
    s ~ half_normal(5)
    b1 ~ normal(0, 10)
    b0 ~ normal(0, 10)
  })
  expect_equal(as.numeric(logLik(jaba(rev_mod, data = list(y = y, x = x), method = "ml"))), ref, tolerance = 1e-7)
  expect_error(dsl_translate(jaba_model({
    a <- b + 1
    b <- a * 2
    y ~ normal(a, 1)
  }), list(y = y)), "cycle")
  # X %*% beta 與 inprod(X[rows, ], beta)：彙總函數裡的名稱是整個向量
  X <- cbind(1, x, x^2)
  ref_q <- as.numeric(logLik(lm(y ~ x + I(x^2))))
  mm <- jaba_model({
    beta ~ normal(0, 10, dim = 3)
    s ~ half_normal(5)
    y ~ normal(X %*% beta, s, observed = TRUE)
  })
  expect_match(vapply(as.list(dsl_translate(mm, list(y = y, X = X))$code)[-1], deparse1, ""), all = FALSE,
    "inprod(X[X_row[i], 1L:3L], beta[1L:3L])",
    fixed = TRUE)
  expect_equal(as.numeric(logLik(jaba(mm, data = list(y = y, X = X), method = "ml"))), ref_q, tolerance = 1e-7)
  ip <- jaba_model({
    beta ~ normal(0, 10, dim = 3)
    s ~ half_normal(5)
    y ~ normal(inprod(X[obs, ], beta), s, observed = TRUE)
  })
  expect_equal(as.numeric(logLik(jaba(ip, data = list(y = y, X = X, obs = seq_len(n)), method = "ml"))), ref_q,
    tolerance = 1e-7)
  # 用不到的資料（含文字欄）不往下傳；空的模式給清楚的錯誤
  lm_mod <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    s ~ half_normal(5)
    y ~ normal(b0 + b1 * x, s, observed = TRUE)
  })
  expect_equal(as.numeric(logLik(jaba(lm_mod, data = list(y = y, x = x, note = letters), method = "ml"))), ref,
    tolerance = 1e-7)
  expect_error(dsl_translate(jaba_model({}), list(y = y)), "no statements")
  # 尺度差很多（y 以萬為單位）：nlminb 停在 singular convergence 時用 Hessian 對角線給 scale 重跑
  big <- jaba(lm_mod, data = list(y = y * 1e4, x = x), method = "ml")
  expect_equal(as.numeric(logLik(big)), as.numeric(logLik(lm(I(y * 1e4) ~ x))), tolerance = 1e-9)
})

test_that("min() and max() with two arguments are elementwise; pow() outside a reducer is indexed (review findings)", {
  set.seed(2)
  n <- 200
  x <- rnorm(n)
  y <- 1 + 2 * pmax(0, x) + rnorm(n, 0, 0.5)
  hinge <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    s ~ half_normal(5)
    y ~ normal(b0 + b1 * max(0, x), s, observed = TRUE)
  })
  fit <- jaba(hinge, data = list(y = y, x = x), method = "ml")
  expect_equal(as.numeric(logLik(fit)), as.numeric(logLik(lm(y ~ pmax(0, x)))), tolerance = 1e-7)
  sq <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    s ~ half_normal(5)
    x2 <- pow(x, 2)
    y ~ normal(b0 + b1 * x2, s, observed = TRUE)
  })
  code <- vapply(as.list(dsl_translate(sq, list(y = y, x = x))$code)[-1], deparse1, "")
  expect_match(code, "pow(x[i], 2)", all = FALSE, fixed = TRUE)
  # 只有一個引數的 max(v[rows, ]) 仍是列內彙總
  rm <- jaba_model({
    b ~ normal(0, 10)
    s ~ half_normal(5)
    y ~ normal(b * max(W[id, ]), s, observed = TRUE)
  })
  w_mat <- matrix(runif(n * 3), n, 3)
  code <- vapply(as.list(dsl_translate(rm, list(y = y, W = w_mat, id = seq_len(n)))$code)[-1], deparse1, "")
  expect_match(code, "max(W[id[i], 1L:3L])", all = FALSE, fixed = TRUE)
})

test_that("jaba() takes only jaba_model() models from users; BUGS code points to jabaBugs", {
  skip_if_not_installed("mirt")
  withr::local_options(jaba.rtmb.internal_bugs = FALSE)
  expect_error(jaba(code_2pl, data = list(y = lsat7_y())), "jabaBugs")
  expect_error(jaba("model { y ~ dnorm(0, 1) }"), "jabaBugs")
  expect_error(jaba_ml(code_2pl, list(y = lsat7_y()), latent = "theta"), "jabaBugs")
  m <- jaba_model({
    mu ~ normal(0, 10)
    s ~ half_normal(5)
    y ~ normal(mu, s, observed = TRUE)
  })
  dat <- list(y = c(0.1, -0.4, 1.2, 0.3))
  expect_error(jaba(m, data = dat, latent = list(laplace = "mu")), "`latent` is not an argument of jaba")
  expect_error(jaba(m, data = dat, fixed = "mu", sr_grid = 1:3), "`fixed`, `sr_grid` are not")
  mod <- jaba(m, data = dat)
  expect_s3_class(mod, "jaba_model")
  expect_error(jaba(mod), "already a built model")
  fit <- jaba(m, data = dat, method = "ml")
  expect_equal(unname(coef(fit)[["mu"]]), mean(dat$y), tolerance = 1e-5)
})
