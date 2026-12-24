# 內嵌語法的擴充分配與管線：censor()、asymmetric_laplace()、shash()、HETOP、名義反應、TPPCM、lkj_corr()、隨機斜率 CCREM
# 參考值多半事先算好（凍結），只有 survreg、rq、clm、optim 這類秒級的參考在測試裡現算

# 翻好的 BUGS 每個敘述一行
bugs_lines <- function(code) vapply(as.list(code)[-1], deparse1, "")

test_that("censor(upper =) on a log-normal time matches survreg", {
  skip_if_not_installed("survival")
  set.seed(1)
  n <- 400
  x <- rnorm(n)
  t_raw <- exp(1 + 0.5 * x + rnorm(n, 0, 0.6))
  cens <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    s ~ half_normal(5)
    t ~ lognormal(b0 + b1 * x, s, observed = TRUE) |> censor(upper = 5)
  })
  dat <- list(t = pmin(t_raw, 5), x = x)
  code <- dsl_translate(cens, dat)$code
  expect_match(bugs_lines(code), all = FALSE, "t_cens\\[i\\] ~ dinterval\\(t = t\\[i\\], c = t_limits\\[i, 1L:2L\\]\\)")
  fit <- jaba(cens, data = dat, method = "ml")
  ref <- survival::survreg(survival::Surv(pmin(t_raw, 5), t_raw < 5) ~ x, dist = "lognormal")
  expect_equal(as.numeric(logLik(fit)), as.numeric(logLik(ref)), tolerance = 1e-6)
  expect_equal(unname(coef(fit)[c("b0", "b1")]), unname(coef(ref)), tolerance = 1e-4)
})

test_that("censor() needs fully observed data", {
  cens <- jaba_model({
    b0 ~ normal(0, 10)
    s ~ half_normal(5)
    t ~ lognormal(b0, s, observed = TRUE) |> censor(upper = 5)
  })
  expect_error(dsl_translate(cens, list(t = c(1, NA, 3))), "missing values")
})

test_that("asymmetric_laplace() gives the rq quantile regression", {
  skip_if_not_installed("quantreg")
  set.seed(1)
  n <- 400
  x <- rnorm(n)
  y <- 1 + 0.5 * x + rnorm(n) * (1 + 0.3 * (x > 0))
  ald <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    s ~ half_normal(5)
    y ~ asymmetric_laplace(b0 + b1 * x, s, 0.9, observed = TRUE)
  })
  fit <- jaba(ald, data = list(y = y, x = x), method = "ml")
  ref <- quantreg::rq(y ~ x, tau = 0.9)
  expect_equal(fit$convergence, 0)
  expect_equal(unname(coef(fit)[c("b0", "b1")]), unname(coef(ref)), tolerance = 1e-8)
  # 折點上沒有曲率：不能拿 Hessian 當 SE（有先驗時會安靜地給出先驗的 SD）
  expect_warning(sm <- summary(fit), "piecewise linear")
  expect_true(all(is.na(sm$se)))
  fit_map <- jaba(ald, data = list(y = y, x = x), method = "ml", bayes = TRUE)
  expect_warning(v <- summary(fit_map), "piecewise linear")
  expect_true(all(is.na(v$se)))
})

test_that("quantile regression with several predictors and unscaled data reaches the quantreg solution", {
  skip_if_not_installed("quantreg")
  qr <- jaba_model({
    b0 ~ normal(0, 1000)
    b ~ normal(0, 1000, dim = P)
    s ~ half_normal(500)
    y ~ asymmetric_laplace(b0 + X %*% b, s, tau, observed = TRUE)
  })
  check <- function(X, y, tau) {
    fit <- jaba(qr, data = list(y = y, X = X, P = ncol(X), tau = tau), method = "ml")
    ref <- suppressWarnings(quantreg::rq(y ~ X, tau = tau))
    expect_equal(fit$convergence, 0)
    expect_equal(unname(fit$par[names(fit$par) %in% c("b0", "b")]), unname(coef(ref)), tolerance = 1e-7)
  }
  sl <- datasets::stackloss
  for (tau in c(0.25, 0.5, 0.75)) check(as.matrix(sl[, 1:3]), sl$stack.loss, tau)
  env <- new.env()
  utils::data("engel", package = "quantreg", envir = env)
  for (tau in c(0.1, 0.9)) check(as.matrix(env$engel$income), env$engel$foodexp, tau)
})

test_that("shash() matches a direct optim of the SHASH density", {
  set.seed(1)
  y <- 2 + sinh((asinh(rnorm(400)) + 0.5) / 0.8)
  sh <- jaba_model({
    mu ~ normal(0, 10)
    sigma ~ half_normal(5)
    skew ~ normal(0, 5)
    tail ~ lognormal(0, 1)
    y ~ shash(mu, sigma, skew, tail, observed = TRUE)
  })
  fit <- jaba(sh, data = list(y = y), method = "ml")
  nll <- function(p) {
    z <- (y - p[1]) / exp(p[2])
    s <- exp(p[4]) * asinh(z) - p[3]
    -sum(p[4] + log(cosh(s)) - p[2] - 0.5 * log(2 * pi) - 0.5 * log(1 + z^2) - 0.5 * sinh(s)^2)
  }
  ref <- optim(c(2, 0, 0, 0), nll, method = "BFGS", control = list(reltol = 1e-12, maxit = 1000))
  expect_equal(as.numeric(logLik(fit)), -ref$value, tolerance = 1e-7)
})

test_that("ordered_probit(scale =) is the HETOP model of ordinal::clm with a scale part", {
  skip_if_not_installed("ordinal")
  set.seed(1)
  n_g <- 8
  g <- rep(seq_len(n_g), each = 150)
  ystar <- rnorm(length(g), seq(-0.8, 0.8, length.out = n_g)[g], exp(seq(-0.3, 0.3, length.out = n_g))[g])
  y <- cut(ystar, c(-Inf, -1, 0, 1, Inf), labels = FALSE)
  hetop <- jaba_model({
    mu ~ normal(0, 5, dim = n_g) |> fix(mu_fix)
    s ~ lognormal(0, 1, dim = n_g) |> fix(s_fix)
    cut ~ normal(0, 5, dim = 3) |> ordered()
    y ~ ordered_probit(mu[g], cut, scale = s[g], observed = TRUE)
  })
  dat <- list(y = y, g = g, n_g = n_g, mu_fix = c(0, rep(NA, n_g - 1)), s_fix = c(1, rep(NA, n_g - 1)))
  fit <- jaba(hetop, data = dat, method = "ml")
  ref <- ordinal::clm(factor(y) ~ factor(g), scale = ~ factor(g), link = "probit")
  expect_equal(as.numeric(logLik(fit)), as.numeric(logLik(ref)), tolerance = 1e-7)
})

test_that("categorical(logit =) is the nominal response model of mirt (Science)", {
  skip_if_not_installed("mirt")
  sci <- as.matrix(mirt::Science)
  ns <- nrow(sci)
  dat <- list(y = as.vector(sci), person = rep(seq_len(ns), 4), item = rep(1:4, each = ns), n = ns, n_item = 4,
    zero_first = cbind(0, matrix(NA, 4, 3)))
  nrm <- jaba_model({
    a ~ normal(0, 5, dim = c(n_item, 4)) |> fix(zero_first)
    c ~ normal(0, 5, dim = c(n_item, 4)) |> fix(zero_first)
    theta ~ normal(0, 1, dim = n) |> quadrature()
    y ~ categorical(logit = a[item, ] * theta[person] + c[item, ], observed = TRUE)
  })
  expect_match(bugs_lines(dsl_translate(nrm, dat)$code), "dcatlogit", all = FALSE)
  a0 <- cbind(0, matrix(1:3, 4, 3, byrow = TRUE))
  fit <- jaba(nrm, data = dat, inits = list(a = a0, c = matrix(0, 4, 4)), method = "ml")
  # mirt::mirt(Science, 1, "nominal")：-1608.455（mirt 的 EM 收斂門檻較寬）
  expect_equal(as.numeric(logLik(fit)), -1608.455, tolerance = 1e-5)
})

test_that("partial_credit(disc = a[item, ]) is the TPPCM (CDM::data.Students)", {
  skip_if_not_installed("CDM")
  data("data.Students", package = "CDM", envir = environment())
  sc <- as.matrix(data.Students[, c("sc1", "sc2", "sc3", "sc4")]) + 1
  np <- nrow(sc)
  keep <- !is.na(as.vector(sc))
  dat <- list(y = as.vector(sc)[keep], person = rep(seq_len(np), 4)[keep], item = rep(1:4, each = np)[keep], n = np,
    n_item = 4)
  tppcm <- jaba_model({
    a ~ normal(1, 2, dim = c(n_item, 3))
    b ~ normal(0, 3, dim = c(n_item, 3))
    theta ~ normal(0, 1, dim = n) |> grid()
    y ~ partial_credit(theta[person], b[item, ], disc = a[item, ], observed = TRUE)
  })
  expect_match(bugs_lines(dsl_translate(tppcm, dat)$code), "dtppcm", all = FALSE)
  fit <- jaba(tppcm, data = dat, inits = list(a = matrix(1, 4, 3), b = matrix(0, 4, 3)), method = "ml")
  # 同一資料的 BUGS 版（dtppcm 手寫 BUGS）與 TAM：-9419.604 / -9419.605
  expect_equal(as.numeric(logLik(fit)), -9419.604, tolerance = 1e-6)
})

test_that("lkj_corr() fixes factor variances at 1 (HS CFA equals lavaan std.lv)", {
  skip_if_not_installed("lavaan")
  hs <- lavaan::HolzingerSwineford1939
  y_wide <- as.matrix(hs[, paste0("x", 1:9)])
  nh <- nrow(y_wide)
  dat <- list(y = as.vector(y_wide), person = rep(seq_len(nh), 9), ind = rep(1:9, each = nh),
    factor = rep(1:3, each = 3), n = nh, n_ind = 9)
  cfa <- jaba_model({
    nu ~ normal(0, 10, dim = n_ind)
    lambda ~ normal(0, 10, dim = n_ind)
    sigma ~ half_normal(10, dim = n_ind)
    R ~ lkj_corr(1, dim = 3)
    eta ~ multi_normal(c(0, 0, 0), cov = R, dim = n) |> laplace()
    y ~ normal(nu[ind] + lambda[ind] * eta[person, factor[ind]], sigma[ind], observed = TRUE)
  })
  fit <- jaba(cfa, data = dat, inits = list(nu = colMeans(y_wide), sigma = rep(0.7, 9), lambda = rep(0.8, 9)),
    method = "ml")
  # lavaan::cfa(..., meanstructure = TRUE, std.lv = TRUE)
  expect_equal(as.numeric(logLik(fit)), -3737.745, tolerance = 1e-6)
  code <- bugs_lines(dsl_translate(cfa, dat)$code)
  expect_true(all(c("R[1L, 1L] <- 1", "R[2L, 2L] <- 1", "R[3L, 3L] <- 1") %in% code))
  expect_equal(sum(grepl("R_cpc\\[m\\] ~ dbeta", code)), 1)
})

test_that("a random item slope in a CCREM matches glmer (VerbAgg)", {
  skip_if_not_installed("lme4")
  va <- lme4::VerbAgg
  anger <- as.numeric(scale(va$Anger))
  dat <- list(y = as.integer(va$r2 == "Y"), person = as.integer(va$id), item = as.integer(va$item),
    male = as.integer(va$Gender == "M"), anger = anger, n = nlevels(va$id), n_item = nlevels(va$item))
  ccrem <- jaba_model({
    mu ~ normal(0, 5)
    b_anger ~ normal(0, 5)
    b_male ~ normal(0, 5)
    sigma_p ~ half_normal(2)
    s_int ~ half_normal(2)
    s_slope ~ half_normal(2)
    r ~ uniform(-1, 1)
    theta ~ normal(0, sigma_p, dim = n) |> laplace()
    z ~ normal(0, 1, dim = c(n_item, 2)) |> laplace()
    u_int <- s_int * z[item, 1]
    u_slope <- s_slope * (r * z[item, 1] + sqrt(1 - r^2) * z[item, 2])
    y ~ bernoulli(logit = mu + (b_anger + u_slope) * anger + b_male * male + theta[person] + u_int, observed = TRUE)
  })
  fit <- jaba(ccrem, data = dat, inits = list(s_int = 0.5, s_slope = 0.2, sigma_p = 1), method = "ml")
  # glmer(r2 ~ anger_c + Gender + (1 | id) + (1 + anger_c | item), binomial)：-4094.035；
  # SD(item) 1.1310、SD(slope) 0.0679、r -0.398、SD(id) 1.3419
  expect_equal(as.numeric(logLik(fit)), -4094.035, tolerance = 1e-6)
  expect_equal(unname(coef(fit)[c("sigma_p", "s_int", "s_slope", "r")]), c(1.3419, 1.1310, 0.0679, -0.398),
    tolerance = 2e-3)
})
