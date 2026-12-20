# 論文的作答時間模式（RT-IRT 家族與 HGRM）和二類混合 Rasch，用內嵌語法寫，和凍結的參考值比對
# RT-IRT 家族與 HGRM 的資料和參考值都由 birt 產生（testdata/make_birt_reference.R）；兩維求積較慢，CRAN 上跳過
# birt 用 AGHQ（k = 9 或 21），jaba 用每維 10 點的求積，兩者差在 1e-3 以內

birt_reference <- readRDS(test_path("testdata", "birt_reference.rds"))

rt_list <- function() {
  rt_data <- birt_reference$rt_data
  n <- nrow(rt_data)
  n_item <- 6L
  y <- as.matrix(rt_data[paste0("y", 1:n_item)])
  t <- as.matrix(rt_data[paste0("t", 1:n_item)])
  list(y = as.vector(y), t = as.vector(t), person = rep(seq_len(n), n_item), item = rep(seq_len(n_item), each = n),
    n = n, n_item = n_item)
}

rt_start <- function(dat) {
  t <- matrix(dat$t, dat$n)
  list(xi = colMeans(t), sig = apply(t, 2, sd) * 0.7)
}

expect_birt <- function(fit, which) {
  expect_equal(as.numeric(logLik(fit)), birt_reference$loglik[[which]], tolerance = 1e-6)
}

test_that("van der Linden RT-IRT with correlated ability and speed matches birt", {
  skip_on_cran()
  dat <- rt_list()
  rtirt <- jaba_model({
    lam ~ lognormal(0, 1, dim = n_item)
    d ~ normal(0, 5, dim = n_item)
    xi ~ normal(0, 10, dim = n_item)
    sig ~ half_normal(2, dim = n_item)
    s_speed ~ half_normal(2)
    r ~ uniform(-1, 1)
    z ~ normal(0, 1, dim = c(n, 2)) |> quadrature()
    y ~ bernoulli(logit = d[item] + lam[item] * z[person, 1], observed = TRUE)
    t ~ normal(xi[item] - s_speed * (r * z[person, 1] + sqrt(1 - r^2) * z[person, 2]), sig[item], observed = TRUE)
  })
  fit <- suppressMessages(jaba(rtirt, data = dat, inits = rt_start(dat), method = "ml"))
  expect_birt(fit, "rtirt")
})

test_that("RT-IRT with cross-loadings of time on ability matches birt", {
  skip_on_cran()
  dat <- rt_list()
  cross <- jaba_model({
    lam ~ lognormal(0, 1, dim = n_item)
    d ~ normal(0, 5, dim = n_item)
    xi ~ normal(0, 10, dim = n_item)
    rho ~ normal(0, 1, dim = n_item)
    sig ~ half_normal(2, dim = n_item)
    s_speed ~ half_normal(2)
    ability ~ normal(0, 1, dim = n) |> quadrature()
    speed ~ normal(0, s_speed, dim = n) |> quadrature()
    y ~ bernoulli(logit = d[item] + lam[item] * ability[person], observed = TRUE)
    t ~ normal(xi[item] - speed[person] + rho[item] * ability[person], sig[item], observed = TRUE)
  })
  fit <- suppressMessages(jaba(cross, data = dat, inits = rt_start(dat), method = "ml"))
  expect_birt(fit, "cross")
})

test_that("RT-IRT with the time SD moderated by ability matches birt", {
  skip_on_cran()
  dat <- rt_list()
  scale_mod <- jaba_model({
    lam ~ lognormal(0, 1, dim = n_item)
    d ~ normal(0, 5, dim = n_item)
    xi ~ normal(0, 10, dim = n_item)
    rho ~ normal(0, 1, dim = n_item)
    psi ~ normal(0, 1, dim = n_item)
    sig ~ half_normal(2, dim = n_item)
    s_speed ~ half_normal(2)
    ability ~ normal(0, 1, dim = n) |> quadrature()
    speed ~ normal(0, s_speed, dim = n) |> quadrature()
    y ~ bernoulli(logit = d[item] + lam[item] * ability[person], observed = TRUE)
    t ~ normal(xi[item] - speed[person] + rho[item] * ability[person], sig[item] * exp(psi[item] * ability[person]), observed = TRUE)
  })
  fit <- suppressMessages(jaba(scale_mod, data = dat, inits = rt_start(dat), method = "ml"))
  expect_birt(fit, "scale")
})

test_that("RT-IRT with SHASH time residuals matches birt", {
  skip_on_cran()
  dat <- rt_list()
  shash_mod <- jaba_model({
    lam ~ lognormal(0, 1, dim = n_item)
    d ~ normal(0, 5, dim = n_item)
    xi ~ normal(0, 10, dim = n_item)
    sig ~ half_normal(2, dim = n_item)
    skew ~ normal(0, 2, dim = n_item)
    tail ~ lognormal(0, 1, dim = n_item)
    s_speed ~ half_normal(2)
    r ~ uniform(-1, 1)
    z ~ normal(0, 1, dim = c(n, 2)) |> quadrature()
    y ~ bernoulli(logit = d[item] + lam[item] * z[person, 1], observed = TRUE)
    t ~ shash(xi[item] - s_speed * (r * z[person, 1] + sqrt(1 - r^2) * z[person, 2]), sig[item], skew[item],
      tail[item], observed = TRUE)
  })
  fit <- suppressMessages(jaba(shash_mod, data = dat, inits = rt_start(dat), method = "ml"))
  expect_birt(fit, "shash")
})

test_that("RT-IRT with times right-censored at a time limit matches birt", {
  skip_on_cran()
  dat <- c(rt_list(), list(limit = birt_reference$limits))
  cens <- jaba_model({
    lam ~ lognormal(0, 1, dim = n_item)
    d ~ normal(0, 5, dim = n_item)
    xi ~ normal(0, 10, dim = n_item)
    sig ~ half_normal(2, dim = n_item)
    s_speed ~ half_normal(2)
    r ~ uniform(-1, 1)
    z ~ normal(0, 1, dim = c(n, 2)) |> quadrature()
    y ~ bernoulli(logit = d[item] + lam[item] * z[person, 1], observed = TRUE)
    t ~ normal(xi[item] - s_speed * (r * z[person, 1] + sqrt(1 - r^2) * z[person, 2]), sig[item], observed = TRUE) |>
      censor(upper = limit[item])
  })
  fit <- suppressMessages(jaba(cens, data = dat, inits = rt_start(dat), method = "ml"))
  expect_birt(fit, "censor")
})

test_that("HGRM with discrimination, DIF and latent mean and SD moderated by log time matches birt", {
  hgrm_data <- birt_reference$hgrm_data
  n <- nrow(hgrm_data)
  y <- as.matrix(hgrm_data[paste0("y", 1:8)])
  # 第 1 題只有 3 個類別：第 3 個切點固定在 30
  y[, 1] <- match(y[, 1], sort(unique(y[, 1])))
  b_fix <- matrix(NA, 8, 3)
  b_fix[1, 3] <- 30
  dat <- list(y = as.vector(y), person = rep(seq_len(n), 8), item = rep(1:8, each = n), logT = hgrm_data$logT,
    n = n, n_item = 8, dif = c(1, 1, rep(0, 6)), b_fix = b_fix)
  # 照 birt 的參數化：第 1 題的第 3 個切點固定在 30（等於沒有這個切點），birt 也沒有順序拘束。
  # ordered() 不能只固定一個元素，所以這個對照關掉 strict（jaba.ir 0.2.0 起預設開）
  op <- options(jaba.ir.strict = FALSE)
  on.exit(options(op), add = TRUE)
  hgrm <- jaba_model({
    lam ~ lognormal(0, 1, dim = n_item)
    b ~ normal(0, 5, dim = c(n_item, 3)) |> fix(b_fix)
    beta_i ~ normal(0, 2, dim = n_item)
    pa ~ normal(0, 1)
    beta ~ normal(0, 2)
    psi ~ normal(0, 1)
    SA ~ normal(beta * logT, exp(psi * logT), dim = n) |> quadrature()
    a_ij <- lam[item] * exp(pa * logT[person])
    y ~ ordered_logistic(a_ij * (SA[person] - dif[item] * beta_i[item] * logT[person]), a_ij * b[item, ], observed = TRUE)
  })
  b_start <- matrix(c(-1, 0, 1), 8, 3, byrow = TRUE)
  b_start[1, 3] <- 30
  fit <- jaba(hgrm, data = dat, inits = list(b = b_start), method = "ml")
  expect_birt(fit, "hgrm")
  expect_true(all(c("log(lam[1])", "pa", "beta", "psi") %in% names(coef(fit))))
  expect_false("b[1, 3]" %in% names(coef(fit)))
})

test_that("two-class mixture Rasch with enumerate() and quadrature() matches Gauss-Hermite", {
  set.seed(20261205)
  n <- 1000
  n_item <- 10
  cls_true <- rbinom(n, 1, 0.35) + 1
  b_true <- cbind(seq(-1.5, 1.5, length.out = n_item), rev(seq(-1.5, 1.5, length.out = n_item)))
  theta_true <- rnorm(n)
  y <- t(sapply(seq_len(n), \(i) rbinom(n_item, 1, plogis(theta_true[i] - b_true[, cls_true[i]]))))
  dat <- list(y = as.vector(y), person = rep(seq_len(n), n_item), item = rep(seq_len(n_item), each = n), n = n,
    n_item = n_item, n_class = 2)
  mix <- jaba_model({
    w ~ dirichlet(rep(1, n_class))
    b ~ normal(0, 5, dim = c(n_item, n_class))
    s ~ half_normal(3, dim = n_class)
    cls ~ categorical(w, dim = n) |> enumerate()
    z ~ normal(0, 1, dim = n) |> quadrature()
    y ~ bernoulli(logit = s[cls[person]] * z[person] - b[item, cls[person]], observed = TRUE)
  })
  fit <- jaba(mix, data = dat, inits = list(b = b_true, w = c(0.6, 0.4), s = c(1, 1)), method = "ml")
  # 參考：每類 81 點 Gauss-Hermite，optim（BFGS，reltol 1e-12）最大化同一個邊際概似；SD 1.106、1.026，第 1 類權重 0.690
  expect_equal(as.numeric(logLik(fit)), -6331.492, tolerance = 1e-6)
  s_hat <- unname(coef(fit)[c("s[1]", "s[2]")])
  expect_equal(s_hat, c(1.106, 1.026), tolerance = 2e-3)
})
