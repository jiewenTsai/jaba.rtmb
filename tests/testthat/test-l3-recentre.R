# 貝氏外層的內層求積要在每個外層值重新放點（recentre.R）。
# 參考值：每個單位一維的 integrate()，和 jaba 無關。
# HPV（Plummer, 2015）：每國的 phi 後驗很尖，外層 th2 一動，條件眾數就移動好幾個 SD；
# 固定在眾數的格點在 th2 = 34 時 log 後驗錯 130（改之前的行為），重新放點後誤差約 0.01

hpv_data <- function() {
  list(
    Z = c(7, 6, 10, 10, 1, 1, 10, 4, 35, 0, 10, 8, 4),
    N = c(111, 71, 162, 188, 145, 215, 166, 37, 173, 143, 229, 696, 93),
    Y = c(16, 215, 362, 97, 76, 62, 710, 56, 133, 28, 62, 413, 194),
    T = c(26983, 250930, 829348, 157775, 150467, 352445, 553066, 26751, 75815, 150302, 354993, 3683043,
      507218) / 1000,
    n = 13
  )
}

hpv_code <- quote({
  for (i in 1:n) {
    u[i] ~ dlogis(0, 1)
    phi[i] <- ilogit(u[i])
    Z[i] ~ dbin(phi[i], N[i])
    Y[i] ~ dpois(T[i] * exp(th1 + th2 * phi[i]))
  }
  th1 ~ dnorm(0, sd = 100)
  th2 ~ dnorm(0, sd = 100)
})

# log p(Z, Y | th) + log p(th)，每國對 phi 用 integrate()（先找眾數，從眾數兩邊積）
hpv_log_post <- function(dat, th1, th2) {
  ll <- vapply(seq_len(dat$n), \(i) {
    lf <- function(p) dbinom(dat$Z[i], dat$N[i], p, log = TRUE) +
      dpois(dat$Y[i], dat$T[i] * exp(th1 + th2 * p), log = TRUE)
    m <- stats::optimize(\(p) -lf(p), c(1e-9, 1 - 1e-9))$minimum
    top <- lf(m)
    f <- function(p) exp(lf(p) - top)
    top + log(stats::integrate(f, 0, m, rel.tol = 1e-10, subdivisions = 2000)$value +
      stats::integrate(f, m, 1, rel.tol = 1e-10, subdivisions = 2000)$value)
  }, numeric(1))
  sum(ll) + dnorm(th1, 0, 100, log = TRUE) + dnorm(th2, 0, 100, log = TRUE)
}

test_that("the Bayesian outer layer re-centres the inner quadrature at each value (HPV)", {
  dat <- hpv_data()
  mod <- jaba(hpv_code, dat, latent = list(quadrature = "u"), bayes = TRUE)
  fz <- suppressMessages(jaba.rtmb:::freeze_adaptive(mod))
  expect_false(is.null(fz$model$recentred))
  pts <- rbind(c(-2.35, 24), c(-2.35, 30), c(-2.2, 18), c(-2.4, 34))
  ref <- apply(pts, 1, \(p) hpv_log_post(dat, p[1], p[2]))
  rc <- apply(pts, 1, \(p) -fz$model$recentred$fn(p))
  # 剩下的差是 Gauss–Hermite 本身的誤差（10 到 20 點，約 0.01），不是中心的問題
  expect_lt(max(abs(rc - ref)), 0.02)
  # 固定在眾數的格點離眾數遠時錯很多：這正是要修的
  frozen <- apply(pts, 1, \(p) -fz$model$obj$fn(p))
  expect_gt(max(abs(frozen - ref)), 10)
})

test_that("ELGM and MH on HPV match the brute-force posterior", {
  skip_on_cran()
  dat <- hpv_data()
  fit <- suppressMessages(suppressWarnings(jaba(hpv_code, dat, latent = list(quadrature = "u"),
    method = "bayes", k = 9)))
  s <- summary(fit)
  # 參考值：(th1, th2) 二維格點 × 每國 2000 點中點格點（見 notebook 10）：th2 平均 24.275、SD 2.825，
  # th1 平均 -2.357，log p(y) = -157.717
  expect_lt(abs(s$mean[s$par == "th2"] - 24.275), 0.05)
  expect_lt(abs(s$sd[s$par == "th2"] - 2.825), 0.05)
  expect_lt(abs(s$mean[s$par == "th1"] + 2.357), 0.01)
  expect_lt(abs(fit$log_ml + 157.717), 0.05)
  expect_match(paste(utils::capture.output(print(fit)), collapse = "\n"), "re-centred")
})

test_that("Seeds: the re-centred objective equals integrate() over each plate", {
  seeds_code <- quote({
    alpha0 ~ dnorm(0, sd = 10)
    alpha1 ~ dnorm(0, sd = 10)
    alpha2 ~ dnorm(0, sd = 10)
    alpha12 ~ dnorm(0, sd = 10)
    sigma ~ dunif(0, 10)
    for (i in 1:N) {
      b[i] ~ dnorm(0, sd = sigma)
      logit(p[i]) <- alpha0 + alpha1 * x1[i] + alpha2 * x2[i] + alpha12 * x1[i] * x2[i] + b[i]
      r[i] ~ dbin(p[i], n[i])
    }
  })
  seeds <- list(
    r = c(10, 23, 23, 26, 17, 5, 53, 55, 32, 46, 10, 8, 10, 8, 23, 0, 3, 22, 15, 32, 3),
    n = c(39, 62, 81, 51, 39, 6, 74, 72, 51, 79, 13, 16, 30, 28, 45, 4, 12, 41, 30, 51, 7),
    x1 = c(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    x2 = c(0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1),
    N = 21
  )
  mod <- jaba(seeds_code, seeds, bayes = TRUE)
  fz <- suppressMessages(jaba.rtmb:::freeze_adaptive(mod))
  # 外層的順序是 alpha0, alpha1, alpha2, alpha12, sigma（原尺度）；sigma 在右尾
  x <- c(-0.5, 0.1, 1.3, -0.8, 0.65)
  expect_equal(names(fz$start), c("alpha0", "alpha1", "alpha2", "alpha12", "sigma"))
  eta <- x[1] + x[2] * seeds$x1 + x[3] * seeds$x2 + x[4] * seeds$x1 * seeds$x2
  ll <- sum(vapply(seq_len(21), \(i) {
    f <- function(b) dbinom(seeds$r[i], seeds$n[i], plogis(eta[i] + b)) * dnorm(b, 0, x[5])
    log(stats::integrate(f, -Inf, Inf, rel.tol = 1e-10)$value)
  }, numeric(1)))
  ref <- ll + sum(dnorm(x[1:4], 0, 10, log = TRUE)) + dunif(x[5], 0, 10, log = TRUE)
  expect_lt(abs(-fz$model$recentred$fn(x) - ref), 1e-4)
})

test_that("one Newton step from the extrapolated mode matches the exact inner solve; grid points in parallel", {
  dat <- hpv_data()
  mod <- jaba(hpv_code, dat, latent = list(quadrature = "u"), bayes = TRUE)
  fz <- suppressMessages(jaba.rtmb:::freeze_adaptive(mod))
  expect_equal(fz$model$recentred$inner, "newton1")
  q <- fz$model$sr_frozen
  rc_exact <- jaba.rtmb:::recentred_ff(mod, fz$start, q, inner = "exact")
  pts <- rbind(c(-2.35, 24), c(-2.35, 30), c(-2.2, 18), c(-2.4, 34))
  one <- apply(pts, 1, fz$model$recentred$fn)
  exact <- apply(pts, 1, rc_exact$fn)
  # 一步 Newton 的中心不是精確的條件眾數，但適應性求積對中心的小偏差不敏感：實測最多差 1.3e-4（th2 = 18），
  # 比 Gauss–Hermite 本身對 integrate() 的誤差（0.006 到 0.008，見上一個測試）小得多
  expect_lt(max(abs(one - exact)), 1e-3)
  # 這一步真的有走：中心和外推的起點不同（之前 Matrix::solve() 用了 spHess() 帶的舊因式分解，步長約 1e-10）
  e <- environment(fz$model$recentred$fn)
  x <- c(-2.2, 18)
  expect_gt(max(abs(e$newton_one(x)$centre - e$predict_u(x)[e$pos])), 1e-3)
  # 自己的正規化（可平行）和 aghq::normalize_logpost() 相同
  skip_on_os("windows")
  fit1 <- suppressMessages(jaba_elgm(fz$model, start = fz$start, k = 5))
  fit2 <- suppressMessages(jaba_elgm(fz$model, start = fz$start, k = 5, cores = 2))
  expect_equal(fit2$log_ml, fit1$log_ml)
  expect_equal(fit2$summary, fit1$summary)
  ref <- aghq::normalize_logpost(fit1$optresults, k = 5)
  expect_equal(fit1$log_ml, ref$lognormconst, tolerance = 1e-12)
})
