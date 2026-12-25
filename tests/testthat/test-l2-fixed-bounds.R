# fix() 的值在先驗範圍的界限上、範圍外
set.seed(1)
fb <- list(person = rep(1:30, 6), item = rep(1:6, each = 30), N = 30L, J = 6L)
fb$y <- stats::rbinom(180, 1, stats::plogis(stats::rnorm(30)[fb$person] - seq(-1, 1, length.out = 6)[fb$item]))
fb_g <- seq(-8, 8, length.out = 321)
fb_marg <- function(eta) {
  L <- vapply(fb_g, \(t) rowsum(stats::plogis(ifelse(fb$y == 1, 1, -1) * eta(t), log.p = TRUE), fb$person)[, 1] +
    stats::dnorm(t, log = TRUE), numeric(fb$N))
  m <- apply(L, 1, max)
  sum(m + log(rowSums(exp(L - m)))) + fb$N * log(diff(fb_g)[1])
}
fb_rasch <- jaba.ir::jaba_model({
  b ~ normal(0, 2, lower = -0.2, upper = 0.3, dim = J) |> fix(fx)
  theta ~ normal(0, 1, dim = N) |> quadrature()
  y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
})
fb_first <- \(x) c(fb, list(fx = c(x, rep(NA, 5))))

test_that("a value fixed on or inside the range of the prior is kept", {
  for (x in c(-0.2, 0.1, 0.3)) {
    for (how in c("map", "ml")) {
      expect_no_message(f <- jaba(fb_rasch, data = fb_first(x), method = how), message = "moved inside")
      b <- jaba_values(f)$b
      expect_equal(b[1], x)
      expect_equal(as.numeric(logLik(f)), fb_marg(\(t) t - b[fb$item]), tolerance = 1e-5)
    }
  }
})

test_that("a value fixed outside the range of the prior stops with the element, the value and the range", {
  for (how in c("map", "ml")) {
    expect_error(jaba(fb_rasch, data = fb_first(1), method = how), "fix\\(\\).*b\\[1\\].*outside the range|fix\\(\\).*outside the range.*b\\[1\\] = 1")
  }
  m <- jaba.ir::jaba_model({
    a ~ lognormal(0, 0.5, lower = 0.5, upper = 2, dim = J) |> fix(fx)
    d ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item], observed = TRUE)
  })
  expect_error(jaba(m, data = fb_first(3), method = "map"), "a\\[1\\] to 3, outside the range|outside the range.*a\\[1\\] = 3")
  expect_equal(jaba_values(jaba(m, data = fb_first(2), method = "map"))$a[1], 2)
})

test_that("a slope fixed at 0 under a lognormal prior is refused with the reason", {
  m <- jaba.ir::jaba_model({
    a ~ lognormal(0, 0.5, dim = J) |> fix(fx)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[item] * theta[person], observed = TRUE)
  })
  expect_error(jaba(m, data = fb_first(0), method = "map"), "a\\[1\\] to 0.*log scale|outside the range.*a\\[1\\] = 0")
})

test_that("a parameter fixed at 0 where its scale or its distribution does not allow it is named, not the starting values", {
  d <- c(fb, list(g = rep(1:2, 90)))
  d$z <- stats::rnorm(180)
  go <- \(text, how) suppressMessages(jaba(eval(parse(text = paste0("jaba.ir::jaba_model({", text, "})"))), data = d, method = how))
  for (how in c("map", "ml")) {
    expect_error(go("s ~ half_normal(1, dim = 2) |> fix(c(0, NA)); m ~ normal(0, 1); z ~ normal(m, s[g], observed = TRUE)", how),
      "fix\\(\\) holds s\\[1\\] at 0.*standard deviation")
    expect_error(go("s ~ half_normal(1) |> fix(0); m ~ normal(0, 1); u ~ normal(0, s, dim = N) |> quadrature(); z ~ normal(m + u[person], 1, observed = TRUE)", how),
      "fix\\(\\) holds s at 0")
    guess <- "g0 ~ %s |> fix(c(0, NA)); theta ~ normal(0, 1, dim = N) |> quadrature(); y ~ bernoulli(g0[g] + (1 - g0[g]) * plogis(theta[person]), observed = TRUE)"
    expect_error(go(sprintf(guess, "beta(2, 5, dim = 2)"), how), "fix\\(\\) sets g0\\[1\\] to 0.*logit scale.*uniform\\(0, 1\\)")
    # 訊息建議的寫法真的能跑
    expect_equal(jaba_values(suppressWarnings(go(sprintf(guess, "uniform(0, 1, dim = 2)"), how)))$g0[1], 0)
    expect_error(go("a ~ exponential(1, dim = 2) |> fix(c(0, NA)); z ~ normal(a[g], 1, observed = TRUE)", how), "a\\[1\\] to 0.*log scale")
    expect_equal(jaba_values(suppressWarnings(go("a ~ normal(0, 1, lower = 0, dim = 2) |> fix(c(0, NA)); z ~ normal(a[g], 1, observed = TRUE)", how)))$a[1], 0)
  }
})

test_that("the engine checks fixed values too", {
  ir <- jaba(fb_rasch, data = fb_first(0.1), method = "map")$model$ir
  expect_silent(jaba.rtmb:::check_fixed_values(ir, list(b = c(0.3, rep(NA, 5)))))
  expect_error(jaba.rtmb:::check_fixed_values(ir, list(b = c(NA, 1, rep(NA, 4)))), "sets b\\[2\\] to 1, outside the range \\[-0.2, 0.3\\]")
})
