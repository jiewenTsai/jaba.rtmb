# grid(nodes = )：點數不夠或寫錯時
gn_data <- function(n = 30, j = 6) {
  set.seed(1)
  d <- list(person = rep(1:n, j), item = rep(1:j, each = n), N = n, J = j)
  d$y <- stats::rbinom(n * j, 1, stats::plogis(stats::rnorm(n)[d$person] - seq(-1, 1, length.out = j)[d$item]))
  d
}
gn_model <- function(how, eta = "theta[person] - b[item]") {
  eval(parse(text = sprintf(paste("jaba.ir::jaba_model({ b ~ normal(0, 2, dim = J); theta ~ normal(0, 1, dim = N) |> %s;",
    "y ~ bernoulli(logit = %s, observed = TRUE) })"), how, eta)))
}

test_that("nodes that are not two or more increasing numbers stop, and the message says what to write", {
  d <- gn_data()
  go <- \(nodes) suppressMessages(jaba(gn_model(sprintf("grid(nodes = %s)", nodes)), data = d, method = "map"))
  expect_error(go("21"), "length.out = 21", fixed = TRUE)
  for (x in c("0", "c(1, NA)", "c(1, 1)", "c(2, 1)", "c(-Inf, 0, Inf)", "\"a\"")) expect_error(go(x), "increasing numbers", label = x)
  expect_error(jaba_rtmb(\(p) sum(p$a^2) + sum(p$u^2), list(a = 0, u = 0), sr = "u", sr_grid = 21), "increasing numbers")
})

test_that("a rule without points never reaches the compiled code", {
  expect_error(jaba.rtmb:::eng_sr_integrate(list(u = TMB::SR(0)), c(u = 1)), "rule of `u` has no usable points")
  expect_error(jaba.rtmb:::check_rules(list(u = TMB::SR(numeric()))), "no usable points")
})

test_that("grid() with too few nodes for a steep curve warns with the size of the error", {
  d <- gn_data()
  expect_warning(f <- suppressMessages(jaba(gn_model("grid(nodes = seq(-7, 7, 0.7))", "2 * plogis(12 * (theta[person] - 0.6)) - b[item]"),
    data = d, method = "map")), "too coarse for the distribution of `theta`.* too (low|high)")
  g <- seq(-8, 8, length.out = 6401)
  b <- jaba_values(f)$b[d$item]
  L <- vapply(g, \(t) rowsum(stats::plogis(ifelse(d$y == 1, 1, -1) * (2 * stats::plogis(12 * (t - 0.6)) - b), log.p = TRUE),
    d$person)[, 1] + stats::dnorm(t, log = TRUE), numeric(d$N))
  m <- apply(L, 1, max)
  gap <- as.numeric(logLik(f)) - sum(m + log(rowSums(exp(L - m)))) - d$N * log(diff(g)[1])
  msg <- tryCatch(suppressMessages(jaba(gn_model("grid(nodes = seq(-7, 7, 0.7))", "2 * plogis(12 * (theta[person] - 0.6)) - b[item]"),
    data = d, method = "map")), warning = conditionMessage)
  expect_match(msg, sprintf("is %.2g too %s", abs(gap), if (gap > 0) "high" else "low"), fixed = TRUE)
  expect_no_warning(suppressMessages(jaba(gn_model("grid()"), data = d, method = "map")))
})
