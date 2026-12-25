# laplace()：每人資料少時積分不準，要說差多少
lc_n <- 30L
set.seed(1)
lc <- list(person = rep(1:lc_n, 6), item = rep(1:6, each = lc_n), N = lc_n, J = 6L)
lc$y <- stats::rbinom(lc_n * 6, 1, stats::plogis(stats::rnorm(lc_n)[lc$person] - seq(-1, 1, length.out = 6)[lc$item]))
lc_model <- \(eta) eval(parse(text = sprintf(paste("jaba.ir::jaba_model({ b ~ normal(0, 1, dim = J);",
  "theta ~ normal(0, 1, dim = N) |> laplace(); y ~ bernoulli(logit = %s, observed = TRUE) })"), eta)))

test_that("laplace() with little data per person warns with the size of the error", {
  for (how in c("map", "ml", "bayes")) {
    w <- character()
    f <- withCallingHandlers(suppressMessages(jaba(lc_model("theta[person] - b[item]"), data = lc, method = how)),
      warning = \(e) {
        w <<- c(w, conditionMessage(e))
        invokeRestart("muffleWarning")
      })
    w <- grep("Laplace approximation is not accurate", w, value = TRUE)
    expect_length(w, 1)
    expect_match(w, "quadrature() for `theta`", fixed = TRUE)
    if (how != "map") next
    g <- seq(-8, 8, length.out = 321)
    b <- jaba_values(f)$b
    L <- vapply(g, \(t) rowsum(stats::plogis(ifelse(lc$y == 1, 1, -1) * (t - b[lc$item]), log.p = TRUE), lc$person)[, 1] +
      stats::dnorm(t, log = TRUE), numeric(lc_n))
    gap <- as.numeric(logLik(f)) - sum(log(rowSums(exp(L)) * diff(g)[1]))
    expect_match(w, sprintf("%.2g too %s", abs(gap), if (gap > 0) "high" else "low"))
  }
})

test_that("laplace() on a normal outcome is exact and gives no warning", {
  set.seed(2)
  d <- list(g = rep(1:20, each = 3), G = 20L, y = rnorm(60) + rep(rnorm(20), each = 3))
  m <- jaba.ir::jaba_model({
    mu ~ normal(0, 5)
    tau ~ half_normal(1)
    s ~ half_normal(1)
    u ~ normal(0, tau, dim = G) |> laplace()
    y ~ normal(mu + u[g], s, observed = TRUE)
  })
  expect_no_warning(jaba(m, data = d, method = "map"))
})

test_that("laplace() on a curve with a bend or two peaks says so and names quadrature()", {
  for (eta in c("sqrt(theta[person]^2) - b[item]", "theta[person]^2 - b[item]")) {
    expect_error(suppressWarnings(jaba(lc_model(eta), data = lc, method = "map")),
      "one smooth peak for `theta`.*\\|> quadrature\\(\\) for `theta`")
  }
})

test_that("laplace() together with classes is refused in the words of the model", {
  m <- jaba.ir::jaba_model({
    w ~ dirichlet(al)
    z ~ categorical(w, dim = N) |> enumerate()
    m ~ normal(0, 1, dim = 2)
    b ~ normal(0, 1, dim = J)
    theta ~ normal(0, 1, dim = N) |> laplace()
    y ~ bernoulli(logit = theta[person] + m[z[person]] - b[item], observed = TRUE)
  })
  e <- tryCatch(jaba(m, data = c(lc, list(al = c(2, 2))), method = "map"), error = conditionMessage)
  expect_match(e, "|> quadrature()", fixed = TRUE)
  expect_no_match(e, "`sr`|`random`")
})
