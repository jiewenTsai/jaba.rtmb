# max()、min()、pmax()、pmin()、abs()：連續、只有折角。對照值是手寫的細格點積分
bd_lse <- \(L, step) {
  m <- apply(L, 1, max)
  sum(m + log(rowSums(exp(L - m)))) + nrow(L) * log(step)
}
bd_model <- \(text) eval(parse(text = paste0("jaba.ir::jaba_model({", text, "})")), globalenv())

bd_irt <- function(seed = 1, n = 30, j = 6) {
  set.seed(seed)
  d <- list(person = rep(1:n, j), item = rep(1:j, each = n), N = n, J = j)
  d$y <- stats::rbinom(n * j, 1, stats::plogis(stats::rnorm(n)[d$person] - seq(-1, 1, length.out = j)[d$item]))
  d
}
bd_irt_ll <- function(d, eta, g = seq(-8, 8, length.out = 3201)) {
  bd_lse(vapply(g, \(t) rowsum(stats::plogis(ifelse(d$y == 1, 1, -1) * eta(t), log.p = TRUE), d$person)[, 1] +
    stats::dnorm(t, log = TRUE), numeric(d$N)), diff(g)[1])
}

test_that("max(), min(), pmax(), pmin() and abs() of unknowns are recorded as functions, not as one branch", {
  fun <- jaba.rtmb:::vec_fun
  at <- list(c(3, 1), c(1, 3), c(-1, -3), c(-3, -1))
  forms <- list(\(x) fun$max(x[1] - x[2], 0), \(x) fun$max(0, x[1] - x[2]), \(x) fun$min(x[1], x[2], 0.5), \(x) fun$max(x),
    \(x) fun$pmax(x, c(0, 2)), \(x) fun$pmax(0, x), \(x) fun$pmin(x, x[2]), \(x) abs(x[1] - x[2]))
  for (f in forms) {
    tape <- RTMB::MakeTape(f, c(1, 2))
    for (x in at) {
      expect_equal(tape(x), f(x))
      expect_equal(unname(tape$jacobian(x)), unname(numDeriv::jacobian(f, x)), tolerance = 1e-6)
    }
  }
})

test_that("change-point models with max(x - k, 0) are fitted, from different starting values", {
  set.seed(3)
  n <- 200L
  p <- rep(1:n, 8)
  th <- stats::rnorm(n)
  d <- list(person = p, N = n, x = stats::runif(n * 8, 0, 4))
  d$cc <- stats::rpois(n * 8, exp(0.2 + 0.6 * pmax(d$x - 2, 0) + 0.3 * th[p]))
  d$z <- stats::rnorm(n * 8, 0.2 + 0.6 * pmax(d$x - 2, 0) + 0.3 * th[p], 0.5)
  g <- seq(-7, 7, length.out = 281)
  hand <- \(row) bd_lse(vapply(g, \(t) rowsum(row(t), p)[, 1] + stats::dnorm(t, log = TRUE), numeric(n)), diff(g)[1])
  prior <- "b ~ normal(0, 2); w ~ normal(0, 1); k ~ normal(2, 0.5); s ~ lognormal(-1, 0.5); theta ~ normal(0, 1, dim = N) |> quadrature();"
  eta <- \(v, t) v$b + v$w * pmax(d$x - v$k, 0) + v$s * t
  pois <- \(v) hand(\(t) stats::dpois(d$cc, exp(eta(v, t)), log = TRUE))
  norm <- \(v) hand(\(t) stats::dnorm(d$z, eta(v, t), 0.5, log = TRUE))
  runs <- list(list("cc ~ poisson(log = b + w * max(x - k, 0) + s * theta[person], observed = TRUE)", list(), pois),
    list("cc ~ poisson(log = b + w * pmax(0, x - k) + s * theta[person], observed = TRUE)", list(k = 3.5, w = 0.3), pois),
    list("z ~ normal(b + w * max(x - k, 0) + s * theta[person], 0.5, observed = TRUE)", list(k = 0.5, w = 0.3), norm))
  ll <- vapply(runs, \(r) {
    f <- suppressMessages(jaba(bd_model(paste0(prior, r[[1]])), data = d, method = "map", inits = r[[2]]))
    expect_equal(as.numeric(logLik(f)), r[[3]](jaba_values(f)), tolerance = 1e-6)
    as.numeric(logLik(f))
  }, 0)
  expect_equal(ll[2], ll[1], tolerance = 1e-7)
})

test_that("a bend that reads only parameters changes nothing in the integral", {
  d <- bd_irt()
  m <- bd_model(paste("b ~ normal(0, 2, dim = J); h ~ normal(0, 1); theta ~ normal(0, 1, dim = N) |> quadrature();",
    "y ~ bernoulli(logit = theta[person] - max(b[item], h), observed = TRUE)"))
  expect_no_warning(f <- suppressMessages(jaba(m, data = d, method = "map")))
  v <- jaba_values(f)
  expect_equal(as.numeric(logLik(f)), bd_irt_ll(d, \(t) t - pmax(v$b[d$item], v$h)), tolerance = 1e-6)
  expect_null(f$model$wide_grid)
  # b[1] = b[2] = h 剛好在折角上：Hessian 看不到，不給 SE；其他題照常
  expect_warning(s <- withCallingHandlers(summary(f), warning = \(w) if (!grepl("bend", conditionMessage(w))) invokeRestart("muffleWarning")),
    "no standard errors for b\\[1\\], b\\[2\\], h")
  expect_equal(is.na(s$se), c(TRUE, TRUE, FALSE, FALSE, FALSE, FALSE, TRUE))
})

test_that("a bend in the latent variable is right under quadrature(), also inside an own function", {
  d <- bd_irt()
  assign("bd_floor", \(x, low) pmax(x, low), envir = globalenv())
  withr::defer(rm("bd_floor", envir = globalenv()))
  runs <- list(list("min(theta[person], b[item])", \(t, b) pmin(t, b)), list("max(theta[person] - b[item], -1)", \(t, b) pmax(t - b, -1)),
    list("pmin(b[item], theta[person])", \(t, b) pmin(t, b)), list("bd_floor(theta[person] - b[item], -1)", \(t, b) pmax(t - b, -1)))
  for (r in runs) {
    m <- bd_model(sprintf(paste("b ~ normal(0, 2, dim = J); theta ~ normal(0, 1, dim = N) |> quadrature();",
      "y ~ bernoulli(logit = %s, observed = TRUE)"), r[[1]]))
    f <- suppressWarnings(suppressMessages(jaba(m, data = d, method = "map")))
    b <- jaba_values(f)$b[d$item]
    expect_lt(abs(as.numeric(logLik(f)) - bd_irt_ll(d, \(t) r[[2]](t, b))), 0.02)
  }
})

test_that("a bend in a latent variable that cannot be compared with a fine grid gives a warning", {
  set.seed(2)
  d <- list(person = rep(1:20, 10), item = rep(1:10, each = 20), N = 20L, J = 10L)
  d$y <- stats::rnorm(200, pmax(stats::rnorm(20)[d$person], 0) + stats::rnorm(10)[d$item], 0.5)
  m <- bd_model(paste("mu ~ normal(0, 2); s ~ lognormal(0, 1); theta ~ normal(0, 1, dim = N) |> laplace();",
    "u ~ normal(0, 1, dim = J) |> laplace(); y ~ normal(mu + max(theta[person], 0) + u[item], s, observed = TRUE)"))
  expect_warning(suppressMessages(jaba(m, data = d, method = "map")), "max\\(\\), min\\(\\) or abs\\(\\) of `theta`")
})
