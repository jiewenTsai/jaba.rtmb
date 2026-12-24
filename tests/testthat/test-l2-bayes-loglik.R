# 有先驗的配適：logLik()、AIC()、BIC() 用眾數上不含先驗的對數概似
qt_ <- function(x) suppressWarnings(suppressMessages(x))

test_that("random intercept model: logLik at the mode is the exact normal log-likelihood", {
  set.seed(1)
  g <- rep(1:20, each = 8)
  d <- list(y = 1 + rnorm(20)[g] + rnorm(160), g = g, G = 20)
  code <- jaba.ir::jaba_model({
    mu ~ normal(0, 2)
    tau ~ half_normal(1)
    s ~ half_normal(1)
    u ~ normal(0, tau, dim = G) |> laplace()
    y ~ normal(mu + u[g], s, observed = TRUE)
  })
  exact <- function(v) {
    V <- diag(v$s^2, 160) + v$tau^2 * outer(g, g, "==")
    r <- d$y - v$mu
    -0.5 * (160 * log(2 * pi) + as.numeric(determinant(V)$modulus) + sum(r * solve(V, r)))
  }
  f <- qt_(jaba(code, d, method = "map"))
  ll <- logLik(f)
  expect_equal(as.numeric(ll), exact(jaba_values(f)), tolerance = 1e-8)
  expect_equal(attr(ll, "df"), 3L)
  expect_equal(attr(ll, "nobs"), 20L)
  ml <- qt_(jaba(code, d, method = "ml"))
  expect_lt(as.numeric(ll), as.numeric(logLik(ml)))
  expect_equal(AIC(f), -2 * as.numeric(ll) + 6)
  expect_equal(BIC(f), -2 * as.numeric(ll) + 3 * log(20))
  # ELGM 與 MCMC 的結果：同一個模型的眾數，所以和 map 相同
  b <- qt_(jaba(code, d, method = "bayes"))
  expect_equal(AIC(b), AIC(f), tolerance = 1e-6)
  mc <- qt_(jaba_mcmc(jaba(code, d), iter = 400, warmup = 200, chains = 1, seed = 1))
  expect_equal(BIC(mc), BIC(f), tolerance = 1e-6)
  expect_equal(nobs(b), 20L)
  # 概似比檢定與卡方不適用於有先驗的配適
  expect_error(anova(f, f), "priors")
  fi <- jaba_fit_indices(f)
  expect_equal(fi[["AIC"]], AIC(f))
  expect_error(jaba_fit_indices(f, y = matrix(d$y, 20, byrow = TRUE)), "priors")
})

test_that("2PL by adaptive quadrature: logLik at the mode agrees with direct integration", {
  set.seed(3)
  n <- 150
  a <- c(1, 1.4, .8, 1.1, 1.6)
  b <- c(-1, -.4, 0, .5, 1)
  th <- rnorm(n)
  y <- sapply(1:5, \(j) rbinom(n, 1, plogis(a[j] * (th - b[j]))))
  d <- list(y = as.vector(y), person = rep(1:n, 5), item = rep(1:5, each = n), N = n, J = 5)
  code <- jaba.ir::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 1, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
  })
  f <- qt_(jaba(code, d, method = "map"))
  v <- jaba_values(f)
  t <- seq(-8, 8, length.out = 2001)
  p <- sapply(1:5, \(j) plogis(v$a[j] * (t - v$b[j])))
  lt <- y %*% t(log(p)) + (1 - y) %*% t(log1p(-p))
  exact <- sum(log(exp(lt) %*% (dnorm(t) * diff(t)[1])))
  expect_equal(as.numeric(logLik(f)), exact, tolerance = 1e-5)
})
