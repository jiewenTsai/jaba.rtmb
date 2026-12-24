# 對抗審查找到的問題：nobs()／BIC() 的樣本數、尺度很大的資料、分類模型的 MAP、離散參數、MH-RM
qt_ <- function(x) suppressWarnings(suppressMessages(x))

test_that("nobs counts persons when shared effects connect all data, and only units with data", {
  set.seed(2)
  n <- 60
  th <- rnorm(n)
  b <- rnorm(5)
  d <- list(person = rep(1:n, 5), item = rep(1:5, each = n), N = n, J = 5)
  d$y <- rbinom(5 * n, 1, plogis(th[d$person] - b[d$item]))
  code <- jaba.ir::jaba_model({
    mb ~ normal(0, 1)
    sb ~ half_normal(1)
    b ~ normal(mb, sb, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  f <- qt_(jaba(code, d, method = "map"))
  expect_equal(nobs(f), n)
  expect_equal(BIC(f), -2 * as.numeric(logLik(f)) + 2 * log(n))

  # 沒有資料的組不算；結果和不列出那些組相同
  d2 <- list(y = rnorm(60) + rnorm(12)[rep(1:12, each = 5)], g = rep(1:12, each = 5))
  code2 <- jaba.ir::jaba_model({
    mu ~ normal(0, 2)
    tau ~ half_normal(1)
    s ~ half_normal(1)
    u ~ normal(0, tau, dim = G) |> laplace()
    y ~ normal(mu + u[g], s, observed = TRUE)
  })
  f1 <- qt_(jaba(code2, c(d2, G = 12), method = "map"))
  f2 <- qt_(jaba(code2, c(d2, G = 30), method = "map"))
  expect_equal(nobs(f1), 12L)
  expect_equal(nobs(f2), 12L)
  expect_equal(BIC(f1), BIC(f2), tolerance = 1e-6)
})

test_that("nobs: ridge weights, a missing covariate and censoring", {
  set.seed(3)
  X <- matrix(rnorm(160), 40)
  d <- list(X = X, y = as.numeric(X %*% c(.5, 0, 1, 0) + rnorm(40)), P = 4)
  ridge <- jaba.ir::jaba_model({
    a ~ normal(0, 2)
    tau ~ half_normal(1)
    s ~ half_normal(1)
    beta ~ normal(0, tau, dim = P) |> laplace()
    y ~ normal(a + X %*% beta, s, observed = TRUE)
  })
  expect_equal(nobs(qt_(jaba(ridge, d, method = "map"))), 40L)

  x <- rnorm(50)
  dm <- list(x = x, y = x + rnorm(50))
  dm$x[1] <- NA
  miss <- jaba.ir::jaba_model({
    mx ~ normal(0, 1)
    b ~ normal(0, 1)
    s ~ half_normal(1)
    x ~ normal(mx, 1, observed = TRUE)
    y ~ normal(b * x, s, observed = TRUE)
  })
  expect_equal(nobs(qt_(jaba(miss, dm, method = "map"))), 99L)

  yc <- rnorm(50, 1)
  yc[yc > 1.5] <- NA
  cens <- jaba.ir::jaba_model({
    mu ~ normal(0, 1)
    s ~ half_normal(1)
    y ~ normal(mu, s, observed = TRUE) |> censor(upper = 1.5)
  })
  dc <- list(y = ifelse(is.na(yc), 1.5, yc))
  expect_equal(nobs(qt_(jaba(cens, dc, method = "map"))), 50L)
})

test_that("outcomes on a large raw scale: map and bayes reach the mode", {
  set.seed(1)
  sc <- 1e6
  g <- rep(1:20, each = 5)
  d <- list(y = sc * (5 + .8 * rnorm(20)[g] + rnorm(100)), g = g, G = 20, m0 = 5 * sc, s0 = 2 * sc)
  code <- jaba.ir::jaba_model({
    mu ~ normal(m0, s0)
    tau ~ half_normal(s0)
    sigma ~ half_normal(s0)
    u ~ normal(0, tau, dim = G) |> laplace()
    y ~ normal(mu + u[g], sigma, observed = TRUE)
  })
  nlp <- function(p) {
    V <- diag((exp(p[3]) * sc)^2, 100) + (exp(p[2]) * sc)^2 * outer(g, g, "==")
    r <- d$y - p[1] * sc
    0.5 * (100 * log(2 * pi) + determinant(V)$modulus[1] + sum(r * solve(V, r))) -
      dnorm(p[1] * sc, d$m0, d$s0, log = TRUE) - sum(log(2) + dnorm(exp(p[2:3]) * sc, 0, d$s0, log = TRUE))
  }
  best <- optim(c(5, 0, 0), nlp, method = "BFGS", control = list(reltol = 1e-15))$value
  f <- qt_(jaba(code, d, method = "map"))
  expect_equal(f$nll, best, tolerance = 1e-7)
  expect_equal(AIC(qt_(jaba(code, d, method = "bayes"))), AIC(f), tolerance = 1e-6)
})

test_that("latent classes: map leaves the one-class saddle, and the counts follow logLik()", {
  set.seed(4)
  n <- 200
  z <- rbinom(n, 1, .5) + 1
  y <- matrix(rbinom(n * 6, 1, c(.2, .85)[z]), n)
  d <- list(y = as.vector(y), person = rep(1:n, 6), item = rep(1:6, each = n), N = n, J = 6)
  code <- jaba.ir::jaba_model({
    w ~ dirichlet(c(2, 2))
    p ~ beta(2, 2, dim = c(2, J))
    z ~ categorical(w, dim = N) |> enumerate()
    y ~ bernoulli(p[z[person], item], observed = TRUE)
  })
  f <- qt_(jaba(code, d, method = "map"))
  ml <- qt_(jaba(code, d, method = "ml"))
  expect_lt(AIC(f) - AIC(ml), 2)
  # 貝氏結果沒有 $par：參數個數要從 logLik() 拿
  b <- qt_(jaba(code, d, method = "bayes"))
  fi <- jaba_fit_indices(b)
  expect_equal(fi[["npar"]], 13)
  expect_equal(fi[["AIC"]], AIC(b), tolerance = 1e-6)
  expect_error(jaba_blrt(f, f, identity, identity, B = 2), "priors")
})

test_that("discrete parameters have no single likelihood", {
  set.seed(5)
  d <- list(y = c(rnorm(12), rnorm(8, 3)), tt = 1:20, pi1 = rep(1 / 20, 20), n = 20)
  code <- jaba.ir::jaba_model({
    cp ~ categorical(pi1, observed = TRUE)
    m1 ~ normal(0, 3)
    m2 ~ normal(0, 3)
    s ~ half_normal(2)
    y ~ normal(m1 + (m2 - m1) * step(tt - cp), s, observed = TRUE)
  })
  g <- qt_(jaba_mcmc(jaba(code, c(d, cp = 10)), gibbs = list(cp = 8:16), iter = 300, warmup = 100, chains = 1, seed = 1))
  expect_error(logLik(g), "discrete parameters")
  expect_error(AIC(g), "discrete parameters")
})

test_that("jaba_mhrm on a model with priors: logLik without the priors", {
  set.seed(6)
  g <- rep(1:20, each = 5)
  d <- list(y = 1 + rnorm(20)[g] + rnorm(100), g = g, G = 20)
  code <- jaba.ir::jaba_model({
    mu ~ normal(0, 2)
    tau ~ half_normal(1)
    s ~ half_normal(1)
    u ~ normal(0, tau, dim = G) |> laplace()
    y ~ normal(mu + u[g], s, observed = TRUE)
  })
  m <- qt_(jaba(code, d))
  set.seed(1)
  h <- qt_(jaba_mhrm(m, mll_draws = 2000))
  v <- jaba_values(h)
  V <- diag(v$s^2, 100) + v$tau^2 * outer(g, g, "==")
  r <- d$y - v$mu
  exact <- -0.5 * (100 * log(2 * pi) + determinant(V)$modulus[1] + sum(r * solve(V, r)))
  expect_equal(as.numeric(logLik(h)), exact, tolerance = 2e-3)
  expect_equal(h$AIC, 6 - 2 * exact, tolerance = 2e-3)
})
