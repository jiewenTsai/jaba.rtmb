# 對抗審查（2026-12-03）找到的靜默錯誤，各一個回歸測試

test_that("a sum over two ranges of one array is the full sum, not the diagonal", {
  code <- quote({
    for (r in 1:2) {
      for (c in 1:2) {
        W[r, c] ~ dnorm(0, sd = 10)
      }
    }
    tot <- sum(W[1:2, 1:2])
    for (i in 1:N) {
      y[i] ~ dnorm(tot, sd = 1)
    }
  })
  y <- c(9.5, 10.2, 10.8)
  md <- jaba(code, data = list(y = y), constants = list(N = 3), inits = list(W = matrix(0, 2, 2)), fixed = "W")
  expect_equal(-md$obj$fn(1:4), sum(dnorm(y, 10, 1, log = TRUE)), tolerance = 1e-10)
})

test_that("the Gibbs prior of a discrete parameter is added (non-uniform dcat)", {
  code <- quote({
    for (t in 1:N) {
      y[t] ~ dnorm(m1 + (m2 - m1) * step(t - cp - 0.5), sd = 1)
    }
    cp ~ dcat(pi[1:K])
  })
  pi1 <- c(0.9, rep(0.1 / 4, 4))
  md <- jaba(code, data = list(y = rnorm(5), cp = 3), constants = list(N = 5, K = 5, pi = pi1),
    inits = list(m1 = 0, m2 = 0), fixed = c("m1", "m2"))
  expect_equal(jaba.rtmb:::gibbs_log_prior(md$ir, "cp"), log(pi1[3]), tolerance = 1e-12)
})

test_that("marginalize sums only the missing classes and refuses a fully observed variable", {
  code <- quote({
    for (i in 1:N) {
      z[i] ~ dcat(p[1:2])
      y[i] ~ dnorm(m[z[i]], sd = 1)
    }
  })
  y <- c(-0.8, 0.3, 1.2, -0.1)
  z <- c(1, NA, 2, NA)
  md <- jaba(code, data = list(y = y, z = z), constants = list(N = 4, p = c(0.3, 0.7)),
    inits = list(m = c(-1, 1)), fixed = "m", marginalize = "z")
  # 觀測到的人只用自己的類別；缺失的人對兩類加總
  m_val <- c(-1, 1)
  lik <- c(0.3 * dnorm(y[1], m_val[1]), 0.3 * dnorm(y[2], m_val[1]) + 0.7 * dnorm(y[2], m_val[2]),
    0.7 * dnorm(y[3], m_val[2]), 0.3 * dnorm(y[4], m_val[1]) + 0.7 * dnorm(y[4], m_val[2]))
  expect_equal(md$obj$fn(md$obj$par), -sum(log(lik)), tolerance = 1e-10)
  expect_error(jaba(code, data = list(y = y, z = c(1, 2, 2, 1)), constants = list(N = 4, p = c(0.3, 0.7)),
    inits = list(m = c(-1, 1)), fixed = "m", marginalize = "z"), "fully observed")
})

test_that("a random effect reaching a marginalized block through a deterministic node is refused", {
  code <- quote({
    for (i in 1:N) {
      z[i] ~ dcat(p[1:2])
      u[i] ~ dnorm(0, sd = 1)
      base[i] <- tau * u[i]
      for (t in 1:2) {
        y[i, t] ~ dnorm(m[z[i]] + base[i], sd = 1)
      }
    }
  })
  expect_error(jaba(code, data = list(y = matrix(rnorm(8), 4)), constants = list(N = 4, p = c(0.5, 0.5)),
    inits = list(m = c(-1, 1), tau = 1), fixed = c("m", "tau"), random = "u", marginalize = "z"),
    "Laplace approximation can be badly wrong")
})

test_that("dunif data with an estimated bound is refused", {
  code <- quote({
    for (i in 1:N) {
      y[i] ~ dunif(0, b)
    }
  })
  expect_error(jaba(code, data = list(y = c(1, 2, 3)), constants = list(N = 3), inits = list(b = 5), fixed = "b"),
    "dunif\\(\\) bounds that depend on unknowns")
})

test_that("map: labels name the free elements and bounds follow them", {
  code <- quote({
    for (i in 1:N) {
      y[i] ~ dnorm(mu[g[i]], sd = s[g[i]])
    }
    for (k in 1:3) {
      mu[k] ~ dnorm(0, sd = 10)
      s[k] ~ dgamma(1, 1)
    }
  })
  gg <- rep(1:3, 4)
  md <- jaba(code, data = list(y = rnorm(12, c(0, 5, 10)[gg])), constants = list(N = 12, g = gg),
    inits = list(mu = c(0, 5, 10), s = c(1, 1, 1)), fixed = c("mu", "s"),
    map = list(mu = factor(c(NA, 1, 2)), s = factor(c(1, 1, 1))))
  expect_equal(jaba.rtmb:::outer_labels(md), c("mu[2]", "mu[3]", "s[1]"))
  expect_equal(md$lower, c(-Inf, -Inf, 1e-8))
})

test_that("T() divides by F(U) - F(L), for data and for a half-t prior", {
  y <- c(0.2, 1.4, 0.7, 2.1)
  txt <- "model { for (i in 1:N) { y[i] ~ dnorm(mu, sd = 1) T(0, ) }
    mu ~ dnorm(0, sd = 10) }"
  md <- jaba(txt, data = list(y = y), constants = list(N = 4), inits = list(mu = 0), fixed = "mu")
  ref <- sum(dnorm(y, 0.3, 1, log = TRUE) - pnorm(0, 0.3, 1, lower.tail = FALSE, log.p = TRUE))
  expect_equal(-md$obj$fn(0.3), ref, tolerance = 1e-10)
  txt2 <- "model { for (i in 1:N) { y[i] ~ dnorm(mu, sd = s) }
    mu ~ dnorm(0, sd = 10)
    s ~ dt(0, 1, 3) T(0, ) }"
  md2 <- jaba(txt2, data = list(y = y), constants = list(N = 4), inits = list(mu = 0, s = 1),
    fixed = c("mu", "s"), bayes = TRUE)
  ref2 <- sum(dnorm(y, 0.3, 1, log = TRUE)) + dnorm(0.3, 0, 10, log = TRUE) + dt(1, 3, log = TRUE) + log(2)
  expect_equal(-md2$obj$fn(c(0.3, 1)), ref2, tolerance = 1e-10)
  expect_equal(md2$lower[2], 1e-8)
})

test_that("missing data: scalar responses are skipped, other NA patterns stop with a message", {
  code <- quote({
    for (i in 1:N) {
      y[i] ~ dnorm(b0 + b1 * x[i], sd = 1)
    }
  })
  x <- c(-1, 0, 1, 2)
  y <- c(0.1, NA, 1.2, 2.3)
  md <- jaba(code, data = list(y = y), constants = list(N = 4, x = x), inits = list(b0 = 0, b1 = 0),
    fixed = c("b0", "b1"))
  expect_equal(-md$obj$fn(c(0.5, 0.8)), sum(dnorm(y, 0.5 + 0.8 * x, 1, log = TRUE), na.rm = TRUE), tolerance = 1e-10)
  expect_error(jaba(code, data = list(y = c(0.1, 0.5, 1.2, 2.3), x = c(-1, NA, 1, 2)), constants = list(N = 4),
    inits = list(b0 = 0, b1 = 0), fixed = c("b0", "b1")), "is not modeled")
  code_mv <- quote({
    for (i in 1:N) {
      y[i, 1:2] ~ dmnorm(mu[1:2], cov = S[1:2, 1:2])
    }
  })
  ymv <- matrix(c(0.1, 0.4, NA, 1.0, 0.3, 0.2), 3, byrow = TRUE)
  expect_error(jaba(code_mv, data = list(y = ymv), constants = list(N = 3, S = diag(2)), inits = list(mu = c(0, 0)),
    fixed = "mu"), "partly missing")
})
