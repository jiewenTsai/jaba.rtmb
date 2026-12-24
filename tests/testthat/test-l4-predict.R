# fitted()、residuals()、predict()：對照 lm、lme4、mirt、MASS，以及每個分配的期望值與變異數公式

quiet_fit <- function(...) suppressMessages(jaba(..., method = "ml"))

test_that("the mean and variance of every distribution agree with its sampler", {
  args <- list(
    dnorm = list(mean = 1, sd = 2), dlnorm = list(meanlog = 0.2, sdlog = 0.5), dbern = list(prob = 0.3),
    dbern_3pl = list(g = 0.2, eta = 0.4), dbin = list(size = 7, prob = 0.3), dpois = list(lambda = 3),
    dexp = list(rate = 2), dgamma = list(shape = 3, scale = 0.5), dbeta = list(shape1 = 2, shape2 = 5),
    dunif = list(min = -1, max = 3), dlogis = list(location = 1, scale = 0.7), dt = list(mu = 1, sigma = 2, df = 9),
    dweib = list(shape = 2, scale = 3), dnegbin = list(size = 4, prob = 0.4), dnegbin_log = list(size = 4, log_mu = 1),
    dinvgamma = list(shape = 9, rate = 0.2), dzipois = list(lambda = 3, zi = 0.3),
    dzipois_logit = list(log_lambda = 1, logit_zi = -1), dzinb = list(size = 4, prob = 0.4, zi = 0.3),
    dshash = list(mu = 1, sigma = 2, nu = 0.3, tau = 1.2), dald = list(mu = 1, sigma = 2, tau = 0.3)
  )
  expect_setequal(names(args), names(ir_moments))
  set.seed(1)
  n <- 4e5
  for (d in names(args)) {
    a <- args[[d]]
    x <- ir_rdist[[d]](n, a)
    mo <- ir_moments[[d]](a)
    # dald 的 m 是分量 mu，不是平均
    m_true <- if (d == "dald") a$mu + a$sigma * (1 - 2 * a$tau) / (a$tau * (1 - a$tau)) else mo$m
    expect_lt(abs(mean(x) - m_true) / (stats::sd(x) / sqrt(n)), 4.5, label = paste(d, "mean z"))
    expect_equal(mo$v, stats::var(x), tolerance = 0.03, label = paste(d, "variance"))
    if (d == "dald") expect_equal(mean(x < mo$m), a$tau, tolerance = 0.01)
  }
  x <- stats::rnorm(n, 1, 2)
  for (b in list(c(0, 3), c(0, Inf), c(-Inf, 0.5))) {
    mo <- ir_moments_tnorm(list(mean = 1, sd = 2), b[1], b[2])
    y <- x[x > b[1] & x < b[2]]
    expect_equal(c(mo$m, mo$v), c(mean(y), stats::var(y)), tolerance = 0.02)
  }
})

test_that("fitted(), residuals() and predict(newdata) agree with lm()", {
  set.seed(1)
  x <- rnorm(50)
  y <- 1 + 2 * x + rnorm(50)
  y_na <- replace(y, 3, NA)
  m <- jaba_model({
    a ~ normal(0, 10)
    b ~ normal(0, 10)
    s ~ half_normal(5)
    y ~ normal(a + b * x, s, observed = TRUE)
  })
  fit <- quiet_fit(m, data = list(y = y, x = x))
  ref <- stats::lm(y ~ x)
  expect_equal(fitted(fit), unname(fitted(ref)), tolerance = 1e-6)
  expect_equal(predict(fit), fitted(fit))
  expect_equal(residuals(fit), unname(residuals(ref)), tolerance = 1e-6)
  expect_equal(residuals(fit, "pearson"), unname(residuals(ref)) / sqrt(mean(residuals(ref)^2)), tolerance = 1e-5)
  expect_equal(predict(fit, newdata = data.frame(x = c(0, 1, 5))), unname(predict(ref, data.frame(x = c(0, 1, 5)))),
    tolerance = 1e-6)
  expect_error(predict(fit, newdata = list(zz = 1)), "not there: zz")
  expect_error(predict(fit, type = "prob"), "categorical outcomes")
  fit_na <- quiet_fit(m, data = list(y = y_na, x = x))
  ref_na <- stats::lm(y_na ~ x)
  expect_equal(fitted(fit_na), unname(predict(ref_na, data.frame(x = x))), tolerance = 1e-6)
  expect_identical(which(is.na(residuals(fit_na))), 3L)
})

test_that("fitted() uses the conditional modes, latent = 'population' leaves the random effects out", {
  skip_if_not_installed("lme4")
  cb <- lme4::cbpp
  herd <- as.integer(cb$herd)
  m <- jaba_model({
    b ~ normal(0, 10, dim = 4)
    s ~ half_normal(5)
    u ~ normal(0, s, dim = J) |> laplace()
    y ~ binomial(size, logit = P %*% b + u[h], observed = TRUE)
  })
  fit <- quiet_fit(m, data = list(y = cb$incidence, size = cb$size, P = stats::model.matrix(~period, cb), h = herd, J = 15))
  ref <- lme4::glmer(cbind(incidence, size - incidence) ~ period + (1 | herd), cb, family = stats::binomial)
  expect_equal(fitted(fit) / cb$size, unname(fitted(ref)), tolerance = 1e-3)
  expect_equal(fitted(fit, latent = "population") / cb$size, unname(predict(ref, re.form = NA, type = "response")),
    tolerance = 1e-3)
  expect_equal(residuals(fit, "pearson"), unname(residuals(ref, "pearson")), tolerance = 1e-2)
})

test_that("a 2PL gives the item response function at the EAP", {
  set.seed(2)
  n <- 150
  j <- 5
  pp <- rep(1:n, j)
  it <- rep(1:j, each = n)
  y <- rbinom(n * j, 1, plogis(1.2 * rnorm(n)[pp] - seq(-1, 1, length.out = j)[it]))
  m <- jaba_model({
    a ~ lognormal(0, 1, dim = J)
    d ~ normal(0, 5, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[it] * theta[pp] + d[it], observed = TRUE)
  })
  fit <- quiet_fit(m, data = list(y = y, N = n, J = j, pp = pp, it = it))
  v <- jaba_values(fit)
  eap <- unname(jaba_casewise(fit)$eap)
  expect_equal(fitted(fit), plogis(v$a[it] * eap[pp] + v$d[it]))
  expect_equal(predict(fit, newdata = list(pp = c(5, 5), it = c(1, 4))), plogis(v$a[c(1, 4)] * eap[5] + v$d[c(1, 4)]))
  new <- list(N = 10, pp = 1:10, it = rep(1, 10))
  expect_error(predict(fit, newdata = new), "population")
  expect_equal(predict(fit, newdata = new, latent = "population"), rep(plogis(v$d[1]), 10))
})

test_that("ordered categories: probabilities and expected category as in MASS::polr", {
  skip_if_not_installed("MASS")
  h <- MASS::housing
  h <- h[rep(seq_len(nrow(h)), h$Freq), ]
  x <- stats::model.matrix(~ Infl + Cont, h)[, -1]
  m <- jaba_model({
    b ~ normal(0, 10, dim = P)
    cut ~ normal(0, 10, dim = K - 1) |> ordered()
    y ~ ordered_logistic(X %*% b, cut, observed = TRUE)
  })
  fit <- quiet_fit(m, data = list(y = as.integer(h$Sat), X = x, P = ncol(x), K = 3))
  p_ref <- unname(predict(MASS::polr(Sat ~ Infl + Cont, h), type = "probs"))
  expect_equal(predict(fit, type = "prob"), p_ref, tolerance = 1e-5, ignore_attr = TRUE)
  expect_equal(fitted(fit), as.vector(p_ref %*% 1:3), tolerance = 1e-5)
})

test_that("a mixture weights the class means by the class probabilities", {
  set.seed(1)
  y <- c(rnorm(120, -1.5), rnorm(80, 2))
  m <- jaba_model({
    p ~ dirichlet(rep(1, 2))
    mu ~ normal(0, 10, dim = 2)
    sigma ~ half_normal(5)
    z ~ categorical(p, dim = n) |> enumerate()
    y ~ normal(mu[z], sigma, observed = TRUE)
  })
  fit <- quiet_fit(m, data = list(y = y, n = 200))
  v <- jaba_values(fit)
  expect_equal(fitted(fit), as.vector(post_class(fit) %*% v$mu))
  expect_equal(fitted(fit, latent = "population"), rep(sum(v$p * v$mu), 200))
  # 正規方程式：後驗加權的平均等於樣本平均
  expect_equal(mean(fitted(fit)), mean(y), tolerance = 1e-6)
})
