# 心計模式的內嵌語法：和 mirt、poLCA、lme4 或手寫 BUGS 比對

science_long <- function() {
  sci <- as.matrix(mirt::Science)
  n <- nrow(sci)
  list(y = as.vector(sci), person = rep(seq_len(n), 4), item = rep(1:4, each = n), n = n, n_item = 4)
}

test_that("GRM, GPCM and PCM in the embedded syntax match mirt (Science)", {
  skip_if_not_installed("mirt")
  dat <- science_long()
  grm <- jaba_model({
    a ~ lognormal(0, 1, dim = n_item)
    kappa ~ normal(0, 5, dim = c(n_item, 3)) |> ordered(axis = 2)
    theta ~ normal(0, 1, dim = n) |> quadrature()
    y ~ ordered_logistic(a[item] * theta[person], kappa[item, ], observed = TRUE)
  })
  expect_equal(deparse1(dsl_translate(grm, dat)$code[[5]]),
    "for (i in 1L:1568L) y[i] ~ dordlogit(eta = a[item[i]] * theta[person[i]], cut = kappa[item[i], 1L:3L])")
  fit <- jaba(grm, data = dat, method = "ml")
  ref <- mirt::mirt(mirt::Science, 1, "graded", verbose = FALSE)
  expect_equal(as.numeric(logLik(fit)), mirt::extract.mirt(ref, "logLik"), tolerance = 1e-5)

  gpcm <- jaba_model({
    a ~ lognormal(0, 1, dim = n_item)
    delta ~ normal(0, 5, dim = c(n_item, 3))
    theta ~ normal(0, 1, dim = n) |> quadrature()
    y ~ partial_credit(theta[person], delta[item, ], disc = a[item], observed = TRUE)
  })
  fit <- jaba(gpcm, data = dat, method = "ml")
  ref <- mirt::mirt(mirt::Science, 1, "gpcm", verbose = FALSE)
  expect_equal(as.numeric(logLik(fit)), mirt::extract.mirt(ref, "logLik"), tolerance = 1e-5)

  pcm <- jaba_model({
    delta ~ normal(0, 5, dim = c(n_item, 3))
    sigma ~ half_normal(2)
    theta ~ normal(0, sigma, dim = n) |> quadrature()
    y ~ partial_credit(theta[person], delta[item, ], observed = TRUE)
  })
  fit <- jaba(pcm, data = dat, method = "ml")
  ref <- mirt::mirt(mirt::Science, 1, "Rasch", verbose = FALSE)
  expect_equal(as.numeric(logLik(fit)), mirt::extract.mirt(ref, "logLik"), tolerance = 1e-5)
})

test_that("dpcm equals the softmax of cumulated logits", {
  eta <- c(0.3, -1, 2)
  cut <- c(-0.5, 0.2, 1)
  disc <- 1.4
  for (x in 1:4) {
    z <- c(0, cumsum(disc * (eta[1] - cut)))
    expect_equal(as.numeric(pcm_cols(x, eta[1], disc, cut[1], cut[2], cut[3])), z[x] - log(sum(exp(z))),
      tolerance = 1e-12)
  }
})

test_that("probit, plogis and row reductions translate as in BUGS", {
  dat <- list(y = rep(0:1, 6), person = rep(1:3, 4), item = rep(1:4, each = 3), Q = matrix(c(1, 0, 1, 1, 0, 1, 1, 1), 4),
    n = 3, n_item = 4, K = 2)
  m <- jaba_model({
    pk ~ beta(1, 1, dim = K)
    alpha ~ bernoulli(p = pk, dim = c(n, K)) |> enumerate()
    g ~ normal(0, 3, dim = n_item)
    mastery <- prod(alpha[person, ]^Q[item, ])
    y ~ bernoulli(p = mastery * 0.9 + (1 - mastery) * plogis(g[item]), observed = TRUE)
  })
  code <- dsl_translate(m, dat)$code
  expect_equal(deparse1(code[[3]]), "for (i in 1L:3L) for (j in 1L:2L) alpha[i, j] ~ dbern(prob = pk[j])")
  expect_equal(deparse1(code[[5]]), "for (i in 1L:12L) mastery[i] <- prod(pow(alpha[person[i], 1L:2L], Q[item[i], 1L:2L]))")
  expect_match(deparse1(code[[6]]), "ilogit(g[item[i]])", fixed = TRUE)
  m2 <- jaba_model({
    d ~ normal(0, 1, dim = n_item)
    y ~ bernoulli(probit = d[item], observed = TRUE)
  })
  expect_equal(deparse1(dsl_translate(m2, dat)$code[[3]]), "for (i in 1L:12L) y[i] ~ dbern(prob = phi(d[item[i]]))")
  # 列與欄的長度相同時要自己寫索引；整列只能用在彙總函數裡
  expect_error(dsl_translate(jaba_model({
    v ~ normal(0, 1, dim = n)
    x ~ normal(v, 1, dim = c(n, n))
    y ~ bernoulli(logit = x[person, 1], observed = TRUE)
  }), dat), "matching multiple axes")
  expect_error(dsl_translate(jaba_model({
    d ~ normal(0, 1, dim = c(n_item, 2))
    y ~ bernoulli(logit = d[item, ], observed = TRUE)
  }), dat), "empty index")
})

test_that("normal-ogive 2PL and DINA in the embedded syntax equal the BUGS models", {
  skip_if_not_installed("mirt")
  skip_if_not_installed("GDINA")
  ls7 <- as.matrix(mirt::expand.table(mirt::LSAT7))
  nl <- nrow(ls7)
  ogive <- jaba_model({
    a ~ lognormal(0, 1, dim = n_item)
    d ~ normal(0, 5, dim = n_item)
    theta ~ normal(0, 1, dim = n) |> quadrature()
    y ~ bernoulli(probit = a[item] * theta[person] + d[item], observed = TRUE)
  })
  fit <- jaba(ogive, data = list(y = as.vector(ls7), person = rep(seq_len(nl), 5), item = rep(1:5, each = nl), n = nl,
    n_item = 5), method = "ml")
  code <- quote({
    for (j in 1:J) {
      a[j] ~ dlnorm(0, sdlog = 1)
      d[j] ~ dnorm(0, sd = 5)
    }
    for (p in 1:N) {
      theta[p] ~ dnorm(0, sd = 1)
      for (j in 1:J) {
        y[p, j] ~ dbern(phi(a[j] * theta[p] + d[j]))
      }
    }
  })
  ref <- jaba(code, data = list(y = ls7, N = nl, J = 5), latent = list(quadrature = "theta"), method = "ml")
  expect_equal(as.numeric(logLik(fit)), as.numeric(logLik(ref)), tolerance = 1e-8)

  y_cdm <- as.matrix(GDINA::realdata_ECPE$dat)[1:300, ]
  q_mat <- as.matrix(GDINA::realdata_ECPE$Q)
  ne <- nrow(y_cdm)
  nj <- ncol(y_cdm)
  dina <- jaba_model({
    pk ~ beta(1, 1, dim = K)
    alpha ~ bernoulli(p = pk, dim = c(n, K)) |> enumerate()
    guess ~ normal(0, 3, dim = n_item)
    one_minus_slip ~ normal(0, 3, dim = n_item)
    mastery <- prod(alpha[person, ]^Q[item, ])
    y ~ bernoulli(p = mastery * plogis(one_minus_slip[item]) + (1 - mastery) * plogis(guess[item]), observed = TRUE)
  })
  fit <- jaba(dina, data = list(y = as.vector(y_cdm), person = rep(seq_len(ne), nj), item = rep(seq_len(nj), each = ne),
    Q = q_mat, n = ne, n_item = nj, K = 3), method = "ml")
  code <- quote({
    for (k in 1:K) {
      pk[k] ~ dbeta(1, 1)
    }
    for (i in 1:N) {
      for (k in 1:K) {
        alpha[i, k] ~ dbern(pk[k])
      }
      for (j in 1:J) {
        eta[i, j] <- prod(pow(alpha[i, 1:K], Q[j, 1:K]))
        y[i, j] ~ dbern(eta[i, j] * ilogit(one_minus_slip[j]) + (1 - eta[i, j]) * ilogit(guess[j]))
      }
    }
    for (j in 1:J) {
      guess[j] ~ dnorm(0, sd = 3)
      one_minus_slip[j] ~ dnorm(0, sd = 3)
    }
  })
  ref <- jaba(code, data = list(y = y_cdm, N = ne, J = nj, K = 3, Q = q_mat), latent = list(sum = "alpha"), method = "ml")
  expect_equal(as.numeric(logLik(fit)), as.numeric(logLik(ref)), tolerance = 1e-8)
})

test_that("LCA in the embedded syntax matches poLCA (carcinoma, 3 classes)", {
  skip_if_not_installed("poLCA")
  data(carcinoma, package = "poLCA", envir = environment())
  x <- as.matrix(carcinoma) - 1
  nc <- nrow(x)
  lca <- jaba_model({
    w ~ dirichlet(rep(1, n_class))
    p ~ beta(1, 1, dim = c(n_item, n_class))
    cls ~ categorical(w, dim = n) |> enumerate()
    y ~ bernoulli(p = p[item, cls[person]], observed = TRUE)
  })
  fit <- jaba(lca, data = list(y = as.vector(x), person = rep(seq_len(nc), 7), item = rep(1:7, each = nc), n = nc,
    n_item = 7, n_class = 3), inits = list(p = matrix(c(0.1, 0.5, 0.9), 7, 3, byrow = TRUE), w = rep(1 / 3, 3)),
    method = "ml")
  # poLCA(nclass = 3, nrep = 10) 的最大對數概似
  expect_equal(as.numeric(logLik(fit)), -293.705, tolerance = 1e-5)
})

test_that("crossed random persons and items with DIF match glmer; school-level IRT equals BUGS", {
  skip_if_not_installed("lme4")
  va <- lme4::VerbAgg
  cross <- jaba_model({
    mu ~ normal(0, 5)
    b_anger ~ normal(0, 5)
    b_male ~ normal(0, 5)
    sigma_p ~ half_normal(2)
    sigma_i ~ half_normal(2)
    theta ~ normal(0, sigma_p, dim = n) |> laplace()
    b ~ normal(0, sigma_i, dim = n_item) |> laplace()
    y ~ bernoulli(logit = mu + b_anger * anger + b_male * male + theta[person] + b[item], observed = TRUE)
  })
  fit <- jaba(cross, data = list(y = as.integer(va$r2 == "Y"), person = as.integer(va$id), item = as.integer(va$item),
    male = as.integer(va$Gender == "M"), anger = va$Anger, n = nlevels(va$id), n_item = nlevels(va$item)),
    method = "ml")
  ref <- lme4::glmer(r2 ~ Anger + Gender + (1 | id) + (1 | item), va, binomial)
  expect_equal(as.numeric(logLik(fit)), as.numeric(logLik(ref)), tolerance = 1e-6)
  expect_equal(unname(coef(fit)[c("mu", "b_anger", "b_male")]), unname(lme4::fixef(ref)), tolerance = 1e-2)

  set.seed(11)
  school <- rep(1:30, each = 20)
  theta <- rnorm(600, rnorm(30, 0, 0.5)[school], 1)
  y <- matrix(rbinom(600 * 8, 1, plogis(outer(theta, seq(-1.5, 1.5, length.out = 8), "-"))), 600)
  mlirt <- jaba_model({
    b ~ normal(0, 5, dim = n_item)
    tau ~ half_normal(2)
    u ~ normal(0, tau, dim = n_school) |> laplace()
    theta ~ normal(u[school], 1, dim = n) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  fit <- jaba(mlirt, data = list(y = as.vector(y), person = rep(1:600, 8), item = rep(1:8, each = 600), school = school,
    n = 600, n_item = 8, n_school = 30), method = "ml")
  code <- quote({
    for (j in 1:J) {
      b[j] ~ dnorm(0, sd = 5)
    }
    tau ~ T(dnorm(0, sd = 2), 0, Inf)
    for (s in 1:S) {
      u[s] ~ dnorm(0, sd = tau)
    }
    for (p in 1:N) {
      theta[p] ~ dnorm(u[school[p]], sd = 1)
      for (j in 1:J) {
        y[p, j] ~ dbern(ilogit(theta[p] - b[j]))
      }
    }
  })
  ref <- jaba(code, data = list(y = y, school = school, N = 600, J = 8, S = 30),
    latent = list(quadrature = "theta", laplace = "u"), method = "ml")
  expect_equal(as.numeric(logLik(fit)), as.numeric(logLik(ref)), tolerance = 1e-8)
  expect_equal(coef(fit), coef(ref), tolerance = 1e-6)
})
