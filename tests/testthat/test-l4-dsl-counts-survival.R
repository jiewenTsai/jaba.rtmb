# 內嵌語法的計數、存活、比例分配與兩個心計延伸：和參考套件現算比對（都在一秒內）
# negative_binomial（glm.nb、glmmTMB nbinom2）、zero_inflated_poisson（glmmTMB ziformula）、
# weibull + censor（survreg）、logistic（optim）、beta_proportion（glmmTMB beta_family）、
# 潛在類別迴歸 categorical(logit =) + enumerate()（poLCA）、序位混合模式（clmm）、LLTM（glmer）

ll <- function(x) as.numeric(logLik(x))

sim_counts <- function() {
  set.seed(11)
  n <- 400
  list(n = n, x = rnorm(n), g = sample(1:20, n, replace = TRUE))
}

test_that("negative_binomial matches glm.nb and glmmTMB nbinom2", {
  skip_if_not_installed("MASS")
  skip_if_not_installed("glmmTMB")
  s <- sim_counts()
  y <- rnbinom(s$n, mu = exp(0.5 + 0.6 * s$x), size = 1.8)
  nb <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    phi ~ gamma(1, 0.1)
    y ~ negative_binomial(log = b0 + b1 * x, phi = phi, observed = TRUE)
  })
  fit <- jaba(nb, data = list(y = y, x = s$x), method = "ml")
  ref <- MASS::glm.nb(y ~ s$x)
  expect_equal(ll(fit), ll(ref), tolerance = 1e-8)
  expect_equal(unname(coef(fit)[c("b0", "b1")]), unname(coef(ref)), tolerance = 1e-4)
  y_m <- rnbinom(s$n, mu = exp(0.5 + 0.6 * s$x + rnorm(20, 0, 0.5)[s$g]), size = 2)
  nbm <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    phi ~ gamma(1, 0.1)
    tau ~ half_normal(2)
    u ~ normal(0, tau, dim = n_g) |> laplace()
    y ~ negative_binomial(log = b0 + b1 * x + u[g], phi = phi, observed = TRUE)
  })
  fit <- jaba(nbm, data = list(y = y_m, x = s$x, g = s$g, n_g = 20), method = "ml")
  d <- data.frame(y = y_m, x = s$x, g = s$g)
  expect_equal(ll(fit), ll(glmmTMB::glmmTMB(y ~ x + (1 | g), d, family = glmmTMB::nbinom2)), tolerance = 1e-8)
})

test_that("zero_inflated_poisson matches glmmTMB with ziformula = ~1", {
  skip_if_not_installed("glmmTMB")
  s <- sim_counts()
  y <- ifelse(runif(s$n) < 0.3, 0, rpois(s$n, exp(0.8 + 0.5 * s$x)))
  zip <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    zi ~ beta(1, 1)
    y ~ zero_inflated_poisson(log = b0 + b1 * x, zi = zi, observed = TRUE)
  })
  fit <- jaba(zip, data = list(y = y, x = s$x), method = "ml")
  d <- data.frame(y = y, x = s$x)
  expect_equal(ll(fit), ll(glmmTMB::glmmTMB(y ~ x, d, ziformula = ~1, family = poisson)), tolerance = 1e-8)
})

test_that("weibull with censor() matches survreg; logistic matches optim", {
  s <- sim_counts()
  t_raw <- rweibull(s$n, shape = 1.5, scale = exp(1 + 0.4 * s$x))
  wb <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    k ~ gamma(1, 0.1)
    t ~ weibull(k, exp(b0 + b1 * x), observed = TRUE) |> censor(upper = 4)
  })
  fit <- jaba(wb, data = list(t = pmin(t_raw, 4), x = s$x), method = "ml")
  ref <- survival::survreg(survival::Surv(pmin(t_raw, 4), t_raw < 4) ~ s$x, dist = "weibull")
  expect_equal(ll(fit), ll(ref), tolerance = 1e-8)
  # survreg：scale = 1 / shape
  expect_equal(exp(-coef(fit)[["log(k)"]]), ref$scale, tolerance = 1e-4)
  y <- 1 + 2 * s$x + rlogis(s$n, 0, 0.7)
  lo <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    sc ~ half_normal(5)
    y ~ logistic(b0 + b1 * x, sc, observed = TRUE)
  })
  fit <- jaba(lo, data = list(y = y, x = s$x), method = "ml")
  o <- optim(c(1, 2, 0), \(p) -sum(dlogis(y, p[1] + p[2] * s$x, exp(p[3]), log = TRUE)), method = "BFGS",
    control = list(reltol = 1e-14))
  expect_equal(ll(fit), -o$value, tolerance = 1e-8)
})

test_that("beta_proportion matches glmmTMB beta_family", {
  skip_if_not_installed("glmmTMB")
  s <- sim_counts()
  mu <- plogis(-0.3 + 0.8 * s$x)
  y <- rbeta(s$n, mu * 15, (1 - mu) * 15)
  be <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    phi ~ gamma(1, 0.1)
    y ~ beta_proportion(plogis(b0 + b1 * x), phi, observed = TRUE)
  })
  fit <- jaba(be, data = list(y = y, x = s$x), method = "ml")
  d <- data.frame(y = y, x = s$x)
  expect_equal(ll(fit), ll(glmmTMB::glmmTMB(y ~ x, d, family = glmmTMB::beta_family())), tolerance = 1e-8)
})

test_that("latent class regression with categorical(logit =) and enumerate() matches poLCA", {
  skip_if_not_installed("poLCA")
  set.seed(5)
  n <- 800
  n_item <- 6
  z <- rnorm(n)
  cls <- 1 + rbinom(n, 1, plogis(-0.3 + 1.2 * z))
  p <- cbind(runif(n_item, 0.15, 0.35), runif(n_item, 0.65, 0.85))
  y <- matrix(rbinom(n * n_item, 1, p[cbind(rep(seq_len(n_item), each = n), rep(cls, n_item))]), n)
  # k01 = c(0, 1)：第 1 類 logit 是 0，第 2 類是 g0 + g1 z
  lcr <- jaba_model({
    g0 ~ normal(0, 5)
    g1 ~ normal(0, 5)
    p ~ beta(1, 1, dim = c(n_item, 2))
    cls ~ categorical(logit = k01 * (g0 + g1 * z), dim = n) |> enumerate()
    y ~ bernoulli(p = p[item, cls[person]], observed = TRUE)
  })
  dat <- list(y = as.vector(y), person = rep(seq_len(n), n_item), item = rep(seq_len(n_item), each = n), n = n,
    n_item = n_item, z = z, k01 = c(0, 1))
  fit <- jaba(lcr, data = dat, inits = list(p = cbind(rep(0.3, n_item), rep(0.7, n_item))), method = "ml")
  df <- as.data.frame(y + 1)
  names(df) <- paste0("v", seq_len(n_item))
  df$z <- z
  ref <- poLCA::poLCA(as.formula(paste0("cbind(", paste(names(df)[1:n_item], collapse = ","), ") ~ z")), df,
    nclass = 2, nrep = 5, verbose = FALSE)
  expect_equal(ll(fit), ref$llik, tolerance = 1e-8)
  expect_error(dsl_translate(jaba_model({
    g0 ~ normal(0, 5)
    cls ~ categorical(logit = g0 + z, dim = n) |> enumerate()
    y ~ bernoulli(p = 0.5 + 0 * cls[person], observed = TRUE)
  }), dat), "needs a slice")
})

test_that("ordinal mixed model matches clmm; LLTM is at least as good as glmer", {
  skip_if_not_installed("ordinal")
  skip_if_not_installed("lme4")
  wine <- ordinal::wine
  om <- jaba_model({
    b_temp ~ normal(0, 5)
    b_contact ~ normal(0, 5)
    cut ~ normal(0, 5, dim = 4) |> ordered()
    tau ~ half_normal(2)
    u ~ normal(0, tau, dim = n_j) |> laplace()
    y ~ ordered_logistic(b_temp * temp + b_contact * contact + u[judge], cut, observed = TRUE)
  })
  fit <- jaba(om, data = list(y = as.integer(wine$rating), temp = as.integer(wine$temp == "warm"),
    contact = as.integer(wine$contact == "yes"), judge = as.integer(wine$judge), n_j = nlevels(wine$judge)),
    inits = list(cut = c(-1.5, 0, 1.5, 3)), method = "ml")
  # clmm 的收斂容忍度約 1e-6
  expect_equal(ll(fit), ll(ordinal::clmm(rating ~ temp + contact + (1 | judge), data = wine)), tolerance = 1e-7)
  va <- lme4::VerbAgg
  iq <- unique(data.frame(item = va$item, btype = va$btype, situ = va$situ, mode = va$mode))
  iq <- iq[match(levels(va$item), iq$item), ]
  q_mat <- model.matrix(~ btype + situ + mode, iq)
  lltm <- jaba_model({
    eta ~ normal(0, 5, dim = n_q)
    sigma ~ half_normal(2)
    theta ~ normal(0, sigma, dim = n) |> laplace()
    y ~ bernoulli(logit = theta[person] + inprod(Q[item, ], eta), observed = TRUE)
  })
  fit <- jaba(lltm, data = list(y = as.integer(va$r2 == "Y"), person = as.integer(va$id), item = as.integer(va$item),
    Q = q_mat, n = nlevels(va$id), n_q = ncol(q_mat)), method = "ml")
  ref <- lme4::glmer(r2 ~ btype + situ + mode + (1 | id), va, family = binomial)
  # 同一個 Laplace 概似；glmer 停得較早（jaba 高 6e-3）
  expect_gte(ll(fit), ll(ref) - 1e-6)
  expect_lt(ll(fit) - ll(ref), 0.05)
})
