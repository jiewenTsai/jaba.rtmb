# 部分給成資料的變數（E78）：缺的元素直接連到資料時積掉（適應性求積），超參數（子節點是未知量）照
# 整個沒給時的規則分層；管線作用在缺的元素上
partly_2pl <- function() {
  set.seed(21)
  n_person <- 80
  n_item <- 5
  a0 <- exp(rnorm(n_item, 0, 0.3))
  b0 <- rnorm(n_item)
  theta0 <- rnorm(n_person)
  person <- rep(seq_len(n_person), times = n_item)
  item <- rep(seq_len(n_item), each = n_person)
  y <- rbinom(length(person), 1, plogis(a0[item] * (theta0[person] - b0[item])))
  theta <- rep(NA_real_, n_person)
  theta[c(4, 17, 50)] <- c(0.3, -1.1, 0.8)
  list(y = y, person = person, item = item, n_person = n_person, n_item = n_item, theta = theta)
}

test_that("theta partly in data is integrated adaptively, with or without quadrature()", {
  dat <- partly_2pl()
  spec_auto <- jaba_model({
    a ~ lognormal(0, 1, dim = n_item)
    b ~ normal(0, 2, dim = n_item)
    theta ~ normal(0, 1, dim = n_person, observed = TRUE)
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
  })
  spec <- jaba_model({
    a ~ lognormal(0, 1, dim = n_item)
    b ~ normal(0, 2, dim = n_item)
    theta ~ normal(0, 1, dim = n_person, observed = TRUE) |> quadrature()
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
  })
  m_auto <- expect_no_warning(jaba(spec_auto, data = dat))
  m <- jaba(spec, data = dat)
  for (mm in list(m_auto, m)) {
    expect_equal(mm$layers$sr, "theta")
    expect_false(is.null(mm$sr_adaptive))
    expect_length(mm$idx$theta, dat$n_person - 3)
  }
  expect_equal(m_auto$obj$fn(m_auto$obj$par), m$obj$fn(m$obj$par))
  dat_full <- dat
  dat_full$theta <- NULL
  expect_error(jaba(spec, data = c(dat_full, list(theta = rep(0, dat$n_person)))),
    "give NA for the elements to integrate")
})

test_that("an outer vector partly in data stays an outer parameter", {
  dat <- partly_2pl()
  dat$theta <- NULL
  dat$grp <- rep(1:2, length.out = dat$n_item)
  spec <- jaba_model({
    mu_b ~ normal(0, 3, dim = 2, observed = TRUE)
    a ~ lognormal(0, 1, dim = n_item)
    b ~ normal(mu_b[grp], 1, dim = n_item)
    theta ~ normal(0, 1, dim = n_person) |> quadrature()
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
  })
  m <- jaba(spec, data = c(dat, list(mu_b = c(NA, 0))))
  expect_true("mu_b" %in% m$layers$fixed)
  expect_equal(m$layers$sr, "theta")
  expect_length(m$idx$mu_b, 1)
})

test_that("a missing covariate is still integrated out, and matches the closed form", {
  set.seed(11)
  n_obs <- 120
  x <- rnorm(n_obs, 1, 2)
  yy <- 0.5 + 0.8 * x + rnorm(n_obs)
  x[sample.int(n_obs, 25)] <- NA
  spec <- jaba_model({
    mu_x ~ normal(0, 10)
    sd_x ~ half_normal(5)
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    s ~ half_normal(5)
    x ~ normal(mu_x, sd_x, dim = n_obs, observed = TRUE)
    yy ~ normal(b0 + b1 * x, s, observed = TRUE)
  })
  m <- jaba(spec, data = list(yy = yy, x = x, n_obs = n_obs))
  expect_equal(m$layers$sr, "x")
  fit <- jaba_ml(m)
  cf <- coef(fit)
  obs <- !is.na(x)
  ll_obs <- sum(dnorm(x[obs], cf[["mu_x"]], cf[["sd_x"]], log = TRUE)) +
    sum(dnorm(yy[obs], cf[["b0"]] + cf[["b1"]] * x[obs], cf[["s"]], log = TRUE))
  sd_miss <- sqrt(cf[["s"]]^2 + cf[["b1"]]^2 * cf[["sd_x"]]^2)
  ll_miss <- sum(dnorm(yy[!obs], cf[["b0"]] + cf[["b1"]] * cf[["mu_x"]], sd_miss, log = TRUE))
  expect_equal(fit$opt$objective, -(ll_obs + ll_miss), tolerance = 1e-6)
  # 先驗參數全是常數的缺失共變量也積掉（缺的元素直接連到資料），不會變成逐一估計的參數
  spec_const <- jaba_model({
    b0 ~ normal(0, 10)
    b1 ~ normal(0, 10)
    s ~ half_normal(5)
    x ~ normal(1, 2, dim = n_obs, observed = TRUE)
    yy ~ normal(b0 + b1 * x, s, observed = TRUE)
  })
  m_const <- jaba(spec_const, data = list(yy = yy, x = x, n_obs = n_obs))
  expect_equal(m_const$layers$sr, "x")
  expect_false("x" %in% m_const$layers$fixed)
})
