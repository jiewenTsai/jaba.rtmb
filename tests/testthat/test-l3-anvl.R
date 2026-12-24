# 選配的 anvl 後端（R/anvl.R，control = list(backend = "anvl")）：和 RTMB 的結構化 Laplace 物件比函數值與梯度，
# θ 有一部分是資料（idx 不是 1..n），不支援的模式要停下。anvl 或 PJRT 外掛不在時跳過（control 的檢查除外）
# anvl 一建 XLA client 就保留約 4.7 GB 虛擬位址，和其他測試同一個行程時，ulimit -v 下 TMB 會 bad_alloc。
# 所以只在 JABA_TEST_ANVL=true 時跑，而且單獨跑這個檔：devtools::test(filter = "anvl")
skip_if_no_anvl <- function() {
  skip_if_not(identical(Sys.getenv("JABA_TEST_ANVL"), "true"), "set JABA_TEST_ANVL=true and run this file alone")
  skip_if_not_installed("anvl")
  skip_if_not(anvl_available()$ok, "no PJRT plugin")
}

anvl_tppcm <- function(n_person = 60, n_item = 4, seed = 7, sigma_prior = "half_normal") {
  set.seed(seed)
  log_a0 <- matrix(rnorm(n_item * 3, 0, 0.3), n_item, 3)
  b0 <- matrix(rnorm(n_item * 3, rep(c(-1, 0, 1), each = n_item), 0.5), n_item, 3)
  theta0 <- rnorm(n_person)
  person <- rep(seq_len(n_person), times = n_item)
  item <- rep(seq_len(n_item), each = n_person)
  y <- integer(length(person))
  for (r in seq_along(y)) {
    eta <- exp(log_a0[item[r], ]) * (theta0[person[r]] - b0[item[r], ])
    lg <- c(0, cumsum(eta))
    y[r] <- sample.int(4, 1, prob = exp(lg - max(lg)))
  }
  dat <- list(y = y, person = person, item = item, n_person = n_person, n_item = n_item)
  spec <- if (sigma_prior == "half_normal") {
    jaba_model({
      mu_a ~ normal(0, 1)
      sigma_a ~ half_normal(1)
      mu_b ~ normal(0, 3, dim = 3)
      sigma_b ~ half_normal(2)
      log_a ~ normal(mu_a, sigma_a, dim = c(n_item, 3)) |> laplace()
      b ~ normal(mu_b, sigma_b, dim = c(n_item, 3)) |> laplace()
      theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 6)
      y ~ partial_credit(theta[person], b[item, ], disc = exp(log_a[item, ]), observed = TRUE)
    })
  } else {
    jaba_model({
      mu_a ~ normal(0, 1)
      sigma_a ~ lognormal(0, 1)
      mu_b ~ normal(0, 3, dim = 3)
      sigma_b ~ half_normal(2)
      log_a ~ normal(mu_a, sigma_a, dim = c(n_item, 3)) |> laplace()
      b ~ normal(mu_b, sigma_b, dim = c(n_item, 3)) |> laplace()
      theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 6)
      y ~ partial_credit(theta[person], b[item, ], disc = exp(log_a[item, ]), observed = TRUE)
    })
  }
  list(spec = spec, data = dat)
}

# adaptive_obj() 的前半：Laplace 磁帶的眾數與 Hessian、θ 的位置（test-l3-louis.R 的 louis_parts() 相同）
anvl_parts <- function(m, q) {
  m$sr_adaptive <- q
  m$sr_units <- sr_unit_info(m)
  m$quad_tape <- "lse"
  par <- m$obj$par
  lap <- m$obj
  lap$fn(par)
  lp <- eng_last_par(lap)
  rnd <- eng_random_index(lap)
  pos <- unlist(lapply(m$layers$sr, \(v) which(names(lp)[rnd] == v)))
  list(m = m, par = par, q = q, lap = lap, lp = lp, hess = eng_inner_hessian(lap, lp),
    start = eng_par_list(lap, par), pos = pos, mode = lp[rnd][pos])
}

anvl_pair <- function(pp) {
  o_r <- with(pp, louis_obj(m, par, q, lap, lp, hess, start, pos, mode))
  o_a <- with(pp, louis_obj(m, par, q, lap, lp, hess, start, pos, mode, backend = "anvl"))
  list(r = o_r, a = o_a)
}

expect_same_core <- function(o, p) {
  f_r <- o$r$fn(p)
  expect_true(is.finite(f_r))
  expect_lt(abs(o$a$fn(p) - f_r) / abs(f_r), 1e-10)
  expect_lt(max(abs(as.vector(o$a$gr(p)) - as.vector(o$r$gr(p)))), 1e-6)
}

test_that("control$backend is checked without anvl", {
  expect_error(louis_control(list(backend = "torch")), "rtmb")
  expect_identical(louis_control(list())$backend, "rtmb")
  expect_error(louis_control(list(backend = "anvl", laplace_engine = "tmb")), "laplace_engine")
  expect_equal(louis_control(list(backend = "anvl", laplace_is = 400))$n_is, 400L)
  # backend 不傳給 nlminb
  expect_false("backend" %in% names(strip_jaba_control(list(backend = "anvl", rel.tol = 1e-8))))
  # Laplace 層加求積以外的模式：停下並說明
  set.seed(1)
  m <- jaba(jaba_model({
    mu ~ normal(0, 10)
    y ~ normal(mu, 1, observed = TRUE)
  }), data = list(y = rnorm(20)))
  expect_error(jaba_ml(m, control = list(backend = "anvl")), "backend = \"anvl\" cannot be used here")
})

test_that("without anvl the backend stops and points to jaba_install_anvl()", {
  skip_if(anvl_available()$ok, "anvl is installed")
  td <- anvl_tppcm()
  m <- jaba(td$spec, data = td$data)
  expect_error(jaba_ml(m, control = list(backend = "anvl")), "jaba_install_anvl")
})

test_that("anvl gives the RTMB structured Laplace objective and gradient (TPPCM, random items)", {
  skip_if_no_anvl()
  td <- anvl_tppcm()
  pp <- anvl_parts(jaba(td$spec, data = td$data), 6)
  pp$m$anvl_cache <- new.env()
  o <- anvl_pair(pp)
  expect_identical(o$a$jaba_louis$backend, "anvl")
  set.seed(3)
  for (p in list(pp$par, pp$par + rnorm(length(pp$par), 0, 0.15))) expect_same_core(o, p)
  # 換中心（動差中心）後仍相同，而且不重新編譯（同一個 n_t 只編一次）
  o$r$moment_centre(pp$par)
  o$a$moment_centre(pp$par)
  expect_same_core(o, pp$par)
  expect_setequal(names(pp$m$anvl_cache$log), c("nt6 jg", "nt6 h", "nt6 fn_gr"))
  # control$laplace_is：anvl 物件把 IS 交給 RTMB 的同款物件，中心要是目前的（動差中心），不是建物件時的
  k <- o$a$jaba_louis$k
  eps <- matrix(rnorm(k * 20), k)
  eps <- cbind(eps, -eps)
  c_a <- o$a$is_corr(pp$par, eps, eps)
  expect_true(is.finite(c_a$c))
  expect_equal(c_a$c, o$r$is_corr(pp$par, eps, eps)$c, tolerance = 1e-6)
})

test_that("anvl maps quadrature nodes through idx (theta partly given as data)", {
  skip_if_no_anvl()
  # 內部的 BUGS 讀取器：jaba_model() 不讓求積變數有資料
  build <- jaba_build_code
  set.seed(5)
  n <- 70
  n_item <- 8
  la0 <- rnorm(n_item, 0, 0.3)
  b0 <- rnorm(n_item)
  th <- rnorm(n)
  person <- rep(seq_len(n), n_item)
  item <- rep(seq_len(n_item), each = n)
  y <- rbinom(n * n_item, 1, plogis(exp(la0[item]) * (th[person] - b0[item])))
  theta <- rep(NA_real_, n)
  theta[c(2, 9, 30, 31)] <- th[c(2, 9, 30, 31)]
  dat <- list(y = y, person = person, item = item, n = n, n_item = n_item, N = length(y), theta = theta)
  code <- quote({
    for (r in 1:N) {
      y[r] ~ dbern(ilogit(exp(la[item[r]]) * (theta[person[r]] - b[item[r]])))
    }
    for (p in 1:n) {
      theta[p] ~ dnorm(0, sd = 1)
    }
    for (i in 1:n_item) {
      la[i] ~ dnorm(mu_a, sd = sigma_a)
      b[i] ~ dnorm(mu_b, sd = sigma_b)
    }
    mu_a ~ dnorm(0, sd = 1)
    sigma_a ~ dunif(0, 5)
    mu_b ~ dnorm(0, sd = 3)
    sigma_b ~ dunif(0, 5)
  })
  m <- build(code, data = dat, inits = list(la = rep(0, n_item), b = rep(0, n_item), mu_a = 0, sigma_a = 0.5,
    mu_b = 0, sigma_b = 1), latent = list(quadrature = "theta", laplace = c("la", "b")))
  expect_false(identical(m$idx$theta, seq_len(n)))
  pp <- anvl_parts(m, 8)
  o <- anvl_pair(pp)
  set.seed(3)
  for (p in list(pp$par, pp$par + rnorm(length(pp$par), 0, 0.15))) expect_same_core(o, p)
})

test_that("anvl supports log and logit outer transforms (ML and Bayes) matching RTMB", {
  skip_if_no_anvl()
  # log 變換（lognormal 先驗的參數在 log 尺度估計）：ML 與 Bayes 皆需對齊 RTMB
  td <- anvl_tppcm(n_person = 60, n_item = 5, sigma_prior = "lognormal")
  for (by in c(FALSE, TRUE)) {
    m <- jaba(td$spec, data = td$data, bayes = by)
    expect_true("log" %in% vapply(m$ir$layer$transform, \(x) x$kind, character(1)))
    pp <- anvl_parts(m, 6)
    o <- anvl_pair(pp)
    expect_same_core(o, pp$par)
    set.seed(21 + as.integer(by))
    expect_same_core(o, pp$par + rnorm(length(pp$par), 0, 0.15))
  }
  # logit 變換（beta 先驗的參數在 logit 尺度估計）+ log 變換（gamma 先驗）
  set.seed(22)
  n <- 60
  n_item <- 5
  person <- rep(seq_len(n), n_item)
  item <- rep(seq_len(n_item), each = n)
  th <- rnorm(n)
  b_true <- rnorm(n_item, 0, 0.6)
  y <- rbinom(n * n_item, 1, plogis(0.4 + th[person] - b_true[item]))
  m_logit <- jaba_model({
    p_shift ~ beta(2, 2)
    sd_b ~ gamma(2, 2)
    b ~ normal(p_shift, sd_b, dim = n_item) |> laplace()
    theta ~ normal(0, 1, dim = n) |> quadrature(points = 6)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  dat_l <- list(y = y, person = person, item = item, n = n, n_item = n_item)
  for (by in c(FALSE, TRUE)) {
    m <- jaba(m_logit, data = dat_l, bayes = by)
    kinds <- vapply(m$ir$layer$transform, \(x) x$kind, character(1))
    expect_identical(unname(kinds["p_shift"]), "logit")
    expect_identical(unname(kinds["sd_b"]), "log")
    pp <- anvl_parts(m, 6)
    o <- anvl_pair(pp)
    expect_same_core(o, pp$par)
    set.seed(31 + as.integer(by))
    expect_same_core(o, pp$par + rnorm(length(pp$par), 0, 0.15))
  }
})

test_that("anvl stops on models outside the translator", {
  skip_if_no_anvl()
  # 外層參數在 Laplace 區塊裡（每題的斜率是外層參數，難度是 Laplace 變數）
  set.seed(11)
  n <- 80
  n_item <- 6
  person <- rep(seq_len(n), n_item)
  item <- rep(seq_len(n_item), each = n)
  y <- rbinom(n * n_item, 1, 0.5)
  m2 <- jaba(jaba_model({
    a ~ normal(1, 1, dim = n_item)
    mu_b ~ normal(0, 3)
    sigma_b ~ half_normal(2)
    b ~ normal(mu_b, sigma_b, dim = n_item) |> laplace()
    theta ~ normal(0, 1, dim = n) |> quadrature(points = 6)
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
  }), data = list(y = y, person = person, item = item, n = n, n_item = n_item))
  pp2 <- anvl_parts(m2, 6)
  expect_error(with(pp2, louis_obj(m, par, q, lap, lp, hess, start, pos, mode, backend = "anvl")),
    "outer parameters enter the Laplace blocks")
  # IS 修正與 stan 不支援
  expect_error(suppressMessages(jaba_mcmc(m2, method = "stan", control = list(backend = "anvl"))), "anvl")
})

test_that("jaba_ml() with backend = \"anvl\" reaches the RTMB fit", {
  skip_if_no_anvl()
  td <- anvl_tppcm(n_person = 80, n_item = 5)
  m <- jaba(td$spec, data = td$data)
  fit_r <- suppressMessages(jaba_ml(m, control = list(laplace_engine = "louis")))
  fit_a <- suppressMessages(jaba_ml(m, control = list(backend = "anvl")))
  expect_identical(fit_a$laplace_engine, "louis")
  expect_identical(fit_a$model$obj$jaba_louis$backend, "anvl")
  expect_equal(fit_a$nll, fit_r$nll, tolerance = 1e-7)
  expect_equal(unname(fit_a$par), unname(fit_r$par), tolerance = 1e-4)
  expect_equal(unname(fit_a$quad_check[["nll_2q"]]), unname(fit_r$quad_check[["nll_2q"]]), tolerance = 1e-7)
})
