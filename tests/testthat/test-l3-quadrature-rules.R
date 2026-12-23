test_that("the degree-7 spherical rule is exact for N(0, I) moments up to degree 7 (d = 3 to 6)", {
  # 單項式 x^a 對 N(0, I) 的期望：各維 a_i 都是偶數時 = Π (a_i − 1)!!，否則 0
  dfact <- function(a) if (a <= 0) 1 else prod(seq(a - 1, 1, by = -2))
  exact <- function(a) if (any(a %% 2 == 1)) 0 else prod(vapply(a, dfact, numeric(1)))
  for (d in 3:6) {
    r <- stroud7_rule(d)
    expect_equal(nrow(r$x), 2^d + 2 * d^2 + 1)
    expect_true(all(r$w > 0))
    expect_equal(sum(r$w), 1, tolerance = 1e-12)
    # 總次數 ≤ 7 的所有指數組合
    expo <- as.matrix(expand.grid(rep(list(0:7), d)))
    expo <- expo[rowSums(expo) <= 7, , drop = FALSE]
    err <- apply(expo, 1, \(a) sum(r$w * apply(r$x, 1, \(x) prod(x^a))) - exact(a))
    expect_lt(max(abs(err)), 1e-10)
    # 8 次不精確（確認不是更高次的規則）：x1^8 的期望 105
    expect_gt(abs(sum(r$w * r$x[, 1]^8) - 105), 1)
  }
  expect_error(stroud7_rule(7), "3 to 6")
})

test_that("options(jaba.rtmb.inner_rule = \"stroud7\") beats the product rule with 3 points per dimension in 4 dimensions", {
  # 4 維單位：每題載在兩個相鄰因素上（已知載荷），所以每人的 4 個 theta 連成一個單位。
  # 2026-12-06 實測（對乘積 q = 7 或 9）：球面規則和乘積 q = 4 同為 7 次精確，但常數大得多：
  #   d = 3、200 人：球面 27 點 +0.22，乘積 q = 3（27 點）−0.24，q = 4（64 點）−0.033
  #   d = 4、200 人：球面 49 點 +0.21，q = 3（81 點）−0.55，q = 4（256 點）−0.050
  #   d = 5、100 人：球面 83 點 +0.12，q = 3（243 點）−0.18，q = 4（1,024 點）−0.021
  # 所以 d ≥ 4 時它用較少的點勝過 q = 3，但不能取代 q = 4
  set.seed(11)
  d <- 4
  n <- 40
  n_item <- 4 * d
  lmat <- matrix(0, n_item, d)
  for (j in seq_len(n_item)) lmat[j, c((j - 1) %% d + 1, j %% d + 1)] <- c(1, 0.7)
  th <- matrix(rnorm(n * d), n, d)
  eta <- th %*% t(lmat) - rep(rep(seq(-1, 1, length.out = 4), d), each = n)
  y_wide <- matrix(rbinom(n * n_item, 1, plogis(eta)), n)
  dat <- list(y = as.vector(y_wide), person = rep(seq_len(n), n_item), item = rep(seq_len(n_item), each = n),
    lmat = lmat, n = n, n_item = n_item, d = d)
  m <- jaba_model({
    b ~ normal(0, 5, dim = n_item)
    theta ~ normal(0, 1, dim = c(n, d)) |> quadrature()
    y ~ bernoulli(logit = inprod(lmat[item, ], theta[person, ]) - b[item], observed = TRUE)
  })
  fit <- suppressMessages(jaba(m, data = dat, method = "ml"))
  ll <- function(q, rule = "product") {
    withr::with_options(list(jaba.rtmb.inner_rule = rule), {
      g <- unit_grid(fit$model, fit$par, q, 1e5, "test")
      c(ll = sum(unit_post(g, fit$par)$loglik), points = g$n_t)
    })
  }
  ref <- ll(6)[["ll"]]
  p3 <- ll(3)
  s7 <- ll(3, "stroud7")
  expect_equal(s7[["points"]], 49)
  expect_lt(abs(s7[["ll"]] - ref), abs(p3[["ll"]] - ref))
  expect_lt(abs(s7[["ll"]] - ref), 0.1)
})

test_that("summary() does not build the AD Hessian of a grid sum over 3-dimensional units", {
  # obj$he() 的梯度磁帶在 3 維 sr 單位時爆增（3 人 54 倍，30 人在 16 GB 下 bad_alloc）：改用梯度差分
  set.seed(12)
  d <- 3
  n <- 10
  n_item <- 4 * d
  lmat <- matrix(0, n_item, d)
  for (j in seq_len(n_item)) lmat[j, c((j - 1) %% d + 1, j %% d + 1)] <- c(1, 0.7)
  th <- matrix(rnorm(n * d), n, d)
  eta <- th %*% t(lmat) - rep(rep(seq(-1, 1, length.out = 4), d), each = n)
  y_wide <- matrix(rbinom(n * n_item, 1, plogis(eta)), n)
  dat <- list(y = as.vector(y_wide), person = rep(seq_len(n), n_item), item = rep(seq_len(n_item), each = n),
    lmat = lmat, n = n, n_item = n_item, d = d)
  m <- jaba_model({
    b ~ normal(0, 5, dim = n_item)
    theta ~ normal(0, 1, dim = c(n, d)) |> grid()
    y ~ bernoulli(logit = inprod(lmat[item, ], theta[person, ]) - b[item], observed = TRUE)
  })
  fit <- suppressMessages(jaba(m, data = dat, method = "ml"))
  expect_equal(fit$model$obj$jaba_sr_dim, 3)
  expect_null(ad_hessian(fit$model$obj, fit$par))
  expect_true(all(is.finite(sqrt(diag(vcov(fit))))))
  # quadrature() 不給點數：3 維單位也走適應性求積（每維 10 點），不再落到固定格點，也不提醒「改用 Laplace」
  m_q <- jaba_model({
    b ~ normal(0, 5, dim = n_item)
    theta ~ normal(0, 1, dim = c(n, d)) |> quadrature()
    y ~ bernoulli(logit = inprod(lmat[item, ], theta[person, ]) - b[item], observed = TRUE)
  })
  expect_no_message(fit_q <- jaba(m_q, data = dat, method = "ml"), message = "Laplace")
  expect_equal(fit_q$model$sr_adaptive, 10)
  expect_equal(fit_q$opt$objective, fit$opt$objective, tolerance = 1e-5)
})

test_that("default_quad_points() keeps q^d at most 5,000 and above the Laplace rate class", {
  expect_equal(vapply(1:7, default_quad_points, numeric(1)), c(10, 10, 10, 7, 4, 4, 4))
})
