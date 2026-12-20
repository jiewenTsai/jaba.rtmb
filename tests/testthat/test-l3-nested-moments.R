nested_test_model <- function() {
  set.seed(5)
  n_school <- 25
  per <- 2
  n <- n_school * per
  school <- rep(seq_len(n_school), each = per)
  u0 <- rnorm(n_school, 0, 0.7)
  th <- rnorm(n, u0[school], 1)
  n_item <- 6
  y_wide <- matrix(rbinom(n * n_item, 1, plogis(outer(th, seq(-1, 1, length.out = n_item), `-`))), n)
  dat <- list(y = as.vector(y_wide), person = rep(seq_len(n), n_item), item = rep(seq_len(n_item), each = n),
    school = school, n = n, n_item = n_item, n_school = n_school)
  m <- jaba_model({
    b ~ normal(0, 5, dim = n_item)
    sigma ~ half_normal(3)
    tau ~ half_normal(3)
    u ~ normal(0, tau, dim = n_school) |> laplace()
    theta ~ normal(u[school], sigma, dim = n) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  list(m = m, dat = dat)
}

test_that("nested jaba_casewise() gives the EAP, posterior SD and Kass-Steffey term of the product grid", {
  # 每校 2 人：學校單位 3 維，乘積格點（7^3 點）也做得到。u 排在前面時，巢狀規則就是分塊 Cholesky 座標下的
  # 同一個乘積規則，所以兩條獨立的程式路徑應該一致到捨入誤差
  tm <- nested_test_model()
  fit <- suppressMessages(jaba(tm$m, data = tm$dat, method = "ml"))
  cw_n <- jaba_casewise(fit, q = 7, max_points = 10)
  cw_p <- jaba_casewise(fit, q = 7, max_points = 1e5)
  expect_true(isTRUE(cw_n$nested))
  expect_false(isTRUE(cw_p$nested))
  expect_identical(names(cw_n$eap), names(cw_p$eap))
  expect_equal(cw_n$loglik, cw_p$loglik, tolerance = 1e-10)
  expect_equal(cw_n$eap, cw_p$eap, tolerance = 1e-10)
  expect_equal(cw_n$post_sd, cw_p$post_sd, tolerance = 1e-10)
  expect_equal(cw_n$post_sd_total, cw_p$post_sd_total, tolerance = 1e-8)
})

test_that("jaba_latent() uses nested quadrature for an ELGM fit of a three-layer model", {
  tm <- nested_test_model()
  el <- suppressMessages(jaba_elgm(tm$m, data = tm$dat))
  lat_n <- jaba_latent(el, q = 5, max_points = 10)
  lat_p <- jaba_latent(el, q = 5, max_points = 1e5)
  expect_identical(lat_n$node, lat_p$node)
  expect_equal(lat_n$mean, lat_p$mean, tolerance = 1e-8)
  expect_equal(lat_n$sd, lat_p$sd, tolerance = 1e-8)
  expect_equal(lat_n$unit, lat_p$unit)
})
