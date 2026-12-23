# engine_tmb.R 的守門測試：每個碰 TMB 內部的 accessor 一個。TMB／RTMB 升版改了內部欄位時，這裡最先壞

glmm_code_e <- quote({
  beta ~ dnorm(0, sd = 10)
  sigma ~ dunif(0, 10)
  for (g in 1:G) u[g] ~ dnorm(0, sd = sigma)
  for (i in 1:N) {
    y[i] ~ dbern(ilogit(beta + u[group[i]]))
  }
})

make_glmm_e <- function(bayes = FALSE) {
  set.seed(4)
  n_group <- 6
  group <- rep(seq_len(n_group), each = 8)
  u_true <- rnorm(n_group, sd = 1)
  y <- rbinom(length(group), 1, plogis(0.3 + u_true[group]))
  jaba(glmm_code_e, data = list(y = y), constants = list(N = length(y), G = n_group, group = group),
    inits = list(beta = 0, sigma = 1, u = rep(0, n_group)), fixed = c("beta", "sigma"), random = "u",
    bayes = bayes)
}

test_that("parameter list, random index, map and full parameter vector", {
  m <- make_glmm_e()
  obj <- m$obj
  pl <- eng_par_list(obj, obj$par)
  expect_named(pl, c("beta", "sigma", "u"), ignore.order = TRUE)
  expect_length(pl$u, 6)
  rnd <- eng_random_index(obj)
  expect_length(rnd, 6)
  expect_length(eng_full_par(obj), 8)
  expect_true(all(names(eng_full_par(obj))[rnd] == "u"))
  expect_length(eng_map(obj), 0)
  expect_named(eng_parameters(obj), c("beta", "sigma", "u"), ignore.order = TRUE)
})

test_that("inner mode, inner Hessian and joint density agree with each other", {
  m <- make_glmm_e()
  obj <- m$obj
  psi <- obj$par + 0.1
  u_hat <- eng_inner_mode(obj, psi)
  expect_length(u_hat, 6)
  full <- eng_last_par(obj)
  expect_equal(unname(full[eng_random_index(obj)]), unname(u_hat))
  # 內層眾數：聯合密度對 u 的梯度是 0
  g <- eng_joint(obj, full, order = 1)
  expect_lt(max(abs(g[eng_random_index(obj)])), 1e-6)
  # 內層 Hessian 和梯度的數值差分一致
  h <- as.matrix(eng_inner_hessian(obj, full))
  rnd <- eng_random_index(obj)
  grad_u <- function(u) {
    p <- full
    p[rnd] <- u
    as.vector(eng_joint(obj, p, order = 1))[rnd]
  }
  h_num <- numDeriv::jacobian(grad_u, full[rnd])
  expect_equal(unname(h), h_num, tolerance = 1e-6)
})

test_that("the inner start is used and then restored", {
  m <- make_glmm_e()
  obj <- m$obj
  old <- obj$env$random.start
  v <- eng_with_inner_start(obj, rep(0.5, 6), obj$fn(obj$par))
  expect_true(is.finite(v))
  expect_identical(obj$env$random.start, old)
})

test_that("state save and restore undo what fn() changes", {
  m <- make_glmm_e()
  obj <- m$obj
  obj$fn(obj$par)
  state <- eng_state_save(obj)
  expect_true(all(c("last.par.best", "last.par", "random.start") %in% names(state)))
  eng_with_state(obj, {
    obj$fn(obj$par + c(1, 1))
    obj$fn(obj$par - c(0.5, 0.2))
  })
  expect_identical(obj$env$last.par, state$last.par)
  expect_identical(obj$env$last.par.best, state$last.par.best)
  expect_identical(obj$env$value.best, state$value.best)
})

test_that("jaba_elgm() leaves the objective in its state at the posterior mode", {
  skip_if_not_installed("aghq")
  m <- make_glmm_e(bayes = TRUE)
  fit <- jaba_elgm(m, k = 3)
  obj <- fit$model$obj
  best <- obj$env$last.par.best
  # 節點迴圈之後，last.par.best 的外層部分是後驗眾數，而不是某個格點節點或 fn 在 x 尺度的最小值
  # （這個例子 fn 的最小值在 σ = 0 的邊界）
  outer_best <- best[-eng_random_index(obj)]
  expect_equal(unname(outer_best), unname(fit$mode), tolerance = 1e-8)
})

test_that("resetting the inner start sets the random effects to zero", {
  m <- make_glmm_e()
  obj <- m$obj
  obj$fn(obj$par)
  expect_true(eng_reset_inner(obj))
  expect_true(all(eng_last_par(obj)[eng_random_index(obj)] == 0))
})

test_that("tape_left_open() sees RTMB's tape context only while a tape is recorded", {
  expect_false(tape_left_open())
  seen <- NA
  tp <- RTMB::MakeTape(function(x) {
    seen <<- tape_left_open()
    sum(x^2)
  }, c(1, 2))
  expect_true(seen)
  expect_false(tape_left_open())
  expect_silent(stop_if_tape_open("jaba_ml"))
})

test_that("the DataEval readers of louis cannot reach the tapes", {
  # 閉包的環境鏈走得到磁帶時，刪掉 louis 物件後磁帶不會釋放（R/louis.R 的 le_getter()）
  le <- new.env(parent = emptyenv())
  le$x <- 1:3
  getter <- le_getter(le, "x")
  expect_identical(getter(0), 1:3)
  expect_setequal(ls(environment(getter)), c("le", "nm"))
  expect_identical(parent.env(environment(getter)), asNamespace("jaba.rtmb"))
  expect_identical(parent.env(le), emptyenv())
})
