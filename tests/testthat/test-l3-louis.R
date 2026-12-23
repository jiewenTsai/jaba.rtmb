# 結構化 Laplace（R/louis.R）：函數值與梯度和 TMB 的 lse 物件相同，分派與 control 選項
louis_2pl <- function(n = 80, n_item = 6, slope = c("item", "common"), seed = 11) {
  slope <- match.arg(slope)
  set.seed(seed)
  a0 <- exp(rnorm(n_item, 0, 0.3))
  b0 <- rnorm(n_item)
  th <- rnorm(n)
  person <- rep(seq_len(n), n_item)
  item <- rep(seq_len(n_item), each = n)
  y <- rbinom(n * n_item, 1, plogis(a0[item] * (th[person] - b0[item])))
  dat <- list(y = y, person = person, item = item, n = n, n_item = n_item, N = length(y))
  code <- if (slope == "item") {
    quote({
      for (r in 1:N) {
        y[r] ~ dbern(ilogit(a[item[r]] * (theta[person[r]] - b[item[r]])))
      }
      for (p in 1:n) {
        theta[p] ~ dnorm(0, sd = 1)
      }
      for (i in 1:n_item) {
        a[i] ~ dlnorm(0, sdlog = 1)
        b[i] ~ dnorm(mu_b, sd = sigma_b)
      }
      mu_b ~ dnorm(0, sd = 3)
      sigma_b ~ dunif(0, 5)
    })
  } else {
    quote({
      for (r in 1:N) {
        y[r] ~ dbern(ilogit(a * (theta[person[r]] - b[item[r]])))
      }
      for (p in 1:n) {
        theta[p] ~ dnorm(0, sd = 1)
      }
      a ~ dlnorm(0, sdlog = 1)
      for (i in 1:n_item) {
        b[i] ~ dnorm(mu_b, sd = sigma_b)
      }
      mu_b ~ dnorm(0, sd = 3)
      sigma_b ~ dunif(0, 5)
    })
  }
  inits <- list(a = if (slope == "item") rep(1, n_item) else 1, b = rep(0, n_item), mu_b = 0, sigma_b = 1)
  m <- jaba(code, data = dat, inits = inits, latent = list(quadrature = "theta", laplace = "b"))
  m$sr_adaptive <- 8
  m$sr_units <- sr_unit_info(m)
  m
}

# adaptive_obj() 前半：Laplace 磁帶的眾數與 Hessian，θ 的位置
louis_parts <- function(m, par = m$obj$par) {
  lap <- m$obj
  lap$fn(par)
  lp <- eng_last_par(lap)
  rnd <- eng_random_index(lap)
  pos <- unlist(lapply(m$layers$sr, \(v) which(names(lp)[rnd] == v)))
  list(m = m, par = par, q = m$sr_adaptive, lap = lap, lp = lp, hess = eng_inner_hessian(lap, lp),
    start = eng_par_list(lap, par), pos = pos, mode = lp[rnd][pos])
}

test_that("louis gives TMB's objective and gradient (item slopes inside the blocks)", {
  m <- louis_2pl()
  m$quad_tape <- "lse"
  pp <- louis_parts(m)
  o_tmb <- with(pp, adaptive_obj_atomic(m, par, q, lap, lp, hess, start, pos, mode, inline = TRUE))
  o_lo <- with(pp, louis_obj(m, par, q, lap, lp, hess, start, pos, mode))
  expect_identical(names(o_lo$par), names(o_tmb$par))
  expect_equal(o_lo$jaba_louis$n_block, 6)
  expect_equal(o_lo$jaba_louis$n_outer_in_blocks, 6)
  set.seed(2)
  for (p in list(pp$par, pp$par + rnorm(length(pp$par), 0, 0.15))) {
    expect_equal(o_lo$fn(p), o_tmb$fn(p), tolerance = 1e-9, ignore_attr = TRUE)
    expect_equal(as.vector(o_lo$gr(p)), as.vector(o_tmb$gr(p)), tolerance = 1e-7)
  }
  # parList：外層值與那裡的內層眾數
  pl_lo <- o_lo$env$parList(pp$par)
  o_tmb$fn(pp$par)
  pl_tmb <- o_tmb$env$parList(pp$par, o_tmb$env$last.par)
  expect_equal(as.vector(pl_lo$b), as.vector(pl_tmb$b), tolerance = 1e-6)
  expect_equal(as.vector(pl_lo$a), as.vector(pl_tmb$a))
})

test_that("louis changes the quadrature centre without retaping", {
  # 對照組是在 p2 重建的物件（聯合眾數的中心）：換中心也要用聯合眾數才可比
  withr::local_options(jaba.rtmb.louis_moments = FALSE)
  m <- louis_2pl()
  m$quad_tape <- "lse"
  pp <- louis_parts(m)
  o_lo <- with(pp, louis_obj(m, par, q, lap, lp, hess, start, pos, mode))
  p2 <- pp$par + 0.2
  pp2 <- louis_parts(m, p2)
  o_new <- with(pp2, louis_obj(m, par, q, lap, lp, hess, start, pos, mode))
  f_ref <- o_new$fn(p2)
  f_old <- o_lo$fn(p2)
  rc <- louis_recentred(m, o_lo)
  expect_equal(rc$fn(p2), f_ref, tolerance = 1e-9)
  # 換回原來的中心
  expect_equal(o_lo$fn(p2), f_old, tolerance = 1e-12)
})

test_that("a slope shared by all blocks is not supported by louis", {
  m <- louis_2pl(slope = "common")
  m$quad_tape <- "lse"
  pp <- louis_parts(m)
  expect_error(with(pp, louis_obj(m, par, q, lap, lp, hess, start, pos, mode)), "more than one Laplace block")
  pp$m$laplace_engine <- "louis"
  expect_error(with(pp, louis_dispatch(m, par, q, lap, lp, hess, start, pos, mode)), "cannot be used here")
  pp$m$laplace_engine <- "auto"
  expect_null(with(pp, louis_dispatch(m, par, q, lap, lp, hess, start, pos, mode)))
})

test_that("control checks laplace_engine and louis_max_block and keeps them from nlminb", {
  expect_error(louis_control(list(laplace_engine = "stan")), "laplace_engine")
  expect_error(louis_control(list(louis_max_block = 0)), "louis_max_block")
  expect_equal(louis_control(list())$engine, "auto")
  expect_equal(names(strip_jaba_control(list(rel.tol = 1e-8, laplace_engine = "tmb", louis_max_block = 3))), "rel.tol")
  m <- louis_2pl()
  m$quad_tape <- "lse"
  m$louis_max_block <- 1L
  pp <- louis_parts(m)
  # 區塊只有 b[i] 一個元素，上限 1 仍然合格；a[i] 是外層，不算在上限裡
  expect_true(louis_plan(m, pp$start, pp$lap, 1L)$ok)
})

test_that("jaba_ml gives the same fit with louis and TMB", {
  m <- louis_2pl(n = 150)
  # 同一個起點：louis 在沒給起點時會先跑 hyper_fit()，TMB 不會，起點不同就不是在比引擎。
  # 同一個中心：louis 預設換成動差中心，TMB 用聯合眾數，這裡比的是引擎，先關掉
  withr::local_options(jaba.rtmb.louis_moments = FALSE)
  start <- m$obj$par
  fit_lo <- suppressWarnings(jaba_ml(m, start = start, control = list(laplace_engine = "louis")))
  fit_tmb <- suppressWarnings(jaba_ml(m, start = start, control = list(laplace_engine = "tmb")))
  expect_equal(fit_lo$laplace_engine, "louis")
  expect_equal(fit_tmb$laplace_engine, "tmb")
  expect_equal(fit_lo$nll, fit_tmb$nll, tolerance = 1e-8)
  expect_equal(fit_lo$par, fit_tmb$par, tolerance = 1e-5)
  expect_equal(sqrt(diag(vcov(fit_lo))), sqrt(diag(vcov(fit_tmb))), tolerance = 1e-5)
  expect_output(print(fit_lo), "structured")
})

test_that("moment centring brings a coarse grid closer to a fine one than the joint mode does", {
  m <- louis_2pl(n = 150)
  m$quad_tape <- "lse"
  pp <- louis_parts(m)
  o_5 <- with(pp, louis_obj(m, par, 5, lap, lp, hess, start, pos, mode))
  o_40 <- with(pp, louis_obj(m, par, 40, lap, lp, hess, start, pos, mode))
  f_joint <- as.numeric(o_5$fn(pp$par))
  expect_true(o_5$moment_centre(pp$par))
  f_mom <- as.numeric(o_5$fn(pp$par))
  # 40 點的參考也換成動差中心（點數夠多時兩種中心都收斂到同一個值）
  o_40$moment_centre(pp$par)
  f_ref <- as.numeric(o_40$fn(pp$par))
  # 實測（起始值、150 人 6 題）：5 點聯合眾數 4.2e-3、動差 2.5e-3；8 點 2.8e-5 對 3.3e-6
  expect_lt(abs(f_mom - f_ref), abs(f_joint - f_ref))
  # 換中心不重錄：點數與磁帶列數不變，梯度仍和數值微分一致
  g <- as.vector(o_5$gr(pp$par))
  g_num <- numDeriv::grad(\(p) as.numeric(o_5$fn(p)), pp$par)
  expect_equal(g, g_num, tolerance = 1e-5)
})

test_that("the importance-sampling correction of the Laplace layer matches TMB's joint density", {
  m <- louis_2pl()
  m$quad_tape <- "lse"
  pp <- louis_parts(m)
  o_tmb <- with(pp, adaptive_obj_atomic(m, par, q, lap, lp, hess, start, pos, mode, inline = TRUE))
  o_lo <- with(pp, louis_obj(m, par, q, lap, lp, hess, start, pos, mode))
  p <- pp$par + 0.1
  k <- o_lo$jaba_louis$k
  set.seed(7)
  z <- matrix(rnorm(k * 20), k)
  eps <- cbind(z, -z)
  # 逐區塊的抽樣全是 0：平移 δ = 0，c 就是提議 N(ψ̂, H⁻¹) 的 IS
  r <- o_lo$is_corr(p, matrix(0, k, 2), eps)
  # 同一組 ψ 在 TMB 物件上：env$f 是 −log 聯合密度（外層值固定在 p）
  o_tmb$fn(p)
  env <- o_tmb$env
  lp_t <- env$last.par
  rnd <- env$random
  h <- as.matrix(env$spHess(lp_t, random = TRUE))
  j_hat <- env$f(lp_t, order = 0)
  lw <- apply(eps, 2, \(e) {
    x <- lp_t
    x[rnd] <- lp_t[rnd] + backsolve(chol(h), e)
    -(env$f(x, order = 0) - j_hat) + 0.5 * sum(e^2)
  })
  c_tmb <- max(lw) + log(mean(exp(lw - max(lw))))
  expect_equal(r$c, c_tmb, tolerance = 1e-7)
  expect_gt(r$ess, 0.5)
  expect_error(louis_control(list(laplace_is = 5)), "at least 20")
  expect_error(louis_control(list(laplace_is = -1)), "laplace_is")
  expect_equal(louis_control(list(laplace_is = 401))$n_is, 404L)
  expect_equal(names(strip_jaba_control(list(rel.tol = 1e-8, laplace_is = 400))), "rel.tol")
})

test_that("louis re-centred values equal TMB's re-centred tape with exact centres", {
  # 同一個中心（聯合眾數）才是比引擎：louis 預設的動差中心另外測（下一個測試）
  withr::local_options(jaba.rtmb.louis_moments = FALSE)
  m <- louis_2pl()
  m$quad_tape <- "lse"
  pp <- louis_parts(m)
  o_lo <- with(pp, louis_obj(m, par, q, lap, lp, hess, start, pos, mode))
  rc_lo <- louis_recentred(m, o_lo)
  rc_tmb <- recentred_ff(m, pp$par, pp$q, inner = "exact")
  set.seed(5)
  for (i in 1:3) {
    p_i <- pp$par + rnorm(length(pp$par), 0, 0.15)
    expect_equal(rc_lo$fn(p_i), rc_tmb$fn(p_i), tolerance = 1e-9)
  }
})

test_that("louis re-centres each outer value at the posterior moments, closer to a fine grid", {
  m <- louis_2pl(n = 150)
  m$quad_tape <- "lse"
  pp <- louis_parts(m)
  o_5 <- louis_obj(m, pp$par, 5, pp$lap, pp$lp, pp$hess, pp$start, pp$pos, pp$mode)
  o_40 <- louis_obj(m, pp$par, 40, pp$lap, pp$lp, pp$hess, pp$start, pp$pos, pp$mode)
  rc_mom <- louis_recentred(m, o_5)
  rc_ref <- louis_recentred(m, o_40)
  rc_joint <- withr::with_options(list(jaba.rtmb.louis_moments = FALSE), louis_recentred(m, o_5))
  set.seed(5)
  for (i in 1:3) {
    p_i <- pp$par + rnorm(length(pp$par), 0, 0.15)
    f_ref <- rc_ref$fn(p_i)
    f_mom <- rc_mom$fn(p_i)
    f_joint <- withr::with_options(list(jaba.rtmb.louis_moments = FALSE), rc_joint$fn(p_i))
    expect_lt(abs(f_mom - f_ref), abs(f_joint - f_ref))
  }
  # 換回來：求值後物件的中心不變
  f0 <- as.numeric(o_5$fn(pp$par))
  rc_mom$fn(pp$par + 0.2)
  expect_equal(as.numeric(o_5$fn(pp$par)), f0, tolerance = 1e-12)
})
