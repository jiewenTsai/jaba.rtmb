# 模組化估計：|> cut()（cut.R；讀書筆記 doc3 §4、§5 的 V1–V3）

cut_rasch_data <- function() {
  set.seed(7)
  n_school <- 30
  per <- 20
  n_item <- 6
  school <- rep(seq_len(n_school), each = per)
  n_person <- length(school)
  z <- stats::rnorm(n_school)
  u0 <- 0.5 * z + stats::rnorm(n_school, 0, 0.6)
  th <- stats::rnorm(n_person, u0[school], 1)
  b0 <- seq(-1.5, 1.5, length.out = n_item)
  y_wide <- matrix(stats::rbinom(n_person * n_item, 1, stats::plogis(outer(th, b0, "-"))), n_person)
  list(y = as.vector(y_wide), person = rep(seq_len(n_person), times = n_item), item = rep(seq_len(n_item), each = n_person),
    school = school, z = z, n_person = n_person, n_item = n_item, n_school = n_school)
}

test_that("cut() splits the model into a measurement module and a structural step", {
  m <- jaba_model({
    b ~ normal(0, 5, dim = n_item) |> cut()
    gamma ~ normal(0, 5)
    tau ~ half_normal(2)
    sw ~ half_normal(2)
    u ~ normal(gamma * z, tau, dim = n_school) |> laplace()
    theta ~ normal(u[school], sw, dim = n_person) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  mods <- cut_modules(m, cut_rasch_data())
  m1 <- vapply(as.list(mods$m1$expr)[-1], deparse1, character(1))
  m2 <- vapply(as.list(mods$m2$expr)[-1], deparse1, character(1))
  # 模組 1：θ 的結構部分換成 normal(0, SD)（Rasch 沒有乘在 θ 上的參數，SD 自由）；u、gamma、tau 不在模組 1
  expect_true(any(grepl("theta ~ quadrature(normal(mu = 0, sigma = cut_sd_theta", m1, fixed = TRUE)))
  expect_false(any(grepl("gamma|tau|u ~", m1)))
  # 第二步：b 不再宣告（在 data 裡），θ 多一個位置參數
  expect_false(any(startsWith(m2, "b ~")))
  expect_true(any(grepl("mu = cut_loc_theta + u[school]", m2, fixed = TRUE)))
  expect_equal(mods$se, "auto")
})

test_that("cut() on a correctly specified multilevel Rasch gives the full-model estimates and SEs", {
  dat <- cut_rasch_data()
  # se = "corrected" 明寫：預設 "auto" 在 30 校時選 "md"（SE 0.075、0.093、0.069），這裡檢查兩步修正本身
  m <- jaba_model({
    b ~ normal(0, 5, dim = n_item) |> cut(se = "corrected")
    gamma ~ normal(0, 5)
    tau ~ half_normal(2)
    sw ~ half_normal(2)
    u ~ normal(gamma * z, tau, dim = n_school) |> laplace()
    theta ~ normal(u[school], sw, dim = n_person) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  fit <- jaba(m, data = dat, method = "ml")
  s <- summary(fit)
  # 完整模式（同一份碼不加 cut()，2026-12-06 實測）：gamma 0.3614（SE 0.0842）、tau 0.4020（0.0836）、sw 0.9735（0.0713）。
  # 模式沒有設錯時兩步估計和完整模式幾乎相同；第二步不修正的 SE 偏小（sw 0.0669）
  est <- stats::setNames(s$est, s$par)
  se <- stats::setNames(s$se, s$par)
  expect_equal(unname(est[c("gamma", "tau", "sw")]), c(0.3614, 0.4020, 0.9735), tolerance = 1e-3)
  expect_equal(unname(se[c("gamma", "tau", "sw")]), c(0.0842, 0.0836, 0.0713), tolerance = 0.02)
  naive <- sqrt(diag(fit$modular$cov_naive))
  expect_lt(naive[["sw"]], se[["sw"]] - 0.003)
  # Rasch 的難度只差一個常數（位置由 cut_loc_theta 吸收）：完整模式 b[1] = -1.711
  expect_equal(fit$modular$psi_hat$b[1] - est[["cut_loc_theta"]], -1.711, tolerance = 2e-3)
  expect_s3_class(fit, "jaba_cut")
})

test_that("cut() matches lavaan::sam() (global SAM, two measurement blocks) on HolzingerSwineford1939", {
  skip_if_not_installed("lavaan")
  hs <- lavaan::HolzingerSwineford1939
  y_wide <- as.matrix(hs[, paste0("x", 1:6)])
  nh <- nrow(y_wide)
  dat <- list(y = as.vector(y_wide), person = rep(seq_len(nh), 6), ind = rep(1:6, each = nh),
    f1 = c(1, 1, 1, 0, 0, 0), f2 = c(0, 0, 0, 1, 1, 1), n = nh, n_ind = 6)
  m <- jaba_model({
    nu ~ normal(0, 10, dim = n_ind) |> cut()
    lambda ~ normal(0, 10, dim = n_ind) |> cut()
    sigma ~ half_normal(10, dim = n_ind) |> cut()
    beta ~ normal(0, 10)
    eta1 ~ normal(0, 1, dim = n) |> laplace()
    eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
    y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind], observed = TRUE)
  })
  fit <- jaba(m, data = dat, method = "ml")
  est <- stats::setNames(fit$par, names(fit$par))
  # lavaan 0.7.2：sam(visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; textual ~ visual,
  #   sam.method = "global", std.lv = TRUE, meanstructure = TRUE)：beta 0.38845、textual 殘差變異 0.84911；
  #   se = "naive" 的 beta SE 0.07198；se = "twostep" 的 beta SE 0.08705（information = "observed"）、0.07810（"expected"）
  expect_equal(est[["beta"]], 0.38845, tolerance = 1e-4)
  expect_equal(est[["cut_scale_eta2"]]^2, 0.84911, tolerance = 1e-4)
  expect_equal(sqrt(diag(fit$modular$cov_naive))[["beta"]], 0.07198, tolerance = 1e-3)
  # 修正 SE：jaba 用觀察資訊，0.08751。另外對 ψ 做中央差分、重估第二步得到的 dβ̂/dψ 算出 0.08749
  # （2026-12-06），所以公式和實作一致；和 lavaan observed 的 0.08705 差 0.5%，來自 lavaan 交叉區塊的資訊慣例
  expect_equal(sqrt(diag(vcov(fit)))[["beta"]], 0.08705, tolerance = 0.01)
})

test_that("cut() errors where the module cannot be cut", {
  dat <- cut_rasch_data()
  m_lat <- jaba_model({
    b ~ normal(0, 5, dim = n_item)
    sw ~ half_normal(2)
    theta ~ normal(0, sw, dim = n_person) |> quadrature() |> cut()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  expect_error(jaba(m_lat, data = dat, method = "ml"), "integrated out, so it cannot be cut")
  m_ok <- jaba_model({
    b ~ normal(0, 5, dim = n_item) |> cut()
    sw ~ half_normal(2)
    theta ~ normal(0, sw, dim = n_person) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  expect_error(jaba(m_ok, data = dat), "method = \"ml\"")
  expect_error(jaba(m_ok, data = dat, method = "stan"), "method = \"ml\"")
  m_prior <- jaba_model({
    mb ~ normal(0, 5) |> cut()
    b ~ normal(mb, 1, dim = n_item)
    theta ~ normal(0, 1, dim = n_person) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  expect_error(jaba(m_prior, data = dat, method = "ml"), "used in the distribution of `b`")
  m_se <- jaba_model({
    b ~ normal(0, 5, dim = n_item) |> cut(se = "robust")
    theta ~ normal(0, 1, dim = n_person) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  expect_error(jaba(m_se, data = dat, method = "ml"), "cut\\(se =\\)")
  m_order <- jaba_model({
    b ~ normal(0, 5, dim = n_item) |> cut() |> fix(c(0, NA, NA, NA, NA, NA))
    theta ~ normal(0, 1, dim = n_person) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  expect_error(jaba(m_order, data = dat, method = "ml"), "cut\\(\\) last")
})

# ---- 第二期：cut 後驗（method = "bayes"）、回饋權重、BUGS 的 cut()（doc3 §3.3、§4.5、V4–V5）----

cut_normal_toy <- function() {
  set.seed(11)
  n <- 50
  n_item <- 4
  x <- as.vector(scale(stats::rnorm(n)))
  th <- 0.6 * x + stats::rnorm(n)
  b0 <- c(-1, 0, 0.5, 1)
  person <- rep(seq_len(n), times = n_item)
  item <- rep(seq_len(n_item), each = n)
  list(y = th[person] + b0[item] + stats::rnorm(n * n_item), person = person, item = item, x = x, n = n, J = n_item)
}

test_that("cut() with method = \"bayes\" gives the exact cut posterior of a normal model", {
  dat <- cut_normal_toy()
  m <- jaba_model({
    b ~ normal(0, 10, dim = J) |> cut(draws = 40, feedback = TRUE)
    beta ~ normal(0, 10)
    theta ~ normal(beta * x, 1, dim = n) |> laplace()
    y ~ normal(theta[person] + b[item], 1, observed = TRUE)
  })
  fit <- jaba(m, data = dat, method = "bayes")
  s <- stats::setNames(fit$summary$mean, fit$summary$par)
  sd <- stats::setNames(fit$summary$sd, fit$summary$par)
  # 精確的 cut 後驗（2026-12-06，tmp/q4/v4_cut_bayes.R）：給定變異數時兩步都是線性高斯，
  # 模組 1 的 SD 用一維格點積掉。beta 0.52171（SD 0.15970），cut_loc_theta 0.00022（SD 0.23205）。
  # 400 個第一步抽樣時 jaba 給 0.52193（0.1597）與 0.00090（0.2322）；這裡 40 個抽樣，位置參數的 SD 受
  # 抽樣誤差影響大，只檢查 beta
  expect_equal(s[["beta"]], 0.52171, tolerance = 0.005)
  expect_equal(sd[["beta"]], 0.15970, tolerance = 0.03)
  # feedback = TRUE：完整模式（不加 cut）的 ELGM。這個模式的完整後驗 beta 也是 0.52171（SD 0.15970）：
  # x 已中心化，b 的不確定性不傳到 beta
  tab <- fit$modular$feedback$table
  expect_lt(abs(tab$shift[tab$par == "beta"]), 0.05)
  expect_equal(tab$sd_ratio[tab$par == "beta"], 1, tolerance = 0.03)
  expect_s3_class(fit, "jaba_cut_bayes")
  expect_equal(dim(jaba_draws(fit)), c(40 * 100, 2))
})

test_that("cut() in BUGS code gives the same fit as the embedded syntax", {
  dat <- cut_rasch_data()
  dat$n_obs <- length(dat$y)
  code <- quote({
    for (j in 1:n_item) {
      b[j] ~ dnorm(0, sd = 5)
    }
    gamma ~ dnorm(0, sd = 5)
    tau ~ T(dnorm(0, sd = 2), 0, Inf)
    sw ~ T(dnorm(0, sd = 2), 0, Inf)
    for (s in 1:n_school) {
      u[s] ~ dnorm(gamma * z[s], sd = tau)
    }
    for (i in 1:n_person) {
      theta[i] ~ dnorm(u[school[i]], sd = sw)
    }
    for (k in 1:n_obs) {
      logit(p[k]) <- theta[person[k]] - cut(b[item[k]])
      y[k] ~ dbern(p[k])
    }
  })
  fit <- jaba(code, data = dat, latent = list(quadrature = "theta", laplace = "u"), method = "ml")
  est <- stats::setNames(summary(fit)$est, summary(fit)$par)
  # 同內嵌語法的 cut()（上面的多層 Rasch）：第二步 -logLik 2086.8103
  expect_equal(fit$nll, 2086.8103, tolerance = 1e-6)
  expect_equal(unname(est[c("gamma", "tau", "sw")]), c(0.3614, 0.4020, 0.9735), tolerance = 1e-3)
  code_part <- quote({
    for (j in 1:n_item) {
      b[j] ~ dnorm(0, sd = 5)
    }
    for (i in 1:n_person) {
      theta[i] ~ dnorm(0, 1)
    }
    for (k in 1:n_obs) {
      logit(p[k]) <- theta[person[k]] - cut(b[item[k]]) + 0 * b[1]
      y[k] ~ dbern(p[k])
    }
  })
  expect_error(jaba(code_part, data = dat, method = "ml"), "wrapped in cut\\(\\) at some uses")
  # cut 的參數沒有自己的分配：以前是 R 內部錯誤「missing value where TRUE/FALSE needed」（jaba.torch 研究組回報）
  # 內嵌語法不會遇到：|> cut() 接在敘述上
  code_noprior <- quote({
    for (i in 1:n_x) {
      x[i] ~ dnorm(cut(mx), sd = cut(sx))
      y[i] ~ dnorm(b0 + b1 * x[i], sd = s)
    }
  })
  set.seed(3)
  x <- rnorm(40)
  dat_np <- list(x = x, y = 0.5 * x + rnorm(40), n_x = 40)
  expect_error(jaba(code_noprior, data = dat_np, method = "ml"), "`mx` is wrapped in cut\\(\\) but has no distribution")
})

# ---- 第三期：巢狀求積的逐學校對數概似（doc2 E63）、堆疊三明治 SE（C）、PBMI（G）----

test_that("nested quadrature gives the per-school log-likelihoods of a three-layer model", {
  dat <- cut_rasch_data()
  m <- jaba_model({
    b ~ normal(0, 5, dim = n_item)
    gamma ~ normal(0, 5)
    tau ~ half_normal(2)
    sw ~ half_normal(2)
    u ~ normal(gamma * z, tau, dim = n_school) |> laplace()
    theta ~ normal(u[school], sw, dim = n_person) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  fit <- jaba(m, data = dat, method = "ml")
  cw <- jaba_casewise(fit)
  expect_true(isTRUE(cw$nested))
  expect_equal(dim(cw$scores), c(dat$n_school, length(fit$par)))
  # 細格點的直接積分（u 701 點 × θ 801 點，基本 R）：每校差 2e-5 以內（2026-12-06）
  v <- jaba_values(fit)
  ug <- seq(-7, 7, length.out = 701)
  tg <- seq(-10, 10, length.out = 801)
  yw <- matrix(dat$y, dat$n_person)
  eta <- outer(tg, v$b, "-")
  lp1 <- stats::plogis(eta, log.p = TRUE)
  lp0 <- stats::plogis(-eta, log.p = TRUE)
  brute <- vapply(1:3, \(s) {
    ps <- which(dat$school == s)
    lik_p <- exp(sapply(ps, \(i) as.vector(lp1 %*% yw[i, ] + lp0 %*% (1 - yw[i, ]))))
    inner <- vapply(v$gamma * dat$z[s] + ug * v$tau, \(u) {
      sum(log(colSums(lik_p * stats::dnorm(tg, u, v$sw) * diff(tg)[1])))
    }, numeric(1))
    max(inner) + log(sum(exp(inner - max(inner)) * stats::dnorm(ug) * diff(ug)[1]))
  }, numeric(1))
  expect_equal(cw$loglik[1:3], brute, tolerance = 1e-6)
  expect_equal(cw$loglik_total, -fit$nll, tolerance = 1e-5)
  # 加權估計（巢狀求積，單位是學校）：權重全為 1 時接近未加權的 MLE
  fw <- jaba_ml(fit$model, weights = rep(1, dat$n_school))
  expect_equal(unname(fw$par), unname(fit$par), tolerance = 1e-3)
})

test_that("V3: the Laplace cut (delta method through refits of stage 2) equals the corrected covariance", {
  # doc3 §2 的 D：β̂(ψ) 對 ψ 線性化，Var = V₂ + J Σ₁₁ J'，J = dβ̂/dψ 用第二步在 ψ̂ ± h 重配的差分。
  # 它等於 cut(se = "corrected") 的 V₂ + V₂ H₂₁ Σ₁₁ H₁₂ V₂（隱函數定理：J = -V₂ H₂₁），所以這裡檢查的是 H₂₁
  dat <- cut_normal_toy()
  m <- jaba_model({
    b ~ normal(0, 10, dim = J) |> cut()
    beta ~ normal(0, 10)
    theta ~ normal(beta * x, 1, dim = n) |> laplace()
    y ~ normal(theta[person] + b[item], 1, observed = TRUE)
  })
  fit <- suppressMessages(jaba(m, data = dat, method = "ml"))
  m2 <- jaba_model({
    beta ~ normal(0, 10)
    cut_loc_theta ~ normal(0, 5)
    theta ~ normal(cut_loc_theta + beta * x, 1, dim = n) |> laplace()
    y ~ normal(theta[person] + b[item], 1, observed = TRUE)
  })
  b_hat <- fit$modular$psi_hat$b
  refit <- function(b) suppressMessages(jaba(m2, data = c(dat, list(b = b)), method = "ml"))$par[names(fit$par)]
  expect_equal(refit(b_hat), fit$par, tolerance = 1e-5)
  h <- 1e-4
  jac <- vapply(seq_along(b_hat), \(j) {
    e <- replace(numeric(length(b_hat)), j, h)
    (refit(b_hat + e) - refit(b_hat - e)) / (2 * h)
  }, numeric(length(fit$par)))
  fit1 <- fit$modular$stage1
  s11 <- vcov(fit1)[names(fit1$par) == "b", names(fit1$par) == "b"]
  v_lap <- fit$modular$cov_naive + jac %*% s11 %*% t(jac)
  expect_equal(unname(v_lap), unname(fit$modular$cov_corrected), tolerance = 1e-4)
  # 位置參數確實多了第一步的變異（不是 0 對 0 的空檢查）
  expect_gt(fit$modular$cov_corrected[1, 1], 1.3 * fit$modular$cov_naive[1, 1])
})

test_that("the stacked sandwich reduces to the corrected SE under the information equality", {
  set.seed(3)
  a11 <- crossprod(matrix(stats::rnorm(16), 4))
  a22 <- crossprod(matrix(stats::rnorm(9), 3))
  a21 <- matrix(stats::rnorm(12), 3)
  b <- as.matrix(Matrix::bdiag(a11, a22))
  v2 <- solve(a22)
  expect_equal(stacked_sandwich(a11, a21, a22, b), v2 + v2 %*% a21 %*% solve(a11) %*% t(a21) %*% v2)
})

test_that("cut(se = \"sandwich\") matches the bootstrap of the two-step estimator (HolzingerSwineford1939)", {
  skip_if_not_installed("lavaan")
  hs <- lavaan::HolzingerSwineford1939
  y_wide <- as.matrix(hs[, paste0("x", 1:6)])
  nh <- nrow(y_wide)
  dat <- list(y = as.vector(y_wide), person = rep(seq_len(nh), 6), ind = rep(1:6, each = nh),
    f1 = c(1, 1, 1, 0, 0, 0), f2 = c(0, 0, 0, 1, 1, 1), n = nh, n_ind = 6)
  m <- jaba_model({
    nu ~ normal(0, 10, dim = n_ind) |> cut(se = "sandwich")
    lambda ~ normal(0, 10, dim = n_ind) |> cut()
    sigma ~ half_normal(10, dim = n_ind) |> cut()
    beta ~ normal(0, 10)
    eta1 ~ normal(0, 1, dim = n) |> laplace()
    eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
    y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind], observed = TRUE)
  })
  fit <- jaba(m, data = dat, method = "ml")
  se <- sqrt(diag(vcov(fit)))
  # cut(se = "md")：Mancl–DeRouen 修正。逐單位 Hessian 加總回到 A；301 人時修正很小，而且只會往上加
  m_md <- jaba_model({
    nu ~ normal(0, 10, dim = n_ind) |> cut(se = "md")
    lambda ~ normal(0, 10, dim = n_ind) |> cut()
    sigma ~ half_normal(10, dim = n_ind) |> cut()
    beta ~ normal(0, 10)
    eta1 ~ normal(0, 1, dim = n) |> laplace()
    eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
    y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind], observed = TRUE)
  })
  fit_md <- jaba(m_md, data = dat, method = "ml")
  md <- fit_md$modular$sandwich$md
  expect_lt(md$a_rel_diff, 0.01)
  se_md <- sqrt(diag(vcov(fit_md)))
  expect_equal(se_md, sqrt(diag(md$cov)))
  expect_equal(sqrt(diag(fit_md$modular$sandwich$cov)), se)
  expect_true(se_md[["beta"]] >= se[["beta"]])
  expect_equal(se_md[["beta"]], se[["beta"]], tolerance = 0.02)
  out <- paste(capture.output(print(fit_md)), collapse = "\n")
  expect_match(out, "Mancl-DeRouen")
  # 預設 se = "auto"：301 個獨立單位（100 以上）選堆疊三明治，SE 和 se = "sandwich" 相同
  m_auto <- jaba_model({
    nu ~ normal(0, 10, dim = n_ind) |> cut()
    lambda ~ normal(0, 10, dim = n_ind) |> cut()
    sigma ~ half_normal(10, dim = n_ind) |> cut()
    beta ~ normal(0, 10)
    eta1 ~ normal(0, 1, dim = n) |> laplace()
    eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
    y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind], observed = TRUE)
  })
  fit_auto <- jaba(m_auto, data = dat, method = "ml")
  expect_equal(fit_auto$modular$se, "sandwich")
  expect_equal(fit_auto$modular$se_auto$n_unit, nh)
  expect_equal(sqrt(diag(vcov(fit_auto))), se)
  out_auto <- paste(capture.output(print(fit_auto)), collapse = "\n")
  expect_match(out_auto, "se = \"auto\": 301 independent units")
  expect_match(out, "marker indicator")
  # 301 人時槓桿小，不提示；槓桿 > 0.75（Fay & Graubard 的上限 b）才提示
  expect_lt(max(md$leverage), 0.75)
  expect_no_match(out, "largest unit leverage")
  fit_hi <- fit_md
  fit_hi$modular$sandwich$md$leverage <- c(0.2, 0.9)
  expect_match(paste(capture.output(print(fit_hi)), collapse = "\n"), "largest unit leverage 0.90")
  # 對人重抽 2000 次、用 lavaan::sam(sam.method = "global") 重算 beta：SD 0.0848（MC 誤差 0.0013；
  # tmp/q4/c_boot_lavaan.R，2026-12-06）。jaba 的三明治 0.0863；修正 SE 0.0875；不修正 0.0720
  expect_equal(se[["beta"]], 0.0848, tolerance = 0.04)
  # 模組 1 的截距是樣本平均數，第二步的位置參數對任何資料都是 0：抽樣變異是 0。
  # 三明治有交叉項 R_I，所以給 0；修正 SE（忽略 R_I）給 0.087
  expect_lt(se[["cut_loc_eta2"]], 1e-4)
  pb <- jaba_pbmi(fit, n_boot = 3)
  expect_equal(pb$n_failed, 0)
  expect_equal(nrow(pb$draws), 3)
})
