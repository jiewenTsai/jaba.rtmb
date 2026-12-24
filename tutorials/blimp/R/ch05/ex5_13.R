# Blimp UG 5.13：潛在 × 外顯變數的交互作用：d 調節 x → eta_m 與 eta_m → eta_y（測量模式同 5.12）
source("tutorials/blimp/R/ch05/ex5_common.R")

d <- read_blimp("5.13")
Y <- as.matrix(d[, paste0("y", 1:6)])   # 6 類
M <- as.matrix(d[, paste0("m", 1:6)])   # 4 類
oy <- which(!is.na(Y), arr.ind = TRUE)
om <- which(!is.na(M), arr.ind = TRUE)
dat <- list(x = d$x, d = d$d, N = nrow(d), J = 6,
  ry = Y[oy], py = oy[, 1], iy = oy[, 2], Ky = nrow(oy),
  rm = M[om], pm = om[, 1], im = om[, 2], Km = nrow(om))

code <- quote({
  for (i in 1:N) {
    # x 不完整：條件在完整的 d 上
    x[i] ~ dnorm(g0 + g_d * d[i], sd = s_x)
    # 結構模式：潛在變數的殘差變異固定為 1，截距固定為 0
    eta_m[i] ~ dnorm(b_mx * x[i] + b_md * d[i] + b_mxd * x[i] * d[i], sd = 1)
    # 潛在 × 外顯的乘積：eta_m * d
    eta_y[i] ~ dnorm(b_ym * eta_m[i] + b_yx * x[i] + b_yd * d[i] + b_ymd * eta_m[i] * d[i], sd = 1)
  }
  # 測量模式：probit 有序，第一個門檻固定為 0
  for (k in 1:Km) {
    mu_m[k] <- nu_m[im[k]] + lam_m[im[k]] * eta_m[pm[k]]
    prm[k, 1] <- phi(-mu_m[k])
    for (c in 2:3) {
      prm[k, c] <- phi(cut_m[im[k], c] - mu_m[k]) - phi(cut_m[im[k], c - 1] - mu_m[k])
    }
    prm[k, 4] <- 1 - phi(cut_m[im[k], 3] - mu_m[k])
    rm[k] ~ dcat(prm[k, 1:4])
  }
  for (k in 1:Ky) {
    mu_y[k] <- nu_y[iy[k]] + lam_y[iy[k]] * eta_y[py[k]]
    pry[k, 1] <- phi(-mu_y[k])
    for (c in 2:5) {
      pry[k, c] <- phi(cut_y[iy[k], c] - mu_y[k]) - phi(cut_y[iy[k], c - 1] - mu_y[k])
    }
    pry[k, 6] <- 1 - phi(cut_y[iy[k], 5] - mu_y[k])
    ry[k] ~ dcat(pry[k, 1:6])
  }
  for (j in 1:J) {
    cut_m[j, 1] <- 0
    for (c in 2:3) {
      cut_m[j, c] <- cut_m[j, c - 1] + gap_m[j, c - 1]
    }
    cut_y[j, 1] <- 0
    for (c in 2:5) {
      cut_y[j, c] <- cut_y[j, c - 1] + gap_y[j, c - 1]
    }
    for (c in 1:2) {
      gap_m[j, c] ~ dunif(0, 20)
    }
    for (c in 1:4) {
      gap_y[j, c] ~ dunif(0, 20)
    }
    nu_m[j] ~ dnorm(0, sd = 10)
    nu_y[j] ~ dnorm(0, sd = 10)
  }
  lam_m[1] ~ dunif(0, 20)
  lam_y[1] ~ dunif(0, 20)
  for (j in 2:J) {
    lam_m[j] ~ dnorm(0, sd = 10)
    lam_y[j] ~ dnorm(0, sd = 10)
  }
})

inits <- list(gap_m = matrix(0.8, 6, 2), gap_y = matrix(0.8, 6, 4), nu_m = rep(0, 6), nu_y = rep(1, 6),
  lam_m = rep(1, 6), lam_y = rep(1, 6), b_mx = 0, b_md = 0, b_ym = 0, b_yx = 0, b_yd = 0, b_mxd = 0, b_ymd = 0,
  g0 = mean(d$x, na.rm = TRUE), g_d = 0, s_x = sd(d$x, na.rm = TRUE))
t0 <- tic()
fit <- jaba_ml(code, dat, inits = inits, dcat_sum_one = TRUE)
sec <- tic() - t0
print(fit)
ml <- ml_table(fit, \(p) c(v_x = p$s_x^2, mu_x = p$g0 + p$g_d * mean(d$d)))

blimp <- parse_blimp_out("5.13")
cf <- "Coefficients"
spec <- list(
  b_mx = bp("latentm", "x", cf), b_md = bp("latentm", "d", cf),
  b_mxd = bp("latentm", "x*d", cf),
  b_ym = bp("latenty", "latentm", cf), b_yx = bp("latenty", "x", cf), b_yd = bp("latenty", "d", cf),
  b_ymd = bp("latenty", "latentm*d", cf),
  mu_x = bp("x", "Grand Mean"), g_d = bp("x", "d"), v_x = bp("x", "Residual Var."))
for (j in 1:6) {
  spec[[sprintf("nu_m[%d]", j)]] <- bp(paste0("m", j), "Intercept", cf)
  spec[[sprintf("lam_m[%d]", j)]] <- bp(paste0("m", j), "latentm", cf)
}
for (j in 1:6) {
  spec[[sprintf("nu_y[%d]", j)]] <- bp(paste0("y", j), "Intercept", cf)
  spec[[sprintf("lam_y[%d]", j)]] <- bp(paste0("y", j), "latenty", cf)
}
compare_and_write("5.13", ml, blimp, spec, note = c(mu_x = "jaba.rtmb: g0 + g_d * mean(d)"))
write_fit(fit, "5.13", n_obs = nrow(d), n_missing = sum(is.na(cbind(d$x, Y, M))), sec = sec)
