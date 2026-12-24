# Blimp UG 5.18：殘差 SEM 的 AR(1) 成長模式。前一期的殘差 ry[t-1] = y[t-1] - (eta_i + (t-2) eta_s)
# 預測下一期的 y[t]。(a) 每期一個自迴歸係數 ac1–ac5 與 Wald 檢定；(b) 單一 ac
# Ex5.18a.blimp-out 在範例倉庫中被截斷；同一模式的迴圈寫法 Ex5.18a.loop 有完整輸出，用它對照
source("tutorials/blimp/R/ch05/ex5_common.R")

d <- read_blimp("5.18")
Y <- as.matrix(d[, paste0("y", 1:6)])
dat <- list(Y = Y, N = nrow(d), Tn = 6)

code_a <- quote({
  for (i in 1:N) {
    z1[i] ~ dnorm(0, sd = 1)
    z2[i] ~ dnorm(0, sd = 1)
    eta_i[i] <- m_i + s_i * z1[i]
    eta_s[i] <- m_s + s_s * (r * z1[i] + sqrt(1 - r^2) * z2[i])
    Y[i, 1] ~ dnorm(eta_i[i], sd = s_e[1])
    for (t in 2:Tn) {
      # 殘差 ry 是函數，不是隨機變數
      ry[i, t - 1] <- Y[i, t - 1] - (eta_i[i] + (t - 2) * eta_s[i])
      Y[i, t] ~ dnorm(eta_i[i] + (t - 1) * eta_s[i] + ac[t - 1] * ry[i, t - 1], sd = s_e[t])
    }
  }
  s_i ~ dunif(0, 100)
  s_s ~ dunif(0, 100)
  r ~ dunif(-1, 1)
})
code_b <- quote({
  for (i in 1:N) {
    z1[i] ~ dnorm(0, sd = 1)
    z2[i] ~ dnorm(0, sd = 1)
    eta_i[i] <- m_i + s_i * z1[i]
    eta_s[i] <- m_s + s_s * (r * z1[i] + sqrt(1 - r^2) * z2[i])
    Y[i, 1] ~ dnorm(eta_i[i], sd = s_e[1])
    for (t in 2:Tn) {
      ry[i, t - 1] <- Y[i, t - 1] - (eta_i[i] + (t - 2) * eta_s[i])
      Y[i, t] ~ dnorm(eta_i[i] + (t - 1) * eta_s[i] + ac * ry[i, t - 1], sd = s_e[t])
    }
  }
  s_i ~ dunif(0, 100)
  s_s ~ dunif(0, 100)
  r ~ dunif(-1, 1)
})

inits_a <- list(m_i = mean(Y[, 1]), m_s = 0.1, s_i = 1, s_s = 0.2, r = 0, s_e = rep(1, 6), ac = rep(0.3, 5))
inits_b <- inits_a
inits_b$ac <- 0.3
t0 <- tic()
# 潛在變數線性進入常態模式，Laplace（random 層）是精確的；預設的適應求積在 ulimit 4 GB 下 bad_alloc（見 notes）
fit_a <- jaba_ml(code_a, dat, latent = list(random = c("z1", "z2")), inits = inits_a)
sec_a <- tic() - t0
print(fit_a)

derived <- \(p) c(var_i = p$s_i^2, var_s = p$s_s^2, cov_is = p$r * p$s_i * p$s_s,
  stats::setNames(p$s_e^2, sprintf("resvar[%d]", 1:6)))
ml_a <- ml_table(fit_a, derived)

# Wald：ac1 = ac2 = ... = ac5（4 個限制）
cv <- ml_cov(fit_a)
idx <- which(names(fit_a$par) == "ac")
L <- cbind(1, -diag(4))
th <- L %*% fit_a$par[idx]
w_stat <- as.numeric(t(th) %*% solve(L %*% cv[idx, idx] %*% t(L)) %*% th)
print(c(wald = w_stat, p = stats::pchisq(w_stat, 4, lower.tail = FALSE)))

make_spec <- function(ac_names) {
  cf <- "Coefficients"
  spec <- list(m_i = bp("icept", "Intercept", cf), m_s = bp("slope", "Intercept", cf),
    var_i = bp("icept", "Residual Var."), var_s = bp("slope", "Residual Var."),
    cov_is = bp("slope", "Cov(icept,slope)"))
  for (t in 1:6) spec[[sprintf("resvar[%d]", t)]] <- bp(paste0("y", t), "Residual Var.")
  for (k in seq_along(ac_names)) spec[[ac_names[k]]] <- bp(paste0("y", k + 1), paste0("ry", k), cf)
  spec
}
# .blimp-out 依檔名排序：1 = 5.18a（截斷），2 = 5.18a.loop，3 = 5.18b，4 = 5.18b.loop
tab_a <- compare_and_write("5.18", ml_a, parse_blimp_out("5.18", 2), make_spec(sprintf("ac[%d]", 1:5)),
  write = FALSE, model = "a: ac1-ac5")
tab_a <- rbind(tab_a, data.frame(model = "a: ac1-ac5", parameter = "Wald chi2: ac1 = ac2:ac5 (df 4)",
  jaba = w_stat, jaba_se = NA, blimp = 2.917, blimp_sd = NA, diff_sd = NA,
  note = "jaba.rtmb: ML Wald; Blimp: Bayesian Wald"))
# 記憶體：ulimit 4 GB 下兩個模式同時在記憶體會 bad_alloc，先釋放 (a)
row_a <- fit_row(fit_a, "a: ac1-ac5", nrow(d), 0, sec_a)
rm(fit_a, cv)
gc()
t0 <- tic()
fit_b <- jaba_ml(code_b, dat, latent = list(random = c("z1", "z2")), inits = inits_b)
sec_b <- tic() - t0
print(fit_b)
ml_b <- ml_table(fit_b, derived)
tab_b <- compare_and_write("5.18", ml_b, parse_blimp_out("5.18", 3), make_spec("ac"), write = FALSE,
  model = "b: common ac")
write_compare(rbind(tab_a, tab_b), "5.18")
write_fit_rows(list(row_a, fit_row(fit_b, "b: common ac", nrow(d), 0, sec_b)),
  "5.18")
