# Blimp UG 5.14：調節式非線性因素分析（MNLFA）。g 改變因素的平均數與變異數（對數線性），
# 也改變 y2–y6 的截距與負荷量（測量不變性的檢驗）
source("tutorials/blimp/R/ch05/ex5_common.R")

d <- read_blimp("5.14")
Y <- as.matrix(d[, paste0("y", 1:6)])
dat <- list(Y = Y, g = d$g, N = nrow(d))

code <- quote({
  for (i in 1:N) {
    # 非中心化：eta = kappa * g + exp(omega * g / 2) * z；g = 0 時因素平均 0、變異 1
    z[i] ~ dnorm(0, sd = 1)
    eta[i] <- kappa * g[i] + exp(0.5 * omega * g[i]) * z[i]
    Y[i, 1] ~ dnorm(nu[1] + lam[1] * eta[i], sd = s[1])
    for (j in 2:6) {
      Y[i, j] ~ dnorm(nu[j] + dicept[j - 1] * g[i] + (lam[j] + dload[j - 1] * g[i]) * eta[i], sd = s[j])
    }
  }
  lam[1] ~ dunif(0, 20)
  for (j in 2:6) {
    lam[j] ~ dnorm(0, sd = 10)
  }
  for (j in 1:5) {
    dicept[j] ~ dnorm(0, sd = 10)
    dload[j] ~ dnorm(0, sd = 10)
  }
})

inits <- list(nu = colMeans(Y, na.rm = TRUE), lam = rep(0.7, 6), s = rep(1, 6), dicept = rep(0, 5),
  dload = rep(0, 5), kappa = 0, omega = 0)
t0 <- tic()
fit <- jaba_ml(code, dat, latent = "z", inits = inits)
sec <- tic() - t0
print(fit)
ml <- ml_table(fit, \(p) stats::setNames(p$s^2, sprintf("v[%d]", 1:6)))

# Wald 檢定：用 ML 的共變異（觀察資訊的反矩陣）
cv <- ml_cov(fit)
wald <- function(nm) {
  idx <- which(names(fit$par) == nm)
  th <- fit$par[idx]
  stat <- as.numeric(t(th) %*% solve(cv[idx, idx]) %*% th)
  c(stat = stat, df = length(idx), p = stats::pchisq(stat, length(idx), lower.tail = FALSE))
}
w_load <- wald("dload")
w_icept <- wald("dicept")
print(rbind(dload = w_load, dicept = w_icept))

blimp <- parse_blimp_out("5.14")
cf <- "Coefficients"
spec <- list(kappa = bp("latenty", "g", cf), omega = bp("var(latenty)", "g", cf),
  `nu[1]` = bp("y1", "Intercept", cf), `lam[1]` = bp("y1", "latenty", cf), `v[1]` = bp("y1", "Residual Var."))
for (j in 2:6) {
  blk <- paste0("y", j)
  spec[[sprintf("nu[%d]", j)]] <- bp(blk, "Intercept", cf)
  spec[[sprintf("dicept[%d]", j - 1)]] <- bp(blk, "g", cf)
  spec[[sprintf("lam[%d]", j)]] <- bp(blk, "latenty", cf)
  spec[[sprintf("dload[%d]", j - 1)]] <- bp(blk, "g*latenty", cf)
  spec[[sprintf("v[%d]", j)]] <- bp(blk, "Residual Var.")
}
tab <- compare_and_write("5.14", ml, blimp, spec, write = FALSE)
# Blimp 的 Wald 統計量（Asparouhov & Muthén, 2021，以後驗為基礎）
tab <- rbind(tab, data.frame(parameter = c("Wald chi2: dload = 0 (df 5)", "Wald chi2: dicept = 0 (df 5)"),
  jaba = c(w_load[["stat"]], w_icept[["stat"]]), jaba_se = NA, blimp = c(4.171, 3.124), blimp_sd = NA,
  diff_sd = NA, note = "jaba.rtmb: ML Wald with observed information; Blimp: Bayesian Wald"))
write_compare(tab, "5.14")
write_fit(fit, "5.14", n_obs = nrow(d), n_missing = sum(is.na(Y)), sec = sec)
