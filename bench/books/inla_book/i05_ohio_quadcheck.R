# Ohio：jaba 預設的適應性求積（每單位 10 點）-logLik 比 RTMB SR 差 0.147。檢查原因
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
raw <- faraway::ohio
dat <- list(y = raw$resp, age = raw$age, smoke = raw$smoke, child = raw$id + 1, N = nrow(raw),
  C = length(unique(raw$id)))
code <- quote({
  for (i in 1:N) {
    y[i] ~ dbern(p[i])
    logit(p[i]) <- b0 + b_age * age[i] + b_smoke * smoke[i] + u[child[i]]
  }
  for (c in 1:C) {
    u[c] ~ dnorm(0, tau)
  }
  b0 ~ dflat()
  b_age ~ dnorm(0, 0.001)
  b_smoke ~ dnorm(0, 0.001)
  tau ~ dgamma(1, 5e-5)
})
code_nc <- quote({
  for (i in 1:N) {
    y[i] ~ dbern(p[i])
    logit(p[i]) <- b0 + b_age * age[i] + b_smoke * smoke[i] + sigma * z[child[i]]
  }
  for (c in 1:C) {
    z[c] ~ dnorm(0, 1)
  }
  sigma <- 1 / sqrt(tau)
  b0 ~ dflat()
  b_age ~ dnorm(0, 0.001)
  b_smoke ~ dnorm(0, 0.001)
  tau ~ dgamma(1, 5e-5)
})
nll_rtmb <- 797.648756843782
report <- function(fit, label) {
  v <- jaba_values(fit)
  cat(sprintf("%-40s -logLik %.6f (diff to RTMB %+.2e), b0 %.5f, log sigma %.5f, max|g| %.1e, %.1f s\n", label,
    fit$nll, fit$nll - nll_rtmb, v$b0, -0.5 * log(v$tau), fit$max_grad, fit$sec_fit))
}
f1 <- jaba_ml(code, dat)
report(f1, "default (adaptive, 10 pts)")
print(f1$adaptive_path)
f2 <- jaba_ml(code, dat, sr_adaptive = 25)
report(f2, "sr_adaptive = 25")
f3 <- jaba_ml(code_nc, dat, latent = list(sr = "z"))
report(f3, "non-centered, fixed grid [-7, 7] h 0.2")
# 固定格點下，在 RTMB 的估計值算 jaba 的目標函數
rt <- c(b0 = -3.10144519128889, b_age = -0.175626141735083, b_smoke = 0.398561026116077, tau = exp(-2 * 0.77232521483788))
m4 <- f3$model
p4 <- m4$obj$par
for (nm in c("b0", "b_age", "b_smoke")) p4[names(p4) == nm] <- rt[[nm]]
p4[names(p4) == "tau"] <- log(rt[["tau"]])
cat(sprintf("fixed-grid objective at the RTMB estimates: %.6f\n", m4$obj$fn(p4)))
m1 <- f1$model
cat("adaptive model par names:", names(m1$obj$par), "\n")
