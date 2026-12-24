# 第 1 組資料：估計 + SE 的完整時間（和 nimbleQuad 的 fit+se 對照）
source("crossed_common.R")
suppressPackageStartupMessages(library(jaba.rtmb))
layout <- commandArgs(TRUE)[1]
dat <- sim_crossed(1)
sr <- if (layout == "three_layer") "theta" else character()
random <- if (layout == "three_layer") "b" else c("b", "theta")
t0 <- elapsed()
mod <- jaba(code_crossed, data = list(y = dat$y), constants = const_crossed, inits = inits_crossed,
  fixed = c("a", "mu_b", "sigma_b"), random = random, sr = sr, log_par = c("a", "sigma_b"),
  sr_grid = seq(-7, 7, 0.2))
t1 <- elapsed()
fit <- jaba_ml(mod)
t2 <- elapsed()
sm <- summary(fit)
t3 <- elapsed()
cat(sprintf("%s: build %.1f  fit %.1f  se %.1f  total %.1f  logLik %.6f\n", layout, t1 - t0, t2 - t1, t3 - t2,
  t3 - t0, -fit$nll))
tab <- data.frame(par = sm$par_orig, est = sm$est_orig, se = sm$se_orig)
print(tail(tab, 3), digits = 6)
saveRDS(list(layout = layout, build = t1 - t0, fit = t2 - t1, se = t3 - t2, tab = tab),
  sprintf("res_crossed_se_%s.rds", layout))
