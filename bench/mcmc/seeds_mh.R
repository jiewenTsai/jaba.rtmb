# Seeds（b 用 Laplace 積掉）：外層 5 個參數，MH 對照 AGHQ
suppressPackageStartupMessages(library(jaba.rtmb))
source("../nimblequad/common.R")
md <- jaba(code_seeds, data = data_seeds, constants = const_seeds, inits = inits_seeds,
  fixed = c("alpha0", "alpha1", "alpha2", "alpha12", "tau"), random = "b", log_par = "tau", bayes = TRUE)
fit_aghq <- jaba_elgm(md, k = 3)
fit_mh <- jaba_mcmc(md, iter = 22000, warmup = 2000)
print(fit_aghq)
print(fit_mh)
cmp <- data.frame(par = fit_mh$summary$par, mean_aghq = fit_aghq$summary$mean, mean_mh = fit_mh$summary$mean,
  mcse = fit_mh$summary$sd / sqrt(fit_mh$summary$ess), sd_aghq = fit_aghq$summary$sd, sd_mh = fit_mh$summary$sd)
print(cmp, digits = 3)
