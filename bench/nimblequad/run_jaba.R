# jaba：建模（剖析＋產生＋錄帶）、ML、標準誤，各自計時；第二次 ML 是「暖」的時間
source("common.R")
suppressPackageStartupMessages(library(jaba.rtmb))
one <- function(label, build) {
  t0 <- elapsed()
  mod <- build()
  t1 <- elapsed()
  fit <- jaba_ml(mod)
  t2 <- elapsed()
  smry <- summary(fit)
  t3 <- elapsed()
  fit_warm <- jaba_ml(mod)
  t4 <- elapsed()
  list(label = label, build = t1 - t0, fit = t2 - t1, se = t3 - t2, warm_fit = t4 - t3, total = t3 - t0,
    loglik = -fit$nll, convergence = fit$convergence, values = jaba_values(fit), summary = smry)
}
res <- list(
  lsat7_sr = one("2PL, theta SR (0.1 grid)", \() jaba(code_2pl, data = data_2pl, constants = const_2pl,
    inits = inits_2pl, fixed = c("a", "b"), sr = "theta", log_par = "a", sr_grid = seq(-7, 7, 0.1))),
  lsat7_lap = one("2PL, theta Laplace", \() jaba(code_2pl, data = data_2pl, constants = const_2pl,
    inits = inits_2pl, fixed = c("a", "b"), random = "theta", log_par = "a")),
  seeds_lap = one("Seeds, b Laplace", \() jaba(code_seeds, data = data_seeds, constants = const_seeds,
    inits = inits_seeds, fixed = c("alpha0", "alpha1", "alpha2", "alpha12", "tau"), random = "b", log_par = "tau")),
  lca = one("LCA, cls marginalized", \() jaba(code_lca, data = data_lca, constants = const_lca,
    inits = inits_lca, fixed = c("lp", "a_logit"), marginalize = "cls"))
)
for (r in res) cat(sprintf("%-28s build %6.2f  fit %6.2f  se %5.2f  total %6.2f  warm %5.2f  logLik %.6f  conv %d\n",
  r$label, r$build, r$fit, r$se, r$total, r$warm_fit, r$loglik, r$convergence))
saveRDS(res, "res_jaba.rds")
