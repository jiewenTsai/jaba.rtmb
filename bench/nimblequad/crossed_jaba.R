# jaba 兩種分層，20 組模擬資料：
#   three_layer：theta SR（最內層）＋ b Laplace（中層）＋ a、mu_b、sigma_b ML（外層）
#   all_laplace：theta 和 b 都 Laplace（nimbleQuad 對交叉模式只能這樣做）
source("crossed_common.R")
suppressPackageStartupMessages(library(jaba.rtmb))
fit_one <- function(dat, layout) {
  sr <- if (layout == "three_layer") "theta" else character()
  random <- if (layout == "three_layer") "b" else c("b", "theta")
  t0 <- elapsed()
  mod <- jaba(code_crossed, data = list(y = dat$y), constants = const_crossed, inits = inits_crossed,
    fixed = c("a", "mu_b", "sigma_b"), random = random, sr = sr, log_par = c("a", "sigma_b"),
    sr_grid = seq(-7, 7, 0.2))
  fit <- jaba_ml(mod)
  sec <- elapsed() - t0
  vals <- jaba_values(fit)
  out <- data.frame(layout = layout, loglik = -fit$nll, conv = fit$convergence, sec = sec, mu_b = vals$mu_b,
    sigma_b = vals$sigma_b, a_bias = mean(vals$a - dat$a), a_rmse = sqrt(mean((vals$a - dat$a)^2)))
  rm(mod, fit)
  gc()
  out
}
# 每組資料一個新程序（避免 tape 記憶體累積），由 crossed_jaba.sh 迴圈呼叫
r <- as.integer(commandArgs(TRUE)[1])
dat <- sim_crossed(r)
safe_fit <- function(layout) {
  tryCatch(fit_one(dat, layout), error = function(e) {
    message(sprintf("rep %d %s ERROR: %s", r, layout, conditionMessage(e)))
    data.frame(layout = layout, loglik = NA, conv = NA, sec = NA, mu_b = NA, sigma_b = NA, a_bias = NA,
      a_rmse = NA)
  })
}
out <- rbind(safe_fit("three_layer"), safe_fit("all_laplace"))
out$rep <- r
saveRDS(out, sprintf("res_crossed_jaba_rep%02d.rds", r))
print(out, digits = 6)
