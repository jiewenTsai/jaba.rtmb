suppressPackageStartupMessages(library(jaba.rtmb))
source("../nimblequad/common.R")
md <- jaba(code_seeds, data = data_seeds, constants = const_seeds, inits = inits_seeds,
  fixed = c("alpha0", "alpha1", "alpha2", "alpha12", "tau"), random = "b", log_par = "tau", bayes = TRUE)
for (k in c(5, 7)) {
  f <- jaba_elgm(md, k = k, max_points = 1e5)
  cat(sprintf("k = %d (%.1f s): sd ", k, f$sec), sprintf("%.3f", f$summary$sd), " mean log(tau)", sprintf("%.3f", f$summary$mean[5]), "\n")
}
f <- jaba_elgm(md, k = 5, max_points = 1e5)
d <- jaba_draws(f, n = 20000, method = "sir", inflate = 3)
cat("SIR (k = 5, inflate 3) sd:", sprintf("%.3f", apply(d, 2, sd)), " ess", attr(d, "ess"), "\n")
