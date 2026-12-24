# Blimp UG 5.2：調節式中介（d 調節 a 路徑與 b 路徑）
source("tutorials/blimp/R/ch05/ex5_common.R")

d <- read_blimp("5.2")
dat <- list(y = d$y, m = d$m, x = d$x, d = d$d, N = nrow(d), dbar = mean(d$d))

code <- quote({
  for (i in 1:N) {
    # x 不完整，模式條件在完整的 d 上（Blimp 的預設 predictor model）
    x[i] ~ dnorm(g0 + g_d * d[i], sd = s_x)
    m[i] ~ dnorm(i_m + alpha * x[i] + a_d * d[i] + alphadif * x[i] * d[i], sd = s_m)
    y[i] ~ dnorm(i_y + beta * m[i] + tau * x[i] + b_d * d[i] + betadif * m[i] * d[i], sd = s_y)
  }
})

t0 <- tic()
fit <- jaba_ml(code, dat)
sec <- tic() - t0
print(fit)
derived <- \(p) c(s_m2 = p$s_m^2, s_y2 = p$s_y^2, s_x2 = p$s_x^2, mu_x = p$g0 + p$g_d * dat$dbar,
  indirect_d0 = p$alpha * p$beta, indirect_d1 = (p$alpha + p$alphadif) * (p$beta + p$betadif),
  indirect_dif = (p$alpha + p$alphadif) * (p$beta + p$betadif) - p$alpha * p$beta)
ml <- ml_table(fit, derived)

t1 <- tic()
bfit <- jaba(code, dat, method = "bayes")
sec_b <- tic() - t1
bq <- bayes_medians(bfit, c("i_m", "alpha", "a_d", "alphadif", "i_y", "beta", "tau", "b_d", "betadif", "g_d"), list(
  s_m2 = \(g) g("s_m")^2, s_y2 = \(g) g("s_y")^2, s_x2 = \(g) g("s_x")^2,
  mu_x = \(g) g("g0") + g("g_d") * dat$dbar,
  indirect_d0 = \(g) g("alpha") * g("beta"),
  indirect_d1 = \(g) (g("alpha") + g("alphadif")) * (g("beta") + g("betadif")),
  indirect_dif = \(g) (g("alpha") + g("alphadif")) * (g("beta") + g("betadif")) - g("alpha") * g("beta")))

blimp <- parse_blimp_out("5.2")
cf <- "Coefficients"
gp <- "GENERATED PARAMETERS"
spec <- list(
  i_m = bp("m", "Intercept"), alpha = bp("m", "x", cf), a_d = bp("m", "d", cf), alphadif = bp("m", "x*d", cf),
  s_m2 = bp("m", "Residual Var."),
  i_y = bp("y", "Intercept"), beta = bp("y", "m", cf), tau = bp("y", "x", cf), b_d = bp("y", "d", cf),
  betadif = bp("y", "m*d", cf), s_y2 = bp("y", "Residual Var."),
  mu_x = bp("x", "Grand Mean"), g_d = bp("x", "d"), s_x2 = bp("x", "Residual Var."),
  indirect_d0 = bp(NULL, "indirect_d0", part = gp), indirect_d1 = bp(NULL, "indirect_d1", part = gp),
  indirect_dif = bp(NULL, "indirect_dif", part = gp))
compare_and_write("5.2", ml, blimp, spec, bayes = bq,
  note = c(mu_x = "jaba.rtmb: g0 + g_d * mean(d)"))
write_fit(fit, "5.2", n_obs = nrow(d), n_missing = sum(is.na(d[, c("y", "m", "x")])), sec = sec,
  extra = list(seconds_bayes = sec_b))
