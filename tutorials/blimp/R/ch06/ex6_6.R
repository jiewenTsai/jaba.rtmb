# Ex6.6 檢查殘差：Blimp 把隨機效果與第 1 層殘差的插補值存下來（savelatent saveresidual）。
# jaba 不插補；這裡用 Laplace 的條件眾數（隨機效果的預測值）與觀察列的殘差算偏態、峰度，
# 和 Blimp 存下的 20 組插補值並排。模式和 Ex6.5 相同
source("tutorials/blimp/R/ch06/ex6_common.R")

d <- read_blimp6("6.6")
cl <- cluster_index(d$level2id)
J <- max(cl)

code <- quote({
  for (j in 1:J) {
    m1[j] <- mu_x1 + u_x1[j]
    u_x1[j] ~ dnorm(0, sd = tau_x1)
    u_x2[j] ~ dnorm(0, sd = tau_x2)
    b0[j] ~ dnorm(0, sd = tau0)
    b1[j] ~ dnorm(k10 * b0[j], sd = tau1c)
  }
  for (i in 1:N) {
    x1[i] ~ dnorm(m1[cl[i]], sd = s_x1)
    x2[i] ~ dnorm(mu_x2 + g21 * (x1[i] - m1[cl[i]]) + g22 * (m1[cl[i]] - mu_x1) + u_x2[cl[i]], sd = s_x2)
    y[i] ~ dnorm(b00 + b0[cl[i]] + (b10 + b1[cl[i]]) * (x1[i] - m1[cl[i]]) + b2 * (x2[i] - mu_x2), sd = s_y)
  }
})

dat <- list(y = d$y_i, x1 = d$x1_i, x2 = d$x2_i, cl = cl, N = nrow(d), J = J)
inits <- list(mu_x1 = mean(d$x1_i, na.rm = TRUE), s_x1 = sd(d$x1_i, na.rm = TRUE),
  mu_x2 = mean(d$x2_i, na.rm = TRUE), s_x2 = sd(d$x2_i, na.rm = TRUE), b00 = mean(d$y_i, na.rm = TRUE),
  s_y = sd(d$y_i, na.rm = TRUE), tau0 = 0.5, tau1c = 0.1, tau_x1 = 0.5, tau_x2 = 0.5, k10 = 0)

fit <- timed_ml(code, dat, inits = inits)
print(fit)
v <- jaba_values(fit)
# Laplace 的條件眾數（obj 在估計值重算一次，random 的眾數存在 last.par）
invisible(fit$model$obj$fn(fit$par))
pl <- fit$model$obj$env$parList()
m1 <- v$mu_x1 + pl$u_x1
ok <- !is.na(d$y_i) & !is.na(d$x1_i) & !is.na(d$x2_i)
fitted <- v$b00 + pl$b0[cl] + (v$b10 + pl$b1[cl]) * (d$x1_i - m1[cl]) + v$b2 * (d$x2_i - v$mu_x2)
resid <- (d$y_i - fitted)[ok]

skew <- function(x) mean((x - mean(x))^3) / mean((x - mean(x))^2)^1.5
exkurt <- function(x) mean((x - mean(x))^4) / mean((x - mean(x))^2)^2 - 3

imps <- utils::read.table(file.path(blimp_folder("6.6"), "imps.dat"))
names(imps) <- c("imputation", "level1id", "level2id", "x1_i", "x2_i", "y_i", "v1_i", "v2_i", "d_j", "v3_j", "v4_j",
  "v5_j", "x3_j", "v6_j", "v7_j", "y_i.ranicept", "x1_i.ranslope", "x1_i.mean", "x2_i.mean", "y_i.residual")
# Blimp 的隨機效果每列重複：每組插補每個叢集取一列
one <- imps[!duplicated(imps[c("imputation", "level2id")]), ]
mi_stat <- function(x, g, f) mean(vapply(split(x, g), f, numeric(1)))

cmp <- data.frame(
  quantity = c("skewness b0", "excess kurtosis b0", "skewness b1", "excess kurtosis b1", "skewness level-1 residual",
    "excess kurtosis level-1 residual"),
  jaba = c(skew(pl$b0), exkurt(pl$b0), skew(pl$b1), exkurt(pl$b1), skew(resid), exkurt(resid)),
  blimp = c(mi_stat(one$y_i.ranicept, one$imputation, skew), mi_stat(one$y_i.ranicept, one$imputation, exkurt),
    mi_stat(one$x1_i.ranslope, one$imputation, skew), mi_stat(one$x1_i.ranslope, one$imputation, exkurt),
    mi_stat(imps$y_i.residual, imps$imputation, skew), mi_stat(imps$y_i.residual, imps$imputation, exkurt)))
cmp$jaba <- round(cmp$jaba, 3)
cmp$blimp <- round(cmp$blimp, 3)
cmp$note <- c(rep("jaba.rtmb: Laplace conditional modes (132 clusters); Blimp: imputed values, mean over 20 imputations", 4),
  rep("jaba.rtmb: rows with y, x1, x2 observed; Blimp: all rows incl. imputed", 2))
utils::write.csv(cmp, "tutorials/blimp/results/ex6_6.csv", row.names = FALSE)
fit_row <- data.frame(method = "ML", neg_loglik = round(fit$nll, 4), seconds = round(fit$sec_total, 2),
  convergence = fit$convergence, max_grad = signif(fit$max_grad, 3), n_obs = nrow(d),
  n_missing = sum(is.na(d[c("y_i", "x1_i", "x2_i")])), layers = layer_text(fit$model), note = "same model as ex6_5")
utils::write.csv(fit_row, "tutorials/blimp/results/ex6_6_fit.csv", row.names = FALSE)
print(cmp)
