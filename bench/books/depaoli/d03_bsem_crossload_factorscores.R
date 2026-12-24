# Depaoli (2021) 例 11.5：BSEM 近零交叉負荷，jaba 版的第一種寫法（因素分數當潛在變數；結果見報告，不採用）
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "depaoli/d03_bsem_crossload")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/depaoli/d03_bsem_crossload_factorscores.csv"

# 資料：和 model.R 的 simulate_bsem() 一樣（seed 20261130）
main_factor <- rep(1:2, each = 10)
set.seed(20261130)
n <- 5000
lambda_true <- matrix(0, 20, 2)
lambda_true[cbind(1:20, main_factor)] <- 1
lambda_true[11:15, 1] <- c(0.05, 0.15, 0.25, 0.35, 0.45)
eta <- matrix(rnorm(n * 2), n, 2)
y <- eta %*% t(lambda_true) + matrix(rnorm(n * 20), n, 20)

# BUGS 模式：因素分數非中心化（f1 = z1，f2 = ρ z1 + sqrt(1 − ρ²) z2），
# 每題在主因素上負荷 lam，在另一個因素上交叉負荷 cross ~ N(0, sd_c)
code <- quote({
  for (i in 1:N) {
    z1[i] ~ dnorm(0, sd = 1)
    z2[i] ~ dnorm(0, sd = 1)
    f[i, 1] <- z1[i]
    f[i, 2] <- rho * z1[i] + sqrt(1 - rho^2) * z2[i]
    for (j in 1:J) {
      y[i, j] ~ dnorm(nu[j] + lam[j] * f[i, mf[j]] + cross[j] * f[i, 3 - mf[j]], sd = theta[j])
    }
  }
  for (j in 1:J) {
    cross[j] ~ dnorm(0, sd = sd_c)
    nu[j] ~ dnorm(0, sd = 10)
    lam[j] ~ dnorm(0, sd = 10)
    theta[j] ~ dunif(0, 10)
  }
  rho ~ dunif(-1, 1)
})

# (a) 書的設定：σ_c² 固定 0.001（sd_c 當資料給），cross 的分配完全已知，要寫進 latent
dat_fixed <- list(y = y, N = n, J = 20, mf = main_factor, sd_c = sqrt(0.001))
t0 <- proc.time()[["elapsed"]]
fit_a <- jaba_ml(code, dat_fixed, latent = c("z1", "z2", "cross"))
sec_a <- proc.time()[["elapsed"]] - t0
print(fit_a)
cat("fixed sigma2 seconds (build + fit):", sec_a, "\n")

# (b) σ_c 估計（經驗貝氏 BSEM），先驗照 RTMB 的 ELGM：half-normal(0, 0.5)
code_b <- quote({
  for (i in 1:N) {
    z1[i] ~ dnorm(0, sd = 1)
    z2[i] ~ dnorm(0, sd = 1)
    f[i, 1] <- z1[i]
    f[i, 2] <- rho * z1[i] + sqrt(1 - rho^2) * z2[i]
    for (j in 1:J) {
      y[i, j] ~ dnorm(nu[j] + lam[j] * f[i, mf[j]] + cross[j] * f[i, 3 - mf[j]], sd = theta[j])
    }
  }
  for (j in 1:J) {
    cross[j] ~ dnorm(0, sd = sd_c)
    nu[j] ~ dnorm(0, sd = 10)
    lam[j] ~ dnorm(0, sd = 10)
    theta[j] ~ dunif(0, 10)
  }
  rho ~ dunif(-1, 1)
  sd_c ~ T(dnorm(0, sd = 0.5), 0, Inf)
})
dat_est <- list(y = y, N = n, J = 20, mf = main_factor)
t0 <- proc.time()[["elapsed"]]
fit_b <- jaba_ml(code_b, dat_est, latent = c("z1", "z2"))
sec_b <- proc.time()[["elapsed"]] - t0
print(fit_b)
sm_b <- summary(fit_b)
print(sm_b |> filter(grepl("rho|sd_c", par)))
cat("estimated sigma_c seconds (build + fit):", sec_b, "\n")

# 比較：交叉負荷的 Laplace 眾數。cross 連到所有人，jaba_casewise() 會把整份資料當成一個單位
# （10,020 維），所以直接從 RTMB 物件取內層眾數
cw_try <- tryCatch(jaba_casewise(fit_a), error = function(e) conditionMessage(e))
if (is.character(cw_try)) cat("jaba_casewise failed:", cw_try, "\n")
inner_mode <- function(fit) {
  obj <- fit$model$obj
  obj$fn(fit$par)
  obj$env$parList(fit$par, obj$env$last.par)
}
cross_a <- inner_mode(fit_a)$cross
cross_b <- inner_mode(fit_b)$cross
tab_cross <- read.csv(file.path(ex_dir, "report/table_cross_loadings.csv"))
est_rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
fit_rtmb <- read.csv(file.path(ex_dir, "report/fit.csv"))
book <- read.csv(file.path(ex_dir, "report/table_book.csv"))

va <- jaba_values(fit_a)
vb <- jaba_values(fit_b)
out <- bind_rows(
  tibble(setting = "sigma2 fixed 0.001", parameter = paste0("cross_", tab_cross$on_factor, "_", tab_cross$item),
    jaba_ml = cross_a, rtmb_ml = tab_cross$lemml_fixed_0.001),
  tibble(setting = "sigma2 fixed 0.001", parameter = "rho_F1F2", jaba_ml = va$rho,
    rtmb_ml = est_rtmb$estimate[est_rtmb$method == "LE-MML (sigma2 = 0.001 fixed)"]),
  tibble(setting = "sigma2 fixed 0.001", parameter = "-logLik", jaba_ml = -as.numeric(logLik(fit_a)),
    rtmb_ml = fit_rtmb$nll[fit_rtmb$method == "LE-MML (sigma2 fixed 0.001)"]),
  tibble(setting = "sigma_c estimated", parameter = paste0("cross_", tab_cross$on_factor, "_", tab_cross$item),
    jaba_ml = cross_b, rtmb_ml = tab_cross$lemml_sd_estimated),
  tibble(setting = "sigma_c estimated", parameter = c("rho_F1F2", "sd_c"), jaba_ml = c(vb$rho, vb$sd_c),
    rtmb_ml = c(est_rtmb$estimate[est_rtmb$method == "LE-MML (sigma_c estimated)" & est_rtmb$parameter == "rho_F1F2"],
      est_rtmb$estimate[est_rtmb$method == "LE-MML (sigma_c estimated)" & est_rtmb$parameter == "sd_c"])),
  tibble(setting = "sigma_c estimated", parameter = "-logLik", jaba_ml = -as.numeric(logLik(fit_b)),
    rtmb_ml = fit_rtmb$nll[fit_rtmb$method == "LE-MML (sigma_c estimated)"])
) |>
  mutate(diff = jaba_ml - rtmb_ml) |>
  left_join(book |> mutate(setting = "sigma2 fixed 0.001") |>
    select(setting, parameter, book_value), by = c("setting", "parameter")) |>
  mutate(book_sd = NA_real_, diff_in_book_sd = NA_real_) |>
  select(setting, parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd)
print(out, n = Inf, width = Inf)
write.csv(out, out_csv, row.names = FALSE)
cat("book: only population values (no SD); book_value column = population value\n")
cat("ELGM: skipped (62 outer parameters > 6)\n")
