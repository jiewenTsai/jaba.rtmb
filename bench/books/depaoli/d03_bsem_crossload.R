# Depaoli (2021) 例 11.5：BSEM 近零交叉負荷（模擬兩因素 CFA），jaba 版
# 因素分數解析積掉（y_i ~ MVN(ν, Λ(c) Φ Λ(c)' + Θ)），交叉負荷 c 放 Laplace，和 RTMB 版同一個概似。
# 第一種寫法（因素分數 z1、z2 也當潛在變數）見 d03_bsem_crossload_factorscores.R：
# jaba 把 z 和 c 一起放 Laplace，c × f 是乘積，聯合 Laplace 不精確，−logLik 差 2.5，σ_c 估計版不收斂
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "depaoli/d03_bsem_crossload")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/depaoli/d03_bsem_crossload.csv"

# 資料：和 model.R 的 simulate_bsem() 一樣（seed 20261130）
main_factor <- rep(1:2, each = 10)
set.seed(20261130)
n <- 5000
lambda_true <- matrix(0, 20, 2)
lambda_true[cbind(1:20, main_factor)] <- 1
lambda_true[11:15, 1] <- c(0.05, 0.15, 0.25, 0.35, 0.45)
eta <- matrix(rnorm(n * 2), n, 2)
y <- eta %*% t(lambda_true) + matrix(rnorm(n * 20), n, 20)

# BUGS 模式：L1、L2 是兩個因素的負荷欄；主因素放 lam，另一個因素放 cross
code_body <- quote({
  for (i in 1:N) {
    y[i, 1:J] ~ dmnorm(nu[1:J], cov = Sig[1:J, 1:J])
  }
  for (j in 1:J) {
    cross[j] ~ dnorm(0, sd = sd_c)
    nu[j] ~ dnorm(0, sd = 10)
    lam[j] ~ dnorm(0, sd = 10)
    theta[j] ~ dunif(0, 10)
    L1[j] <- lam[j] * m1[j] + cross[j] * m2[j]
    L2[j] <- lam[j] * m2[j] + cross[j] * m1[j]
  }
  for (j in 1:J) {
    for (k in 1:J) {
      Sig[j, k] <- L1[j] * L1[k] + L2[j] * L2[k] + rho * (L1[j] * L2[k] + L2[j] * L1[k]) +
        I20[j, k] * theta[j]^2
    }
  }
  rho ~ dunif(-1, 1)
})
code_fixed <- eval(substitute(quote(B), list(B = code_body)))
body_est <- code_body
body_est[[length(body_est) + 1]] <- quote(sd_c ~ T(dnorm(0, sd = 0.5), 0, Inf))
code_est <- eval(substitute(quote(B), list(B = body_est)))

base <- list(y = y, N = n, J = 20, m1 = as.numeric(main_factor == 1), m2 = as.numeric(main_factor == 2),
  I20 = diag(20))
# 起始值：先驗抽的 ρ、θ 可能讓 Σ 不正定（實測 d05 的同型寫法第一步就 NaN），所以給
inits <- list(nu = colMeans(y), lam = rep(0.9, 20), theta = rep(1, 20), rho = 0)

# (a) 書的設定：σ_c² 固定 0.001（sd_c 當資料給），cross 的分配完全已知，寫進 latent
t0 <- proc.time()[["elapsed"]]
fit_a <- jaba_ml(code_fixed, c(base, list(sd_c = sqrt(0.001))), latent = "cross", inits = inits)
sec_a <- proc.time()[["elapsed"]] - t0
print(fit_a)
cat("fixed sigma2 seconds (build + fit):", sec_a, "\n")

# (b) σ_c 估計（經驗貝氏 BSEM），先驗照 RTMB 的 ELGM：half-normal(0, 0.5)
t0 <- proc.time()[["elapsed"]]
fit_b <- jaba_ml(code_est, base, inits = c(inits, list(sd_c = 0.1)))
sec_b <- proc.time()[["elapsed"]] - t0
print(fit_b)
sm_b <- summary(fit_b)
print(sm_b |> filter(grepl("rho|sd_c", par)))
cat("estimated sigma_c seconds (build + fit):", sec_b, "\n")

# 交叉負荷的 Laplace 眾數：從 RTMB 物件取（jaba_values() 只給外層參數）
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
