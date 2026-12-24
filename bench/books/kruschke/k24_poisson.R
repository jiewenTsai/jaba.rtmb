# Kruschke DBDA2 Ch 24 計數依變數（雙因子列聯表的 Poisson-exponential 模式），用 jaba 重寫
# RTMB 版：log λ_rc = a0 + σ1 v1_r + σ2 v2_c + σ12 z_rc；z（每格）用 SR、v1、v2 用 Laplace
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
library(tidyverse)
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "kruschke/k24_poisson")
out_dir <- "~/.claude/jobs/0338e0c6/tmp/books/kruschke"

load_counts <- function(dataset) {
  if (dataset == "hair_eye") {
    raw <- read_csv(file.path(book_dir, "data/kruschke_HairEyeColor.csv"), show_col_types = FALSE)
    row_f <- factor(raw$Hair)
    col_f <- factor(raw$Eye)
    y <- raw$Count
  } else {
    raw <- read_csv(file.path(book_dir, "data/kruschke_FourByFourCount.csv"), show_col_types = FALSE)
    row_f <- factor(raw$A)
    col_f <- factor(raw$B)
    y <- raw$Count * 3
  }
  n_cell <- length(y)
  # 書的先驗常數：yLogMean、yLogSD；σ ~ Gamma(mode = yLogSD, sd = 2 yLogSD)
  y_log_mean <- log(sum(y) / n_cell)
  y_log_sd <- log(sd(c(rep(0, n_cell - 1), sum(y))))
  sd_g <- 2 * y_log_sd
  rate <- (y_log_sd + sqrt(y_log_sd^2 + 4 * sd_g^2)) / (2 * sd_g^2)
  shape <- 1 + y_log_sd * rate
  list(
    y = y, row = as.integer(row_f), col = as.integer(col_f),
    R = nlevels(row_f), C = nlevels(col_f), N = n_cell,
    y_log_mean = y_log_mean, a0_sd = 2 * y_log_sd, g_shape = shape, g_rate = rate
  )
}

# 書的模式（中心化，和 JAGS 碼一樣；書的 sum-to-zero 轉換是事後的，不影響概似）
code <- quote({
  for (i in 1:N) {
    y[i] ~ dpois(exp(a0 + a1[row[i]] + a2[col[i]] + a12[i]))
    a12[i] ~ dnorm(0, sd = s12)
  }
  for (r in 1:R) {
    a1[r] ~ dnorm(0, sd = s1)
  }
  for (c in 1:C) {
    a2[c] ~ dnorm(0, sd = s2)
  }
  a0 ~ dnorm(y_log_mean, sd = a0_sd)
  s1 ~ dgamma(g_shape, g_rate)
  s2 ~ dgamma(g_shape, g_rate)
  s12 ~ dgamma(g_shape, g_rate)
})

# 非中心化版：交互作用的格點放在 z 上（和 RTMB 的 LE-MML 一樣，z 用 SR、v 用 Laplace）
code_nc <- quote({
  for (i in 1:N) {
    y[i] ~ dpois(exp(a0 + s1 * v1[row[i]] + s2 * v2[col[i]] + s12 * z[i]))
    z[i] ~ dnorm(0, sd = 1)
  }
  for (r in 1:R) {
    v1[r] ~ dnorm(0, sd = 1)
  }
  for (c in 1:C) {
    v2[c] ~ dnorm(0, sd = 1)
  }
  a0 ~ dnorm(y_log_mean, sd = a0_sd)
  s1 ~ dgamma(g_shape, g_rate)
  s2 ~ dgamma(g_shape, g_rate)
  s12 ~ dgamma(g_shape, g_rate)
})

rtmb_est <- read_csv(file.path(ex_dir, "report/estimates.csv"), show_col_types = FALSE)
rtmb_fit <- read_csv(file.path(ex_dir, "report/fit.csv"), show_col_types = FALSE)

tab_of <- function(fit) {
  sm <- summary(fit)
  print(sm)
  tibble(par = sm$par, jaba_ml = sm$est, jaba_se = sm$se) |>
    mutate(parameter = par |>
      str_replace("^log\\(s1\\)$", "log_sigma1") |>
      str_replace("^log\\(s2\\)$", "log_sigma2") |>
      str_replace("^log\\(s12\\)$", "log_sigma12")) |>
    select(-par)
}
compare <- function(fit, method, label) {
  ref <- rtmb_est |>
    filter(method == !!method) |>
    select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd)
  nll_ref <- rtmb_fit$nll[rtmb_fit$method == method]
  tab_of(fit) |>
    left_join(ref, by = "parameter") |>
    mutate(diff = jaba_ml - rtmb_ml, diff_in_se = diff / rtmb_se) |>
    bind_rows(tibble(parameter = "-logLik", jaba_ml = fit$nll, rtmb_ml = nll_ref, diff = fit$nll - nll_ref)) |>
    mutate(variant = label)
}

dat_he <- load_counts("hair_eye")
dat_44 <- load_counts("four_by_four")

# (1) 簡易介面：書的中心化寫法，jaba 自動決定分層
t0 <- proc.time()[["elapsed"]]
fit_he <- jaba_ml(code, dat_he)
sec_he <- proc.time()[["elapsed"]] - t0
print(fit_he)
cmp_he_auto <- compare(fit_he, "hair-eye: all-Laplace", "hair-eye auto vs RTMB all-Laplace")
cmp_he_auto2 <- compare(fit_he, "hair-eye: LE-MML (SR by 0.05)", "hair-eye auto vs RTMB LE-MML")

# (2) 指定分層：非中心化，z 用 SR（格寬 0.05，和 RTMB 一樣），v 用 Laplace
t0 <- proc.time()[["elapsed"]]
fit_he_sr <- jaba_ml(code_nc, dat_he, latent = list(sr = "z", random = c("v1", "v2")),
  sr_grid = seq(-7, 7, 0.05))
sec_he_sr <- proc.time()[["elapsed"]] - t0
print(fit_he_sr)
cmp_he_sr <- compare(fit_he_sr, "hair-eye: LE-MML (SR by 0.05)", "hair-eye SR(z, 0.05) + Laplace(v)")

# (2b) 同上但用預設格寬 0.2（RTMB 版說 0.2 太粗、不收斂）
fit_he_sr2 <- tryCatch(jaba_ml(code_nc, dat_he, latent = list(sr = "z", random = c("v1", "v2"))),
  error = function(e) {
    cat("SR 0.2 error:", conditionMessage(e), "\n")
    NULL
  })
if (!is.null(fit_he_sr2)) {
  print(fit_he_sr2)
}
cmp_he_sr2 <- if (is.null(fit_he_sr2)) tibble() else
  compare(fit_he_sr2, "hair-eye: LE-MML (SR by 0.2, too coarse)", "hair-eye SR(z, 0.2 default) + Laplace(v)")

# (3) 4 × 4 表：ML 的三個 σ 都跑到 0（RTMB 也是）
t0 <- proc.time()[["elapsed"]]
fit_44 <- tryCatch(jaba_ml(code, dat_44), error = function(e) {
  cat("4x4 error:", conditionMessage(e), "\n")
  NULL
})
sec_44 <- proc.time()[["elapsed"]] - t0
cmp_44 <- tibble()
if (!is.null(fit_44)) {
  print(fit_44)
  cmp_44 <- compare(fit_44, "4x4: all-Laplace", "4x4 auto vs RTMB all-Laplace")
}

out <- bind_rows(cmp_he_sr, cmp_he_auto, cmp_he_auto2, cmp_he_sr2, cmp_44) |>
  mutate(book_value = NA_real_, book_sd = NA_real_, diff_in_book_sd = NA_real_) |>
  select(parameter, variant, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, everything())
print(as.data.frame(out), digits = 7)
cat("ML seconds: hair-eye auto", sec_he, " SR", sec_he_sr, " 4x4", sec_44, "\n")

# ELGM（外層 4 個：a0、s1、s2、s12）。書沒有數字，和 RTMB 的 ELGM（a0 平坦、放 Laplace 層）比
elgm_rows <- tibble()
if (sec_he < 30) {
  t0 <- proc.time()[["elapsed"]]
  fit_b <- jaba_elgm(code, dat_he)
  sec_b <- proc.time()[["elapsed"]] - t0
  print(fit_b)
  cat("ELGM seconds:", sec_b, "\n")
  bs <- fit_b$summary
  ref_b <- rtmb_est |>
    filter(method == "hair-eye: ELGM") |>
    select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd)
  elgm_rows <- tibble(par = bs$par, jaba_ml = bs$mean, jaba_se = bs$sd) |>
    mutate(parameter = par |>
      str_replace("^log\\(s1\\)$", "log_sigma1") |>
      str_replace("^log\\(s2\\)$", "log_sigma2") |>
      str_replace("^log\\(s12\\)$", "log_sigma12")) |>
    select(-par) |>
    left_join(ref_b, by = "parameter") |>
    mutate(diff = jaba_ml - rtmb_ml, diff_in_se = diff / rtmb_se, variant = "hair-eye ELGM (k = 3)")
  print(as.data.frame(elgm_rows), digits = 5)
  # 4x4 的 ELGM：ML 退化，但後驗是 proper（書的 gamma 先驗），RTMB 版有數字
  fit_b44 <- tryCatch(jaba_elgm(code, dat_44), error = function(e) {
    cat("4x4 ELGM error:", conditionMessage(e), "\n")
    NULL
  })
  if (!is.null(fit_b44)) {
    print(fit_b44)
    ref_b44 <- rtmb_est |>
      filter(method == "4x4: ELGM (cells by Laplace)") |>
      select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd)
    bs44 <- fit_b44$summary
    elgm44 <- tibble(par = bs44$par, jaba_ml = bs44$mean, jaba_se = bs44$sd) |>
      mutate(parameter = par |>
        str_replace("^log\\(s1\\)$", "log_sigma1") |>
        str_replace("^log\\(s2\\)$", "log_sigma2") |>
        str_replace("^log\\(s12\\)$", "log_sigma12")) |>
      select(-par) |>
      left_join(ref_b44, by = "parameter") |>
      mutate(diff = jaba_ml - rtmb_ml, diff_in_se = diff / rtmb_se, variant = "4x4 ELGM (k = 3)")
    print(as.data.frame(elgm44), digits = 5)
    elgm_rows <- bind_rows(elgm_rows, elgm44)
  }
}
write_csv(bind_rows(out, elgm_rows), file.path(out_dir, "k24_poisson.csv"))
