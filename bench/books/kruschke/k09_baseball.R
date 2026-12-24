# Kruschke DBDA2 §9.5.1 棒球打擊率，用 jaba 重寫
# RTMB 版：logit θ_i = β0 + u_c + σ_{p,c} z_i，z_i ~ N(0, 1)（SR），u_c ~ N(0, σ_u)（Laplace）
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
library(tidyverse)
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "kruschke/k09_baseball")
out_dir <- "~/.claude/jobs/0338e0c6/tmp/books/kruschke"

raw <- read_csv(file.path(book_dir, "data/kruschke_BattingAverage.csv"), show_col_types = FALSE)
dat <- list(
  y = raw$Hits,
  n = raw$AtBats,
  pos = raw$PriPosNumber,
  N = nrow(raw),
  C = max(raw$PriPosNumber)
)
pos_name <- as.vector(tapply(raw$PriPos, raw$PriPosNumber, unique))

# BUGS 模式（先驗照 RTMB 版的 ELGM：β0 平坦，log σ_u ~ N(log 0.5, 1)，log σ_{p,c} ~ N(log 0.2, 1)）
code <- quote({
  for (i in 1:N) {
    z[i] ~ dnorm(0, sd = 1)
    y[i] ~ dbin(ilogit(b0 + u[pos[i]] + sigma_p[pos[i]] * z[i]), n[i])
  }
  for (c in 1:C) {
    u[c] ~ dnorm(0, sd = sigma_u)
    sigma_p[c] ~ dlnorm(log(0.2), sdlog = 1)
  }
  b0 ~ dflat()
  sigma_u ~ dlnorm(log(0.5), sdlog = 1)
})

# 參照
rtmb_est <- read_csv(file.path(ex_dir, "report/estimates.csv"), show_col_types = FALSE)
rtmb_fit <- read_csv(file.path(ex_dir, "report/fit.csv"), show_col_types = FALSE)
rtmb_ml <- rtmb_est |>
  filter(method == "LE-MML") |>
  select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd)
rtmb_lap <- rtmb_est |>
  filter(method == "all-Laplace") |>
  select(parameter, rtmb_lap = estimate)
nll_lemml <- rtmb_fit$nll[rtmb_fit$method == "LE-MML"]
nll_lap <- rtmb_fit$nll[rtmb_fit$method == "all-Laplace"]

# jaba summary 的名稱 → RTMB 的名稱（log(sigma_p[1]) → log_sigma_p[1]，b0 → beta0）
rename_par <- function(p) {
  p |>
    str_replace("^log\\((.*)\\)$", "log_\\1") |>
    str_replace("^b0$", "beta0")
}
tab_of <- function(fit) {
  sm <- summary(fit)
  tibble(parameter = rename_par(sm$par), jaba_ml = sm$est, jaba_se = sm$se)
}

# (1) 簡易介面：只寫 latent = "z"
t0 <- proc.time()[["elapsed"]]
fit_auto <- jaba_ml(code, dat, latent = "z")
sec_auto <- proc.time()[["elapsed"]] - t0
print(fit_auto)
tab_auto <- tab_of(fit_auto)

# (2) 指定分層：z 用 SR（固定格點，和 RTMB 的 LE-MML 一樣），u 用 Laplace
t0 <- proc.time()[["elapsed"]]
fit_sr <- jaba_ml(code, dat, latent = list(sr = "z", random = "u"))
sec_sr <- proc.time()[["elapsed"]] - t0
print(fit_sr)
tab_sr <- tab_of(fit_sr)

cmp_auto <- tab_auto |>
  left_join(rtmb_ml, by = "parameter") |>
  left_join(rtmb_lap, by = "parameter") |>
  mutate(variant = "auto", diff = jaba_ml - rtmb_ml, diff_in_se = diff / rtmb_se,
    diff_vs_all_laplace = jaba_ml - rtmb_lap)
cmp_sr <- tab_sr |>
  left_join(rtmb_ml, by = "parameter") |>
  left_join(rtmb_lap, by = "parameter") |>
  mutate(variant = "sr_z_random_u", diff = jaba_ml - rtmb_ml, diff_in_se = diff / rtmb_se,
    diff_vs_all_laplace = jaba_ml - rtmb_lap)
nll_rows <- tibble(
  parameter = "-logLik",
  variant = c("auto", "sr_z_random_u"),
  jaba_ml = c(fit_auto$nll, fit_sr$nll),
  rtmb_ml = nll_lemml,
  rtmb_lap = nll_lap
) |>
  mutate(diff = jaba_ml - rtmb_ml, diff_vs_all_laplace = jaba_ml - rtmb_lap)

# 書：位置層的眾數（logit-常態在 θ 尺度上的眾數），用 RTMB 的 logitnormal_mode()
logitnormal_mode <- function(m, s, n_iter = 200) {
  x <- m
  for (i in seq_len(n_iter)) {
    x <- m + s^2 * (2 * plogis(x) - 1)
  }
  plogis(x)
}
book <- read_csv(file.path(ex_dir, "report/table_book.csv"), show_col_types = FALSE) |>
  filter(rtmb_method == "LE-MML")
book_rows <- map_dfr(list(list(name = "sr_z_random_u", fit = fit_sr), list(name = "auto", fit = fit_auto)), function(v) {
  vals <- jaba_values(v$fit)
  # u 的條件眾數：從 Laplace 層讀（random 層才有）；沒有的話用 casewise
  # Laplace 層的條件眾數：jaba 沒有直接的函數，從 RTMB 物件讀
  obj <- v$fit$model$obj
  obj$fn(v$fit$par)
  par_all <- obj$env$last.par
  cat(v$name, "names in last.par:", unique(names(par_all)), "\n")
  u_hat <- unname(par_all[names(par_all) == "u"])
  if (length(u_hat) != dat$C) u_hat <- rep(NA_real_, dat$C)
  m <- vals$b0 + u_hat
  modes <- logitnormal_mode(m, vals$sigma_p)
  tibble(parameter = pos_name, variant = v$name, jaba_ml = as.vector(modes))
})
print(book_rows)
book_cmp <- book_rows |>
  inner_join(book |> select(parameter, rtmb_ml = rtmb_value, book_value, book_sd = book_sd_or_se), by = "parameter") |>
  mutate(diff = jaba_ml - rtmb_ml, diff_in_book_sd = (jaba_ml - book_value) / book_sd)

out <- bind_rows(cmp_sr, cmp_auto, nll_rows, book_cmp) |>
  select(parameter, variant, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, everything())
print(as.data.frame(out), digits = 6)
cat("seconds: auto", sec_auto, " sr", sec_sr, "\n")
write_csv(out, file.path(out_dir, "k09_baseball.csv"))
cat("ELGM: 略過（jaba 的外層有 11 個參數 > 6）\n")
