# Kruschke DBDA2 §17.3 個體內多筆觀測的階層線性迴歸（標準化尺度），用 jaba 重寫
# RTMB 版：非中心化 β0_j = μ0 + σ0 z0_j、β1_j = μ1 + σ1 z1_j，二維 SR；t 版另有 log(ν − 1)
# 這裡照書寫成中心化（β0[j] ~ dnorm(μ0, sd = σ0)），讓 jaba 自己認出潛在變數
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
library(tidyverse)
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "kruschke/k17_hier_regression")
out_dir <- "~/.claude/jobs/0338e0c6/tmp/books/kruschke"

raw <- read_csv(file.path(book_dir, "data/kruschke_HierLinRegressData.csv"), show_col_types = FALSE)
subj <- as.integer(factor(raw$Subj))
dat <- list(
  zx = (raw$X - mean(raw$X)) / sd(raw$X),
  zy = (raw$Y - mean(raw$Y)) / sd(raw$Y),
  subj = subj,
  N = nrow(raw),
  S = max(subj)
)

# 書的 t 版（JAGS 碼照抄，精準度改成 sd =）
code_t <- quote({
  for (i in 1:N) {
    zy[i] ~ dt(b0[subj[i]] + b1[subj[i]] * zx[i], sigma = zsigma, df = nu)
  }
  for (j in 1:S) {
    b0[j] ~ dnorm(mu0, sd = sigma0)
    b1[j] ~ dnorm(mu1, sd = sigma1)
  }
  mu0 ~ dnorm(0, sd = 10)
  mu1 ~ dnorm(0, sd = 10)
  sigma0 ~ dunif(1.0E-3, 1.0E+3)
  sigma1 ~ dunif(1.0E-3, 1.0E+3)
  zsigma ~ dunif(1.0E-3, 1.0E+3)
  nu <- nu_m1 + 1
  nu_m1 ~ dexp(1 / 29)
})

# 常態對照版（RTMB 版用它對 lmer）
code_n <- quote({
  for (i in 1:N) {
    zy[i] ~ dnorm(b0[subj[i]] + b1[subj[i]] * zx[i], sd = zsigma)
  }
  for (j in 1:S) {
    b0[j] ~ dnorm(mu0, sd = sigma0)
    b1[j] ~ dnorm(mu1, sd = sigma1)
  }
  mu0 ~ dnorm(0, sd = 10)
  mu1 ~ dnorm(0, sd = 10)
  sigma0 ~ dunif(1.0E-3, 1.0E+3)
  sigma1 ~ dunif(1.0E-3, 1.0E+3)
  zsigma ~ dunif(1.0E-3, 1.0E+3)
})

rtmb_est <- read_csv(file.path(ex_dir, "report/estimates.csv"), show_col_types = FALSE)
rtmb_fit <- read_csv(file.path(ex_dir, "report/fit.csv"), show_col_types = FALSE)

# jaba 名稱 → RTMB 名稱；正值參數一律換成 log 尺度
to_log_tab <- function(fit) {
  sm <- summary(fit)
  print(sm)
  tibble(par = sm$par, est = sm$est, se = sm$se) |>
    mutate(
      is_log = str_detect(par, "^log\\("),
      base = str_replace(par, "^log\\((.*)\\)$", "\\1"),
      need_log = !is_log & base %in% c("sigma0", "sigma1", "zsigma", "nu_m1"),
      est_log = if_else(need_log, log(est), est),
      se_log = if_else(need_log, se / est, se),
      parameter = recode(base, sigma0 = "log_sigma0", sigma1 = "log_sigma1", zsigma = "log_sigma",
        nu_m1 = "log_nu_m1")
    ) |>
    select(parameter, jaba_ml = est_log, jaba_se = se_log)
}

compare <- function(fit, method, label) {
  ref <- rtmb_est |>
    filter(method == !!method) |>
    select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd)
  nll_ref <- rtmb_fit$nll[rtmb_fit$method == method]
  to_log_tab(fit) |>
    left_join(ref, by = "parameter") |>
    mutate(diff = jaba_ml - rtmb_ml, diff_in_se = diff / rtmb_se) |>
    bind_rows(tibble(parameter = "-logLik", jaba_ml = fit$nll, rtmb_ml = nll_ref, diff = fit$nll - nll_ref)) |>
    mutate(model = label)
}

t0 <- proc.time()[["elapsed"]]
fit_n <- jaba_ml(code_n, dat)
sec_n <- proc.time()[["elapsed"]] - t0
print(fit_n)
cmp_n <- compare(fit_n, "normal: LE-MML (SR)", "normal")

t0 <- proc.time()[["elapsed"]]
fit_t <- jaba_ml(code_t, dat)
sec_t <- proc.time()[["elapsed"]] - t0
print(fit_t)
cmp_t <- compare(fit_t, "t: LE-MML (SR)", "t (no inits)")

# 不給 inits 時從 dunif(1e-3, 1e3) 的先驗挑起點（σ 約數百），最佳化停在很遠的地方；給 inits 再跑一次
t0 <- proc.time()[["elapsed"]]
fit_t2 <- jaba_ml(code_t, dat, inits = list(sigma0 = 1, sigma1 = 0.3, zsigma = 0.5, nu_m1 = 10))
sec_t2 <- proc.time()[["elapsed"]] - t0
print(fit_t2)
cmp_t <- bind_rows(cmp_t, compare(fit_t2, "t: LE-MML (SR)", "t (inits)"))

# 原尺度的群體斜率 β1_μ = μ1 · sd(Y) / sd(X)（書式 17.2）
slope_orig <- function(fit) {
  sm <- summary(fit)
  sm$est[sm$par == "mu1"] * sd(raw$Y) / sd(raw$X)
}
book_rows <- tibble(
  parameter = "beta1_mu (original scale; book: clearly positive, no number)",
  model = c("normal", "t (no inits)", "t (inits)"),
  jaba_ml = c(slope_orig(fit_n), slope_orig(fit_t), slope_orig(fit_t2)),
  rtmb_ml = c(3.09625467545492, NA, NA)
) |>
  mutate(diff = jaba_ml - rtmb_ml)

out <- bind_rows(cmp_n, cmp_t, book_rows) |>
  mutate(book_value = NA_real_, book_sd = NA_real_, diff_in_book_sd = NA_real_) |>
  select(parameter, model, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, everything())
print(as.data.frame(out), digits = 7)
cat("ML seconds: normal", sec_n, " t", sec_t, " t with inits", sec_t2, "\n")

# ELGM：t 版外層 6 個參數（μ0、μ1、σ0、σ1、σ、ν − 1），ML 少於 30 秒才跑
elgm_rows <- tibble()
if (sec_t < 30) {
  t0 <- proc.time()[["elapsed"]]
  fit_b <- jaba_elgm(code_t, dat)
  sec_b <- proc.time()[["elapsed"]] - t0
  print(fit_b)
  cat("ELGM seconds:", sec_b, "\n")
  # RTMB 報 log 尺度的平均與 SD；jaba 的 dunif 參數不在 log 尺度，用 jaba_moment() 算 E[log σ]
  par_names <- fit_b$summary$par
  cat("ELGM par names:", par_names, "\n")
  log_of <- function(p, nm) {
    if (paste0("log(", nm, ")") %in% names(p)) p[[paste0("log(", nm, ")")]] else log(p[[nm]])
  }
  f_log <- function(p) {
    c(p[["mu0"]], p[["mu1"]], log_of(p, "sigma0"), log_of(p, "sigma1"), log_of(p, "zsigma"), log_of(p, "nu_m1"))
  }
  m1 <- jaba_moment(fit_b, f_log)
  m2 <- jaba_moment(fit_b, function(p) f_log(p)^2)
  rtmb_b <- rtmb_est |>
    filter(method == "t: ELGM (AGHQ k = 3 moments)")
  rtmb_rep <- rtmb_est |>
    filter(method == "t: ELGM reported (slice where flagged)")
  elgm_rows <- tibble(
    parameter = paste("ELGM", c("mu0", "mu1", "log_sigma0", "log_sigma1", "log_sigma", "log_nu_m1")),
    model = "t",
    jaba_ml = m1,
    jaba_se = sqrt(m2 - m1^2),
    rtmb_ml = rtmb_b$estimate,
    rtmb_se = rtmb_b$se_or_sd
  ) |>
    mutate(diff = jaba_ml - rtmb_ml, diff_in_se = diff / rtmb_se)
  print(as.data.frame(elgm_rows), digits = 5)
  print(rtmb_rep)
} else {
  cat("ELGM: 略過（ML 超過 30 秒）\n")
}
write_csv(bind_rows(out, elgm_rows), file.path(out_dir, "k17_hier_regression.csv"))
