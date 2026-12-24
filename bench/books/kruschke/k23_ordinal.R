# Kruschke DBDA2 §23.4.3 電影評分（序位 probit），用 jaba 重寫
# 照書的辨識：兩端閾值固定 θ_1 = 1.5、θ_6 = 6.5，σ 自由。
# 書的 JAGS 碼用 max(0, ·) 防止閾值倒置；這裡拿掉（不可微，ML 的解本來就有序）
# 模式 A（書）：μ_i = β0 + β_len zLength + β_year zYear
# 模式 B（RTMB 版的延伸）：年代隨機截距取代線性年份，u_d ~ N(0, τ)
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
library(tidyverse)
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "kruschke/k23_ordinal")
out_dir <- "~/.claude/jobs/0338e0c6/tmp/books/kruschke"

raw <- read_csv(file.path(book_dir, "data/kruschke_Movies.csv"), show_col_types = FALSE)
rating <- as.integer(round(2 * raw$Rating - 1))
decade_f <- factor(10 * floor(raw$Year / 10))
length_sd <- sd(raw$Length)
year_sd <- sd(raw$Year)
dat <- list(
  y = rating,
  z_length = (raw$Length - mean(raw$Length)) / length_sd,
  z_year = (raw$Year - mean(raw$Year)) / year_sd,
  decade = decade_f,
  N = length(rating),
  K = 7,
  D = nlevels(decade_f)
)

# 模式 A：書的 JAGS 碼（Jags-Yord-XmetMulti-Mnormal），先驗照抄
code_a <- quote({
  for (i in 1:N) {
    mu[i] <- b0 + b_len * z_length[i] + b_year * z_year[i]
    y[i] ~ dcat(pr[i, 1:K])
    pr[i, 1] <- phi((thresh[1] - mu[i]) / sigma)
    for (k in 2:(K - 1)) {
      pr[i, k] <- phi((thresh[k] - mu[i]) / sigma) - phi((thresh[k - 1] - mu[i]) / sigma)
    }
    pr[i, K] <- 1 - phi((thresh[K - 1] - mu[i]) / sigma)
  }
  b0 ~ dnorm((1 + K) / 2, sd = K)
  b_len ~ dnorm(0, sd = K)
  b_year ~ dnorm(0, sd = K)
  sigma ~ dunif(K / 1000, K * 10)
  thresh[1] <- 1.5
  for (k in 2:(K - 2)) {
    thresh[k] ~ dnorm(k + 0.5, sd = 2)
  }
  thresh[K - 1] <- K - 0.5
})

# 模式 B：年代隨機截距（RTMB 版的延伸，書上沒有）
code_b <- quote({
  for (i in 1:N) {
    mu[i] <- b0 + b_len * z_length[i] + u[decade[i]]
    y[i] ~ dcat(pr[i, 1:K])
    pr[i, 1] <- phi((thresh[1] - mu[i]) / sigma)
    for (k in 2:(K - 1)) {
      pr[i, k] <- phi((thresh[k] - mu[i]) / sigma) - phi((thresh[k - 1] - mu[i]) / sigma)
    }
    pr[i, K] <- 1 - phi((thresh[K - 1] - mu[i]) / sigma)
  }
  for (d in 1:D) {
    u[d] ~ dnorm(0, sd = tau)
  }
  b0 ~ dnorm((1 + K) / 2, sd = K)
  b_len ~ dnorm(0, sd = K)
  sigma ~ dunif(K / 1000, K * 10)
  tau ~ dunif(0, K * 10)
  thresh[1] <- 1.5
  for (k in 2:(K - 2)) {
    thresh[k] ~ dnorm(k + 0.5, sd = 2)
  }
  thresh[K - 1] <- K - 0.5
})

rtmb_est <- read_csv(file.path(ex_dir, "report/estimates.csv"), show_col_types = FALSE)
rtmb_fit <- read_csv(file.path(ex_dir, "report/fit.csv"), show_col_types = FALSE)

# jaba 的估計值（原尺度）→ RTMB 的 Kruschke 尺度名稱
kruschke_tab <- function(fit, model) {
  sm <- summary(fit)
  print(sm)
  v <- jaba_values(fit)
  se_of <- function(nm) sm$se_orig[sm$par_orig == nm]
  out <- tibble(
    parameter = c("sigma_k", paste0("thresh_", 2:5), "mu0_k", "beta_length_k"),
    jaba_ml = c(v$sigma, v$thresh[2:5], v$b0, v$b_len / length_sd),
    jaba_se = c(se_of("sigma"), se_of("thresh[2]"), se_of("thresh[3]"), se_of("thresh[4]"), se_of("thresh[5]"),
      se_of("b0"), se_of("b_len") / length_sd)
  )
  if (model == "A") {
    out <- bind_rows(out, tibble(parameter = "beta_year_k", jaba_ml = v$b_year / year_sd,
      jaba_se = se_of("b_year") / year_sd))
  } else {
    # RTMB 的 log τ 在標準 probit 尺度上：τ_probit = τ_k / σ_k
    out <- bind_rows(out, tibble(parameter = "log_tau", jaba_ml = log(v$tau / v$sigma), jaba_se = NA_real_))
  }
  out
}

compare <- function(fit, model, method) {
  ref <- rtmb_est |>
    filter(method == !!method) |>
    select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd)
  nll_ref <- rtmb_fit$nll[rtmb_fit$method == method]
  kruschke_tab(fit, model) |>
    left_join(ref, by = "parameter") |>
    mutate(diff = jaba_ml - rtmb_ml, diff_in_se = diff / rtmb_se) |>
    bind_rows(tibble(parameter = "-logLik", jaba_ml = fit$nll, rtmb_ml = nll_ref, diff = fit$nll - nll_ref)) |>
    mutate(model = model)
}

# 簡易介面原樣（不給 inits）：記錄錯誤
try_fit <- function(...) {
  tryCatch(jaba_ml(...), error = function(e) {
    cat("ERROR:", conditionMessage(e), "\n")
    NULL
  })
}
mod_a <- jaba(code_a, dat)
cat("model A starting values (from priors):\n")
print(mod_a$obj$par)
cat("fn at start:", mod_a$obj$fn(mod_a$obj$par), "\n")
cat("gr at start:", mod_a$obj$gr(mod_a$obj$par), "\n")
fit_a0 <- try_fit(code_a, dat)

# 給有序的閾值與合理的 σ 當起點
inits_a <- list(b0 = 4, b_len = 0, b_year = 0, sigma = 1.5, thresh = c(NA, 2.5, 3.5, 4.5, 5.5, NA))
t0 <- proc.time()[["elapsed"]]
fit_a <- try_fit(code_a, dat, inits = inits_a)
sec_a <- proc.time()[["elapsed"]] - t0
if (!is.null(fit_a)) print(fit_a)
cmp_a <- if (is.null(fit_a)) tibble() else compare(fit_a, "A", "A: RTMB ML (standard id)")

fit_b0 <- try_fit(code_b, dat)
inits_b <- list(b0 = 4, b_len = 0, sigma = 1.5, tau = 0.3, thresh = c(NA, 2.5, 3.5, 4.5, 5.5, NA))
t0 <- proc.time()[["elapsed"]]
fit_b <- try_fit(code_b, dat, inits = inits_b)
sec_b <- proc.time()[["elapsed"]] - t0
if (!is.null(fit_b)) print(fit_b)
cmp_b <- if (is.null(fit_b)) tibble() else compare(fit_b, "B", "B: LE-MML")

# 另一種寫法：標準 probit 辨識（σ = 1、沒有截距），閾值 = 第一個 + 正的增量，排序自動成立
code_a_std <- quote({
  for (i in 1:N) {
    eta[i] <- b_len * z_length[i] + b_year * z_year[i]
    y[i] ~ dcat(pr[i, 1:K])
    pr[i, 1] <- phi(cut[1] - eta[i])
    for (k in 2:(K - 1)) {
      pr[i, k] <- phi(cut[k] - eta[i]) - phi(cut[k - 1] - eta[i])
    }
    pr[i, K] <- 1 - phi(cut[K - 1] - eta[i])
  }
  b_len ~ dnorm(0, sd = 10)
  b_year ~ dnorm(0, sd = 10)
  cut[1] ~ dnorm(0, sd = 10)
  for (k in 2:(K - 1)) {
    gap[k - 1] ~ dexp(1)
    cut[k] <- cut[k - 1] + gap[k - 1]
  }
})
mod_std <- jaba(code_a_std, dat)
cat("standard-id starting values (from priors):\n")
print(mod_std$obj$par)
cat("fn at start:", mod_std$obj$fn(mod_std$obj$par), "\n")
fit_std0 <- try_fit(code_a_std, dat)
if (!is.null(fit_std0)) {
  print(fit_std0)
  tryCatch(print(summary(fit_std0)), error = function(e) cat("summary ERROR:", conditionMessage(e), "\n"))
}
inits_std <- list(b_len = 0, b_year = 0, cut = c(-1.6, rep(NA, 5)), gap = rep(0.7, 5))
t0 <- proc.time()[["elapsed"]]
fit_a_std <- try_fit(code_a_std, dat, inits = inits_std)
sec_a_std <- proc.time()[["elapsed"]] - t0
cmp_a_std <- tibble()
if (!is.null(fit_a_std)) {
  print(fit_a_std)
  sm <- summary(fit_a_std)
  print(sm)
  ref <- rtmb_est |>
    filter(method == "A: RTMB ML (standard id)") |>
    mutate(parameter = make.unique(parameter, sep = "_")) |>
    select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd)
  jt <- tibble(par = sm$par, jaba_ml = sm$est, jaba_se = sm$se) |>
    mutate(parameter = case_when(
      par == "cut[1]" ~ "cut1",
      par == "log(gap[1])" ~ "log_gap",
      str_detect(par, "^log\\(gap") ~ paste0("log_gap_", as.integer(str_extract(par, "[0-9]+")) - 1),
      TRUE ~ par
    ))
  cmp_a_std <- jt |>
    select(-par) |>
    left_join(ref, by = "parameter") |>
    mutate(diff = jaba_ml - rtmb_ml, diff_in_se = diff / rtmb_se) |>
    bind_rows(tibble(parameter = "-logLik", jaba_ml = fit_a_std$nll,
      rtmb_ml = rtmb_fit$nll[rtmb_fit$method == "A: RTMB ML (standard id)"])) |>
    mutate(diff = jaba_ml - rtmb_ml, model = "A standard id (cut + exp gaps)")
}

# 書：Fig 23.9 的 σ 眾數 1.25（HDI 寬 / 3.92 當 SD）
book <- read_csv(file.path(ex_dir, "report/table_book.csv"), show_col_types = FALSE) |>
  filter(parameter == "sigma (Kruschke scale)") |>
  slice(1)
out <- bind_rows(cmp_a, cmp_b, cmp_a_std) |>
  mutate(
    book_value = if_else(parameter == "sigma_k" & model == "A", book$book_value, NA_real_),
    book_sd = if_else(parameter == "sigma_k" & model == "A", book$book_sd_or_se, NA_real_),
    diff_in_book_sd = (jaba_ml - book_value) / book_sd
  ) |>
  select(parameter, model, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, everything())
print(as.data.frame(out), digits = 7)
cat("ML seconds: A", sec_a, " B", sec_b, " A std", sec_a_std, "\n")
cat("ELGM: 略過（模式 A 外層 8 個參數、模式 B 外層 8 個參數，都 > 6）\n")
write_csv(out, file.path(out_dir, "k23_ordinal.csv"))
