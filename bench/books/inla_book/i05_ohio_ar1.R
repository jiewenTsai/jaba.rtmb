# Wang, Ryan & Faraway §5：Ohio 兒童喘鳴，每名兒童 4 個時間點的 AR(1) 隨機效果
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(dplyr))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "inla_book/i05_ohio_ar1")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/inla_book/i05_ohio_ar1.csv"

raw <- faraway::ohio
dat <- list(y = raw$resp, tt = raw$age + 3, smoke = raw$smoke, child = raw$id + 1, N = nrow(raw),
  C = length(unique(raw$id)), T = 4)

# 書（INLA）：y ~ factor(age) + smoke + f(time, model = "ar1", replicate = id)
# 照 RTMB 版：sigma * v，v 是平穩、變異數 1 的 AR(1)。
# 先驗：sigma 用 INLA 預設的精確度 Gamma(1, 5e-5)；rho 的 INLA 預設先驗（2 atanh(rho) 上常態）在 BUGS 寫不直接，
# 這裡用 U(-1, 1)（ML 不用）
code <- quote({
  for (i in 1:N) {
    y[i] ~ dbern(p[i])
    logit(p[i]) <- b0 + b_age[tt[i]] + b_smoke * smoke[i] + sigma * v[child[i], tt[i]]
  }
  for (c in 1:C) {
    v[c, 1] ~ dnorm(0, 1)
    for (t in 2:T) {
      v[c, t] ~ dnorm(rho * v[c, t - 1], sd = sqrt(1 - rho * rho))
    }
  }
  b_age[1] <- 0
  for (t in 2:T) {
    b_age[t] ~ dnorm(0, 0.001)
  }
  b0 ~ dflat()
  b_smoke ~ dnorm(0, 0.001)
  sigma <- 1 / sqrt(tau)
  tau ~ dgamma(1, 5e-5)
  rho ~ dunif(-1, 1)
})

rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
rtmb_fit <- read.csv(file.path(ex_dir, "report/fit.csv"))
book <- read.csv(file.path(ex_dir, "report/table_book.csv")) |> select(parameter, book_value, book_sd = book_sd_or_se)

to_rtmb <- function(fit) {
  vals <- jaba_values(fit)
  c(beta0 = vals$b0, beta_age_m1 = vals$b_age[2], beta_age_0 = vals$b_age[3], beta_age_1 = vals$b_age[4],
    beta_smoke = vals$b_smoke, log_sigma = -0.5 * log(vals$tau), atanh_rho = atanh(vals$rho))
}
compare <- function(fit, label, rtmb_method, sec) {
  nll_rtmb <- rtmb_fit |> filter(method == rtmb_method) |> pull(nll)
  cat(sprintf("%s: -logLik jaba %.6f, RTMB %s %.6f, diff %.2e, %.1f s\n", label, fit$nll, rtmb_method, nll_rtmb,
    fit$nll - nll_rtmb, sec))
  est <- to_rtmb(fit)
  tibble(fit_label = label, parameter = names(est), jaba_ml = unname(est)) |>
    left_join(rtmb |> filter(method == rtmb_method) |> select(parameter, rtmb_ml = estimate), by = "parameter") |>
    mutate(diff = jaba_ml - rtmb_ml, nll_diff = fit$nll - nll_rtmb, rtmb_method = rtmb_method, seconds = sec) |>
    left_join(book, by = "parameter") |>
    mutate(diff_in_book_sd = (jaba_ml - book_value) / book_sd)
}
show_summary <- function(fit) {
  print(withCallingHandlers(summary(fit), warning = function(w) {
    cat("summary warning:", conditionMessage(w), "\n")
    invokeRestart("muffleWarning")
  }))
}

# (a) 簡易介面：v 的分配依賴未知的 rho，自動當潛在變數；每名兒童 4 維 > 2，所以 jaba 用 Laplace
t0 <- proc.time()[["elapsed"]]
fit_a <- tryCatch(jaba_ml(code, dat), error = function(e) {
  cat("jaba_ml (auto) error:", conditionMessage(e), "\n")
  NULL
})
sec_a <- proc.time()[["elapsed"]] - t0
res <- NULL
if (!is.null(fit_a)) {
  print(fit_a)
  show_summary(fit_a)
  res <- compare(fit_a, "auto (Laplace v)", "all-Laplace (default start)", sec_a)
}

# (b) v 放 SR（和 RTMB 的 LE-MML 一樣：格點 [-6, 6]、h = 0.1；TMB 的 SR 沿 AR(1) 鏈逐步積分）
t0 <- proc.time()[["elapsed"]]
fit_b <- tryCatch(jaba_ml(code, dat, latent = list(sr = "v"), sr_grid = seq(-6, 6, 0.1)), error = function(e) {
  cat("jaba_ml (sr) error:", conditionMessage(e), "\n")
  NULL
})
sec_b <- proc.time()[["elapsed"]] - t0
if (!is.null(fit_b)) {
  print(fit_b)
  show_summary(fit_b)
  res <- bind_rows(res, compare(fit_b, "latent = list(sr = 'v')", "LE-MML (SR)", sec_b))
}
# (b) 失敗的原因：check_sr_resolution() 用 v 的先驗平均 rho * v[c, t - 1] 算格點外的機率，
# 但 v 是潛在變數（nimble 裡是 NA），平均是 NA，if (max(outside) > tol) 就停了。
# 繞法：直接給 integrate =（jaba 文件寫的進階引數，會跳過這個檢查）
grid_ar1 <- seq(-6, 6, 0.1)
fit_sr_int <- function(label, rtmb_method, ...) {
  t0 <- proc.time()[["elapsed"]]
  f <- tryCatch(jaba_ml(jaba(code, dat, latent = list(sr = "v"), integrate = list(v = TMB::SR(grid_ar1)), ...)),
    error = function(e) {
      cat(label, "error:", conditionMessage(e), "\n")
      NULL
    })
  sec <- proc.time()[["elapsed"]] - t0
  if (is.null(f)) return(NULL)
  cat("==", label, "\n")
  print(f)
  show_summary(f)
  compare(f, label, rtmb_method, sec)
}
# (c) 預設起始值：nlminb 會往 rho = 1 跑（創新 SD 0，固定格點的和失真）
res <- bind_rows(res, fit_sr_int("sr via integrate, default start", "LE-MML (SR)"))
# (d) 從 RTMB 的 LE-MML 估計值附近出發（rho = 0.9），rho 上界 0.99
res <- bind_rows(res, fit_sr_int("sr via integrate, rho start 0.9, rho <= 0.99", "LE-MML (SR)",
  inits = list(rho = 0.9, tau = 0.15, b0 = -3, b_smoke = 0.4), upper = c(rep(Inf, 6), 0.99)))
cat("ELGM: skipped (outer parameters 7 > 6)\n")
res <- res |> select(fit_label, parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, everything())
print(as.data.frame(res))
write.csv(res, out_csv, row.names = FALSE)
