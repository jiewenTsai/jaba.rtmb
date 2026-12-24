# BUGS Book Example 12.4.1 (Seeds)：隨機效果邏輯斯迴歸，用 jaba 的簡易介面重寫
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(dplyr))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "bugs/b10_seeds")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/bugs/b10_seeds.csv"

raw <- read.csv(file.path(book_dir, "data/bugs_seeds.csv"))
dat <- list(r = raw$r, n = raw$n, x1 = raw$x1, x2 = raw$x2, N = nrow(raw))

# 書的寫法：logit(p) 連結、b[i] ~ dnorm(0, tau)、tau ~ dgamma(0.001, 0.001)
code <- quote({
  for (i in 1:N) {
    r[i] ~ dbin(p[i], n[i])
    logit(p[i]) <- alpha0 + alpha1 * x1[i] + alpha2 * x2[i] + alpha12 * x1[i] * x2[i] + b[i]
    b[i] ~ dnorm(0, tau)
  }
  alpha0 ~ dnorm(0, 1.0E-6)
  alpha1 ~ dnorm(0, 1.0E-6)
  alpha2 ~ dnorm(0, 1.0E-6)
  alpha12 ~ dnorm(0, 1.0E-6)
  tau ~ dgamma(0.001, 0.001)
  sigma <- 1 / sqrt(tau)
})

t0 <- proc.time()[["elapsed"]]
fit <- jaba_ml(code, dat)
sec_ml <- proc.time()[["elapsed"]] - t0
print(fit)
sm <- summary(fit)
print(sm)
cat(sprintf("ML wall time %.2f s\n", sec_ml))

# jaba 的 tau（精確度）換成 RTMB 的 log sigma = -0.5 log tau
vals <- jaba_values(fit)
jaba_est <- c(alpha0 = vals$alpha0, alpha1 = vals$alpha1, alpha2 = vals$alpha2, alpha12 = vals$alpha12,
  log_sigma = -0.5 * log(vals$tau))

rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
rtmb_ml <- rtmb |> filter(method == "LE-MML")
rtmb_fit <- read.csv(file.path(ex_dir, "report/fit.csv")) |> filter(method == "LE-MML")
cat(sprintf("-logLik: jaba %.6f, RTMB LE-MML %.6f, diff %.2e\n", fit$nll, rtmb_fit$nll, fit$nll - rtmb_fit$nll))

book <- read.csv(file.path(ex_dir, "report/table_book.csv")) |>
  filter(rtmb_method == "LE-MML (mode)") |>
  select(parameter, book_value, book_sd = book_sd_or_se)
book <- book |> mutate(parameter = ifelse(parameter == "sigma", "log_sigma", parameter))

res <- tibble(parameter = names(jaba_est), jaba_ml = unname(jaba_est)) |>
  left_join(rtmb_ml |> select(parameter, rtmb_ml = estimate), by = "parameter") |>
  mutate(diff = jaba_ml - rtmb_ml) |>
  left_join(book, by = "parameter") |>
  # 書報 sigma 的後驗平均：比較時把 jaba 換回 sigma 尺度
  mutate(
    jaba_book_scale = ifelse(parameter == "log_sigma", exp(jaba_ml), jaba_ml),
    diff_in_book_sd = (jaba_book_scale - book_value) / book_sd
  ) |>
  select(parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd)

# ELGM：外層 5 個參數，ML 很快，所以順便跑
t0 <- proc.time()[["elapsed"]]
fit_b <- jaba_elgm(code, dat)
sec_b <- proc.time()[["elapsed"]] - t0
print(fit_b)
cat(sprintf("ELGM wall time %.2f s\n", sec_b))
describe_layers(fit_b$model)
# k = 3 低估長尾（jaba README 的 Seeds 測試）：再跑 k = 5 比較
t0 <- proc.time()[["elapsed"]]
fit_b5 <- jaba_elgm(fit_b$model, k = 5)
cat(sprintf("ELGM k = 5 wall time %.2f s\n", proc.time()[["elapsed"]] - t0))
print(fit_b5)
fit_b <- fit_b5
# sigma = tau^(-1/2) 的後驗平均與 SD（jaba_moment 的 f 拿到的是 log tau）
pick <- which(fit_b$summary$par == "log(tau)")
m1 <- jaba_moment(fit_b, \(p) exp(-0.5 * p[pick]))
m2 <- jaba_moment(fit_b, \(p) exp(-p[pick]))
cat(sprintf("ELGM sigma: mean %.4f, sd %.4f (RTMB ELGM 0.2848, 0.1436; book 0.2818, 0.1436)\n", m1, sqrt(m2 - m1^2)))
rtmb_elgm <- rtmb |> filter(method == "ELGM")
elgm_cmp <- fit_b$summary |>
  filter(par != "log(tau)") |>
  select(parameter = par, jaba_elgm_mean = mean, jaba_elgm_sd = sd) |>
  bind_rows(tibble(parameter = "sigma", jaba_elgm_mean = m1, jaba_elgm_sd = sqrt(m2 - m1^2))) |>
  left_join(rtmb_elgm |> select(parameter, rtmb_elgm_mean = estimate, rtmb_elgm_sd = se_or_sd), by = "parameter")
print(elgm_cmp)

res <- res |> left_join(elgm_cmp |> mutate(parameter = ifelse(parameter == "sigma", "log_sigma", parameter)),
  by = "parameter")
print(res)
write.csv(res, out_csv, row.names = FALSE)
