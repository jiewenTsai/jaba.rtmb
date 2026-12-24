# Kruschke DBDA2 §9.2.4 治療性觸摸，用 jaba 重寫
# RTMB 版：logit θ_s = β0 + σ z_s，z_s ~ N(0, 1)，y_s ~ Bin(10, θ_s)；外層 β0、log σ
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
library(tidyverse)
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "kruschke/k09_therapeutic_touch")
out_dir <- "~/.claude/jobs/0338e0c6/tmp/books/kruschke"

# 資料：和 load_touch() 一樣，每人加總成二項
raw <- read_csv(file.path(book_dir, "data/kruschke_TherapeuticTouchData.csv"), show_col_types = FALSE)
per_subj <- raw |>
  group_by(s) |>
  summarise(y = sum(y), n = n(), .groups = "drop")
dat <- list(y = per_subj$y, n = per_subj$n, S = nrow(per_subj))

# BUGS 模式：非中心化，和 RTMB 版同一個參數化
# 先驗照 RTMB 版的 ELGM（β0 平坦、σ ~ Gamma(1.64, 0.32)，書 §21.4）
code <- quote({
  for (s in 1:S) {
    z[s] ~ dnorm(0, sd = 1)
    y[s] ~ dbin(ilogit(b0 + sigma * z[s]), n[s])
  }
  b0 ~ dflat()
  sigma ~ dgamma(1.64, 0.32)
})

t0 <- proc.time()[["elapsed"]]
fit <- jaba_ml(code, dat, latent = "z")
sec_ml <- proc.time()[["elapsed"]] - t0
print(fit)
sm <- summary(fit)
print(sm)

# RTMB 參照
rtmb_est <- read_csv(file.path(ex_dir, "report/estimates.csv"), show_col_types = FALSE)
rtmb_fit <- read_csv(file.path(ex_dir, "report/fit.csv"), show_col_types = FALSE)
rtmb_ml <- rtmb_est |>
  filter(method == "LE-MML") |>
  select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd)

jaba_tab <- tibble(
  parameter = c("beta0", "log_sigma"),
  jaba_ml = c(sm$est[sm$par == "b0"], sm$est[sm$par == "log(sigma)"]),
  jaba_se = c(sm$se[sm$par == "b0"], sm$se[sm$par == "log(sigma)"])
)

cmp <- jaba_tab |>
  left_join(rtmb_ml, by = "parameter") |>
  mutate(diff = jaba_ml - rtmb_ml, diff_in_se = diff / rtmb_se)
nll_row <- tibble(
  parameter = "-logLik",
  jaba_ml = fit$nll,
  rtmb_ml = rtmb_fit$nll[rtmb_fit$method == "LE-MML"],
  diff = fit$nll - rtmb_fit$nll[rtmb_fit$method == "LE-MML"]
)

# 書：只給個人層峰值（Fig 9.10），沒有 SD。用 EB 條件眾數比（外層固定在 jaba 的估計）
b0_hat <- sm$est[sm$par == "b0"]
sigma_hat <- exp(sm$est[sm$par == "log(sigma)"])
theta_grid <- seq(0.0005, 0.9995, by = 0.0005)
eb_mode <- function(y, n) {
  log_post <- dbinom(y, n, theta_grid, log = TRUE) +
    dnorm(qlogis(theta_grid), b0_hat, sigma_hat, log = TRUE) - log(theta_grid * (1 - theta_grid))
  theta_grid[which.max(log_post)]
}
book_rows <- tibble(
  parameter = c("theta_S01 EB mode", "theta_S28 EB mode"),
  jaba_ml = c(eb_mode(dat$y[1], 10), eb_mode(dat$y[28], 10)),
  rtmb_ml = c(0.4085, 0.4695),
  book_value = c(0.4, 0.5)
) |>
  mutate(diff = jaba_ml - rtmb_ml)

out <- bind_rows(cmp, nll_row, book_rows) |>
  mutate(book_sd = NA_real_, diff_in_book_sd = NA_real_) |>
  select(parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, everything())
print(as.data.frame(out), digits = 8)
cat("ML seconds:", sec_ml, "\n")

# 貝氏：外層 2 個參數、ML < 30 秒，跑 jaba_elgm()
t0 <- proc.time()[["elapsed"]]
fit_b <- jaba_elgm(code, dat, latent = "z", k = 15)
sec_b <- proc.time()[["elapsed"]] - t0
print(fit_b)
cat("ELGM seconds:", sec_b, "\n")
rtmb_elgm <- read_csv(file.path(ex_dir, "report/table_elgm_outer.csv"), show_col_types = FALSE)
print(rtmb_elgm)
print(rtmb_est |> filter(method == "ELGM"))
bs <- fit_b$summary
elgm_rows <- tibble(
  parameter = c("ELGM beta0 mean", "ELGM beta0 sd", "ELGM log_sigma mean", "ELGM log_sigma sd"),
  jaba_ml = c(bs$mean[bs$par == "b0"], bs$sd[bs$par == "b0"],
    bs$mean[bs$par == "log(sigma)"], bs$sd[bs$par == "log(sigma)"]),
  rtmb_ml = c(-0.251556, 0.144022, -1.170558, 0.664883)
) |>
  mutate(diff = jaba_ml - rtmb_ml)
print(elgm_rows)
out <- bind_rows(out, elgm_rows)
write_csv(out, file.path(out_dir, "k09_therapeutic_touch.csv"))
