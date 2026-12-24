# Depaoli (2021) Ch7 例 2：三層類別 CFA（縮小模擬版 10 國 × 10 校 × 10 人），jaba 版
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "depaoli/d07_cfa_3level_cat")
out_csv <- if (Sys.getenv("D07_MODE", "auto") == "auto") "~/.claude/jobs/0338e0c6/tmp/books/depaoli/d07_cfa_3level_cat.csv" else "~/.claude/jobs/0338e0c6/tmp/books/depaoli/d07_cfa_3level_cat_sr.csv"
mode_run <- Sys.getenv("D07_MODE", "auto")

# 資料：RTMB 版存下的模擬資料（simulate_pisa(10, 10, 10)，seed 20261130）
sim <- readRDS(file.path(ex_dir, "report/sim_data.rds"))
n_stu <- sim$n_student_total
dat <- list(y = unname(sim$y_wide), school = sim$long$school[seq_len(n_stu)],
  country = sim$long$country[seq_len(n_stu)], N = n_stu, S = sim$n_school_total,
  C = sim$n_country, f = c(rep(1, 6), rep(2, 2)))

# BUGS 模式：η = λW θ_f + λS s_school + λC c_country + rC[country, p]
# P(y ≥ m + 1) = ilogit(η − τ_m)，τ 遞增（τ1 + 正的間距）；各層第一題（學生層 F2 是題 7）負荷固定 1
code <- quote({
  for (i in 1:N) {
    z1[i] ~ dnorm(0, sd = 1)
    z2[i] ~ dnorm(0, sd = 1)
    th[i, 1] <- sdW[1] * z1[i]
    th[i, 2] <- sdW[2] * (rho * z1[i] + sqrt(1 - rho^2) * z2[i])
    for (p in 1:8) {
      eta[i, p] <- lamW[p] * th[i, f[p]] + lamS[p] * s[school[i]] + lamC[p] * cc[country[i]] +
        rc[country[i], p]
      for (m in 1:3) {
        Q[i, p, m] <- ilogit(eta[i, p] - tau[p, m])
      }
      pr[i, p, 1] <- 1 - Q[i, p, 1]
      pr[i, p, 2] <- Q[i, p, 1] - Q[i, p, 2]
      pr[i, p, 3] <- Q[i, p, 2] - Q[i, p, 3]
      pr[i, p, 4] <- Q[i, p, 3]
      y[i, p] ~ dcat(pr[i, p, 1:4])
    }
  }
  for (j in 1:S) {
    s[j] ~ dnorm(0, sd = sdS)
  }
  for (k in 1:C) {
    cc[k] ~ dnorm(0, sd = sdC)
    for (p in 1:8) {
      rc[k, p] ~ dnorm(0, sd = sdRC)
    }
  }
  lamW[1] <- 1
  lamW[7] <- 1
  for (p in 2:6) {
    lamW[p] ~ dnorm(0, sd = 5)
  }
  lamW[8] ~ dnorm(0, sd = 5)
  lamS[1] <- 1
  lamC[1] <- 1
  for (p in 2:8) {
    lamS[p] ~ dnorm(0, sd = 5)
    lamC[p] ~ dnorm(0, sd = 5)
  }
  for (p in 1:8) {
    tau[p, 1] ~ dnorm(0, sd = 5)
    for (m in 1:2) {
      gap[p, m] ~ dlnorm(0, sdlog = 1)
      tau[p, m + 1] <- tau[p, m] + gap[p, m]
    }
  }
  sdW[1] ~ dunif(0, 10)
  sdW[2] ~ dunif(0, 10)
  rho ~ dunif(-1, 1)
  sdS ~ T(dnorm(0, sd = 1), 0, Inf)
  sdC ~ T(dnorm(0, sd = 1), 0, Inf)
  sdRC ~ T(dnorm(0, sd = 1), 0, Inf)
})

t0 <- proc.time()[["elapsed"]]
if (mode_run == "auto") {
  mod <- jaba(code, dat, latent = c("z1", "z2"))
} else {
  # 進階：照 RTMB 版分層。學生 (z1, z2) 用 sr（格點和 RTMB 一樣：[−5, 5]、h = 0.5），學校、國家用 Laplace
  mod <- jaba(code, dat, latent = list(sr = c("z1", "z2"), random = c("s", "cc", "rc")),
    sr_grid = seq(-5, 5, 0.5))
}
print(mod)
cat("build seconds:", proc.time()[["elapsed"]] - t0, "\n")
fit <- jaba_ml(mod)
sec <- proc.time()[["elapsed"]] - t0
print(fit)
sm <- summary(fit)
print(sm)
cat("seconds (build + fit):", sec, "\n")

v <- jaba_values(fit)
jaba_tab <- tibble(
  parameter = c(paste0("lamW_item", c(2:6, 8)), "log_sdW1", "log_sdW2", "atanh_rhoW",
    paste0("lamS_item", 2:8), "log_sdS", paste0("lamC_item", 2:8), "log_sdC", "log_sdRC"),
  jaba_ml = c(v$lamW[c(2:6, 8)], log(v$sdW), atanh(v$rho), v$lamS[2:8], log(v$sdS),
    v$lamC[2:8], log(v$sdC), log(v$sdRC))
)
est_rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
fit_rtmb <- read.csv(file.path(ex_dir, "report/fit.csv"))
book <- read.csv(file.path(ex_dir, "report/table_book.csv"))
out <- jaba_tab |>
  left_join(est_rtmb |> select(parameter, rtmb_ml = lemml, rtmb_all_laplace = all_laplace), by = "parameter") |>
  left_join(book |> select(parameter, book_value, book_sd = book_sd_or_se), by = "parameter") |>
  mutate(diff = jaba_ml - rtmb_ml, diff_vs_all_laplace = jaba_ml - rtmb_all_laplace,
    diff_in_book_sd = (jaba_ml - book_value) / book_sd) |>
  bind_rows(tibble(parameter = "-logLik", jaba_ml = -as.numeric(logLik(fit)),
    rtmb_ml = fit_rtmb$nll[1], rtmb_all_laplace = fit_rtmb$nll[2])) |>
  mutate(diff = jaba_ml - rtmb_ml, diff_vs_all_laplace = jaba_ml - rtmb_all_laplace) |>
  select(parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd,
    rtmb_all_laplace, diff_vs_all_laplace)
print(out, n = Inf, width = Inf)
write.csv(out, out_csv, row.names = FALSE)
cat("ELGM: skipped (50 outer parameters > 6)\n")
