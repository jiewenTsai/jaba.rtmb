# Statistical Rethinking 2e §13.1, m13.2：蝌蚪水箱的變動截距，用 jaba 的簡易介面重寫
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "rethinking", "r13_reedfrogs")
out_dir <- "~/.claude/jobs/0338e0c6/tmp/books/rethinking"

raw <- read.csv2(file.path(book_dir, "data", "rethinking_reedfrogs.csv"))
dat <- list(S = raw$surv, N = raw$density, n_tank = nrow(raw))

# 書上的模式（中心化）：a[j] 的分配含未知的 a_bar、sigma，jaba 會自動把 a 積分掉
code <- quote({
  for (j in 1:n_tank) {
    S[j] ~ dbin(ilogit(a[j]), N[j])
    a[j] ~ dnorm(a_bar, sd = sigma)
  }
  a_bar ~ dnorm(0, sd = 1.5)
  sigma ~ dexp(1)
})

t0 <- proc.time()[["elapsed"]]
fit <- jaba_ml(code, dat)
sec_ml <- proc.time()[["elapsed"]] - t0
print(fit)
sm <- summary(fit)
print(sm)

# 非中心化版本（RTMB 版的寫法），檢查兩種寫法一樣
code_nc <- quote({
  for (j in 1:n_tank) {
    S[j] ~ dbin(ilogit(a_bar + sigma * z[j]), N[j])
    z[j] ~ dnorm(0, sd = 1)
  }
  a_bar ~ dnorm(0, sd = 1.5)
  sigma ~ dexp(1)
})
fit_nc <- jaba_ml(code_nc, dat, latent = "z")
print(fit_nc)
print(summary(fit_nc))

# RTMB 參照
rtmb <- read_csv(file.path(ex_dir, "report", "estimates.csv"), show_col_types = FALSE)
rtmb_fit <- read_csv(file.path(ex_dir, "report", "fit.csv"), show_col_types = FALSE)
book <- read_csv(file.path(ex_dir, "report", "table_book.csv"), show_col_types = FALSE)

jaba_ml_tab <- tibble(
  parameter = c("a_bar", "log_sigma", "sigma", "nll"),
  jaba_ml = c(sm$est[sm$par == "a_bar"], sm$est[sm$par == "log(sigma)"], sm$est_orig[sm$par_orig == "sigma"], fit$nll),
  jaba_se = c(sm$se[sm$par == "a_bar"], sm$se[sm$par == "log(sigma)"], sm$se_orig[sm$par_orig == "sigma"], NA)
)
rtmb_ml <- rtmb |>
  filter(method == "LE-MML") |>
  select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd) |>
  bind_rows(tibble(parameter = "nll", rtmb_ml = rtmb_fit$nll[rtmb_fit$method == "LE-MML"], rtmb_se = NA))
book_ml <- book |>
  filter(rtmb_method == "LE-MML (ML mode)") |>
  select(parameter, book_value, book_sd = book_sd_or_se)

res <- jaba_ml_tab |>
  left_join(rtmb_ml, by = "parameter") |>
  left_join(book_ml, by = "parameter") |>
  mutate(
    diff = jaba_ml - rtmb_ml,
    diff_in_book_sd = (jaba_ml - book_value) / book_sd
  ) |>
  select(parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, jaba_se, rtmb_se)
print(as.data.frame(res), digits = 6)

# 貝氏：外層 2 個參數、ML 很快 → 跑 jaba_elgm()，和 RTMB 的 ELGM 比
t1 <- proc.time()[["elapsed"]]
fit_b <- jaba_elgm(code, dat)
sec_elgm <- proc.time()[["elapsed"]] - t1
print(fit_b)
eb <- fit_b$summary
eo <- fit_b$summary_orig
elgm_tab <- tibble(
  parameter = c("a_bar", "log_sigma", "sigma"),
  jaba_elgm_mean = c(eb$mean[eb$par == "a_bar"], eb$mean[eb$par == "log(sigma)"], eo$mean[eo$par == "sigma"]),
  jaba_elgm_sd = c(eb$sd[eb$par == "a_bar"], eb$sd[eb$par == "log(sigma)"], eo$sd[eo$par == "sigma"])
) |>
  left_join(rtmb |> filter(method == "ELGM") |> select(parameter, rtmb_elgm_mean = estimate, rtmb_elgm_sd = se_or_sd),
    by = "parameter") |>
  mutate(diff_in_post_sd = (jaba_elgm_mean - rtmb_elgm_mean) / rtmb_elgm_sd)
print(as.data.frame(elgm_tab), digits = 6)

# ELGM 的內層是怎麼積的？print(fit_b) 沒寫，從 model$layers 看
str(fit_b$model$layers[c("fixed", "random", "sr")])
# 中心化寫法在 bayes = TRUE 時 a 變成 Laplace（先驗尺度未知）；非中心化 z 用固定 sr_grid
fit_b_nc <- jaba_elgm(code_nc, dat, latent = "z")
print(fit_b_nc)
str(fit_b_nc$model$layers[c("fixed", "random", "sr")])
fit_b_nc9 <- jaba_elgm(code_nc, dat, latent = "z", k = 9)
print(fit_b_nc9)
elgm_nc <- tibble(
  parameter = c("a_bar", "log_sigma", "sigma"),
  jaba_elgm_nc_mean = c(fit_b_nc9$summary$mean[fit_b_nc9$summary$par == "a_bar"],
    fit_b_nc9$summary$mean[fit_b_nc9$summary$par == "log(sigma)"],
    fit_b_nc9$summary_orig$mean[fit_b_nc9$summary_orig$par == "sigma"])
)
elgm_tab <- elgm_tab |>
  left_join(elgm_nc, by = "parameter") |>
  mutate(diff_nc_in_post_sd = (jaba_elgm_nc_mean - rtmb_elgm_mean) / rtmb_elgm_sd)
print(as.data.frame(elgm_tab), digits = 6)

res_out <- res |>
  left_join(elgm_tab, by = "parameter") |>
  mutate(jaba_ml_sec = sec_ml, jaba_elgm_sec = sec_elgm)
write_csv(res_out, file.path(out_dir, "r13_reedfrogs.csv"))
cat("ML seconds:", sec_ml, " ELGM seconds:", sec_elgm, "\n")
