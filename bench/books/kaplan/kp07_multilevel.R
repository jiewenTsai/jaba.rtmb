# Kaplan (2024) Ex 7.3：截距與斜率為結果的多層次模式，jaba 版
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "kaplan/kp07_multilevel")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/kaplan/kp07_multilevel.csv"

# 資料：和 model.R 的 load_ml("correct") 一樣（STAFFSHORT 取學校的值）
raw <- read.csv(file.path(book_dir, "data/kaplan_pisa2018.BayesBook.csv"))
school <- as.numeric(as.factor(raw$SchoolID))
staff <- as.vector(tapply(raw$STAFFSHORT, school, function(v) v[1]))
dat <- list(read = raw$PV1READ, escs = raw$ESCS, school = school, staff = staff,
  N = nrow(raw), G = max(school))

# BUGS 模式：先驗照書（γ00 ~ N(400, 100)、其他 γ ~ N(0, 2)、σ ~ 半 Cauchy(0, 1)）
# 半 Cauchy 寫成 T(dt(0, 1, 1), 0, Inf)；nimble 標準寫法 T(dt(0, 1, 1), 0, ) 在 jaba 會出錯（argument "a" is missing）
code <- quote({
  for (i in 1:N) {
    read[i] ~ dnorm(b0[school[i]] + b1[school[i]] * escs[i], sd = sigma_read)
  }
  for (g in 1:G) {
    b0[g] ~ dnorm(gamma00 + gamma01 * staff[g], sd = sigma_b0)
    b1[g] ~ dnorm(gamma10 + gamma11 * staff[g], sd = sigma_b1)
  }
  gamma00 ~ dnorm(400, sd = 100)
  gamma01 ~ dnorm(0, sd = 2)
  gamma10 ~ dnorm(0, sd = 2)
  gamma11 ~ dnorm(0, sd = 2)
  sigma_read ~ T(dt(0, 1, 1), 0, Inf)
  sigma_b0 ~ T(dt(0, 1, 1), 0, Inf)
  sigma_b1 ~ T(dt(0, 1, 1), 0, Inf)
})

mod <- jaba(code, dat)
print(mod)
# 不給 inits 時 jaba_ml(code, dat) 停在「NA/NaN gradient evaluation」：
# 先驗抽出的起點 σ ≈ 1、γ00 ≈ 400，而分數的 SD 約 100，起點的概似下溢。
# 所以給 σ 和 γ00 合理的起點（簡易介面允許的 inits）
t0 <- proc.time()[["elapsed"]]
fit_try <- tryCatch(jaba_ml(code, dat), error = function(e) conditionMessage(e))
if (is.character(fit_try)) cat("no-inits fit failed:", fit_try, "\n")
fit <- jaba_ml(code, dat, inits = list(gamma00 = 500, sigma_read = 100, sigma_b0 = 30, sigma_b1 = 10))
sec <- proc.time()[["elapsed"]] - t0
print(fit)
sm <- summary(fit)
print(sm)
cat("seconds (build + fit):", sec, "\n")

# 比較
est_rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv")) |>
  filter(method == "LE-MML (correct STAFFSHORT)")
fit_rtmb <- read.csv(file.path(ex_dir, "report/fit.csv")) |>
  filter(method == "LE-MML (correct STAFFSHORT)")
book <- read.csv(file.path(ex_dir, "report/table_book.csv")) |>
  distinct(parameter, book_value, book_sd_or_se)

jaba_tab <- tibble(parameter = sm$par_orig, jaba_ml = sm$est_orig, jaba_se = sm$se_orig)
out <- jaba_tab |>
  inner_join(est_rtmb |> select(parameter, rtmb_ml = estimate), by = "parameter") |>
  left_join(book |> rename(book_value = book_value, book_sd = book_sd_or_se), by = "parameter") |>
  mutate(diff = jaba_ml - rtmb_ml, diff_in_book_sd = (jaba_ml - book_value) / book_sd) |>
  select(parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd)
out <- bind_rows(out, tibble(parameter = "-logLik", jaba_ml = -as.numeric(logLik(fit)),
  rtmb_ml = fit_rtmb$nll, diff = jaba_ml - rtmb_ml))
print(out, width = Inf)
write.csv(out, out_csv, row.names = FALSE)
cat("ELGM: skipped (7 outer parameters > 6)\n")
