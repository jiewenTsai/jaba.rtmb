# Statistical Rethinking 2e §13.3.1, m13.4：黑猩猩 actor × block 交叉變動截距，用 jaba 的簡易介面重寫
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "rethinking", "r13_chimpanzees")
out_dir <- "~/.claude/jobs/0338e0c6/tmp/books/rethinking"

raw <- read.csv2(file.path(book_dir, "data", "rethinking_chimpanzees.csv"))
dat <- list(
  L = raw$pulled_left,
  actor = raw$actor,
  block = raw$block,
  treatment = 1L + raw$prosoc_left + 2L * raw$condition,
  N = nrow(raw),
  n_actor = max(raw$actor),
  n_block = max(raw$block)
)

# 書上的 m13.4（中心化），先驗照抄
code <- quote({
  for (i in 1:N) {
    L[i] ~ dbern(ilogit(a[actor[i]] + g[block[i]] + b[treatment[i]]))
  }
  for (t in 1:4) {
    b[t] ~ dnorm(0, sd = 0.5)
  }
  for (j in 1:n_actor) {
    a[j] ~ dnorm(a_bar, sd = sigma_a)
  }
  for (k in 1:n_block) {
    g[k] ~ dnorm(0, sd = sigma_g)
  }
  a_bar ~ dnorm(0, sd = 1.5)
  sigma_a ~ dexp(1)
  sigma_g ~ dexp(1)
})

# 1. 照書直接估：ML 下 a_bar 和 4 個 b 只能辨識 a_bar + b[t]，看 jaba 怎麼反應
fit_raw <- jaba_ml(code, dat)
print(fit_raw)
sm_raw <- withCallingHandlers(summary(fit_raw), warning = function(w) {
  cat("summary warning:", conditionMessage(w), "\n")
  invokeRestart("muffleWarning")
})
print(sm_raw)

# 2. 和 RTMB 版一樣把 a_bar 固定為 0：同一份 BUGS 碼，a_bar = 0 放進 data list
dat0 <- c(dat, list(a_bar = 0))
t0 <- proc.time()[["elapsed"]]
fit <- jaba_ml(code, dat0)
sec_ml <- proc.time()[["elapsed"]] - t0
print(fit)
sm <- summary(fit)
print(sm)

rtmb <- read_csv(file.path(ex_dir, "report", "estimates.csv"), show_col_types = FALSE)
rtmb_fit <- read_csv(file.path(ex_dir, "report", "fit.csv"), show_col_types = FALSE)
book <- read_csv(file.path(ex_dir, "report", "table_book.csv"), show_col_types = FALSE) |>
  distinct(parameter, .keep_all = TRUE)

pick <- function(lab, col = "est") sm[[col]][sm$par == lab]
pick_o <- function(lab, col = "est_orig") sm[[col]][sm$par_orig == lab]
jaba_tab <- tibble(
  parameter = c(paste0("logit_treat", 1:4), "log_sigma_a", "log_sigma_g", "sigma_a", "sigma_g", "nll"),
  jaba_ml = c(map_dbl(1:4, \(t) pick(sprintf("b[%d]", t))), pick("log(sigma_a)"), pick("log(sigma_g)"),
    pick_o("sigma_a"), pick_o("sigma_g"), fit$nll),
  jaba_se = c(map_dbl(1:4, \(t) pick(sprintf("b[%d]", t), "se")), pick("log(sigma_a)", "se"),
    pick("log(sigma_g)", "se"), pick_o("sigma_a", "se_orig"), pick_o("sigma_g", "se_orig"), NA)
)
rtmb_ml <- rtmb |>
  filter(method == "LE-MML (Lap actor)") |>
  select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd) |>
  bind_rows(tibble(parameter = "nll", rtmb_ml = rtmb_fit$nll[rtmb_fit$method == "LE-MML (Lap actor)"], rtmb_se = NA))
# 書上：treat j 的 logit = a_bar + b[j]（平均相加，沒有 SD）；sigma 有後驗 SD
a_bar_book <- book$book_value[book$parameter == "a_bar"]
book_tab <- tibble(
  parameter = c(paste0("logit_treat", 1:4), "sigma_a", "sigma_g"),
  book_value = c(a_bar_book + book$book_value[match(sprintf("b[%d]", 1:4), book$parameter)],
    book$book_value[match(c("sigma_a", "sigma_g"), book$parameter)]),
  book_sd = c(rep(NA, 4), book$book_sd_or_se[match(c("sigma_a", "sigma_g"), book$parameter)])
)
res <- jaba_tab |>
  left_join(rtmb_ml, by = "parameter") |>
  left_join(book_tab, by = "parameter") |>
  mutate(diff = jaba_ml - rtmb_ml, diff_in_book_sd = (jaba_ml - book_value) / book_sd, jaba_ml_sec = sec_ml) |>
  select(parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, jaba_se, rtmb_se, jaba_ml_sec)
print(as.data.frame(res), digits = 6)
write_csv(res, file.path(out_dir, "r13_chimpanzees.csv"))
cat("ML seconds:", sec_ml, "\n")
cat("ELGM: skipped (book model has 7 outer parameters: a_bar, b[1:4], sigma_a, sigma_g)\n")
