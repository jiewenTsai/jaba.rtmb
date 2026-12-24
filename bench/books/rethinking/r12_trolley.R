# Statistical Rethinking 2e §12.3.3 m12.5 + 13H2–13H3：Trolley 有序 logit，
# 受試者 × story 交叉變動截距，用 jaba 的簡易介面重寫
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "rethinking", "r12_trolley")
out_dir <- "~/.claude/jobs/0338e0c6/tmp/books/rethinking"

raw <- read.csv2(file.path(book_dir, "data", "rethinking_Trolley.csv"))
dat <- list(
  R = raw$response,
  act = raw$action,
  con = raw$contact,
  inten = raw$intention,  # nimble 不接受變數名 int（C++ 保留字）
  id = as.integer(factor(raw$id)),
  story = as.integer(factor(raw$story)),
  N = nrow(raw),
  n_id = n_distinct(raw$id),
  n_story = n_distinct(raw$story)
)

# 切點：BUGS 沒有 Stan 的 ordered 型別，寫成 cut[1] 加上正的間距 dc（和 RTMB 版同一個參數化）。
# 書上的先驗是 cut ~ N(0, 1.5)，寫在間距上做不到；ML 只用到範圍（dc > 0），所以間距用 dexp(1)
code <- quote({
  for (i in 1:N) {
    phi[i] <- bA * act[i] + bC * con[i] + (bI + bIA * act[i] + bIC * con[i]) * inten[i] +
      u[id[i]] + v[story[i]]
    for (k in 1:6) {
      q[i, k] <- ilogit(cut[k] - phi[i])
    }
    p[i, 1] <- q[i, 1]
    for (k in 2:6) {
      p[i, k] <- q[i, k] - q[i, k - 1]
    }
    p[i, 7] <- 1 - q[i, 6]
    R[i] ~ dcat(p[i, 1:7])
  }
  for (j in 1:n_id) {
    u[j] ~ dnorm(0, sd = sigma_id)
  }
  for (s in 1:n_story) {
    v[s] ~ dnorm(0, sd = sigma_s)
  }
  cut[1] <- c1
  for (k in 2:6) {
    cut[k] <- cut[k - 1] + dc[k - 1]
  }
  c1 ~ dnorm(0, sd = 1.5)
  for (k in 1:5) {
    dc[k] ~ dexp(1)
  }
  bA ~ dnorm(0, sd = 0.5)
  bC ~ dnorm(0, sd = 0.5)
  bI ~ dnorm(0, sd = 0.5)
  bIA ~ dnorm(0, sd = 0.5)
  bIC ~ dnorm(0, sd = 0.5)
  sigma_id ~ dexp(1)
  sigma_s ~ dexp(1)
})

t0 <- proc.time()[["elapsed"]]
mod <- jaba(code, dat)
sec_build <- proc.time()[["elapsed"]] - t0
print(mod)
cat("build seconds:", sec_build, "\n")
print(mod$timing)
t1 <- proc.time()[["elapsed"]]
fit <- jaba_ml(mod)
sec_ml <- proc.time()[["elapsed"]] - t1
print(fit)
t2 <- proc.time()[["elapsed"]]
sm <- summary(fit)
sec_summary <- proc.time()[["elapsed"]] - t2
print(sm)
cat("ML seconds:", sec_ml, " summary seconds:", sec_summary, "\n")

vals <- jaba_values(fit)
cut_hat <- cumsum(c(vals$c1, vals$dc))
pick <- function(lab, col = "est") sm[[col]][sm$par == lab]
pick_o <- function(lab, col = "est_orig") sm[[col]][sm$par_orig == lab]
beta_names <- c("bA", "bC", "bI", "bIA", "bIC")
jaba_tab <- tibble(
  parameter = c(paste0("cut", 1:6), beta_names, "log_sigma_id", "log_sigma_story", "sigma_id", "sigma_story", "nll"),
  jaba_ml = c(cut_hat, map_dbl(beta_names, pick), pick("log(sigma_id)"), pick("log(sigma_s)"),
    pick_o("sigma_id"), pick_o("sigma_s"), fit$nll),
  jaba_se = c(rep(NA, 6), map_dbl(beta_names, \(b) pick(b, "se")), pick("log(sigma_id)", "se"),
    pick("log(sigma_s)", "se"), pick_o("sigma_id", "se_orig"), pick_o("sigma_s", "se_orig"), NA)
)

rtmb <- read_csv(file.path(ex_dir, "report", "estimates.csv"), show_col_types = FALSE)
rtmb_fit <- read_csv(file.path(ex_dir, "report", "fit.csv"), show_col_types = FALSE)
book <- read_csv(file.path(ex_dir, "report", "table_book.csv"), show_col_types = FALSE)
rtmb_pick <- function(m, nll_m) {
  rtmb |>
    filter(method == m) |>
    select(parameter, estimate, se_or_sd) |>
    bind_rows(tibble(parameter = "nll", estimate = rtmb_fit$nll[rtmb_fit$method == nll_m], se_or_sd = NA))
}
lemml <- rtmb_pick("LE-MML", "LE-MML") |> rename(rtmb_ml = estimate, rtmb_se = se_or_sd)
alllap <- rtmb_pick("all-Laplace", "all-Laplace") |> select(parameter, rtmb_all_laplace = estimate)
res_full <- jaba_tab |>
  left_join(lemml, by = "parameter") |>
  left_join(alllap, by = "parameter") |>
  mutate(
    model = "13H3 (id x story)",
    diff = jaba_ml - rtmb_ml,
    diff_vs_all_laplace = jaba_ml - rtmb_all_laplace,
    book_value = NA_real_,
    book_sd = NA_real_
  )
print(as.data.frame(res_full), digits = 6)

# m12.5：書上有 precis 的版本（沒有變動截距），用來和書比
code_125 <- quote({
  for (i in 1:N) {
    phi[i] <- bA * act[i] + bC * con[i] + (bI + bIA * act[i] + bIC * con[i]) * inten[i]
    for (k in 1:6) {
      q[i, k] <- ilogit(cut[k] - phi[i])
    }
    p[i, 1] <- q[i, 1]
    for (k in 2:6) {
      p[i, k] <- q[i, k] - q[i, k - 1]
    }
    p[i, 7] <- 1 - q[i, 6]
    R[i] ~ dcat(p[i, 1:7])
  }
  cut[1] <- c1
  for (k in 2:6) {
    cut[k] <- cut[k - 1] + dc[k - 1]
  }
  c1 ~ dnorm(0, sd = 1.5)
  for (k in 1:5) {
    dc[k] ~ dexp(1)
  }
  bA ~ dnorm(0, sd = 0.5)
  bC ~ dnorm(0, sd = 0.5)
  bI ~ dnorm(0, sd = 0.5)
  bIA ~ dnorm(0, sd = 0.5)
  bIC ~ dnorm(0, sd = 0.5)
})
dat_125 <- dat[c("R", "act", "con", "inten", "N")]
t3 <- proc.time()[["elapsed"]]
fit_125 <- jaba_ml(code_125, dat_125)
sec_125 <- proc.time()[["elapsed"]] - t3
print(fit_125)
sm_125 <- summary(fit_125)
print(sm_125)
vals_125 <- jaba_values(fit_125)
res_125 <- tibble(
  parameter = c(paste0("cut", 1:6), beta_names),
  jaba_ml = c(cumsum(c(vals_125$c1, vals_125$dc)), map_dbl(beta_names, \(b) sm_125$est[sm_125$par == b])),
  jaba_se = c(rep(NA, 6), map_dbl(beta_names, \(b) sm_125$se[sm_125$par == b]))
) |>
  left_join(rtmb |> filter(method == "m12.5 MAP (RTMB)") |> select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd),
    by = "parameter") |>
  left_join(book |> select(parameter, book_value, book_sd = book_sd_or_se), by = "parameter") |>
  mutate(model = "m12.5 (no varying intercepts; RTMB is MAP)", diff = jaba_ml - rtmb_ml)

res <- bind_rows(res_full, res_125) |>
  mutate(diff_in_book_sd = (jaba_ml - book_value) / book_sd, jaba_ml_sec = if_else(model == "m12.5 (no varying intercepts; RTMB is MAP)", sec_125, sec_ml)) |>
  select(model, parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, jaba_se, rtmb_se,
    rtmb_all_laplace, diff_vs_all_laplace, jaba_ml_sec)
print(as.data.frame(res), digits = 6)
write_csv(res, file.path(out_dir, "r12_trolley.csv"))
cat("m12.5 seconds:", sec_125, "\n")
cat("ELGM: skipped (13 outer parameters)\n")
