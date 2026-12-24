# BUGS Book Example 7.3.1：腎臟移植損傷分數的序位邏輯斯迴歸（加捐贈者隨機截距的延伸；資料是模擬的）
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(dplyr))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "bugs/b06_ordinal")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/bugs/b06_ordinal.csv"

raw <- read.csv(file.path(book_dir, "data/bugs_kidney_sim.csv"))
dat <- list(score = raw$Score, l_apd = raw$lAPD, donor = raw$donor, N = nrow(raw), D = max(raw$donor))

# 書的寫法（累積機率相減）。照 RTMB 版：c1 不受限（書的 c[1] <- dc[1] 讓 c1 > 0 只是寫法的副作用），
# 其餘增量 dc ~ U(0, 20)。延伸：捐贈者隨機截距 u ~ N(0, sigma)，sigma ~ U(0, 10)
code <- quote({
  for (i in 1:N) {
    score[i] ~ dcat(p[i, 1:6])
    p[i, 1] <- 1 - Q[i, 1]
    for (r in 2:5) {
      p[i, r] <- Q[i, r - 1] - Q[i, r]
    }
    p[i, 6] <- Q[i, 5]
    for (r in 1:5) {
      logit(Q[i, r]) <- b_apd * l_apd[i] + u[donor[i]] - cut[r]
    }
  }
  for (d in 1:D) {
    u[d] ~ dnorm(0, sd = sigma)
  }
  cut[1] <- c1
  for (r in 2:5) {
    cut[r] <- cut[r - 1] + dc[r]
    dc[r] ~ dunif(0, 20)
  }
  c1 ~ dnorm(0, 0.001)
  b_apd ~ dnorm(0, 0.001)
  sigma ~ dunif(0, 10)
})

t0 <- proc.time()[["elapsed"]]
fit <- tryCatch(jaba_ml(code, dat), error = function(e) {
  cat("jaba_ml error:", conditionMessage(e), "\n")
  NULL
})
sec_ml <- proc.time()[["elapsed"]] - t0
print(fit)
print(summary(fit))
cat(sprintf("ML wall time %.2f s\n", sec_ml))

# 和 RTMB 版對齊：log dc、log sigma
vals <- jaba_values(fit)
jaba_est <- c(b = vals$b_apd, c1 = vals$c1, setNames(log(vals$dc[2:5]), paste0("log_dc", 2:5)),
  log_sigma = log(vals$sigma))

rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
rtmb_fit <- read.csv(file.path(ex_dir, "report/fit.csv"))
nll_rtmb <- rtmb_fit |> filter(method == "LE-MML") |> pull(nll)
cat(sprintf("-logLik: jaba %.6f, RTMB LE-MML %.6f, diff %.2e\n", fit$nll, nll_rtmb, fit$nll - nll_rtmb))

# 書：勝算比 1.46（真實資料、沒有捐贈者效果），換成 b = log 1.46，SD 0.088
book <- read.csv(file.path(ex_dir, "report/table_book.csv")) |> slice(1)
res <- tibble(model = "donor random intercept", parameter = names(jaba_est), jaba_ml = unname(jaba_est)) |>
  left_join(rtmb |> filter(method == "LE-MML") |> select(parameter, rtmb_ml = estimate), by = "parameter") |>
  mutate(
    diff = jaba_ml - rtmb_ml,
    book_value = ifelse(parameter == "b", book$book_value, NA),
    book_sd = ifelse(parameter == "b", book$book_sd_or_se, NA),
    diff_in_book_sd = (jaba_ml - book_value) / book_sd
  )

# 書的原模式（沒有捐贈者效果）：u 拿掉
code_single <- quote({
  for (i in 1:N) {
    score[i] ~ dcat(p[i, 1:6])
    p[i, 1] <- 1 - Q[i, 1]
    for (r in 2:5) {
      p[i, r] <- Q[i, r - 1] - Q[i, r]
    }
    p[i, 6] <- Q[i, 5]
    for (r in 1:5) {
      logit(Q[i, r]) <- b_apd * l_apd[i] - cut[r]
    }
  }
  cut[1] <- c1
  for (r in 2:5) {
    cut[r] <- cut[r - 1] + dc[r]
    dc[r] ~ dunif(0, 20)
  }
  c1 ~ dnorm(0, 0.001)
  b_apd ~ dnorm(0, 0.001)
})
dat_single <- dat[c("score", "l_apd", "N")]
t0 <- proc.time()[["elapsed"]]
fit_s <- jaba_ml(code_single, dat_single)
sec_s <- proc.time()[["elapsed"]] - t0
print(fit_s)
cat(sprintf("single ML wall time %.2f s\n", sec_s))
nll_rtmb_s <- rtmb_fit |> filter(method == "book model, ML") |> pull(nll)
cat(sprintf("single -logLik: jaba %.6f, RTMB %.6f, diff %.2e\n", fit_s$nll, nll_rtmb_s, fit_s$nll - nll_rtmb_s))
vs <- jaba_values(fit_s)
est_s <- c(b = vs$b_apd, c1 = vs$c1, setNames(log(vs$dc[2:5]), paste0("log_dc", 2:5)))
res_s <- tibble(model = "book (no donor effect)", parameter = names(est_s), jaba_ml = unname(est_s)) |>
  left_join(rtmb |> filter(method == "book model, ML (no donor effect)") |> select(parameter, rtmb_ml = estimate),
    by = "parameter") |>
  mutate(
    diff = jaba_ml - rtmb_ml,
    book_value = ifelse(parameter == "b", book$book_value, NA),
    book_sd = ifelse(parameter == "b", book$book_sd_or_se, NA),
    diff_in_book_sd = (jaba_ml - book_value) / book_sd
  )

# 只為了確認：dcat_sum_one = TRUE（機率已經加總為 1）是否給同樣的結果
fit_one <- jaba_ml(jaba(code, dat, dcat_sum_one = TRUE))
cat(sprintf("dcat_sum_one = TRUE: -logLik %.6f (diff to default %.2e), %.2f s\n", fit_one$nll,
  fit_one$nll - fit$nll, fit_one$sec_fit))

cat("ELGM: skipped (outer parameters 7 > 6)\n")
res <- bind_rows(res, res_s)
print(as.data.frame(res))
write.csv(res, out_csv, row.names = FALSE)
