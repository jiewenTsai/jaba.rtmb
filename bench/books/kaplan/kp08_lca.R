# Kaplan (2024) Ex 8.2：ECLS-K 一年級秋季的潛在類別分析（3 類、5 個二元指標），jaba 版
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "kaplan/kp08_lca")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/kaplan/kp08_lca.csv"

item_names <- c("letterrec3", "beginning3", "ending3", "words3", "reading3")
raw <- read.csv(file.path(book_dir, "data/kaplan_eclsk.reading.csv"))
y <- as.matrix(raw[, item_names])
dat <- list(y = y, N = nrow(y), J = ncol(y), K = 3, alpha_prior = rep(1, 3))

# BUGS 模式：書的先驗 p ~ U(0, 1)、α ~ Dirichlet(1, 1, 1)
code <- quote({
  for (i in 1:N) {
    z[i] ~ dcat(alpha[1:K])
    for (j in 1:J) {
      y[i, j] ~ dbern(p[z[i], j])
    }
  }
  alpha[1:K] ~ ddirch(alpha_prior[1:K])
  for (k in 1:K) {
    for (j in 1:J) {
      p[k, j] ~ dunif(0, 1)
    }
  }
})

# 標籤：RTMB 版用 ending3 遞增排序。jaba 沒有排序限制，
# 起始值讓三類照總分高低分開（和 RTMB 版 start_par 一樣的粗分三群），估完再依 ending3 排序
total <- rowSums(y)
group <- cut(total, c(-1, 1.5, 3.5, 6), labels = FALSE)
rate <- apply(y, 2, function(v) tapply(v, group, mean))
p_start <- pmin(pmax(rate, 0.02), 0.98)

t0 <- proc.time()[["elapsed"]]
fit <- jaba_ml(code, dat, inits = list(p = p_start))
sec <- proc.time()[["elapsed"]] - t0
print(fit)
print(summary(fit))
cat("seconds (build + fit):", sec, "\n")

vals <- jaba_values(fit)
ord <- order(vals$p[, 3])
p_hat <- vals$p[ord, , drop = FALSE]
alpha_hat <- vals$alpha[ord]
jaba_tab <- bind_rows(
  tibble(parameter = sprintf("alpha[%d]", 1:3), jaba_ml = alpha_hat),
  expand_grid(j = 1:5, k = 1:3) |>
    mutate(parameter = sprintf("p[%d,%s]", k, item_names[j]), jaba_ml = p_hat[cbind(k, j)]) |>
    select(parameter, jaba_ml)
)

est_rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv")) |>
  filter(method == "LE-MML (SR discrete)")
fit_rtmb <- read.csv(file.path(ex_dir, "report/fit.csv")) |>
  filter(method == "LE-MML (SR discrete)")
# 書：Table 8.4（poLCA ML，沒有 SD）與 Table 8.3（VB 平均、SD）
book_all <- read.csv(file.path(ex_dir, "report/table_book.csv"))
book_ml <- book_all |> filter(grepl("8.4", book_location)) |> select(parameter, book_ml = book_value)
book_vb <- book_all |> filter(grepl("8.3", book_location)) |>
  select(parameter, book_value, book_sd = book_sd_or_se)

out <- jaba_tab |>
  left_join(est_rtmb |> select(parameter, rtmb_ml = estimate), by = "parameter") |>
  left_join(book_vb, by = "parameter") |>
  left_join(book_ml, by = "parameter") |>
  mutate(diff = jaba_ml - rtmb_ml,
    diff_in_book_sd = if_else(book_sd > 0, (jaba_ml - book_value) / book_sd, NA_real_),
    diff_book_polca = jaba_ml - book_ml) |>
  select(parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, book_ml, diff_book_polca)
out <- bind_rows(out, tibble(parameter = "-logLik", jaba_ml = -as.numeric(logLik(fit)),
  rtmb_ml = fit_rtmb$nll, diff = jaba_ml - rtmb_ml))
print(out, n = Inf, width = Inf)
write.csv(out, out_csv, row.names = FALSE)
cat("ELGM: skipped (17 outer parameters > 6)\n")
