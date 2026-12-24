# Kaplan (2024) Ex 8.1：兩因素 CFA（常態），再改寫成兩維 GRM，jaba 版
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "kaplan/kp08_cfa_grm")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/kaplan/kp08_cfa_grm.csv"

# 資料：和 model.R 的 load_cfa() 一樣（替代資料 PISA 2018 ST160/ST161，三題反向）
item_cols <- c("ST160Q01IA", "ST160Q02IA", "ST160Q03IA", "ST160Q04IA",
  "ST161Q01HA", "ST161Q02HA", "ST161Q03HA", "ST161Q06HA")
reverse_items <- c("ST160Q01IA", "ST160Q04IA", "ST161Q06HA")
raw <- read.csv(file.path(book_dir, "data/kaplan_pisa2018.BayesBook.csv"))
y_wide <- as.matrix(raw[, item_cols])
y_wide[, reverse_items] <- 5 - y_wide[, reverse_items]
y_std <- scale(y_wide)
attributes(y_std) <- list(dim = dim(y_wide))
f_of_item <- c(1, 1, 1, 1, 2, 2, 2, 2)

# ---- 1. 常態 CFA（書的版本）：θ1 = z1，θ2 = ρ z1 + sqrt(1 − ρ²) z2 ----
code_normal <- quote({
  for (i in 1:N) {
    z1[i] ~ dnorm(0, sd = 1)
    z2[i] ~ dnorm(0, sd = 1)
    th[i, 1] <- z1[i]
    th[i, 2] <- rho * z1[i] + sqrt(1 - rho^2) * z2[i]
    for (j in 1:J) {
      y[i, j] ~ dnorm(nu[j] + lambda[j] * th[i, f[j]], sd = psi[j])
    }
  }
  for (j in 1:J) {
    nu[j] ~ dnorm(0, sd = 10)
    lambda[j] ~ dlnorm(0, sdlog = 1)
    psi[j] ~ dunif(0, 10)
  }
  rho ~ dunif(-1, 1)
})
dat_normal <- list(y = y_std, N = nrow(y_std), J = 8, f = f_of_item)
t0 <- proc.time()[["elapsed"]]
fit_n <- jaba_ml(code_normal, dat_normal, latent = c("z1", "z2"))
sec_n <- proc.time()[["elapsed"]] - t0
print(fit_n)
sm_n <- summary(fit_n)
print(sm_n)
cat("normal CFA seconds (build + fit):", sec_n, "\n")

# ---- 2. GRM：P(y ≥ k) = ilogit(a θ − b_k)，門檻 b_{k+1} = b_k + d_k（d > 0） ----
code_grm <- quote({
  for (i in 1:N) {
    z1[i] ~ dnorm(0, sd = 1)
    z2[i] ~ dnorm(0, sd = 1)
    th[i, 1] <- z1[i]
    th[i, 2] <- rho * z1[i] + sqrt(1 - rho^2) * z2[i]
    for (j in 1:J) {
      for (k in 1:3) {
        Q[i, j, k] <- ilogit(a[j] * th[i, f[j]] - b[j, k])
      }
      p[i, j, 1] <- 1 - Q[i, j, 1]
      p[i, j, 2] <- Q[i, j, 1] - Q[i, j, 2]
      p[i, j, 3] <- Q[i, j, 2] - Q[i, j, 3]
      p[i, j, 4] <- Q[i, j, 3]
      y[i, j] ~ dcat(p[i, j, 1:4])
    }
  }
  for (j in 1:J) {
    a[j] ~ dlnorm(0, sdlog = 1)
    b[j, 1] ~ dnorm(0, sd = 5)
    for (k in 1:2) {
      d[j, k] ~ dlnorm(0, sdlog = 1)
      b[j, k + 1] <- b[j, k] + d[j, k]
    }
  }
  rho ~ dunif(-1, 1)
})
dat_grm <- list(y = y_wide, N = nrow(y_wide), J = 8, f = f_of_item)
t0 <- proc.time()[["elapsed"]]
fit_g <- jaba_ml(code_grm, dat_grm, latent = c("z1", "z2"))
sec_g <- proc.time()[["elapsed"]] - t0
print(fit_g)
sm_g <- summary(fit_g)
print(sm_g)
cat("GRM seconds (build + fit):", sec_g, "\n")

# ---- 比較 ----
est_rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
fit_rtmb <- read.csv(file.path(ex_dir, "report/fit.csv"))
thr_rtmb <- read.csv(file.path(ex_dir, "report/table_thresholds.csv"))
book <- read.csv(file.path(ex_dir, "report/table_book.csv"))

vals_n <- jaba_values(fit_n)
vals_g <- jaba_values(fit_g)
tab_n <- tibble(parameter = c(paste0("lambda_", item_cols), "rho"),
  jaba_ml = c(vals_n$lambda, vals_n$rho)) |>
  left_join(est_rtmb |> filter(method == "normal CFA (RTMB Laplace)") |>
    select(parameter, rtmb_ml = estimate), by = "parameter") |>
  mutate(book_param = c(sprintf("lambda[%d]", 1:8), "fac_cor[2,1]")) |>
  left_join(book |> select(book_param = parameter, book_value, book_sd = book_sd_or_se), by = "book_param") |>
  mutate(model = "normal CFA") |>
  select(-book_param)
b_hat <- vals_g$b
tab_g <- bind_rows(
  tibble(parameter = c(paste0("a_", item_cols), "rho"), jaba_ml = c(vals_g$a, vals_g$rho)) |>
    left_join(est_rtmb |> filter(method == "GRM LE-MML (2D SR)") |>
      select(parameter, rtmb_ml = estimate), by = "parameter"),
  tibble(parameter = c(paste0("b1_", item_cols), paste0("b2_", item_cols), paste0("b3_", item_cols)),
    jaba_ml = as.vector(b_hat),
    rtmb_ml = c(thr_rtmb$b1_lemml, thr_rtmb$b2_lemml, thr_rtmb$b3_lemml))
) |>
  mutate(model = "GRM")
out <- bind_rows(tab_n, tab_g) |>
  mutate(diff = jaba_ml - rtmb_ml, diff_in_book_sd = NA_real_) |>
  select(model, parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd)
out <- bind_rows(out,
  tibble(model = "normal CFA", parameter = "-logLik", jaba_ml = -as.numeric(logLik(fit_n)),
    rtmb_ml = fit_rtmb$nll[fit_rtmb$method == "normal CFA (RTMB Laplace)"]),
  tibble(model = "GRM", parameter = "-logLik", jaba_ml = -as.numeric(logLik(fit_g)),
    rtmb_ml = fit_rtmb$nll[fit_rtmb$method == "GRM LE-MML (2D SR h=0.2)"])) |>
  mutate(diff = jaba_ml - rtmb_ml)
print(out, n = Inf, width = Inf)
write.csv(out, out_csv, row.names = FALSE)
cat("book: different data (PISA 2018 substitute), diff_in_book_sd not computed\n")
cat("ELGM: skipped (normal CFA 25 outer, GRM 33 outer parameters > 6)\n")
