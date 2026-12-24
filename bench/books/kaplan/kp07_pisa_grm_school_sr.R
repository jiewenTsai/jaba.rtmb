# 延伸例（書中沒有）：PISA 2018 閱讀樂趣 5 題 GRM，學生巢套於學校，jaba 版（進階分層 SR(z) + Laplace(u)）
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "kaplan/kp07_pisa_grm_school")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/kaplan/kp07_pisa_grm_school_sr.csv"

# 資料：和 model.R 的 load_school() 一樣（Q01、Q04、Q05 反向；ESCS 全樣本置中）
item_cols <- c("ST160Q01IA", "ST160Q02IA", "ST160Q03IA", "ST160Q04IA", "ST160Q05IA")
reverse_items <- c("ST160Q01IA", "ST160Q04IA", "ST160Q05IA")
raw <- read.csv(file.path(book_dir, "data/kaplan_pisa2018.BayesBook.csv"))
y_wide <- as.matrix(raw[, item_cols])
y_wide[, reverse_items] <- 5 - y_wide[, reverse_items]
school <- as.integer(factor(raw$SchoolID))
dat <- list(y = unname(y_wide), escs = raw$ESCS - mean(raw$ESCS), school = school,
  N = nrow(y_wide), J = 5, G = max(school))

# θ_i = γ ESCS_i + u_g(i) + z_i，z ~ N(0, 1)（識別），u ~ N(0, σ_u²)
# GRM：P(y ≥ k) = ilogit(a θ − b_k)，b_{k+1} = b_k + d_k
code <- quote({
  for (i in 1:N) {
    z[i] ~ dnorm(0, sd = 1)
    theta[i] <- gamma_escs * escs[i] + u[school[i]] + z[i]
    for (j in 1:J) {
      for (k in 1:3) {
        Q[i, j, k] <- ilogit(a[j] * theta[i] - b[j, k])
      }
      p[i, j, 1] <- 1 - Q[i, j, 1]
      p[i, j, 2] <- Q[i, j, 1] - Q[i, j, 2]
      p[i, j, 3] <- Q[i, j, 2] - Q[i, j, 3]
      p[i, j, 4] <- Q[i, j, 3]
      y[i, j] ~ dcat(p[i, j, 1:4])
    }
  }
  for (g in 1:G) {
    u[g] ~ dnorm(0, sd = sigma_u)
  }
  for (j in 1:J) {
    a[j] ~ dlnorm(0, sdlog = 1)
    b[j, 1] ~ dnorm(0, sd = 5)
    for (k in 1:2) {
      d[j, k] ~ dlnorm(0, sdlog = 1)
      b[j, k + 1] <- b[j, k] + d[j, k]
    }
  }
  gamma_escs ~ dnorm(0, sd = 5)
  sigma_u ~ T(dt(0, 1, 1), 0, Inf)
})

t0 <- proc.time()[["elapsed"]]
# 進階分層（照 RTMB 的 LE-MML）：簡易介面把 z 和 u 都放進 Laplace（每校一個單位、約 30 維），
# 等於 RTMB 的「全 Laplace」。這裡指定 z 用 sr（預設格點 ±7、h = 0.2）、u 用 Laplace
# 預設格點（±7、h = 0.2）在 20 GB 上限下 NaN（峰值 14.5 GB，見 kp07_pisa_grm_school_sr_h02.log），改用 ±6、h = 0.4
mod <- jaba(code, dat, latent = list(sr = "z", random = "u"), sr_grid = seq(-6, 6, 0.4))
print(mod)
cat("build seconds:", proc.time()[["elapsed"]] - t0, "\n")
fit <- jaba_ml(mod)
sec <- proc.time()[["elapsed"]] - t0
print(fit)
sm <- summary(fit)
print(sm)
cat("seconds (build + fit):", sec, "\n")

# 比較：RTMB 的 a、b（table_items.csv）、γ、log σ_u（estimates.csv）
items_rtmb <- read.csv(file.path(ex_dir, "report/table_items.csv"))
est_rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv")) |>
  filter(method == "LE-MML SR(z)+Lap(school)")
fit_rtmb <- read.csv(file.path(ex_dir, "report/fit.csv")) |>
  filter(method == "LE-MML SR(z)+Lap(school)")
book <- read.csv(file.path(ex_dir, "report/table_book.csv"))

vals <- jaba_values(fit)
sigma_u_rtmb <- exp(est_rtmb$estimate[est_rtmb$parameter == "log_sigma_u"])
out <- tibble(
  parameter = c(paste0("a_", item_cols), paste0("b1_", item_cols), paste0("b2_", item_cols),
    paste0("b3_", item_cols), "gamma_escs", "sigma_u", "ICC"),
  jaba_ml = c(vals$a, vals$b[, 1], vals$b[, 2], vals$b[, 3], vals$gamma_escs, vals$sigma_u,
    vals$sigma_u^2 / (vals$sigma_u^2 + 1)),
  rtmb_ml = c(items_rtmb$a, items_rtmb$b1, items_rtmb$b2, items_rtmb$b3,
    est_rtmb$estimate[est_rtmb$parameter == "gamma_escs"], sigma_u_rtmb,
    sigma_u_rtmb^2 / (sigma_u_rtmb^2 + 1))
) |>
  mutate(diff = jaba_ml - rtmb_ml, book_value = NA_real_, book_sd = NA_real_)
out$book_value[out$parameter == "ICC"] <- book$book_value
out$book_sd[out$parameter == "ICC"] <- book$book_sd_or_se
out <- out |>
  mutate(diff_in_book_sd = (jaba_ml - book_value) / book_sd) |>
  bind_rows(tibble(parameter = "-logLik", jaba_ml = -as.numeric(logLik(fit)),
    rtmb_ml = fit_rtmb$nll, diff = jaba_ml - rtmb_ml))
print(out, n = Inf, width = Inf)
write.csv(out, out_csv, row.names = FALSE)
cat("book: extension, the ICC row compares with the PV1READ ICC (different construct)\n")
cat("ELGM: skipped (22 outer parameters > 6)\n")
