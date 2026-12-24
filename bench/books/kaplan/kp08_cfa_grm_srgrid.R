# Kaplan (2024) Ex 8.1：兩因素 CFA（常態），再改寫成兩維 GRM，jaba 版
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "kaplan/kp08_cfa_grm")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/kaplan/kp08_cfa_grm_q15.csv"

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
# 預設 10 點適應性求積的 −logLik 比 RTMB（60 × 60 格點）高 0.55，改成每維 15 點檢查
# sr_adaptive = 15 在 20 GB 上限下 bad_alloc（見 kp08_cfa_grm_q15_badalloc.log），改用和 RTMB 一樣的固定格點 ±6、h = 0.2
fit_g <- jaba_ml(code_grm, dat_grm, latent = list(sr = c("z1", "z2")), sr_grid = seq(-6, 6, 0.2))

sec_g <- proc.time()[["elapsed"]] - t0
print(fit_g)
sm_g <- summary(fit_g)
print(sm_g)
cat("GRM seconds (build + fit):", sec_g, "\n")

fit_rtmb <- read.csv(file.path(ex_dir, "report/fit.csv"))
est_rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
vals_g <- jaba_values(fit_g)
out <- tibble(parameter = c(paste0("a_", item_cols), "rho", "-logLik"),
  jaba_ml = c(vals_g$a, vals_g$rho, -as.numeric(logLik(fit_g))),
  rtmb_ml = c(est_rtmb |> filter(method == "GRM LE-MML (2D SR)") |> pull(estimate),
    fit_rtmb$nll[fit_rtmb$method == "GRM LE-MML (2D SR h=0.2)"])) |>
  mutate(diff = jaba_ml - rtmb_ml)
print(out, n = Inf, width = Inf)
write.csv(out, out_csv, row.names = FALSE)
