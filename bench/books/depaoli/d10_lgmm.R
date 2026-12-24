# Depaoli (2021) §10.5：兩類潛在成長混合模式（LGMM），jaba 版
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "depaoli/d10_lgmm")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/depaoli/d10_lgmm.csv"

# 資料：和 model.R 的 simulate_lgmm() 一樣（Table 10.1 的值，seed 20261130）
time_code <- c(0, 5, 9, 15)
lambda_growth <- cbind(1, time_code)
tv <- list(
  pi1 = 0.099,
  alpha = list(c(40.886, 2.860), c(20.934, 1.982)),
  psi = list(matrix(c(109.325, -6.026, -6.026, 0.502), 2, 2),
    matrix(c(22.898, 1.244, 1.244, 0.082), 2, 2)),
  theta = c(19.596, 16.366, 23.614, 71.706)
)
set.seed(20261130)
n <- 600
cls <- ifelse(runif(n) < tv$pi1, 1L, 2L)
y <- t(sapply(cls, function(k) {
  eta <- MASS::mvrnorm(1, tv$alpha[[k]], tv$psi[[k]])
  as.vector(lambda_growth %*% eta) + rnorm(4, 0, sqrt(tv$theta))
}))

# BUGS 模式：成長因素解析積掉（類內 y ~ MVN(Λ α_k, Λ Ψ_k Λ' + Θ)），類別 z 加總
# 標籤：α_I,2 = α_I,1 − gap（gap > 0，對應 Mplus 的 a2 < a1）
code <- quote({
  for (i in 1:N) {
    z[i] ~ dcat(pi[1:2])
    y[i, 1:4] ~ dmnorm(m[z[i], 1:4], cov = V[z[i], 1:4, 1:4])
  }
  pi[1:2] ~ ddirch(d_prior[1:2])
  aI[1] ~ dnorm(0, sd = 100)
  gap ~ dlnorm(0, sdlog = 3)
  aI[2] <- aI[1] - gap
  for (k in 1:2) {
    aS[k] ~ dnorm(0, sd = 100)
    sdI[k] ~ dunif(0, 100)
    sdS[k] ~ dunif(0, 100)
    r[k] ~ dunif(-1, 1)
    for (a in 1:4) {
      m[k, a] <- aI[k] + tc[a] * aS[k]
      for (b in 1:4) {
        V[k, a, b] <- sdI[k]^2 + (tc[a] + tc[b]) * r[k] * sdI[k] * sdS[k] +
          tc[a] * tc[b] * sdS[k]^2 + I4[a, b] * th[a]^2
      }
    }
  }
  for (a in 1:4) {
    th[a] ~ dunif(0, 100)
  }
})
dat <- list(y = y, N = n, tc = time_code, I4 = diag(4), d_prior = c(1, 1))

t0 <- proc.time()[["elapsed"]]
# 不給 inits 時（先驗抽的起點）停在退化解：convergence 1、−logLik 8389.88（RTMB 8167.01），π1 = 1。
# 給和 RTMB start_par 一樣的起點
inits <- list(aI = c(35, NA), gap = 12, aS = c(2.5, 2), sdI = c(8, 5), sdS = c(0.6, 0.3),
  r = c(0, 0), th = c(4, 4, 5, 8), pi = c(0.2, 0.8))
fit <- jaba_ml(code, dat, inits = inits)
sec <- proc.time()[["elapsed"]] - t0
print(fit)
print(summary(fit))
cat("seconds (build + fit):", sec, "\n")

v <- jaba_values(fit)
psi_cov <- v$r * v$sdI * v$sdS
jaba_tab <- tibble(
  parameter = c("pi1", "I_mean_1", "S_mean_1", "I_var_1", "S_var_1", "cov_IS_1",
    "I_mean_2", "S_mean_2", "I_var_2", "S_var_2", "cov_IS_2", paste0("theta_", 1:4)),
  jaba_ml = c(v$pi[1], v$aI[1], v$aS[1], v$sdI[1]^2, v$sdS[1]^2, psi_cov[1],
    v$aI[1] - v$gap, v$aS[2], v$sdI[2]^2, v$sdS[2]^2, psi_cov[2], v$th^2)
)
est_rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
fit_rtmb <- read.csv(file.path(ex_dir, "report/fit.csv")) |> filter(method == "LE-MML (ML)")
book <- read.csv(file.path(ex_dir, "report/table_book.csv")) |> slice(1:15)
out <- jaba_tab |>
  left_join(est_rtmb |> select(parameter, rtmb_ml = lemml_ml), by = "parameter") |>
  left_join(book |> select(parameter, book_value, book_sd = book_sd_or_se), by = "parameter") |>
  mutate(diff = jaba_ml - rtmb_ml, diff_in_book_sd = (jaba_ml - book_value) / book_sd) |>
  select(parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd) |>
  bind_rows(tibble(parameter = c("rho_2", "-logLik"), jaba_ml = c(v$r[2], -as.numeric(logLik(fit))),
    rtmb_ml = c(tanh(7.6), fit_rtmb$nll))) |>
  mutate(diff = jaba_ml - rtmb_ml)
print(out, n = Inf, width = Inf)
write.csv(out, out_csv, row.names = FALSE)
cat("rho_2 rtmb_ml is tanh(7.6) from the README (boundary)\n")
cat("ELGM: skipped (15 outer parameters > 6)\n")
