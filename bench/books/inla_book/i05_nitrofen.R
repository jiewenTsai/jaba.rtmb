# Wang, Ryan & Faraway §5：nitrofen 毒性試驗，Poisson 加每隻水蚤的 iid 隨機截距
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(dplyr))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "inla_book/i05_nitrofen")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/inla_book/i05_nitrofen.csv"

# 和 model.R 一樣：每隻水蚤 3 窩，長格式；濃度除以 300
raw <- boot::nitrofen
n_flea <- nrow(raw)
dat <- list(
  live = as.vector(t(as.matrix(raw[, c("brood1", "brood2", "brood3")]))),
  conc = rep(raw$conc, each = 3) / 300,
  brood = rep(1:3, times = n_flea),
  flea = rep(seq_len(n_flea), each = 3),
  N = 3 * n_flea,
  F = n_flea
)

# live ~ conc * brood + (1 | flea)：第一窩當基準（b_br[1] <- 0、b_cb[1] <- 0）
# INLA 預設：固定效果近乎平坦（這裡寫 N(0, 精確度 0.001)），iid 精確度 ~ Gamma(1, 5e-5)
code <- quote({
  for (i in 1:N) {
    live[i] ~ dpois(lambda[i])
    log(lambda[i]) <- b0 + b_conc * conc[i] + b_br[brood[i]] + b_cb[brood[i]] * conc[i] + u[flea[i]]
  }
  for (f in 1:F) {
    u[f] ~ dnorm(0, tau)
  }
  b_br[1] <- 0
  b_cb[1] <- 0
  for (k in 2:3) {
    b_br[k] ~ dnorm(0, 0.001)
    b_cb[k] ~ dnorm(0, 0.001)
  }
  b0 ~ dnorm(0, 0.001)
  b_conc ~ dnorm(0, 0.001)
  tau ~ dgamma(1, 5e-5)
})

t0 <- proc.time()[["elapsed"]]
fit <- jaba_ml(code, dat)
sec_ml <- proc.time()[["elapsed"]] - t0
print(fit)
print(summary(fit))
cat(sprintf("ML wall time %.2f s\n", sec_ml))

rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
rtmb_fit <- read.csv(file.path(ex_dir, "report/fit.csv"))
nll_rtmb <- rtmb_fit |> filter(method == "LE-MML (SR)") |> pull(nll)
cat(sprintf("-logLik: jaba %.6f, RTMB LE-MML %.6f, diff %.2e\n", fit$nll, nll_rtmb, fit$nll - nll_rtmb))

vals <- jaba_values(fit)
jaba_est <- c(beta0 = vals$b0, beta_conc = vals$b_conc, beta_b2 = vals$b_br[2], beta_b3 = vals$b_br[3],
  beta_conc_b2 = vals$b_cb[2], beta_conc_b3 = vals$b_cb[3], log_sigma = -0.5 * log(vals$tau))

# 書的表：md 4176-4182 是 glmer nAGQ = 25（ML），對 ML 比
book <- read.csv(file.path(ex_dir, "report/table_book.csv")) |>
  filter(grepl("glmer", book_location)) |>
  select(parameter, book_value, book_sd = book_sd_or_se) |>
  mutate(parameter = recode(parameter, sigma = "log_sigma"))

res <- tibble(parameter = names(jaba_est), jaba_ml = unname(jaba_est)) |>
  left_join(rtmb |> filter(method == "LE-MML (SR)") |> select(parameter, rtmb_ml = estimate), by = "parameter") |>
  mutate(diff = jaba_ml - rtmb_ml) |>
  left_join(book, by = "parameter") |>
  mutate(
    book_diff_abs = ifelse(parameter == "log_sigma", exp(jaba_ml), jaba_ml) - book_value,
    diff_in_book_sd = book_diff_abs / book_sd
  ) |>
  select(parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, book_diff_abs)
cat("ELGM: skipped (outer parameters 7 > 6)\n")
print(as.data.frame(res))
write.csv(res, out_csv, row.names = FALSE)
