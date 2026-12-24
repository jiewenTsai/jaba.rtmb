# Wang, Ryan & Faraway：二元反應加每筆觀測一個 iid 隨機效果（模擬資料；σ 幾乎無法辨識）
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(dplyr))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "inla_book/i02_iid_binary")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/inla_book/i02_iid_binary.csv"

# 和 model.R 的 simulate_book_data() 一樣
set.seed(1)
n <- 100
u_true <- rnorm(n)
y <- rbinom(n, size = 1, prob = plogis(1 + u_true))
dat <- list(y = y, N = n)

# INLA 的預設：截距平坦、iid 的精確度 ~ log-Gamma(1, 5e-5)，即 tau ~ Gamma(1, rate = 5e-5)
code <- quote({
  for (i in 1:N) {
    y[i] ~ dbern(p[i])
    logit(p[i]) <- mu + u[i]
    u[i] ~ dnorm(0, tau)
  }
  mu ~ dflat()
  tau ~ dgamma(1, 5e-5)
})

t0 <- proc.time()[["elapsed"]]
fit <- jaba_ml(code, dat)
sec_ml <- proc.time()[["elapsed"]] - t0
print(fit)
sm <- withCallingHandlers(summary(fit), warning = function(w) {
  cat("summary warning:", conditionMessage(w), "\n")
  invokeRestart("muffleWarning")
})
print(sm)
cat(sprintf("ML wall time %.2f s\n", sec_ml))

rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
rtmb_fit <- read.csv(file.path(ex_dir, "report/fit.csv"))
nll_rtmb <- rtmb_fit |> filter(method == "LE-MML (SR)") |> pull(nll)
cat(sprintf("-logLik: jaba %.6f, RTMB LE-MML %.6f, diff %.2e\n", fit$nll, nll_rtmb, fit$nll - nll_rtmb))
# 只有邊際機率 E[plogis(mu + sigma z)] 可辨識：兩邊都算出來比
vals <- jaba_values(fit)
p_bar <- function(mu, sigma) integrate(\(z) plogis(mu + sigma * z) * dnorm(z), -Inf, Inf, rel.tol = 1e-12)$value
rt <- rtmb |> filter(method == "LE-MML (SR)")
p_jaba <- p_bar(vals$mu, 1 / sqrt(vals$tau))
p_rtmb <- p_bar(rt$estimate[1], exp(rt$estimate[2]))
cat(sprintf("marginal P(y = 1): jaba %.6f, RTMB %.6f, mean(y) %.2f\n", p_jaba, p_rtmb, mean(y)))

res <- tibble(parameter = c("mu", "log_sigma", "p_bar"),
  jaba_ml = c(vals$mu, -0.5 * log(vals$tau), p_jaba),
  rtmb_ml = c(rt$estimate, p_rtmb)) |>
  mutate(diff = jaba_ml - rtmb_ml)

# ELGM：外層 2 個參數
t0 <- proc.time()[["elapsed"]]
fit_b <- jaba_elgm(code, dat)
cat(sprintf("ELGM k = 3 wall time %.2f s\n", proc.time()[["elapsed"]] - t0))
print(fit_b)
describe_layers(fit_b$model)
t0 <- proc.time()[["elapsed"]]
fit_b9 <- jaba_elgm(fit_b$model, k = 9)
cat(sprintf("ELGM k = 9 wall time %.2f s\n", proc.time()[["elapsed"]] - t0))
print(fit_b9)
pick <- which(fit_b9$summary$par == "log(tau)")
s1 <- jaba_moment(fit_b9, \(p) exp(-0.5 * p[pick]))
s2 <- jaba_moment(fit_b9, \(p) exp(-p[pick]))
sd_sigma <- sqrt(s2 - s1^2)
cat(sprintf("ELGM k = 9 sigma: mean %.4f, sd %.4f\n", s1, sd_sigma))
mu_b <- fit_b9$summary |> filter(par == "mu")

book <- read.csv(file.path(ex_dir, "report/table_book.csv")) |> select(parameter, book_value, book_sd = book_sd_or_se)
rt_b <- rtmb |> filter(method == "ELGM, inla prior")
elgm <- tibble(parameter = c("mu", "sigma"), jaba_elgm_mean = c(mu_b$mean, s1), jaba_elgm_sd = c(mu_b$sd, sd_sigma)) |>
  left_join(rt_b |> select(parameter, rtmb_elgm_mean = estimate, rtmb_elgm_sd = se_or_sd), by = "parameter") |>
  left_join(book, by = "parameter") |>
  mutate(elgm_diff_in_book_sd = (jaba_elgm_mean - book_value) / book_sd)
print(elgm)

# 書（INLA 預設先驗）報後驗平均：ML 眾數和它比，ELGM 平均也和它比
res <- res |>
  left_join(elgm |> mutate(parameter = recode(parameter, sigma = "log_sigma")), by = "parameter") |>
  mutate(diff_in_book_sd = (ifelse(parameter == "log_sigma", exp(jaba_ml), jaba_ml) - book_value) / book_sd) |>
  select(parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, everything())
print(as.data.frame(res))
write.csv(res, out_csv, row.names = FALSE)
