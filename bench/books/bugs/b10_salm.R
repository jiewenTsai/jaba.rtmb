# BUGS Book Example 10.3.1 (Salmonella)：Poisson 對數線性模式加上每個培養皿的過度離散隨機效果
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(dplyr))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "bugs/b10_salm")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/bugs/b10_salm.csv"

raw <- read.csv(file.path(book_dir, "data/bugs_salmonella.csv"))
dat <- list(y = raw$y, dose = raw$dose, N = nrow(raw))

# 書的寫法：lambda ~ dnorm(0, 精確度 1/omega^2)、omega ~ U(0, 100)、係數 N(0, 精確度 1e-4)
code <- quote({
  for (i in 1:N) {
    y[i] ~ dpois(mu[i])
    log(mu[i]) <- alpha + beta * log(dose[i] + 10) + gamma * dose[i] + lambda[i]
    lambda[i] ~ dnorm(0, inv_omega2)
  }
  inv_omega2 <- 1 / pow(omega, 2)
  omega ~ dunif(0, 100)
  alpha ~ dnorm(0, 1.0E-4)
  beta ~ dnorm(0, 1.0E-4)
  gamma ~ dnorm(0, 1.0E-4)
})

# 簡易介面（不給 inits）先試；失敗時記錄錯誤，改給起始值
try_ml <- function(...) tryCatch(jaba_ml(code, dat, ...), error = function(e) {
  cat("jaba_ml error:", conditionMessage(e), "\n")
  NULL
})
t0 <- proc.time()[["elapsed"]]
fit <- try_ml()
used_inits <- list()
if (is.null(fit)) {
  # jaba 預設起始值：omega = 50（U(0, 100) 的中點），beta = gamma = 1（被當成乘積因子）；
  # gamma * dose（dose 到 1000）讓 exp() 溢位
  used_inits <- list(beta = 0, gamma = 0)
  fit <- try_ml(inits = used_inits)
}
if (is.null(fit)) {
  used_inits <- list(beta = 0, gamma = 0, omega = 0.3)
  fit <- try_ml(inits = used_inits)
}
cat("inits used:", deparse(used_inits), "\n")
sec_ml <- proc.time()[["elapsed"]] - t0
print(fit)
print(summary(fit))
cat(sprintf("ML wall time %.2f s\n", sec_ml))

# RTMB 版：gamma_k 是 dose / 1000 的係數，log omega
vals <- jaba_values(fit)
jaba_est <- c(alpha = vals$alpha, beta = vals$beta, gamma_k = 1000 * vals$gamma, log_omega = log(vals$omega))

rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
rtmb_fit <- read.csv(file.path(ex_dir, "report/fit.csv")) |> filter(method == "LE-MML")
cat(sprintf("-logLik: jaba %.6f, RTMB LE-MML %.6f, diff %.2e\n", fit$nll, rtmb_fit$nll, fit$nll - rtmb_fit$nll))

book <- read.csv(file.path(ex_dir, "report/table_book.csv")) |>
  filter(rtmb_method == "LE-MML (mode)") |>
  select(parameter, book_value, book_sd = book_sd_or_se) |>
  mutate(parameter = ifelse(parameter == "omega", "log_omega", parameter))

res <- tibble(parameter = names(jaba_est), jaba_ml = unname(jaba_est)) |>
  left_join(rtmb |> filter(method == "LE-MML") |> select(parameter, rtmb_ml = estimate), by = "parameter") |>
  mutate(diff = jaba_ml - rtmb_ml) |>
  left_join(book, by = "parameter") |>
  mutate(
    jaba_book_scale = ifelse(parameter == "log_omega", exp(jaba_ml), jaba_ml),
    diff_in_book_sd = (jaba_book_scale - book_value) / book_sd
  ) |>
  select(parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd)

# ELGM：外層 4 個參數
t0 <- proc.time()[["elapsed"]]
fit_b <- jaba_elgm(code, dat, inits = used_inits)
cat(sprintf("ELGM k = 3 wall time %.2f s\n", proc.time()[["elapsed"]] - t0))
print(fit_b)
describe_layers(fit_b$model)
t0 <- proc.time()[["elapsed"]]
fit_b5 <- jaba_elgm(fit_b$model, k = 5)
cat(sprintf("ELGM k = 5 wall time %.2f s\n", proc.time()[["elapsed"]] - t0))
print(fit_b5)

elgm_cmp <- fit_b5$summary |>
  select(parameter = par, jaba_elgm_mean = mean, jaba_elgm_sd = sd) |>
  mutate(
    jaba_elgm_mean = ifelse(parameter == "gamma", 1000 * jaba_elgm_mean, jaba_elgm_mean),
    jaba_elgm_sd = ifelse(parameter == "gamma", 1000 * jaba_elgm_sd, jaba_elgm_sd),
    parameter = recode(parameter, gamma = "gamma_k")
  ) |>
  left_join(rtmb |> filter(method == "ELGM") |> select(parameter, rtmb_elgm_mean = estimate, rtmb_elgm_sd = se_or_sd),
    by = "parameter")
print(elgm_cmp)

res <- res |> left_join(elgm_cmp |> mutate(parameter = recode(parameter, omega = "log_omega")), by = "parameter")
print(res)
write.csv(res, out_csv, row.names = FALSE)
