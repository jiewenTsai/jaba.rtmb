# 評分者人數少的多面向序位模式（sirt::data.ratings1），用 jaba 重寫
# RTMB 版：logit Pr(Y ≤ k) = c_k − φ，φ = σ_θ z_p − β_i − σ_rater v_r
#   z_p（SR）、v_r（Laplace）；外層 c1、log dc（2）、β（4）、log σ_θ、log σ_rater
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
library(tidyverse)
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "irt_extra/x03_few_raters")
out_dir <- "~/.claude/jobs/0338e0c6/tmp/books/irt_extra"

build_dat <- function(long) {
  person <- as.integer(factor(long$person))
  rater <- as.integer(factor(long$rater))
  list(
    y = long$score + 1L,
    person = person,
    rater = rater,
    crit = long$crit,
    N = nrow(long),
    P = max(person),
    R = max(rater)
  )
}
utils::data("data.ratings1", package = "sirt", envir = environment())
raw <- data.ratings1
raw$rater <- as.character(raw$rater)
crit_names <- paste0("k", 1:5)
long <- tibble(
  person = rep(raw$idstud, times = 5),
  rater = rep(raw$rater, times = 5),
  crit = rep(1:5, each = nrow(raw)),
  score = unlist(raw[, crit_names], use.names = FALSE)
)
dat <- build_dat(long)

# 模擬資料：和 model.R 的 simulate_ratings() 同一個程式與 seed
simulate_ratings <- function(truth, n_person = 150, n_rater = 10, raters_per_person = 2, seed = 20261201) {
  set.seed(seed)
  theta <- rnorm(n_person, 0, truth$sigma_theta)
  rho <- rnorm(n_rater, 0, truth$sigma_rater)
  rater_of <- lapply(seq_len(n_person), function(p) sample.int(n_rater, raters_per_person))
  pr <- data.frame(person = rep(seq_len(n_person), each = raters_per_person), rater = unlist(rater_of))
  long <- data.frame(
    person = rep(pr$person, times = 5),
    rater = rep(sprintf("S%02d", pr$rater), times = 5),
    crit = rep(1:5, each = nrow(pr))
  )
  beta_full <- c(0, truth$beta)
  phi <- theta[long$person] - beta_full[long$crit] - rho[as.integer(substr(long$rater, 2, 3))]
  cum_prob <- plogis(outer(phi, truth$c, function(p, cc) cc - p))
  u <- runif(nrow(long))
  long$score <- rowSums(u > cum_prob)
  long
}
truth <- list(c = c(-3.7, -0.2, 3.1), beta = c(0.9, 0.1, 0.7, 0.6), sigma_theta = 2.4, sigma_rater = 0.25)
dat_sim <- build_dat(simulate_ratings(truth))

# BUGS：累積 logit（clmm 的參數化），切點用第一個加正的增量
# 註：T(..., 0, ) 的上界留空會讓 jaba 出錯（argument "a" is missing），所以寫 Inf
code <- quote({
  for (n in 1:N) {
    eta[n] <- sigma_theta * z[person[n]] - beta[crit[n]] - rho[rater[n]]
    y[n] ~ dcat(pr[n, 1:4])
    pr[n, 1] <- ilogit(cut[1] - eta[n])
    pr[n, 2] <- ilogit(cut[2] - eta[n]) - ilogit(cut[1] - eta[n])
    pr[n, 3] <- ilogit(cut[3] - eta[n]) - ilogit(cut[2] - eta[n])
    pr[n, 4] <- 1 - ilogit(cut[3] - eta[n])
  }
  for (p in 1:P) {
    z[p] ~ dnorm(0, sd = 1)
  }
  for (r in 1:R) {
    rho[r] ~ dnorm(0, sd = sigma_rater)
  }
  beta[1] <- 0
  for (i in 2:5) {
    beta[i] ~ dnorm(0, sd = 2)
  }
  cut[1] ~ dnorm(0, sd = 5)
  for (k in 1:2) {
    dc[k] ~ dlnorm(0, sdlog = 2)
    cut[k + 1] <- cut[k] + dc[k]
  }
  sigma_theta ~ T(dnorm(0, sd = 2.5), 0, Inf)
  sigma_rater ~ T(dnorm(0, sd = 1), 0, Inf)
})

rtmb_est <- read_csv(file.path(ex_dir, "report/estimates.csv"), show_col_types = FALSE)
rtmb_fit <- read_csv(file.path(ex_dir, "report/fit.csv"), show_col_types = FALSE)

tab_of <- function(fit) {
  sm <- summary(fit)
  print(sm)
  tibble(par = sm$par, est = sm$est, se = sm$se) |>
    mutate(
      is_log = str_detect(par, "^log\\("),
      base = str_replace(par, "^log\\((.*)\\)$", "\\1"),
      need_log = !is_log & str_detect(base, "^sigma|^dc"),
      jaba_ml = if_else(need_log, log(est), est),
      jaba_se = if_else(need_log, se / est, se),
      parameter = case_when(
        base == "cut[1]" ~ "c1",
        str_detect(base, "^dc\\[") ~ paste0("log_", base),
        str_detect(base, "^beta\\[") ~ paste0("beta_k", str_extract(base, "[0-9]+")),
        str_detect(base, "^sigma") ~ paste0("log_", base),
        TRUE ~ base
      )
    ) |>
    select(parameter, jaba_ml, jaba_se)
}
compare <- function(fit, method, label) {
  ref <- rtmb_est |>
    filter(method == !!method) |>
    select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd)
  nll_ref <- rtmb_fit$nll[rtmb_fit$method == method]
  if (length(nll_ref) == 0) nll_ref <- NA_real_
  tab_of(fit) |>
    left_join(ref, by = "parameter") |>
    mutate(diff = jaba_ml - rtmb_ml, diff_in_se = diff / rtmb_se) |>
    bind_rows(tibble(parameter = "-logLik", jaba_ml = fit$nll, rtmb_ml = nll_ref, diff = fit$nll - nll_ref)) |>
    mutate(variant = label)
}

# (1) 簡易介面：latent = "z"；rho 的 SD 是未知數，自動認成潛在變數
t0 <- proc.time()[["elapsed"]]
fit_auto <- jaba_ml(code, dat, latent = "z")
sec_auto <- proc.time()[["elapsed"]] - t0
print(fit_auto)
cmp_auto <- compare(fit_auto, "all-Laplace", "auto vs RTMB all-Laplace (= clmm)")

# (2) 指定分層：z 用 SR、rho 用 Laplace（RTMB 的 LE-MML）
t0 <- proc.time()[["elapsed"]]
fit_sr <- jaba_ml(code, dat, latent = list(sr = "z", random = "rho"))
sec_sr <- proc.time()[["elapsed"]] - t0
print(fit_sr)
cmp_sr <- compare(fit_sr, "LE-MML", "SR(z) + Laplace(rho) vs RTMB LE-MML")

# (3) 模擬資料（10 位評分者，σ_rater = 0.25），同樣的分層
t0 <- proc.time()[["elapsed"]]
fit_sim <- jaba_ml(code, dat_sim, latent = list(sr = "z", random = "rho"))
sec_sim <- proc.time()[["elapsed"]] - t0
print(fit_sim)
cmp_sim <- compare(fit_sim, "simulated LE-MML", "simulated: SR(z) + Laplace(rho) vs RTMB LE-MML")

out <- bind_rows(cmp_sr, cmp_auto, cmp_sim) |>
  mutate(book_value = NA_real_, book_sd = NA_real_, diff_in_book_sd = NA_real_) |>
  select(parameter, variant, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, everything())
print(as.data.frame(out), digits = 7)
cat("ML seconds: auto", sec_auto, " SR", sec_sr, " sim", sec_sim, "\n")
cat("ELGM: 略過（jaba 的外層有 9 個參數 > 6）\n")
write_csv(out, file.path(out_dir, "x03_few_raters.csv"))
