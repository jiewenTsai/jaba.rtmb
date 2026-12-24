# 2PL 題數掃描，用 jaba 重寫
# RTMB 版：P(y_ij = 1) = logit⁻¹(a_j (θ_i − b_j))，θ_i ~ N(0, 1)；θ 用 SR（h = 0.1）對全 Laplace
# 這裡：LSAT7 對 RTMB LE-MML 與 mirt；再重跑三組模擬資料（同 seed），比 −ll
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
library(tidyverse)
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "irt_extra/x02_2pl_item_sweep")
out_dir <- "~/.claude/jobs/0338e0c6/tmp/books/irt_extra"

# BUGS 模式（quickstart 的 2PL）
code <- quote({
  for (p in 1:P) {
    theta[p] ~ dnorm(0, sd = 1)
    for (j in 1:J) {
      y[p, j] ~ dbern(ilogit(a[j] * (theta[p] - b[j])))
    }
  }
  for (j in 1:J) {
    a[j] ~ dlnorm(0, sdlog = 1)
    b[j] ~ dnorm(0, sd = 2)
  }
})

# ---- LSAT7 ----
y_lsat <- as.matrix(mirt::expand.table(mirt::LSAT7))
dimnames(y_lsat) <- NULL
dat_lsat <- list(y = y_lsat, P = nrow(y_lsat), J = ncol(y_lsat))

t0 <- proc.time()[["elapsed"]]
fit_lsat <- jaba_ml(code, dat_lsat, latent = "theta")
sec_lsat <- proc.time()[["elapsed"]] - t0
print(fit_lsat)
fit_lsat_lap <- jaba_ml(code, dat_lsat, latent = list(random = "theta"))
print(fit_lsat_lap)

rtmb_est <- read_csv(file.path(ex_dir, "report/estimates.csv"), show_col_types = FALSE)
rtmb_fit <- read_csv(file.path(ex_dir, "report/fit.csv"), show_col_types = FALSE)
book <- read_csv(file.path(ex_dir, "report/table_book.csv"), show_col_types = FALSE)

tab_of <- function(fit, label) {
  sm <- summary(fit)
  print(sm)
  tibble(parameter = sm$par_orig, jaba_ml = sm$est_orig, jaba_se = sm$se_orig, variant = label)
}
ref_of <- function(method) {
  rtmb_est |>
    filter(method == !!method) |>
    transmute(parameter = paste0(parameter, "[", item, "]"), rtmb_ml = estimate, rtmb_se = se)
}
cmp_sr <- tab_of(fit_lsat, "LSAT7 auto (adaptive quadrature) vs RTMB LE-MML") |>
  left_join(ref_of("LE-MML: SR(theta, h = 0.1) + ML"), by = "parameter")
cmp_lap <- tab_of(fit_lsat_lap, "LSAT7 Laplace(theta) vs RTMB all-Laplace") |>
  left_join(ref_of("all-Laplace + ML"), by = "parameter")
book_ref <- book |>
  select(parameter, book_value, book_sd = book_sd_or_se)
nll_rows <- tibble(
  parameter = "-logLik",
  variant = c("LSAT7 auto (adaptive quadrature) vs RTMB LE-MML", "LSAT7 Laplace(theta) vs RTMB all-Laplace"),
  jaba_ml = c(fit_lsat$nll, fit_lsat_lap$nll),
  rtmb_ml = c(rtmb_fit$nll[1], rtmb_fit$nll[2])
)
lsat <- bind_rows(cmp_sr, cmp_lap) |>
  left_join(book_ref, by = "parameter") |>
  bind_rows(nll_rows |> mutate(book_value = c(book$book_value[book$parameter == "-logLik"], NA))) |>
  mutate(
    diff = jaba_ml - rtmb_ml,
    diff_in_se = diff / rtmb_se,
    book_value = if_else(str_detect(variant, "Laplace"), NA_real_, book_value),
    book_sd = if_else(str_detect(variant, "Laplace"), NA_real_, book_sd),
    diff_in_book_sd = (jaba_ml - book_value) / book_sd
  )

# ---- 模擬資料：和 model.R 的 simulate_2pl() 同一個程式與 seed ----
simulate_2pl <- function(n_item, n_person = 1000, seed) {
  set.seed(seed)
  a_true <- runif(n_item, 0.8, 2)
  b_true <- rnorm(n_item, 0, 1)
  theta_true <- rnorm(n_person, 0, 1)
  eta <- outer(theta_true, b_true, "-")
  eta <- sweep(eta, 2, a_true, "*")
  prob <- plogis(eta)
  matrix(rbinom(length(prob), 1, prob), n_person, n_item)
}
reps <- read_csv(file.path(ex_dir, "report/table_sweep_reps.csv"), show_col_types = FALSE)
sweep_rows <- map_dfr(c(5, 20, 40), function(n_item) {
  ref <- reps |>
    filter(n_item == !!n_item, rep == 1)
  y_sim <- simulate_2pl(n_item, seed = ref$seed)
  d <- list(y = y_sim, P = nrow(y_sim), J = n_item)
  t0 <- proc.time()[["elapsed"]]
  f_q <- jaba_ml(code, d, latent = "theta")
  sec_q <- proc.time()[["elapsed"]] - t0
  t0 <- proc.time()[["elapsed"]]
  f_l <- jaba_ml(code, d, latent = list(random = "theta"))
  sec_l <- proc.time()[["elapsed"]] - t0
  cat(sprintf("J = %d: quadrature %.6f (conv %d, grad %.1e, %.1f s); Laplace %.6f (conv %d, %.1f s)\n",
    n_item, f_q$nll, f_q$convergence, f_q$max_grad, sec_q, f_l$nll, f_l$convergence, sec_l))
  tibble(
    parameter = "-logLik",
    variant = c(sprintf("sim J = %d rep 1: auto vs RTMB SR", n_item), sprintf("sim J = %d rep 1: Laplace vs RTMB all-Laplace", n_item)),
    jaba_ml = c(f_q$nll, f_l$nll),
    rtmb_ml = c(ref$nll_sr, ref$nll_laplace),
    seconds = c(sec_q, sec_l)
  ) |>
    mutate(diff = jaba_ml - rtmb_ml)
})

out <- bind_rows(lsat, sweep_rows) |>
  select(parameter, variant, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, everything())
print(as.data.frame(out), digits = 8)
cat("LSAT7 ML seconds:", sec_lsat, "\n")
cat("ELGM: 略過（外層 10 個參數 > 6）\n")
write_csv(out, file.path(out_dir, "x02_2pl_item_sweep.csv"))
