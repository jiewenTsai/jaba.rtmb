# BUGS Book Example 10.7.1 / 10.7.2：心臟手術死亡率的隨機效果模式（11 家、12 家，另加十分之一資料）
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(dplyr))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "bugs/b10_surgical")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/bugs/b10_surgical.csv"

raw <- read.csv(file.path(book_dir, "data/bugs_bristol.csv"))
make_dat <- function(set) {
  keep <- if (grepl("11", set)) raw$hospital != 1 else rep(TRUE, nrow(raw))
  tenth <- grepl("tenth", set)
  list(
    r = if (tenth) raw$y_tenth[keep] else raw$y[keep],
    n = if (tenth) raw$n_tenth[keep] else raw$n[keep],
    N = sum(keep)
  )
}

# 書（10.7.1）：logit.theta ~ dnorm(mu, 精確度 1/omega^2)、omega ~ U(0, 10)、mu ~ U(-100, 100)
code <- quote({
  for (i in 1:N) {
    r[i] ~ dbin(theta[i], n[i])
    logit(theta[i]) <- logit_theta[i]
    logit_theta[i] ~ dnorm(mu, inv_omega2)
  }
  inv_omega2 <- 1 / pow(omega, 2)
  omega ~ dunif(0, 10)
  mu ~ dunif(-100, 100)
})

code_nc <- quote({
  for (i in 1:N) {
    r[i] ~ dbin(theta[i], n[i])
    logit(theta[i]) <- mu + omega * z[i]
    z[i] ~ dnorm(0, 1)
  }
  omega ~ dunif(0, 10)
  mu ~ dunif(-100, 100)
})

rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
rtmb_fit <- read.csv(file.path(ex_dir, "report/fit.csv"))
book <- read.csv(file.path(ex_dir, "report/table_book.csv")) |>
  filter(parameter == "omega", rtmb_method == "LE-MML (mode)") |>
  select(set, book_value, book_sd = book_sd_or_se)

one_set <- function(set) {
  cat("\n==========", set, "==========\n")
  dat <- make_dat(set)
  t0 <- proc.time()[["elapsed"]]
  fit <- tryCatch(jaba_ml(code, dat), error = function(e) {
    cat("jaba_ml error:", conditionMessage(e), "\n")
    NULL
  })
  sec_ml <- proc.time()[["elapsed"]] - t0
  if (is.null(fit)) return(NULL)
  print(fit)
  print(tryCatch(summary(fit), warning = function(w) {
    cat("summary warning:", conditionMessage(w), "\n")
    suppressWarnings(summary(fit))
  }))
  cat(sprintf("ML wall time %.2f s\n", sec_ml))
  nll_rtmb <- rtmb_fit |> filter(set == !!set, method == "LE-MML") |> pull(nll)
  cat(sprintf("-logLik: jaba %.6f, RTMB LE-MML %.6f, diff %.2e\n", fit$nll, nll_rtmb, fit$nll - nll_rtmb))
  vals <- jaba_values(fit)
  res <- tibble(set = set, parameter = c("mu", "log_omega"), jaba_ml = c(vals$mu, log(vals$omega))) |>
    left_join(rtmb |> filter(set == !!set, method == "LE-MML") |> select(parameter, rtmb_ml = estimate),
      by = "parameter") |>
    mutate(diff = jaba_ml - rtmb_ml, nll_diff = fit$nll - nll_rtmb, seconds_ml = sec_ml)
  # 非中心化寫法（logit_theta = mu + omega * z，z ~ N(0, 1)，要寫 latent = "z"）：對照中心化寫法在邊界的行為
  fit_nc <- jaba_ml(code_nc, dat, latent = "z")
  cat(sprintf("non-centered ML: -logLik %.6f (diff to RTMB %.2e), max |grad| %.2g, omega %.3g, mu %.6f\n",
    fit_nc$nll, fit_nc$nll - nll_rtmb, fit_nc$max_grad, jaba_values(fit_nc)$omega, jaba_values(fit_nc)$mu))
  print(suppressWarnings(summary(fit_nc)))
  res <- res |> mutate(jaba_ml_noncentered = c(jaba_values(fit_nc)$mu, log(jaba_values(fit_nc)$omega)),
    nll_diff_noncentered = fit_nc$nll - nll_rtmb)
  # ELGM：外層 2 個參數（mu、omega）。RTMB 版把 mu 放 Laplace 層、omega 用細格點
  run_elgm <- function(...) tryCatch(jaba_elgm(...), error = function(e) {
    cat("jaba_elgm error:", conditionMessage(e), "\n")
    NULL
  })
  t0 <- proc.time()[["elapsed"]]
  fit_b <- run_elgm(code, dat)
  cat(sprintf("ELGM k = 3 wall time %.2f s\n", proc.time()[["elapsed"]] - t0))
  if (is.null(fit_b)) {
    # 中心化寫法失敗時，試非中心化（z 用固定格點 SR，和 RTMB 版相同）
    fit_b <- run_elgm(code_nc, dat, latent = "z")
    if (is.null(fit_b)) return(res)
    cat("ELGM uses the non-centered code\n")
  }
  print(fit_b)
  describe_layers(fit_b$model)
  t0 <- proc.time()[["elapsed"]]
  fit_b9 <- run_elgm(fit_b$model, k = 9)
  cat(sprintf("ELGM k = 9 wall time %.2f s\n", proc.time()[["elapsed"]] - t0))
  if (is.null(fit_b9)) return(res)
  print(fit_b9)
  elgm <- fit_b9$summary |>
    select(parameter = par, jaba_elgm_mean = mean, jaba_elgm_sd = sd) |>
    left_join(rtmb |> filter(set == !!set, method == "ELGM") |> select(parameter, rtmb_elgm_mean = estimate,
      rtmb_elgm_sd = se_or_sd), by = "parameter") |>
    mutate(jaba_elgm_k3_mean = fit_b$summary$mean, jaba_elgm_k3_sd = fit_b$summary$sd)
  print(elgm)
  # 書報 omega 的後驗平均：ML 的 omega 與 ELGM 的 omega 都和書比
  bk <- book |> filter(set == !!set)
  om <- elgm |> filter(parameter == "omega")
  res <- res |>
    left_join(elgm |> mutate(parameter = recode(parameter, omega = "log_omega")), by = "parameter") |>
    mutate(book_value = NA_real_, book_sd = NA_real_, diff_in_book_sd = NA_real_)
  if (nrow(bk) == 1) {
    res <- res |> mutate(
      book_value = ifelse(parameter == "log_omega", bk$book_value, NA),
      book_sd = ifelse(parameter == "log_omega", bk$book_sd, NA),
      diff_in_book_sd = (exp(jaba_ml) - book_value) / book_sd,
      elgm_diff_in_book_sd = ifelse(parameter == "log_omega", (om$jaba_elgm_mean - book_value) / book_sd, NA)
    )
  }
  res
}

res <- bind_rows(lapply(c("full11", "full12", "tenth12"), one_set)) |>
  select(set, parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, everything())
print(as.data.frame(res))
write.csv(res, out_csv, row.names = FALSE)
