# r12 trolley 補充：簡易介面在交叉設計一律用 Laplace；RTMB 的 LE-MML 是「人 SR（h = 0.1）+ story Laplace」。
# 這裡用進階的 latent = list(sr = , random = ) 重現 LE-MML 的分層，人的截距寫成非中心化
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "rethinking", "r12_trolley")
out_dir <- "~/.claude/jobs/0338e0c6/tmp/books/rethinking"

raw <- read.csv2(file.path(book_dir, "data", "rethinking_Trolley.csv"))
dat <- list(
  R = raw$response,
  act = raw$action,
  con = raw$contact,
  inten = raw$intention,
  id = as.integer(factor(raw$id)),
  story = as.integer(factor(raw$story)),
  N = nrow(raw),
  n_id = n_distinct(raw$id),
  n_story = n_distinct(raw$story)
)

code_nc <- quote({
  for (i in 1:N) {
    phi[i] <- bA * act[i] + bC * con[i] + (bI + bIA * act[i] + bIC * con[i]) * inten[i] +
      sigma_id * z[id[i]] + v[story[i]]
    for (k in 1:6) {
      q[i, k] <- ilogit(cut[k] - phi[i])
    }
    p[i, 1] <- q[i, 1]
    for (k in 2:6) {
      p[i, k] <- q[i, k] - q[i, k - 1]
    }
    p[i, 7] <- 1 - q[i, 6]
    R[i] ~ dcat(p[i, 1:7])
  }
  for (j in 1:n_id) {
    z[j] ~ dnorm(0, sd = 1)
  }
  for (s in 1:n_story) {
    v[s] ~ dnorm(0, sd = sigma_s)
  }
  cut[1] <- c1
  for (k in 2:6) {
    cut[k] <- cut[k - 1] + dc[k - 1]
  }
  c1 ~ dnorm(0, sd = 1.5)
  for (k in 1:5) {
    dc[k] ~ dexp(1)
  }
  bA ~ dnorm(0, sd = 0.5)
  bC ~ dnorm(0, sd = 0.5)
  bI ~ dnorm(0, sd = 0.5)
  bIA ~ dnorm(0, sd = 0.5)
  bIC ~ dnorm(0, sd = 0.5)
  sigma_id ~ dexp(1)
  sigma_s ~ dexp(1)
})

t0 <- proc.time()[["elapsed"]]
mod <- jaba(code_nc, dat, latent = list(sr = "z", random = "v"), sr_grid = seq(-7, 7, 0.1))
sec_build <- proc.time()[["elapsed"]] - t0
print(mod)
cat("build seconds:", sec_build, "\n")
t1 <- proc.time()[["elapsed"]]
fit <- jaba_ml(mod)
sec_ml <- proc.time()[["elapsed"]] - t1
print(fit)
cat("ML seconds:", sec_ml, "\n")
vals <- jaba_values(fit)
rtmb <- read_csv(file.path(ex_dir, "report", "estimates.csv"), show_col_types = FALSE) |>
  filter(method == "LE-MML")
rtmb_nll <- read_csv(file.path(ex_dir, "report", "fit.csv"), show_col_types = FALSE) |>
  filter(method == "LE-MML") |>
  pull(nll)
beta_names <- c("bA", "bC", "bI", "bIA", "bIC")
res <- tibble(
  parameter = c(paste0("cut", 1:6), beta_names, "sigma_id", "sigma_story", "nll"),
  jaba_ml_sr = c(cumsum(c(vals$c1, vals$dc)), unlist(vals[beta_names]), vals$sigma_id, vals$sigma_s, fit$nll)
) |>
  left_join(bind_rows(rtmb |> select(parameter, rtmb_ml = estimate), tibble(parameter = "nll", rtmb_ml = rtmb_nll)),
    by = "parameter") |>
  mutate(diff = jaba_ml_sr - rtmb_ml, jaba_ml_sec = sec_ml)
print(as.data.frame(res), digits = 7)
write_csv(res, file.path(out_dir, "r12_trolley_sr.csv"))
