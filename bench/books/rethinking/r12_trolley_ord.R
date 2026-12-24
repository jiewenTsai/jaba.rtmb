# Trolley（m12.5 + 13H3）改用 dordlogit：受試者截距用求積、story 截距用 Laplace（簡易介面自動分層）
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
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
code <- quote({
  for (i in 1:N) {
    phi[i] <- bA * act[i] + bC * con[i] + (bI + bIA * act[i] + bIC * con[i]) * inten[i] +
      u[id[i]] + v[story[i]]
    R[i] ~ dordlogit(phi[i], cut[1:6])
  }
  for (j in 1:n_id) {
    u[j] ~ dnorm(0, sd = sigma_id)
  }
  for (s in 1:n_story) {
    v[s] ~ dnorm(0, sd = sigma_s)
  }
})
t0 <- proc.time()[["elapsed"]]
mod <- jaba(code, dat)
print(mod)
fit <- jaba_ml(mod)
print(fit)
cat("seconds:", proc.time()[["elapsed"]] - t0, "\n")
print(summary(fit))
cat("RTMB LE-MML -logLik 15694.465 (all-Laplace 15695.760)\n")
cat("peak memory MB:", peak_mb(), "\n")
