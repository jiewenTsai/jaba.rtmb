# Follow-up to sbc_elgm.R: the same replications (same seeds, same data) with other numbers of
# grid points per dimension, to see how the calibration of jaba_elgm() changes with the grid.
#   Rscript bench/sbc/sbc_elgm_k.R [n_rep = 1000] [cores = 6]
# For k = 3, 5 (the default for two outer parameters), 9 and 15: the PIT of the true value under the
# default summary and the position of the truth in the printed intervals. This describes the
# approximation; the study of the default is sbc_elgm.R.
suppressPackageStartupMessages(library(jaba.rtmb))
here <- local({a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "bench/sbc"})
source(file.path(here, "sbc_common.R"))
args <- commandArgs(TRUE)
n_rep <- if (length(args) >= 1) as.integer(args[1]) else 1000L
cores <- if (length(args) >= 2) as.integer(args[2]) else 6L
name <- "elgm_glmm_k"
ks <- c(3L, 5L, 9L, 15L)
set <- list(G = 15L, n_per = 6L, k = ks, seed0 = 20261224L, call = "jaba_elgm(md, k = k)")
model <- jaba_model({
  b0 ~ normal(0, 1)
  tau ~ half_normal(1)
  u ~ normal(0, tau, dim = G) |> laplace()
  y ~ poisson(log = b0 + u[g], observed = TRUE)
})
G <- set$G
g <- rep(seq_len(G), each = set$n_per)

pit_skew <- function(fit, u_true) {
  nw <- fit$quad$nodesandweights
  w <- exp(nw$logpost_normalized) * nw$weights
  vapply(seq_along(u_true), function(j) {
    uj <- nw[[j]]
    m <- sum(w * uj)
    v <- sum(w * (uj - m)^2)
    c6 <- sum(w * (uj - m)^3) / v^1.5 / 6
    t <- (u_true[j] - m) / sqrt(v)
    if (abs(c6) < 1e-10) return(stats::pnorm(t))
    disc <- 1 + 4 * c6 * (c6 + t)
    if (disc < 0) return(if (c6 > 0) 0 else 1)
    stats::pnorm((-1 + sqrt(disc)) / (2 * c6))
  }, numeric(1))
}
interval_bin <- function(q025, q500, q975, truth) 1L + (truth > q025) + (truth > q500) + (truth > q975)

one <- function(i, seed) {
  set.seed(seed)                      # the same draws as in sbc_elgm.R
  b0 <- stats::rnorm(1)
  tau <- abs(stats::rnorm(1))
  u <- stats::rnorm(G, 0, tau)
  y <- stats::rpois(length(g), exp(b0 + u[g]))
  ranks <- numeric(0)
  info <- list(b0 = b0, tau = tau)
  run <- sbc_quiet({
    md <- jaba(model, data = list(y = y, g = g, G = G), bayes = TRUE)
    lapply(ks, function(k) jaba_elgm(md, k = k, check_draws = 0))
  })
  for (a in seq_along(ks)) {
    fit <- run$value[[a]]
    sm <- fit$summary
    ps <- pit_skew(fit, c(b0, log(tau - fit$model$lower[2])))
    ranks[sprintf("k%d_b0", ks[a])] <- sbc_pit_rank(ps[1])
    ranks[sprintf("k%d_tau", ks[a])] <- sbc_pit_rank(ps[2])
    info[[sprintf("bin_k%d_b0", ks[a])]] <- interval_bin(sm$q025[1], sm$q500[1], sm$q975[1], b0)
    info[[sprintf("bin_k%d_tau", ks[a])]] <- interval_bin(sm$q025[2], sm$q500[2], sm$q975[2], tau)
    info[[sprintf("log_ml_k%d", ks[a])]] <- fit$log_ml
  }
  list(ranks = ranks, info = info)
}

dir.create(file.path(here, "results"), showWarnings = FALSE)
log <- file.path(here, "results", paste0(name, ".log"))
unlink(log)
t0 <- proc.time()[["elapsed"]]
res <- sbc_run(one, n_rep, set$seed0, cores, log)
out <- sbc_finish(res, name, here, "jaba.rtmb jaba_elgm(k = 3, 5, 9, 15), Poisson GLMM", set, proc.time()[["elapsed"]] - t0)
info <- out$info
p_exp <- c(0.025, 0.475, 0.475, 0.025)
iv <- do.call(rbind, lapply(grep("^bin_", names(info), value = TRUE), function(v) {
  cnt <- tabulate(info[[v]], 4)
  ex <- nrow(info) * p_exp
  stat <- sum((cnt - ex)^2 / ex)
  data.frame(quantity = sub("^bin_", "", v), n = nrow(info), below_q025 = cnt[1], q025_q500 = cnt[2], q500_q975 = cnt[3],
    above_q975 = cnt[4], cover95 = (cnt[2] + cnt[3]) / nrow(info), chisq = stat, p_value = stats::pchisq(stat, 3, lower.tail = FALSE))
}))
utils::write.csv(iv, file.path(here, "results", paste0(name, "_intervals.csv")), row.names = FALSE)
cat("\nprinted intervals (expected shares 0.025, 0.475, 0.475, 0.025):\n")
print(iv, digits = 4, row.names = FALSE)
