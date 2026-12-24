# SBC of the ELGM grid posterior jaba_elgm() on a small latent Gaussian model
# (Poisson counts in G groups with a random intercept, integrated by Laplace).
#   Rscript bench/sbc/sbc_elgm.R [n_rep = 1000] [cores = 6] [name = elgm_glmm] [seed0 = 20261224]
# jaba_elgm() is a deterministic approximation, not a sampler. Three things are checked:
#   skew_*  the probability integral transform (PIT) of the true value under the default summary
#           (node moments on the unconstrained scale with the Cornish-Fisher skewness correction);
#   marg_*  the PIT under the aghq one-dimensional marginals (quantiles = "marginal");
#   sir_*   the rank of the true value among 99 draws of jaba_draws(fit, method = "sir").
# A PIT is turned into a pseudo-rank 0..99 so that the same histogram and test apply.
# The printed intervals (q025, q500, q975) of b0, tau and the latent u[1] are checked separately.
suppressPackageStartupMessages(library(jaba.rtmb))
here <- local({a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "bench/sbc"})
source(file.path(here, "sbc_common.R"))
args <- commandArgs(TRUE)
n_rep <- if (length(args) >= 1) as.integer(args[1]) else 1000L
cores <- if (length(args) >= 2) as.integer(args[2]) else 6L
name <- if (length(args) >= 3) args[3] else "elgm_glmm"
seed0 <- if (length(args) >= 4) as.integer(args[4]) else 20261224L

set <- list(G = 15L, n_per = 6L, sir_n = 1000L, seed0 = seed0,
  call = c("jaba_elgm(md)", "jaba_elgm(md, quantiles = \"marginal\")",
    "jaba_draws(fit, n = 1000, method = \"sir\", seed = seed)[1:99, ]", "jaba_latent(fit)"))
model <- jaba_model({
  b0 ~ normal(0, 1)
  tau ~ half_normal(1)
  u ~ normal(0, tau, dim = G) |> laplace()
  y ~ poisson(log = b0 + u[g], observed = TRUE)
})
G <- set$G
g <- rep(seq_len(G), each = set$n_per)

# marginal log-likelihood log p(y | b0, tau): u_g = tau * z, z ~ N(0, 1) on a fine fixed grid
grid_z <- seq(-8, 8, length.out = 201)
grid_lw <- stats::dnorm(grid_z, log = TRUE) + log(grid_z[2] - grid_z[1])
loglik_marg <- function(b0, tau, ysum, lfact) {
  eta <- b0 + tau * grid_z                                     # nodes
  ll <- outer(ysum, eta) - set$n_per * rep(exp(eta), each = G) # G x nodes
  ll <- sweep(ll, 2, grid_lw, "+")
  m <- apply(ll, 1, max)
  sum(m + log(rowSums(exp(ll - m)))) - lfact
}

# PIT under the default summary: quantile function m + s (z + (z^2 - 1) g / 6) on the unconstrained scale,
# with m, s, g the node moments (as in the package's summary). Inverted for the true value.
pit_skew <- function(fit, u_true) {
  nw <- fit$quad$nodesandweights
  d <- length(u_true)
  w <- exp(nw$logpost_normalized) * nw$weights
  vapply(seq_len(d), function(j) {
    uj <- nw[[j]]
    m <- sum(w * uj)
    v <- sum(w * (uj - m)^2)
    sk <- sum(w * (uj - m)^3) / v^1.5
    t <- (u_true[j] - m) / sqrt(v)
    c6 <- sk / 6
    if (abs(c6) < 1e-10) return(stats::pnorm(t))
    disc <- 1 + 4 * c6 * (c6 + t)
    if (disc < 0) return(if (c6 > 0) 0 else 1)   # beyond the turning point of the correction
    stats::pnorm((-1 + sqrt(disc)) / (2 * c6))
  }, numeric(1))
}
# PIT under the aghq marginals: trapezoid CDF of the interpolated density, normalized (as the package does)
pit_marg <- function(fit, u_true) {
  vapply(seq_along(u_true), function(j) {
    pc <- aghq::compute_pdf_and_cdf(fit$quad$marginals[[j]])
    ok <- is.finite(pc$pdf)
    th <- pc$theta[ok]
    pdf <- pc$pdf[ok]
    n <- length(th)
    area <- cumsum(c(0, (pdf[-1] + pdf[-n]) / 2 * diff(th)))
    stats::approx(th, area / area[n], xout = u_true[j], rule = 2)$y
  }, numeric(1))
}
# which of the four printed intervals holds the truth: 1 below q025, 2 up to q500, 3 up to q975, 4 above
interval_bin <- function(q025, q500, q975, truth) 1L + (truth > q025) + (truth > q500) + (truth > q975)

one <- function(i, seed) {
  set.seed(seed)
  b0 <- stats::rnorm(1)
  tau <- abs(stats::rnorm(1))
  u <- stats::rnorm(G, 0, tau)
  y <- stats::rpois(length(g), exp(b0 + u[g]))
  ysum <- as.vector(rowsum(y, g))
  lfact <- sum(lgamma(y + 1))
  run <- sbc_quiet({
    md <- jaba(model, data = list(y = y, g = g, G = G), bayes = TRUE)
    fit <- jaba_elgm(md)
    fit_m <- jaba_elgm(md, quantiles = "marginal")
    dr <- jaba_draws(fit, n = set$sir_n, method = "sir", seed = seed)
    lat <- jaba_latent(fit)
    list(fit = fit, fit_m = fit_m, dr = dr, lat = lat)
  })
  fit <- run$value$fit
  fit_m <- run$value$fit_m
  dr <- run$value$dr
  lat <- run$value$lat
  stopifnot(identical(fit$summary$par, c("b0", "tau")), identical(colnames(dr), c("b0", "tau")))
  lower <- fit$model$lower
  u_true <- c(b0, log(tau - lower[2]))                 # unconstrained scale: b0 and log(tau - lower)
  ps <- pit_skew(fit, u_true)
  pm <- if (inherits(fit_m$quad, "aghq")) pit_marg(fit_m, u_true) else c(NA_real_, NA_real_)
  dk <- dr[seq_len(sbc_L), , drop = FALSE]
  qk <- cbind(dk, loglik = vapply(seq_len(nrow(dk)), function(r) loglik_marg(dk[r, 1], dk[r, 2], ysum, lfact), numeric(1)))
  sir <- sbc_rank(qk, c(b0, tau, loglik_marg(b0, tau, ysum, lfact)))
  sm <- fit$summary
  s2 <- fit_m$summary
  l1 <- lat[lat$node == "u[1]", ]
  list(ranks = c(skew_b0 = sbc_pit_rank(ps[1]), skew_tau = sbc_pit_rank(ps[2]), marg_b0 = sbc_pit_rank(pm[1]),
      marg_tau = sbc_pit_rank(pm[2]), sir_b0 = sir[[1]], sir_tau = sir[[2]], sir_loglik = sir[[3]]),
    info = list(b0 = b0, tau = tau, pit_skew_b0 = ps[1], pit_skew_tau = ps[2], pit_marg_b0 = pm[1], pit_marg_tau = pm[2],
      bin_b0 = interval_bin(sm$q025[1], sm$q500[1], sm$q975[1], b0),
      bin_tau = interval_bin(sm$q025[2], sm$q500[2], sm$q975[2], tau),
      bin_marg_b0 = interval_bin(s2$q025[1], s2$q500[1], s2$q975[1], b0),
      bin_marg_tau = interval_bin(s2$q025[2], s2$q500[2], s2$q975[2], tau),
      bin_u1 = interval_bin(l1$q025, l1$q500, l1$q975, u[1]),
      z_b0 = (b0 - sm$mean[1]) / sm$sd[1], z_tau = (tau - sm$mean[2]) / sm$sd[2],
      sir_ess = attr(dr, "ess"), sir_k = attr(dr, "pareto_k"), is_k = fit$checks$pareto_k %||% NA_real_,
      log_ml_change = fit$checks$log_ml_change %||% NA_real_, convergence = fit$convergence,
      n_tail_flagged = length(fit$checks$tail_flagged), n_warn = length(run$warnings),
      warn1 = if (length(run$warnings)) substr(run$warnings[1], 1, 80) else ""))
}
`%||%` <- function(a, b) if (is.null(a)) b else a

dir.create(file.path(here, "results"), showWarnings = FALSE)
log <- file.path(here, "results", paste0(name, ".log"))
unlink(log)
t0 <- proc.time()[["elapsed"]]
res <- sbc_run(one, n_rep, set$seed0, cores, log)
out <- sbc_finish(res, name, here, "jaba.rtmb jaba_elgm(), Poisson GLMM", set, proc.time()[["elapsed"]] - t0)

# The printed intervals: counts of the truth in (below q025, q025-q500, q500-q975, above q975),
# expected shares 0.025, 0.475, 0.475, 0.025; chi-square test with 3 degrees of freedom.
info <- out$info
p_exp <- c(0.025, 0.475, 0.475, 0.025)
iv <- do.call(rbind, lapply(c("bin_b0", "bin_tau", "bin_marg_b0", "bin_marg_tau", "bin_u1"), function(v) {
  x <- info[[v]]
  x <- x[!is.na(x)]
  cnt <- tabulate(x, 4)
  ex <- length(x) * p_exp
  stat <- sum((cnt - ex)^2 / ex)
  data.frame(quantity = sub("^bin_", "", v), n = length(x), below_q025 = cnt[1], q025_q500 = cnt[2], q500_q975 = cnt[3],
    above_q975 = cnt[4], cover95 = (cnt[2] + cnt[3]) / length(x), chisq = stat,
    p_value = stats::pchisq(stat, 3, lower.tail = FALSE))
}))
utils::write.csv(iv, file.path(here, "results", paste0(name, "_intervals.csv")), row.names = FALSE)
cat("\nprinted intervals (expected shares 0.025, 0.475, 0.475, 0.025):\n")
print(iv, digits = 4, row.names = FALSE)
cat(sprintf("\nreplications with a warning: %d; with a tail flag: %d; SIR Pareto k above 0.7: %d\n", sum(info$n_warn > 0),
  sum(info$n_tail_flagged > 0), sum(info$sir_k > 0.7, na.rm = TRUE)))
print(utils::head(sort(table(info$warn1[info$n_warn > 0]), decreasing = TRUE), 5))
