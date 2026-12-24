# Reference for the Poisson GLMM studies: the exact posterior of (b0, tau), computed without jaba.rtmb.
#   Rscript bench/sbc/sbc_exact_glmm.R [n_rep = 1000] [cores = 1] [name = exact_glmm] [seed0 = 20261224]
# Same replications as sbc_elgm.R and sbc_mh_glmm.R (same seeds, same data). For each data set the posterior
# of (b0, tau) is put on a fine two-dimensional grid. The random intercepts are integrated one group at a time
# by Gauss-Hermite quadrature with 25 nodes, centred and scaled at the mode of each integrand.
# The result is the posterior probability below the true value (PIT) of b0 and of tau. It answers two questions:
#   1. Are these 1000 data sets themselves unremarkable? The exact PIT has to be uniform.
#   2. How far is each method from the exact posterior, replication by replication?
# Only base R is used, so nothing here depends on the code under test.
here <- local({a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "bench/sbc"})
source(file.path(here, "sbc_common.R"))
args <- commandArgs(TRUE)
n_rep <- if (length(args) >= 1) as.integer(args[1]) else 1000L
cores <- if (length(args) >= 2) as.integer(args[2]) else 1L
name <- if (length(args) >= 3) args[3] else "exact_glmm"
seed0 <- if (length(args) >= 4) as.integer(args[4]) else 20261224L

set <- list(G = 15L, n_per = 6L, gh_nodes = 25L, n_b0 = 201L, n_tau = 200L, tau_max = 6, seed0 = seed0,
  call = "none: base R grid, see the script")
G <- set$G
g <- rep(seq_len(G), each = set$n_per)

# Gauss-Hermite nodes and weights (Golub-Welsch), for the weight function exp(-x^2)
gauss_hermite <- function(n) {
  i <- seq_len(n - 1)
  e <- eigen(structure(replace(matrix(0, n, n), cbind(c(i, i + 1), c(i + 1, i)), rep(sqrt(i / 2), 2)), dim = c(n, n)), symmetric = TRUE)
  o <- order(e$values)
  list(x = e$values[o], w = sqrt(pi) * e$vectors[1, o]^2)
}
gh <- gauss_hermite(set$gh_nodes)

# log of the integral over v = b0 + u of exp(s v - n e^v) N(v; b0, tau), for matrices b0 and tau of one shape.
# The integrand is log-concave. Newton's method starts to the right of the mode, from where it cannot overshoot.
log_group <- function(s, n, b0, tau) {
  v <- if (s > 0) pmax(b0, log(s / n)) else b0
  for (it in 1:30) {
    ev <- n * exp(v)
    step <- (s - ev - (v - b0) / tau^2) / (-ev - 1 / tau^2)
    v <- v - step
    if (max(abs(step)) < 1e-10) break
  }
  sig <- 1 / sqrt(n * exp(v) + 1 / tau^2)
  acc <- 0
  h0 <- s * v - n * exp(v) - (v - b0)^2 / (2 * tau^2)
  for (k in seq_along(gh$x)) {
    vk <- v + sqrt(2) * sig * gh$x[k]
    acc <- acc + gh$w[k] * exp(gh$x[k]^2 + s * vk - n * exp(vk) - (vk - b0)^2 / (2 * tau^2) - h0)
  }
  h0 + log(acc) + log(sqrt(2) * sig) - log(tau) - 0.5 * log(2 * pi)
}
# log posterior (up to a constant) on a grid: rows b0, columns s with tau = tau_max * s^2.
# The prior of tau is half-normal(1); the factor 2 tau_max s is the Jacobian of tau = tau_max s^2.
log_post <- function(b0v, sv, ysum) {
  tauv <- set$tau_max * sv^2
  b0 <- matrix(b0v, length(b0v), length(sv))
  tau <- matrix(tauv, length(b0v), length(sv), byrow = TRUE)
  lp <- matrix(stats::dnorm(b0v, log = TRUE), length(b0v), length(sv)) +
    matrix(-tauv^2 / 2 + log(2 * set$tau_max * sv), length(b0v), length(sv), byrow = TRUE)
  tab <- table(ysum)
  for (j in seq_along(tab)) lp <- lp + as.integer(tab[j]) * log_group(as.numeric(names(tab)[j]), set$n_per, b0, tau)
  lp
}
# cumulative distribution at x from values f on an equally spaced grid (trapezoid rule, linear interpolation)
cdf_at <- function(grid, f, x) {
  cum <- cumsum(c(0, (f[-1] + f[-length(f)]) / 2))
  stats::approx(grid, cum / cum[length(cum)], xout = x, rule = 2)$y
}

one <- function(i, seed) {
  set.seed(seed)
  b0 <- stats::rnorm(1)
  tau <- abs(stats::rnorm(1))
  u <- stats::rnorm(G, 0, tau)
  y <- stats::rpois(length(g), exp(b0 + u[g]))
  ysum <- as.vector(rowsum(y, g))
  # pass 1: a coarse grid to find where the posterior of b0 is
  b1 <- seq(-8, 8, by = 0.1)
  s1 <- (seq_len(50) - 0.5) / 50
  lp1 <- log_post(b1, s1, ysum)
  m1 <- rowSums(exp(lp1 - max(lp1)))
  keep <- which(m1 > 1e-12 * max(m1))
  lo <- b1[min(keep)] - 0.2
  hi <- b1[max(keep)] + 0.2
  # pass 2: the fine grid. b0 equally spaced (trapezoid rule); s at midpoints of (0, 1)
  bv <- seq(lo, hi, length.out = set$n_b0)
  sv <- (seq_len(set$n_tau) - 0.5) / set$n_tau
  lp <- log_post(bv, sv, ysum)
  w <- exp(lp - max(lp))
  wb <- rep(1, length(bv))
  wb[c(1, length(bv))] <- 0.5
  f_b0 <- rowSums(w)                          # marginal density of b0 on its grid
  f_s <- colSums(w * wb)                      # mass of each s cell
  pit_b0 <- cdf_at(bv, f_b0, b0)
  edges <- seq(0, 1, length.out = set$n_tau + 1)
  pit_tau <- stats::approx(edges, c(0, cumsum(f_s)) / sum(f_s), xout = min(1, sqrt(tau / set$tau_max)), rule = 2)$y
  tot <- sum(w * wb)
  mean_b0 <- sum(w * wb * bv) / tot
  tauv <- set$tau_max * sv^2
  mean_tau <- sum(f_s * tauv) / tot
  list(ranks = c(b0 = sbc_pit_rank(pit_b0), tau = sbc_pit_rank(pit_tau)),
    info = list(b0 = b0, tau = tau, pit_b0 = pit_b0, pit_tau = pit_tau, mean_b0 = mean_b0,
      sd_b0 = sqrt(sum(w * wb * (bv - mean_b0)^2) / tot), mean_tau = mean_tau,
      sd_tau = sqrt(sum(f_s * (tauv - mean_tau)^2) / tot), b0_lo = lo, b0_hi = hi,
      edge_mass = (sum(w[c(1, length(bv)), ]) + sum(w[, set$n_tau])) / tot, total_count = sum(y)))
}

dir.create(file.path(here, "results"), showWarnings = FALSE)
log <- file.path(here, "results", paste0(name, ".log"))
unlink(log)
t0 <- proc.time()[["elapsed"]]
cache <- Sys.getenv("SBC_CACHE", "")
res <- sbc_run(one, n_rep, set$seed0, cores, log, cache = if (nzchar(cache)) file.path(cache, name))
out <- sbc_finish(res, name, here, "exact posterior on a grid (base R), Poisson GLMM", set, proc.time()[["elapsed"]] - t0)
info <- out$info
tails <- function(p) c(below_0.025 = mean(p < 0.025), below_0.05 = mean(p < 0.05), below_0.25 = mean(p < 0.25),
  above_0.75 = mean(p > 0.75), above_0.95 = mean(p > 0.95), above_0.975 = mean(p > 0.975))
cat("\nPIT tails of the exact posterior (expected 0.025, 0.05, 0.25, 0.25, 0.05, 0.025)\n")
print(round(rbind(exact_b0 = tails(info$pit_b0), exact_tau = tails(info$pit_tau)), 3))
cat(sprintf("largest posterior mass on the edge of a grid: %.2e\n", max(info$edge_mass)))
