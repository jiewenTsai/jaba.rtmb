# Follow-up to sbc_elgm.R: random-walk MH, jaba_mcmc(method = "mh"), on the same Poisson GLMM and the
# same replications (same seeds, same data).
#   Rscript bench/sbc/sbc_mh_glmm.R [n_rep = 1000] [cores = 6] [name = mh_glmm] [inner = laplace]
# inner = "laplace": MH draws (b0, tau) from the posterior in which u is integrated by the Laplace
#   approximation, the same target as the ELGM grid and the SIR draws. What is left in the MH ranks is the
#   Laplace layer (and the sampler); what the grid adds on top is the outer grid.
# inner = "quadrature" (use name = mh_glmm_quad): the same, with u integrated by adaptive Gauss-Hermite
#   quadrature (10 points per group), which is close to exact here. The difference between the two runs
#   is the Laplace approximation alone.
suppressPackageStartupMessages(library(jaba.rtmb))
here <- local({a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "bench/sbc"})
source(file.path(here, "sbc_common.R"))
args <- commandArgs(TRUE)
n_rep <- if (length(args) >= 1) as.integer(args[1]) else 1000L
cores <- if (length(args) >= 2) as.integer(args[2]) else 6L
name <- if (length(args) >= 3) args[3] else "mh_glmm"
inner <- if (length(args) >= 4) match.arg(args[4], c("laplace", "quadrature")) else "laplace"

set <- list(inner = inner, G = 15L, n_per = 6L, iter = 3000L, warmup = 1000L, chains = 4L, retry_mult = 4L, seed0 = 20261224L,
  call = "jaba_mcmc(md, method = \"mh\", iter = 3000, warmup = 1000, chains = 4, seed = seed)")
model <- if (inner == "laplace") jaba_model({
  b0 ~ normal(0, 1)
  tau ~ half_normal(1)
  u ~ normal(0, tau, dim = G) |> laplace()
  y ~ poisson(log = b0 + u[g], observed = TRUE)
}) else jaba_model({
  b0 ~ normal(0, 1)
  tau ~ half_normal(1)
  u ~ normal(0, tau, dim = G) |> quadrature()
  y ~ poisson(log = b0 + u[g], observed = TRUE)
})
G <- set$G
g <- rep(seq_len(G), each = set$n_per)
grid_z <- seq(-8, 8, length.out = 201)
grid_lw <- stats::dnorm(grid_z, log = TRUE) + log(grid_z[2] - grid_z[1])
loglik_marg <- function(b0, tau, ysum, lfact) {
  eta <- b0 + tau * grid_z
  ll <- outer(ysum, eta) - set$n_per * rep(exp(eta), each = G)
  ll <- sweep(ll, 2, grid_lw, "+")
  m <- apply(ll, 1, max)
  sum(m + log(rowSums(exp(ll - m)))) - lfact
}

one <- function(i, seed) {
  set.seed(seed)                      # the same draws as in sbc_elgm.R
  b0 <- stats::rnorm(1)
  tau <- abs(stats::rnorm(1))
  u <- stats::rnorm(G, 0, tau)
  y <- stats::rpois(length(g), exp(b0 + u[g]))
  ysum <- as.vector(rowsum(y, g))
  lfact <- sum(lgamma(y + 1))
  warn <- character(0)
  for (mult in c(1L, set$retry_mult)) {
    run <- sbc_quiet({
      md <- jaba(model, data = list(y = y, g = g, G = G), bayes = TRUE)
      jaba_mcmc(md, method = "mh", iter = set$warmup + (set$iter - set$warmup) * mult, warmup = set$warmup,
        chains = set$chains, seed = seed)
    })
    fit <- run$value
    warn <- run$warnings
    d <- fit$draws
    stopifnot(identical(colnames(d), c("b0", "tau")))
    th <- sbc_thin(cbind(d, lp = fit$lp), fit$chain)
    if (th$ok) break
  }
  dk <- d[th$keep, , drop = FALSE]
  qk <- cbind(dk, loglik = vapply(seq_len(nrow(dk)), function(r) loglik_marg(dk[r, 1], dk[r, 2], ysum, lfact), numeric(1)))
  list(ranks = sbc_rank(qk, c(b0, tau, loglik_marg(b0, tau, ysum, lfact))),
    info = list(b0 = b0, tau = tau, iter = set$warmup + (set$iter - set$warmup) * mult, spacing = th$spacing,
      tau_max = th$tau_max, ratio = th$ratio, ok = th$ok, accept_min = min(fit$accept), accept_max = max(fit$accept),
      rhat_max = max(fit$summary$rhat), n_inf = sum(fit$n_inf), n_warn = length(warn),
      warn1 = if (length(warn)) substr(warn[1], 1, 80) else ""))
}

dir.create(file.path(here, "results"), showWarnings = FALSE)
log <- file.path(here, "results", paste0(name, ".log"))
unlink(log)
t0 <- proc.time()[["elapsed"]]
cache <- Sys.getenv("SBC_CACHE", "")
res <- sbc_run(one, n_rep, set$seed0, cores, log, cache = if (nzchar(cache)) file.path(cache, name))
sbc_finish(res, name, here, sprintf("jaba.rtmb jaba_mcmc(method = \"mh\"), Poisson GLMM (u by %s)", inner), set, proc.time()[["elapsed"]] - t0)
