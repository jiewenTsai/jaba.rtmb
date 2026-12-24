# SBC of the random-walk Metropolis-Hastings sampler jaba_mcmc(method = "mh") on a 2PL model.
#   Rscript bench/sbc/sbc_mh.R [n_rep = 500] [cores = 6]
# The sampler draws the outer parameters (log a, b); theta is integrated inside the objective
# by adaptive Gauss-Hermite quadrature (10 points, re-centred at every value).
suppressPackageStartupMessages(library(jaba.rtmb))
here <- local({a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "bench/sbc"})
source(file.path(here, "sbc_common.R"))
args <- commandArgs(TRUE)
n_rep <- if (length(args) >= 1) as.integer(args[1]) else 500L
cores <- if (length(args) >= 2) as.integer(args[2]) else 6L
name <- if (length(args) >= 3) args[3] else "mh_2pl"

set <- list(N = 100L, J = 5L, iter = 11000L, warmup = 1000L, chains = 4L, retry_mult = 4L, seed0 = 20261224L,
  call = "jaba_mcmc(md, method = \"mh\", iter = 11000, warmup = 1000, chains = 4, seed = seed)")
model <- jaba_model({
  a ~ lognormal(0, 0.5, dim = J)
  b ~ normal(0, 1.5, dim = J)
  theta ~ normal(0, 1, dim = N) |> quadrature()
  y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
})
N <- set$N
J <- set$J
person <- rep(seq_len(N), times = J)
item <- rep(seq_len(J), each = N)

# marginal log-likelihood log p(y | a, b), theta ~ N(0, 1) integrated on a fine fixed grid
# (201 equally spaced points on [-8, 8]; independent of the package's quadrature)
grid_t <- seq(-8, 8, length.out = 201)
grid_lw <- stats::dnorm(grid_t, log = TRUE) + log(grid_t[2] - grid_t[1])
loglik_marg <- function(a, b, ymat) {
  eta <- outer(grid_t, b, "-") * rep(a, each = length(grid_t))
  ll <- ymat %*% t(-log1p(exp(-eta))) + (1 - ymat) %*% t(-log1p(exp(eta)))
  ll <- sweep(ll, 2, grid_lw, "+")
  m <- apply(ll, 1, max)
  sum(m + log(rowSums(exp(ll - m))))
}

one <- function(i, seed) {
  set.seed(seed)
  a <- stats::rlnorm(J, 0, 0.5)
  b <- stats::rnorm(J, 0, 1.5)
  theta <- stats::rnorm(N)
  y <- stats::rbinom(N * J, 1, stats::plogis(a[item] * (theta[person] - b[item])))
  ymat <- matrix(y, N, J)
  ia <- paste0("log(a[", seq_len(J), "])")
  ib <- paste0("b[", seq_len(J), "]")
  warn <- character(0)
  for (mult in c(1L, set$retry_mult)) {
    run <- sbc_quiet({
      md <- jaba(model, data = list(y = y, person = person, item = item, N = N, J = J), bayes = TRUE)
      jaba_mcmc(md, method = "mh", iter = set$warmup + (set$iter - set$warmup) * mult, warmup = set$warmup,
        chains = set$chains, seed = seed)
    })
    fit <- run$value
    warn <- run$warnings
    d <- fit$draws
    stopifnot(identical(colnames(d), c(ia, ib)))
    # tau from the ten parameters and the log posterior the sampler stores
    th <- sbc_thin(cbind(d, lp = fit$lp), fit$chain)
    if (th$ok) break
  }
  dk <- d[th$keep, , drop = FALSE]
  qk <- cbind(dk[, c("log(a[1])", "log(a[2])", "b[1]", "b[2]")], b_mean = rowMeans(dk[, ib]),
    loglik = vapply(seq_len(nrow(dk)), function(r) loglik_marg(exp(dk[r, ia]), dk[r, ib], ymat), numeric(1)))
  truth <- c(log(a[1]), log(a[2]), b[1], b[2], mean(b), loglik_marg(a, b, ymat))
  list(ranks = sbc_rank(qk, truth),
    info = list(iter = set$warmup + (set$iter - set$warmup) * mult, spacing = th$spacing, tau_max = th$tau_max,
      ratio = th$ratio, ok = th$ok, accept_min = min(fit$accept), accept_max = max(fit$accept),
      rhat_max = max(fit$summary$rhat), n_inf = sum(fit$n_inf), n_warn = length(warn),
      warn1 = if (length(warn)) substr(warn[1], 1, 80) else ""))
}

dir.create(file.path(here, "results"), showWarnings = FALSE)
log <- file.path(here, "results", paste0(name, ".log"))
unlink(log)
t0 <- proc.time()[["elapsed"]]
res <- sbc_run(one, n_rep, set$seed0, cores, log)
sbc_finish(res, name, here, "jaba.rtmb jaba_mcmc(method = \"mh\"), 2PL", set, proc.time()[["elapsed"]] - t0)
