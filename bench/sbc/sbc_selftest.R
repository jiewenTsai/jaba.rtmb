# Self-test of the SBC helpers in sbc_common.R on a model with a known posterior:
#   theta ~ N(0, 1), y | theta ~ N(theta, 1), so theta | y ~ N(y / 2, 1 / 2).
#   Rscript bench/sbc/sbc_selftest.R [n_sets = 400] [cores = 1]
# One "set" is a whole SBC study (500 replications, L = 99, 20 bins). The table gives the share of
# sets in which the chi-square test rejects, at 0.05 and at 0.05 / 6 (six quantities per study):
#   exact        independent draws from the true posterior: the share should be near the level
#   ar, thinned  an AR(1) chain with the true posterior as stationary law (lag-1 correlation 0.9),
#                4000 draws thinned by sbc_thin() exactly as in the studies
#   sd x f       draws from a posterior whose SD is wrong by the factor f
#   shift d      draws from a posterior whose mean is off by d posterior SDs
# The last two show how large a miscalibration a study of this size can find.
here <- local({a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "bench/sbc"})
source(file.path(here, "sbc_common.R"))
args <- commandArgs(TRUE)
n_sets <- if (length(args) >= 1) as.integer(args[1]) else 400L
cores <- if (length(args) >= 2) as.integer(args[2]) else 1L
n_rep <- 500L
L <- sbc_L

study <- function(kind, f = 1, d = 0) {
  theta <- stats::rnorm(n_rep)
  y <- stats::rnorm(n_rep, theta, 1)
  m <- y / 2
  s <- sqrt(0.5)
  ranks <- vapply(seq_len(n_rep), function(i) {
    if (kind == "ar") {
      phi <- 0.9
      x <- as.numeric(stats::filter(stats::rnorm(4000, 0, sqrt(1 - phi^2)), phi, "recursive", init = stats::rnorm(1)))
      th <- sbc_thin(matrix(x, ncol = 1))
      draws <- m[i] + s * x[th$keep]
    } else {
      draws <- stats::rnorm(L, m[i] + d * s, f * s)
    }
    sum(draws < theta[i])
  }, numeric(1))
  sbc_chisq(ranks)$p.value
}
cases <- list(list("exact", "iid", 1, 0), list("ar, thinned", "ar", 1, 0), list("sd x 0.95", "iid", 0.95, 0),
  list("sd x 0.90", "iid", 0.90, 0), list("sd x 0.80", "iid", 0.80, 0), list("sd x 1.10", "iid", 1.10, 0),
  list("sd x 1.20", "iid", 1.20, 0), list("shift 0.10", "iid", 1, 0.10), list("shift 0.20", "iid", 1, 0.20),
  list("shift 0.30", "iid", 1, 0.30))
set.seed(20261224)
out <- do.call(rbind, lapply(cases, function(cs) {
  n <- if (cs[[2]] == "ar") min(n_sets, 100L) else n_sets
  p <- unlist(parallel::mclapply(seq_len(n), function(k) study(cs[[2]], cs[[3]], cs[[4]]), mc.cores = cores, mc.set.seed = TRUE))
  data.frame(case = cs[[1]], sets = n, reject_0.05 = mean(p < 0.05), reject_0.05_over_6 = mean(p < 0.05 / 6))
}))
dir.create(file.path(here, "results"), showWarnings = FALSE)
utils::write.csv(out, file.path(here, "results", "selftest.csv"), row.names = FALSE)
print(out, row.names = FALSE)
