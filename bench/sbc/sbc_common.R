# Shared helpers for the simulation-based calibration (SBC) studies in bench/sbc.
# Talts, Betancourt, Simpson, Vehtari & Gelman (2018), "Validating Bayesian inference
# algorithms with simulation-based calibration"; ECDF-difference band as in
# Saeilynoja, Buerkner & Vehtari (2022). Base R only.
#
# Conventions used by every study:
#   L = 99 posterior draws per replication, so the rank of the true value takes the
#   100 values 0..99; ranks are put in 20 bins of 5 for the histogram and the
#   chi-square test (19 degrees of freedom).

sbc_L <- 99L
sbc_bins <- 20L

# Integrated autocorrelation time of one series, or of several chains of equal length
# (columns of a matrix): Geyer's (1992) initial monotone positive sequence on the
# autocovariances averaged over chains (computed by FFT). tau >= 1; ESS = n / tau.
sbc_tau <- function(x) {
  x <- as.matrix(x)
  n <- nrow(x)
  xc <- sweep(x, 2, colMeans(x))
  v <- mean(colSums(xc^2) / n)
  if (!is.finite(v) || v <= 0 || n < 8) return(NA_real_)
  np <- stats::nextn(2L * n)
  acov <- rowMeans(apply(xc, 2, function(z) {
    Re(stats::fft(Mod(stats::fft(c(z, numeric(np - n))))^2, inverse = TRUE))[seq_len(n)] / np
  })) / n
  rho <- acov / acov[1]
  max_pair <- (n - 1L) %/% 2L
  s <- 0
  prev <- Inf
  for (m in 0:(max_pair - 1L)) {
    pair <- rho[2L * m + 1L] + rho[2L * m + 2L]
    if (!is.finite(pair) || pair <= 0) break
    if (pair > prev) pair <- prev
    s <- s + pair
    prev <- pair
  }
  max(1, -1 + 2 * s)
}

# Thinning. `q` is a matrix of the scalar quantities (rows = kept iterations in order,
# columns = quantities); `chain` says which chain a row belongs to (all chains the same
# length). tau is taken per quantity (chains pooled) and the largest is used.
# Every chain is thinned with the same spacing, counted back from its last draw, and
# exactly L draws are returned. `ok` is TRUE when spacing >= min_ratio * max tau.
sbc_thin <- function(q, chain = NULL, L = sbc_L, min_ratio = 2) {
  q <- as.matrix(q)
  if (is.null(chain)) chain <- rep(1L, nrow(q))
  ids <- split(seq_len(nrow(q)), chain)
  n_chain <- length(ids)
  len <- length(ids[[1]])
  stopifnot(all(lengths(ids) == len))
  tau <- vapply(seq_len(ncol(q)), function(j) {
    sbc_tau(vapply(ids, function(r) q[r, j], numeric(len)))
  }, numeric(1))
  names(tau) <- colnames(q)
  per_chain <- ceiling(L / n_chain)
  spacing <- len %/% per_chain
  if (spacing < 1) stop("sbc_thin: fewer draws than L")
  keep <- unlist(lapply(ids, function(r) rev(r[len - (seq_len(per_chain) - 1L) * spacing])))
  # drop the surplus (earliest kept draw of the last chains) so that exactly L remain
  extra <- length(keep) - L
  if (extra > 0) {
    first <- (seq_len(n_chain) - 1L) * per_chain + 1L
    keep <- keep[-rev(first)[seq_len(extra)]]
  }
  tau_max <- max(tau, na.rm = TRUE)
  list(keep = keep, spacing = spacing, tau = tau, tau_max = tau_max,
    ess_min = n_chain * len / tau_max, ratio = spacing / tau_max, ok = isTRUE(spacing >= min_ratio * tau_max))
}

# Rank of the true value among the L thinned draws: the number of draws below it (0..L).
sbc_rank <- function(draws, truth) {
  draws <- as.matrix(draws)
  stopifnot(ncol(draws) == length(truth))
  r <- colSums(sweep(draws, 2, truth, "<"))
  names(r) <- colnames(draws)
  r
}

# Chi-square test of uniform ranks in `bins` equal bins. `ranks`: integer 0..L.
sbc_chisq <- function(ranks, L = sbc_L, bins = sbc_bins) {
  ranks <- ranks[!is.na(ranks)]
  stopifnot((L + 1L) %% bins == 0L)
  b <- ranks %/% ((L + 1L) %/% bins) + 1L
  cnt <- tabulate(b, bins)
  e <- length(ranks) / bins
  stat <- sum((cnt - e)^2 / e)
  list(counts = cnt, statistic = stat, df = bins - 1L, p.value = stats::pchisq(stat, bins - 1L, lower.tail = FALSE))
}

# Simultaneous band for the ECDF of n uniform ranks on 0..L (by simulation, fixed seed):
# pointwise binomial limits whose level is tuned so that `level` of the simulated
# ECDFs lie inside the band at every point.
sbc_ecdf_band <- function(n, L = sbc_L, level = 0.95, n_sim = 4000L, seed = 20261224L) {
  if (exists(".Random.seed", envir = globalenv())) {
    old <- get(".Random.seed", envir = globalenv())
    on.exit(assign(".Random.seed", old, envir = globalenv()), add = TRUE)
  }
  set.seed(seed)
  z <- seq_len(L) / (L + 1L)                      # P(rank <= i - 1), i = 1..L
  sims <- matrix(sample.int(L + 1L, n * n_sim, replace = TRUE) - 1L, n_sim, n)
  cum <- t(apply(sims, 1, function(r) cumsum(tabulate(r + 1L, L + 1L))[seq_len(L)]))
  inside <- function(gamma) {
    lo <- stats::qbinom(gamma / 2, n, z)
    hi <- stats::qbinom(1 - gamma / 2, n, z)
    mean(apply(cum, 1, function(cc) all(cc >= lo & cc <= hi)))
  }
  lo_g <- 1e-6
  hi_g <- 1 - level
  for (i in 1:40) {
    mid <- (lo_g + hi_g) / 2
    if (inside(mid) >= level) lo_g <- mid else hi_g <- mid
  }
  gamma <- lo_g
  list(z = z, lo = stats::qbinom(gamma / 2, n, z) / n, hi = stats::qbinom(1 - gamma / 2, n, z) / n, gamma = gamma)
}

# Summary table: one row per quantity.
sbc_table <- function(ranks, L = sbc_L, bins = sbc_bins) {
  band <- sbc_ecdf_band(nrow(ranks), L)
  out <- lapply(colnames(ranks), function(v) {
    r <- ranks[, v]
    r <- r[!is.na(r)]
    ch <- sbc_chisq(r, L, bins)
    ec <- cumsum(tabulate(r + 1L, L + 1L))[seq_len(L)] / length(r)
    data.frame(quantity = v, n = length(r), chisq = ch$statistic, df = ch$df, p_value = ch$p.value,
      mean_rank = mean(r) / L, max_ecdf_diff = max(abs(ec - band$z)),
      outside_ecdf_band = any(ec < band$lo | ec > band$hi),
      cover50 = mean(r >= (L + 1) / 4 & r < 3 * (L + 1) / 4),
      cover90 = mean(r >= (L + 1) / 20 & r < 19 * (L + 1) / 20))
  })
  do.call(rbind, out)
}

# Figures: rank histograms with the 99% binomial band of one bin, and ECDF differences
# with the 95% simultaneous band.
sbc_plot_hist <- function(ranks, file, title = "", L = sbc_L, bins = sbc_bins, tab = NULL) {
  k <- ncol(ranks)
  nc <- min(4L, k)
  nr <- ceiling(k / nc)
  grDevices::png(file, width = 360 * nc, height = 300 * nr + 40, res = 110)
  on.exit(grDevices::dev.off())
  graphics::par(mfrow = c(nr, nc), mar = c(3.4, 3.2, 2.4, 0.6), mgp = c(2, 0.6, 0), oma = c(0, 0, 1.6, 0))
  for (v in colnames(ranks)) {
    r <- ranks[!is.na(ranks[, v]), v]
    n <- length(r)
    ch <- sbc_chisq(r, L, bins)
    lim <- stats::qbinom(c(0.005, 0.5, 0.995), n, 1 / bins)
    mids <- graphics::barplot(ch$counts, space = 0, col = "grey75", border = "white",
      ylim = c(0, max(ch$counts, lim[3]) * 1.1), xlab = "rank of the true value (20 bins)", ylab = "count",
      main = sprintf("%s  (p = %.3f)", v, ch$p.value), cex.main = 0.95)
    graphics::rect(0, lim[1], bins, lim[3], col = grDevices::adjustcolor("steelblue", 0.2), border = NA)
    graphics::abline(h = lim[2], col = "steelblue", lwd = 1.5)
    graphics::axis(1, at = c(0, bins / 2, bins), labels = c(0, (L + 1) / 2, L + 1))
  }
  graphics::mtext(title, outer = TRUE, cex = 0.9)
  invisible(file)
}

sbc_plot_ecdf <- function(ranks, file, title = "", L = sbc_L) {
  k <- ncol(ranks)
  nc <- min(4L, k)
  nr <- ceiling(k / nc)
  grDevices::png(file, width = 360 * nc, height = 300 * nr + 40, res = 110)
  on.exit(grDevices::dev.off())
  graphics::par(mfrow = c(nr, nc), mar = c(3.4, 3.4, 2.4, 0.6), mgp = c(2, 0.6, 0), oma = c(0, 0, 1.6, 0))
  bands <- list()
  for (v in colnames(ranks)) {
    r <- ranks[!is.na(ranks[, v]), v]
    n <- length(r)
    key <- as.character(n)
    if (is.null(bands[[key]])) bands[[key]] <- sbc_ecdf_band(n, L)
    band <- bands[[key]]
    ec <- cumsum(tabulate(r + 1L, L + 1L))[seq_len(L)] / n
    yl <- range(c(ec - band$z, band$lo - band$z, band$hi - band$z)) * 1.1
    graphics::plot(band$z, ec - band$z, type = "n", ylim = yl, xlab = "normalized rank", ylab = "ECDF - uniform",
      main = v, cex.main = 0.95)
    graphics::polygon(c(band$z, rev(band$z)), c(band$lo - band$z, rev(band$hi - band$z)),
      col = grDevices::adjustcolor("steelblue", 0.2), border = NA)
    graphics::abline(h = 0, col = "steelblue")
    graphics::lines(band$z, ec - band$z, type = "s", lwd = 1.5)
  }
  graphics::mtext(title, outer = TRUE, cex = 0.9)
  invisible(file)
}

# Run replications on several cores, each with its own seed; a failed replication is
# kept as a row with `error`. `one(rep_id, seed)` returns a list with `ranks` (named
# numeric) and `info` (named list of scalars).
# Default: forked workers (parallel::mclapply), one replication per fork.
# `psock = TRUE`: separate R processes (a PSOCK cluster) that get a copy of the global
#   environment. Needed for torch, which cannot be loaded in a forked process on macOS.
# `cache`: a directory; each finished replication is saved there and reused on a rerun.
sbc_run <- function(one, n_rep, seed0, cores = 6L, log = NULL, cache = NULL, psock = FALSE) {
  if (!is.null(cache)) dir.create(cache, showWarnings = FALSE, recursive = TRUE)
  do_one <- function(i) {
    f <- if (!is.null(cache)) file.path(cache, sprintf("rep_%04d.rds", i))
    if (!is.null(f) && file.exists(f)) return(readRDS(f))
    t0 <- proc.time()[["elapsed"]]
    out <- tryCatch(one(i, seed0 + i), error = function(e) list(error = conditionMessage(e)))
    out$rep <- i
    out$seed <- seed0 + i
    out$sec <- proc.time()[["elapsed"]] - t0
    if (!is.null(log)) cat(sprintf("%s rep %d %.1fs %s\n", format(Sys.time(), "%H:%M:%S"), i, out$sec,
      if (!is.null(out$error)) paste("ERROR", out$error) else ""), file = log, append = TRUE)
    if (!is.null(f)) saveRDS(out, f)
    out
  }
  if (!psock) return(parallel::mclapply(seq_len(n_rep), do_one, mc.cores = cores, mc.preschedule = FALSE))
  cl <- parallel::makePSOCKcluster(cores)
  on.exit(parallel::stopCluster(cl), add = TRUE)
  parallel::clusterExport(cl, ls(globalenv()), envir = globalenv())
  parallel::clusterApplyLB(cl, seq_len(n_rep), do_one)
}

# Collect: matrix of ranks (replications x quantities) and a data frame of the info.
sbc_collect <- function(res) {
  bad <- vapply(res, function(r) inherits(r, "try-error") || !is.null(r$error) || is.null(r$ranks), logical(1))
  good <- res[!bad]
  ranks <- do.call(rbind, lapply(good, function(r) r$ranks))
  info <- do.call(rbind, lapply(good, function(r) as.data.frame(c(list(rep = r$rep, seed = r$seed, sec = r$sec), r$info))))
  errors <- lapply(res[bad], function(r) if (inherits(r, "try-error")) list(error = as.character(r)) else r[c("rep", "seed", "error")])
  list(ranks = ranks, info = info, errors = errors, n_bad = sum(bad))
}

# Directory of the running script (Rscript path/to/script.R), else the working directory.
sbc_dir <- function() {
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else getwd()
}

# Write everything for one study: <name>.rds (all replications, settings, session),
# <name>_ranks.csv, <name>_info.csv, <name>_table.csv and the two figures. Prints the table.
sbc_finish <- function(res, name, dir, title, settings = list(), wall = NA_real_, L = sbc_L) {
  dir.create(file.path(dir, "results"), showWarnings = FALSE)
  dir.create(file.path(dir, "fig"), showWarnings = FALSE)
  col <- sbc_collect(res)
  tab <- sbc_table(col$ranks, L)
  saveRDS(list(name = name, title = title, settings = settings, ranks = col$ranks, info = col$info, errors = col$errors,
    table = tab, wall_seconds = wall, date = format(Sys.time()), session = utils::sessionInfo()),
    file.path(dir, "results", paste0(name, ".rds")))
  utils::write.csv(cbind(col$info[c("rep", "seed")], col$ranks), file.path(dir, "results", paste0(name, "_ranks.csv")), row.names = FALSE)
  utils::write.csv(col$info, file.path(dir, "results", paste0(name, "_info.csv")), row.names = FALSE)
  utils::write.csv(tab, file.path(dir, "results", paste0(name, "_table.csv")), row.names = FALSE)
  sub <- sprintf("%s: %d replications, L = %d", title, nrow(col$ranks), L)
  sbc_plot_hist(col$ranks, file.path(dir, "fig", paste0(name, "_hist.png")), sub, L)
  sbc_plot_ecdf(col$ranks, file.path(dir, "fig", paste0(name, "_ecdf.png")), sub, L)
  cat(sprintf("\n== %s ==\nreplications kept %d, failed %d, wall time %.1f min\n", title, nrow(col$ranks), col$n_bad, wall / 60))
  print(tab, digits = 4, row.names = FALSE)
  if ("ok" %in% names(col$info)) cat(sprintf("thinning: spacing >= 2 tau in %d of %d replications; median spacing/tau %.2f, min %.2f\n",
    sum(col$info$ok), nrow(col$info), stats::median(col$info$ratio), min(col$info$ratio)))
  if (col$n_bad > 0) { cat("errors:\n"); print(utils::head(unique(vapply(col$errors, function(e) as.character(e$error)[1], "")), 5)) }
  cat(sprintf("smallest p-value %.4g (%s); Bonferroni limit for %d quantities at 0.05: %.4g\n", min(tab$p_value),
    tab$quantity[which.min(tab$p_value)], nrow(tab), 0.05 / nrow(tab)))
  invisible(list(table = tab, ranks = col$ranks, info = col$info))
}

# Evaluate `expr`, collecting warnings (and dropping messages) instead of printing them.
sbc_quiet <- function(expr) {
  w <- character(0)
  value <- withCallingHandlers(expr,
    warning = function(c) { w <<- c(w, conditionMessage(c)); invokeRestart("muffleWarning") },
    message = function(c) invokeRestart("muffleMessage"))
  list(value = value, warnings = w)
}

# A probability integral transform value in [0, 1] as a pseudo-rank 0..L (so that the
# same histogram, ECDF band and chi-square test apply): floor(pit * (L + 1)).
sbc_pit_rank <- function(pit, L = sbc_L) pmin(L, pmax(0L, as.integer(floor(pit * (L + 1L)))))
