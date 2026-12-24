# Poisson GLMM: every method against the exact posterior, replication by replication.
#   Rscript bench/sbc/glmm_compare.R [suffix]
# With suffix "_fresh" it reads exact_glmm_fresh and elgm_glmm_fresh (the second set of data) and skips what was not run there.
# Reads the saved results of sbc_exact_glmm.R, sbc_elgm.R, sbc_elgm_k.R and sbc_mh_glmm.R. No model is fitted.
# p is the exact posterior probability below the true value (from sbc_exact_glmm.R).
here <- local({a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "bench/sbc"})
args <- commandArgs(TRUE)
sfx <- if (length(args) >= 1) args[1] else ""
rd <- function(f) utils::read.csv(file.path(here, "results", f))
has <- function(f) file.exists(file.path(here, "results", f))
el <- rd(sprintf("elgm_glmm%s_info.csv", sfx))
elr <- rd(sprintf("elgm_glmm%s_ranks.csv", sfx))
ex <- rd(sprintf("exact_glmm%s_info.csv", sfx))
ex <- ex[match(el$seed, ex$seed), ]
ek <- if (has(sprintf("elgm_glmm_k%s_info.csv", sfx))) rd(sprintf("elgm_glmm_k%s_info.csv", sfx))
stopifnot(!anyNA(ex$seed), is.null(ek) || identical(ex$seed, ek$seed), isTRUE(all.equal(ex$b0, el$b0)), isTRUE(all.equal(ex$tau, el$tau)))
n <- nrow(ex)
p_exp <- c(0.025, 0.475, 0.475, 0.025)
# bins as in sbc_elgm.R: 1 the truth is below q025, 2 up to q500, 3 up to q975, 4 above q975
bin_of_pit <- function(p) 1L + (p > 0.025) + (p > 0.5) + (p > 0.975)
row4 <- function(label, b) {
  cnt <- tabulate(b, 4)
  e <- length(b) * p_exp
  st <- sum((cnt - e)^2 / e)
  data.frame(method = label, n = length(b), below_q025 = cnt[1], q025_q500 = cnt[2], q500_q975 = cnt[3], above_q975 = cnt[4],
    cover95 = (cnt[2] + cnt[3]) / length(b), chisq = st, p_value = stats::pchisq(st, 3, lower.tail = FALSE))
}

# 1. the same four-interval count for every method
out1 <- list()
for (v in c("b0", "tau")) {
  out1[[length(out1) + 1]] <- row4(paste("exact", v), bin_of_pit(ex[[paste0("pit_", v)]]))
  if (is.null(ek)) out1[[length(out1) + 1]] <- row4(paste("elgm default", v), el[[paste0("bin_", v)]])
  for (k in if (!is.null(ek)) c(3, 5, 9, 15)) out1[[length(out1) + 1]] <- row4(sprintf("elgm k = %d %s", k, v), ek[[sprintf("bin_k%d_%s", k, v)]])
  out1[[length(out1) + 1]] <- row4(paste("elgm marginal", v), el[[paste0("bin_marg_", v)]])
}
out1 <- do.call(rbind, out1)
cat(sprintf("truth in the four intervals of the 95%% interval and the median, %d replications\n", n))
print(out1, digits = 4, row.names = FALSE)

# 2. error of the ELGM posterior probability, replication by replication
err <- function(a, b) {
  d <- a - b
  c(mean_diff = mean(d), mean_abs = mean(abs(d)), q90_abs = stats::quantile(abs(d), 0.9, names = FALSE), max_abs = max(abs(d)))
}
out2 <- rbind(skew_b0 = err(el$pit_skew_b0, ex$pit_b0), skew_tau = err(el$pit_skew_tau, ex$pit_tau),
  marg_b0 = err(el$pit_marg_b0, ex$pit_b0), marg_tau = err(el$pit_marg_tau, ex$pit_tau))
cat("\nELGM posterior probability below the truth minus the exact one\n")
print(round(out2, 4))
grp <- cut(ex$tau, c(0, 0.25, 0.5, 1, Inf), labels = c("tau <= 0.25", "0.25 - 0.5", "0.5 - 1", "> 1"))
out3 <- t(sapply(split(seq_len(n), grp), function(i) c(n = length(i),
  skew_b0_mean_abs = mean(abs(el$pit_skew_b0[i] - ex$pit_b0[i])), skew_tau_mean_abs = mean(abs(el$pit_skew_tau[i] - ex$pit_tau[i])),
  skew_tau_max_abs = max(abs(el$pit_skew_tau[i] - ex$pit_tau[i])),
  exact_tau_below_0.025 = mean(ex$pit_tau[i] < 0.025), skew_tau_below_0.025 = mean(el$pit_skew_tau[i] < 0.025))))
cat("\nby the true tau\n")
print(round(out3, 4))
# where the ELGM interval missed on the low side: was the truth also below the exact 2.5% point?
cat(sprintf("\ntruth below the default q025 of b0 in %d replications; in %d of them also below the exact 2.5%% point\n",
  sum(el$bin_b0 == 1), sum(el$bin_b0 == 1 & ex$pit_b0 < 0.025)))
cat(sprintf("truth below the default q025 of tau in %d replications; in %d of them also below the exact 2.5%% point\n",
  sum(el$bin_tau == 1), sum(el$bin_tau == 1 & ex$pit_tau < 0.025)))

# 3. the draws against the exact posterior. Given the data, the rank of the truth among 99 independent
#    posterior draws is binomial(99, p). z = (rank - 99 p) / sqrt(99 p (1 - p)) then has mean 0 and SD 1.
#    Replications with p outside (0.02, 0.98) are left out of z (the normal scale is poor there).
zrow <- function(label, r, p) {
  ok <- p > 0.02 & p < 0.98
  z <- (r[ok] - 99 * p[ok]) / sqrt(99 * p[ok] * (1 - p[ok]))
  data.frame(draws = label, n = sum(ok), mean_z = mean(z), se = stats::sd(z) / sqrt(sum(ok)), sd_z = stats::sd(z),
    mean_diff = mean(r / 99 - p), cor = stats::cor(r, p))
}
out4 <- list(zrow("sir b0", elr$sir_b0, ex$pit_b0), zrow("sir tau", elr$sir_tau, ex$pit_tau))
for (f in paste0(c("mh_glmm", "mh_glmm_quad"), sfx)) if (has(paste0(f, "_ranks.csv"))) {
  m <- rd(paste0(f, "_ranks.csv"))
  stopifnot(identical(m$seed, ex$seed))
  out4[[length(out4) + 1]] <- zrow(paste(f, "b0"), m$b0, ex$pit_b0)
  out4[[length(out4) + 1]] <- zrow(paste(f, "tau"), m$tau, ex$pit_tau)
}
out4 <- do.call(rbind, out4)
cat("\nranks of the draws against the exact posterior (mean_z 0 and sd_z 1 if the draws are exact and independent)\n")
print(out4, digits = 3, row.names = FALSE)
utils::write.csv(out1, file.path(here, "results", sprintf("glmm_compare%s_intervals.csv", sfx)), row.names = FALSE)
utils::write.csv(data.frame(row = rownames(out2), out2), file.path(here, "results", sprintf("glmm_compare%s_pit_error.csv", sfx)), row.names = FALSE)
utils::write.csv(data.frame(true_tau = rownames(out3), out3), file.path(here, "results", sprintf("glmm_compare%s_by_tau.csv", sfx)), row.names = FALSE)
utils::write.csv(out4, file.path(here, "results", sprintf("glmm_compare%s_draws.csv", sfx)), row.names = FALSE)
