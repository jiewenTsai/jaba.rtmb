# Where the ELGM grid posterior is off: tail frequencies from the saved results of sbc_elgm.R
# (and of sbc_mh_glmm.R when present). No model is fitted here.
#   Rscript bench/sbc/elgm_breakdown.R
here <- local({a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "bench/sbc"})
info <- utils::read.csv(file.path(here, "results", "elgm_glmm_info.csv"))
ranks <- utils::read.csv(file.path(here, "results", "elgm_glmm_ranks.csv"))
n <- nrow(info)

# 1. Share of replications with the true value in each tail. PIT: the posterior probability below the truth.
#    For the draws (SIR, MH) the tail "below 0.025" is rank 0, 1 or 2 of 0..99 (expected 0.03), and so on.
tails <- function(p) c(below_0.025 = mean(p < 0.025), below_0.05 = mean(p < 0.05), below_0.25 = mean(p < 0.25),
  above_0.75 = mean(p > 0.75), above_0.95 = mean(p > 0.95), above_0.975 = mean(p > 0.975))
rank_tails <- function(r) c(rank_0_2 = mean(r <= 2), rank_0_4 = mean(r <= 4), rank_0_24 = mean(r <= 24),
  rank_75_99 = mean(r >= 75), rank_95_99 = mean(r >= 95), rank_97_99 = mean(r >= 97))
t1 <- rbind(skew_b0 = tails(info$pit_skew_b0), skew_tau = tails(info$pit_skew_tau), marg_b0 = tails(info$pit_marg_b0),
  marg_tau = tails(info$pit_marg_tau))
cat(sprintf("PIT tails, %d replications (expected 0.025, 0.05, 0.25, 0.25, 0.05, 0.025)\n", n))
print(round(t1, 3))
t2 <- rbind(sir_b0 = rank_tails(ranks$sir_b0), sir_tau = rank_tails(ranks$sir_tau), sir_loglik = rank_tails(ranks$sir_loglik))
f_mh <- file.path(here, "results", "mh_glmm_ranks.csv")
if (file.exists(f_mh)) {
  mh <- utils::read.csv(f_mh)
  t2 <- rbind(t2, mh_b0 = rank_tails(mh$b0), mh_tau = rank_tails(mh$tau), mh_loglik = rank_tails(mh$loglik))
  cat(sprintf("\nMH replications: %d\n", nrow(mh)))
}
cat("\nrank tails of the draws (expected 0.03, 0.05, 0.25, 0.25, 0.05, 0.03)\n")
print(round(t2, 3))

# 2. The printed 95% interval of the default summary, by the true value of tau
grp <- cut(info$tau, c(0, 0.25, 0.5, 1, Inf), labels = c("tau <= 0.25", "0.25 - 0.5", "0.5 - 1", "> 1"))
t3 <- t(sapply(split(info, grp), function(x) c(n = nrow(x), b0_below_q025 = mean(x$bin_b0 == 1), b0_above_q975 = mean(x$bin_b0 == 4),
  tau_below_q025 = mean(x$bin_tau == 1), tau_above_q975 = mean(x$bin_tau == 4), tail_flag = mean(x$n_tail_flagged > 0),
  sir_pareto_k_above_0.7 = mean(x$sir_k > 0.7))))
cat("\ndefault summary, by the true tau (expected 0.025 in each tail)\n")
print(round(t3, 3))

# 3. Standardized error of the posterior mean: (truth - mean) / sd. Mean 0 and SD 1 if mean and sd are right.
cat(sprintf("\n(truth - posterior mean) / posterior sd: b0 mean %.3f sd %.3f; tau mean %.3f sd %.3f\n", mean(info$z_b0),
  stats::sd(info$z_b0), mean(info$z_tau), stats::sd(info$z_tau)))
cat(sprintf("replications: tail flag printed %d, mode search not converged %d, SIR warning (Pareto k > 0.7) %d\n",
  sum(info$n_tail_flagged > 0), sum(info$convergence != 0), sum(info$sir_k > 0.7)))
utils::write.csv(data.frame(row = rownames(t1), t1), file.path(here, "results", "elgm_glmm_pit_tails.csv"), row.names = FALSE)
utils::write.csv(data.frame(row = rownames(t2), t2), file.path(here, "results", "elgm_glmm_rank_tails.csv"), row.names = FALSE)
utils::write.csv(data.frame(true_tau = rownames(t3), t3), file.path(here, "results", "elgm_glmm_by_tau.csv"), row.names = FALSE)
