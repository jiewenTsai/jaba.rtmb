# Poisson 變點：cp 離散（Gibbs）、l1 與 l2 連續（MH）；事後分配有封閉解，拿來驗證
suppressPackageStartupMessages(library(jaba.rtmb))
code_cp <- quote({
  cp ~ dcat(pi[1:K])
  l1 ~ dgamma(2, 1)
  l2 ~ dgamma(2, 1)
  for (t in 1:T) {
    lambda[t] <- l1 + (l2 - l1) * step(t - cp - 1)
    y[t] ~ dpois(lambda[t])
  }
})
set.seed(3)
n_t <- 30
cp_true <- 12
y <- c(rpois(cp_true, 2), rpois(n_t - cp_true, 5))
n_k <- n_t - 1
const <- list(T = n_t, K = n_k, pi = rep(1 / n_k, n_k))

# 封閉解：每段 Gamma(2, 1)–Poisson 的邊際概似
seg_log_ml <- function(s, n) 2 * log(1) - lgamma(2) + lgamma(2 + s) - (2 + s) * log(1 + n)
log_ml_cp <- vapply(1:n_k, \(k) {
  seg_log_ml(sum(y[1:k]), k) + seg_log_ml(sum(y[-(1:k)]), n_t - k)
}, numeric(1)) - sum(lgamma(y + 1)) + log(1 / n_k)
post_cp <- exp(log_ml_cp - max(log_ml_cp))
post_cp <- post_cp / sum(post_cp)
mean_l1 <- sum(post_cp * vapply(1:n_k, \(k) (2 + sum(y[1:k])) / (1 + k), numeric(1)))
mean_l2 <- sum(post_cp * vapply(1:n_k, \(k) (2 + sum(y[-(1:k)])) / (1 + n_t - k), numeric(1)))

md <- jaba(code_cp, data = list(y = y, cp = 15), constants = const, inits = list(l1 = 3, l2 = 3),
  fixed = c("l1", "l2"), log_par = c("l1", "l2"))
fit <- jaba_mcmc(md, gibbs = list(cp = 1:n_k), iter = 22000, warmup = 2000)
print(fit)
cat(sprintf("build %.1f s (%d models), sampling %.1f s\n", fit$sec_build, length(fit$models), fit$sec))
draws_l <- exp(fit$draws[, 1:2])
cat(sprintf("E[l1]: Gibbs %.4f exact %.4f | E[l2]: Gibbs %.4f exact %.4f\n", mean(draws_l[, 1]), mean_l1,
  mean(draws_l[, 2]), mean_l2))
cmp <- data.frame(cp = 1:n_k, gibbs = fit$discrete$cp$prob, exact = post_cp)
print(cmp[cmp$exact > 0.005, ], digits = 3)
cat(sprintf("total variation distance (cp): %.4f\n", 0.5 * sum(abs(cmp$gibbs - cmp$exact))))
cat("ESS of the discrete draws:", coda::effectiveSize(fit$draws[, "cp"]), "\n")
