# LCA / 混合模式專用工具：Mplus 兩階段 STARTS = (n_init, n_final)、分類診斷（Entropy, AvePP, OCC）與參數自助法檢定（BLRT / TECH14）

#' Two-stage Mplus-style multi-start estimation for LCA and mixture models
#'
#' Mirrors Mplus `STARTS = n_init n_final`: Stage 1 runs `starts[1]` random
#' jittered initializations for `init_iter` optimizer iterations each, then
#' Stage 2 optimizes the top `starts[2]` candidates to tight convergence and
#' checks how many replicate the best log-likelihood.
#'
#' @param model A `jaba_model` (typically using `enumerate()` for LCA / LPA / LCGA).
#' @param starts Integer vector of length 2: `c(n_init, n_final)` (default `c(20L, 4L)`).
#' @param init_iter Maximum optimizer iterations in Stage 1 warm-up (default `20L`).
#' @param start Optional baseline starting vector (estimation scale).
#' @param control List of control options passed to [jaba_ml()].
#' @param weights Optional unit-level weights passed to [jaba_ml()].
#' @param seed Random seed.
#' @param cores Number of CPU cores for parallel Stage-1 / Stage-2 starts
#'   (uses `parallel::mclapply` on Unix/Linux/macOS when `cores > 1L`; falls
#'   back to sequential `lapply` on Windows).
#' @return A `jaba_fit` object with extra fields `lca_starts` (Stage-2 summary
#'   data frame) and `replicated` (number of Stage-2 starts matching the best
#'   log-likelihood within `1e-4`).
#' @export
jaba_lca <- function(model, starts = c(20L, 4L), init_iter = 20L, start = NULL,
                     control = list(), weights = NULL, seed = 1L, cores = 1L) {
  if (!inherits(model, "jaba_model")) {
    stop("jaba_lca: needs a jaba_model from jaba()", call. = FALSE)
  }
  model <- as_ml(model, "jaba_lca")
  starts <- as.integer(starts)
  if (length(starts) == 1L) starts <- c(starts, max(2L, min(4L, starts)))
  if (length(starts) != 2L || any(is.na(starts)) || starts[1L] < 1L || starts[2L] < 1L) {
    stop("jaba_lca: `starts` must be c(n_init, n_final) with positive integers", call. = FALSE)
  }
  n_init <- starts[1L]
  n_final <- min(starts[2L], n_init)
  cores <- max(1L, as.integer(cores))
  par_apply <- function(X, FUN) {
    if (cores > 1L && .Platform$OS.type == "unix" && length(X) > 1L) {
      parallel::mclapply(X, FUN, mc.cores = min(cores, length(X)))
    } else {
      lapply(X, FUN)
    }
  }
  local_seed(seed)

  base <- if (is.null(start)) model$obj$par else start
  lower <- model$lower
  upper <- model$upper
  jitter_start <- function() {
    x <- base + stats::rnorm(length(base), 0, 0.75 * pmax(1, abs(base)))
    both <- is.finite(lower) & is.finite(upper)
    x[both] <- lower[both] + (upper[both] - lower[both]) * stats::runif(sum(both), 0.1, 0.9)
    lo <- is.finite(lower) & !both
    x[lo] <- pmax(x[lo], lower[lo] + 0.1 * pmax(1, abs(lower[lo])))
    up <- is.finite(upper) & !both
    x[up] <- pmin(x[up], upper[up] - 0.1 * pmax(1, abs(upper[up])))
    stats::setNames(x, names(base))
  }
  cand_starts <- c(list(base), lapply(seq_len(max(0L, n_init - 1L)), \(k) jitter_start()))

  # Stage 1: 短步數預熱篩選（支援多核平行）
  ctrl_s1 <- utils::modifyList(control, list(iter.max = as.integer(init_iter), eval.max = as.integer(init_iter * 4L)))
  s1_fits <- par_apply(cand_starts, \(st) {
    tryCatch(suppressWarnings(ml_one(model, st, ctrl_s1, check_grid = FALSE, weights = weights)),
      error = function(e) NULL)
  })
  s1_nll <- vapply(s1_fits, \(f) if (is.null(f)) Inf else f$nll, numeric(1))
  if (all(!is.finite(s1_nll))) stop("jaba_lca: every Stage-1 start failed", call. = FALSE)
  top_idx <- order(s1_nll)[seq_len(n_final)]

  # Stage 2: 前 n_final 個候選精修至收斂（支援多核平行）
  s2_fits <- par_apply(top_idx, \(idx) {
    st2 <- if (!is.null(s1_fits[[idx]])) s1_fits[[idx]]$par else cand_starts[[idx]]
    tryCatch(suppressWarnings(ml_one(model, st2, control, check_grid = FALSE, weights = weights)),
      error = function(e) NULL)
  })
  s2_nll <- vapply(s2_fits, \(f) if (is.null(f)) Inf else f$nll, numeric(1))
  if (all(!is.finite(s2_nll))) stop("jaba_lca: every Stage-2 start failed", call. = FALSE)
  best_i <- which.min(s2_nll)
  best_fit <- s2_fits[[best_i]]
  best_nll <- s2_nll[best_i]
  n_rep <- sum(abs(s2_nll - best_nll) < 1e-4)

  best_fit$lca_starts <- data.frame(
    stage1_id = top_idx,
    stage1_logLik = -s1_nll[top_idx],
    final_logLik = -s2_nll,
    convergence = vapply(s2_fits, \(f) if (is.null(f)) NA_integer_ else as.integer(f$convergence), integer(1))
  )
  best_fit$replicated <- n_rep
  if (n_rep == 1L && n_final >= 2L) {
    warning(sprintf("jaba_lca: best logLik (%.4f) was NOT replicated across %d final starts; increase `starts`",
      -best_nll, n_final), call. = FALSE)
  }
  warn_identical_classes(best_fit)
  best_fit
}

#' Classification diagnostics and information criteria for LCA / mixture fits
#'
#' Computes Mplus-style relative entropy (Celeux & Soromenho, 1996), modal and
#' expected class proportions, Average Posterior Probability of assignment
#' (`AvePP`), Odds of Correct Classification (`OCC`; Nagin, 2005), and
#' information criteria (`AIC`, `BIC`, `aBIC`, `CAIC`).
#'
#' @param fit A `jaba_fit` from [jaba_ml()] or [jaba_lca()] whose model uses `enumerate()`.
#' @return A list of class `"jaba_lca_summary"` with `n`, `k_classes`, `entropy`,
#'   `classes` (data frame with `modal_n`, `modal_prop`, `post_prop`, `AvePP`, `OCC`),
#'   `ic` (named numeric vector), and `replicated` (if fitted via [jaba_lca()]).
#' @export
jaba_lca_summary <- function(fit) {
  P <- post_class(fit)
  n <- nrow(P)
  K <- ncol(P)
  if (K < 2L) stop("jaba_lca_summary: need at least 2 classes", call. = FALSE)
  modal <- max.col(P, ties.method = "first")
  modal_n <- tabulate(modal, nbins = K)
  modal_prop <- modal_n / n
  post_prop <- colMeans(P)
  avepp <- vapply(seq_len(K), \(k) {
    idx <- which(modal == k)
    if (length(idx) == 0L) NA_real_ else mean(P[idx, k])
  }, numeric(1))
  occ <- (avepp / pmax(1 - avepp, 1e-12)) / pmax(post_prop / pmax(1 - post_prop, 1e-12), 1e-12)
  entropy <- 1 - (-sum(P * log(pmax(P, 1e-300)))) / (n * log(K))
  ll <- logLik(fit)
  k_par <- attr(ll, "df")
  ll <- as.numeric(ll)
  ic <- c(
    logLik = ll,
    npar = k_par,
    AIC = -2 * ll + 2 * k_par,
    BIC = -2 * ll + log(n) * k_par,
    aBIC = -2 * ll + log((n + 2) / 24) * k_par,
    CAIC = -2 * ll + (log(n) + 1) * k_par
  )
  classes <- data.frame(
    class = seq_len(K),
    modal_n = modal_n,
    modal_prop = modal_prop,
    post_prop = post_prop,
    AvePP = avepp,
    OCC = occ
  )
  structure(list(
    n = n,
    k_classes = K,
    entropy = entropy,
    classes = classes,
    ic = ic,
    replicated = fit$replicated %||% NA_integer_
  ), class = "jaba_lca_summary")
}

#' @export
print.jaba_lca_summary <- function(x, ...) {
  cat(sprintf("jaba LCA summary (N = %d, K = %d classes, Entropy = %.4f)\n",
    x$n, x$k_classes, x$entropy))
  if (!is.na(x$replicated)) {
    cat(sprintf("  best logLik replicated in %d final starts\n", x$replicated))
  }
  print(round(x$ic, 3))
  cat("\nClass diagnostics:\n")
  df <- x$classes
  df[, -c(1, 2)] <- round(df[, -c(1, 2)], 4)
  print(df, row.names = FALSE)
  invisible(x)
}

#' Parametric Bootstrap Likelihood Ratio Test (BLRT / Mplus TECH14) for LCA
#'
#' Tests a `K0`-class model against a `K1`-class model (`K1 > K0`) by simulating
#' `B` datasets from `fit_k0` via `simulate(..., engine = "ir")`, refitting both
#' models on each bootstrap replicate, and computing the parametric bootstrap
#' p-value for \eqn{2(\ell_{K_1} - \ell_{K_0})}.
#'
#' @param fit_k0 Fitted `K0`-class null model (`jaba_fit`).
#' @param fit_k1 Fitted `K1`-class alternative model (`jaba_fit`).
#' @param refit_k0 Function `function(sim_data)` returning a `jaba_fit` for the null model.
#' @param refit_k1 Function `function(sim_data)` returning a `jaba_fit` for the alternative model.
#' @param B Number of bootstrap replicates (default `50L`).
#' @param seed Random seed.
#' @param cores Number of CPU cores for parallel bootstrap replicates
#'   (`parallel::mclapply` on Unix/Linux/macOS when `cores > 1L`).
#' @return A list of class `"jaba_blrt"` with `lrt_obs`, `df`, `p_value`,
#'   `lrt_boot`, `n_valid`, and `B`.
#' @export
jaba_blrt <- function(fit_k0, fit_k1, refit_k0, refit_k1, B = 50L, seed = 1L, cores = 1L) {
  if (!inherits(fit_k0, "jaba_fit") || !inherits(fit_k1, "jaba_fit")) {
    stop("jaba_blrt: `fit_k0` and `fit_k1` must be jaba_fit objects", call. = FALSE)
  }
  if (isTRUE(fit_k0$model$bayes) || isTRUE(fit_k1$model$bayes)) {
    stop("jaba_blrt: a fit with priors does not maximize the likelihood, so the test does not apply; compare AIC() or ",
      "BIC(), or fit with method = \"ml\"", call. = FALSE)
  }
  B <- as.integer(B)
  cores <- max(1L, as.integer(cores))
  local_seed(seed)
  lrt_obs <- 2 * (as.numeric(logLik(fit_k1)) - as.numeric(logLik(fit_k0)))
  df_diff <- length(fit_k1$par) - length(fit_k0$par)
  sims <- stats::simulate(fit_k0, nsim = B, engine = "ir")
  one_rep <- function(b) {
    tryCatch({
      f0 <- suppressWarnings(refit_k0(sims[[b]]))
      f1 <- suppressWarnings(refit_k1(sims[[b]]))
      2 * (as.numeric(logLik(f1)) - as.numeric(logLik(f0)))
    }, error = function(e) NA_real_)
  }
  lrt_boot <- if (cores > 1L && .Platform$OS.type == "unix" && B > 1L) {
    unlist(parallel::mclapply(seq_len(B), one_rep, mc.cores = min(cores, B)), use.names = FALSE)
  } else {
    vapply(seq_len(B), one_rep, numeric(1))
  }
  ok <- is.finite(lrt_boot)
  n_valid <- sum(ok)
  p_val <- if (n_valid > 0L) (1 + sum(lrt_boot[ok] >= lrt_obs)) / (n_valid + 1) else NA_real_
  structure(list(
    lrt_obs = lrt_obs,
    df = df_diff,
    p_value = p_val,
    lrt_boot = lrt_boot,
    n_valid = n_valid,
    B = B
  ), class = "jaba_blrt")
}
