# 適配指標：資訊準則（所有 ML 模式）與連續常態資料的 χ²、CFI、TLI、RMSEA（對照 Mplus 的 MODEL FIT INFORMATION）

#' Fit indices of an ML fit
#'
#' Information criteria for any ML fit, and, when `y` is given, the
#' chi-square test against the saturated model with CFI, TLI and RMSEA, as in
#' Mplus and lavaan for continuous outcomes.
#'
#' The saturated (H1) model is an unrestricted multivariate normal for the
#' columns of `y`. With covariates `x` (Mplus `y ON x`, lavaan
#' `fixed.x = TRUE`) it is the multivariate regression of `y` on `x` with an
#' unrestricted residual covariance, and the jaba model must condition on `x`
#' (the covariates are constants, not modeled). The baseline model has free
#' means (intercepts) and variances, zero covariances and zero slopes, as in
#' Mplus. With missing values (`NA` in `y`) the saturated model is fitted by
#' EM, so the chi-square is the FIML one; `x` must be complete. The test
#' assumes that the jaba model describes exactly these columns of `y`.
#' SRMR is not computed (jaba does not form the model-implied moments).
#'
#' @param fit A `jaba_fit`. With priors (`method = "map"`) only `logLik`, `npar`,
#'   `AIC`, `BIC` and `aBIC` are given, at the posterior mode; `y` needs a fit
#'   without priors.
#' @param n Number of independent units for BIC and RMSEA. Defaults to
#'   `nrow(y)` when `y` is given; otherwise it must be given for BIC.
#' @param y Optional numeric matrix (or data frame) of the continuous
#'   outcomes the model describes, one row per unit.
#' @param x Optional numeric matrix (or data frame) of covariates the model
#'   conditions on, one row per unit, without `NA`.
#' @param sigma_hat Optional `p x p` model-implied covariance matrix of `y` for
#'   computing Mplus/Bentler `SRMR`.
#' @param scaling Optional positive numeric Yuan-Bentler / MLR scaling factor
#'   (length 1, or length 2 `c(c_model, c_base)`) to compute scaled
#'   `chisq_MLR`, `pvalue_MLR`, `CFI_MLR`, `TLI_MLR`, `RMSEA_MLR` and its 90% CI.
#' @param robust Logical; if `TRUE` (or if `cluster` is supplied) and `scaling`
#'   is `NULL`, automatically computes the Yuan-Bentler / Mplus MLR scaling
#'   factors via [jaba_sandwich()] and the saturated MVN score trace.
#' @param cluster Optional length-`n` cluster membership vector for Mplus
#'   `TYPE = COMPLEX` cluster-robust MLR scaling.
#' @param weights Optional length-`n` sampling weights for pseudo-ML sandwich
#'   scaling.
#' @param q Optional quadrature points passed to [jaba_casewise()] when
#'   computing automatic MLR scaling.
#' @return A named numeric vector: `logLik`, `npar`, `AIC`, `BIC`, `aBIC`
#'   (sample-size adjusted BIC, n* = (n + 2) / 24), and with `y` also
#'   `logLik_H1`, `chisq`, `df`, `pvalue`, `chisq_base`, `df_base`, `CFI`,
#'   `TLI`, `RMSEA`, `RMSEA_lower`, `RMSEA_upper` (90% interval), plus `SRMR`
#'   when `sigma_hat` is given and `*_MLR` indices when `scaling` or `robust` /
#'   `cluster` is given.
#' @export
jaba_fit_indices <- function(fit, n = NULL, y = NULL, x = NULL, sigma_hat = NULL,
                             scaling = NULL, robust = FALSE, cluster = NULL,
                             weights = NULL, q = NULL) {
  ll <- logLik(fit)
  k <- attr(ll, "df")
  ll <- as.numeric(ll)
  if (!is.null(y) && isTRUE(fit$model$bayes)) {
    stop("jaba_fit_indices: the chi-square compares maximized likelihoods, and this fit has priors; use ",
      "method = \"ml\", or leave out `y` for AIC and BIC", call. = FALSE)
  }
  if (!is.null(y) && all_discrete_data(fit$model)) {
    stop(paste0("jaba_fit_indices: the chi-square, CFI, TLI and RMSEA compare with a saturated multivariate normal ",
      "model, so they need continuous (normal) outcomes; this model's data are discrete. Leave out `y` for AIC and BIC"),
      call. = FALSE)
  }
  if (!is.null(y)) {
    y <- as.matrix(y)
    x <- if (is.null(x)) matrix(0, nrow(y), 0) else as.matrix(x)
    if (nrow(x) != nrow(y)) stop("jaba_fit_indices: `x` and `y` need the same number of rows", call. = FALSE)
    if (anyNA(x)) stop("jaba_fit_indices: `x` has missing values", call. = FALSE)
    # 全部缺失的列不提供資訊（Mplus 也不算進 N）
    keep <- rowSums(!is.na(y)) > 0
    y <- y[keep, , drop = FALSE]
    x <- x[keep, , drop = FALSE]
    if (is.null(n)) n <- nrow(y)
  }
  if (is.null(n)) n <- tryCatch(nobs(fit), error = function(e) NULL)
  out <- c(logLik = ll, npar = k, AIC = -2 * ll + 2 * k)
  if (!is.null(n)) {
    out <- c(out, BIC = -2 * ll + log(n) * k, aBIC = -2 * ll + log((n + 2) / 24) * k)
  }
  if (is.null(y)) return(out)
  p <- ncol(y)
  q_x <- ncol(x)
  sat <- mvn_saturated_fit(y, x)
  ll_h1 <- sat$ll
  ll_base <- sum(apply(y, 2, \(v) {
    v <- v[!is.na(v)]
    s2 <- mean((v - mean(v))^2)
    sum(stats::dnorm(v, mean(v), sqrt(s2), log = TRUE))
  }))
  # 條件動差：殘差共變異 p(p + 1)/2，截距與斜率 p(q_x + 1)
  n_moments <- p * (p + 1) / 2 + p * (q_x + 1)
  chisq <- 2 * (ll_h1 - ll)
  df <- n_moments - k
  chisq_b <- 2 * (ll_h1 - ll_base)
  df_b <- n_moments - 2 * p
  den_cfi <- max(chisq - df, chisq_b - df_b, 0)
  cfi <- if (den_cfi == 0) 1 else 1 - max(chisq - df, 0) / den_cfi
  tli <- if (df > 0 && df_b > 0 && abs((chisq_b / df_b) - 1) > 1e-12) {
    ((chisq_b / df_b) - (chisq / df)) / ((chisq_b / df_b) - 1)
  } else {
    NA_real_
  }
  rmsea <- if (df > 0) sqrt(max(chisq - df, 0) / (df * n)) else NA_real_
  ci <- if (df > 0) rmsea_interval(chisq, df, n) else c(NA_real_, NA_real_)
  res <- c(out, logLik_H1 = ll_h1, chisq = chisq, df = df,
    pvalue = if (df > 0) stats::pchisq(chisq, df, lower.tail = FALSE) else NA_real_,
    chisq_base = chisq_b, df_base = df_b, CFI = cfi, TLI = min(tli, 1), RMSEA = rmsea,
    RMSEA_lower = ci[1], RMSEA_upper = ci[2])

  # Mplus / Bentler SRMR（可提供 p x p 矩陣 sigma_hat，或傳 "simulate" 由模型自動模擬隱含共變異）
  if (!is.null(sigma_hat)) {
    sh <- if (is.character(sigma_hat) && length(sigma_hat) == 1L && identical(sigma_hat, "simulate")) {
      sim_implied_cov(fit, p = p, x = x)
    } else {
      as.matrix(sigma_hat)
    }
    if (!identical(dim(sh), c(p, p))) {
      stop(sprintf("jaba_fit_indices: `sigma_hat` must be a %d x %d matrix", p, p), call. = FALSE)
    }
    S <- sat$sigma
    sd_obs <- sqrt(pmax(diag(S), 1e-30))
    std_diff <- (S - sh) / outer(sd_obs, sd_obs)
    lt <- lower.tri(std_diff, diag = TRUE)
    res <- c(res, SRMR = sqrt(mean(std_diff[lt]^2)))
  }

  # Mplus MLR / Yuan-Bentler 縮放適配指標（可手動給 scaling，或由 robust / cluster 自動計算）
  if (is.null(scaling) && (isTRUE(robust) || !is.null(cluster))) {
    if (anyNA(y)) {
      stop("jaba_fit_indices: automatic MLR scaling currently requires complete `y`; supply `scaling` explicitly for FIML",
        call. = FALSE)
    }
    sw0 <- jaba_sandwich(fit, cluster = cluster, weights = weights, q = q)
    cl_y <- if (!is.null(cluster)) cluster[keep] else NULL
    wt_y <- if (!is.null(weights)) weights[keep] else NULL
    tr_sat <- mvn_saturated_trace(y, x, sat, cluster = cl_y, weights = wt_y)
    c_m_auto <- if (df > 0) (tr_sat$tr_h1 - sw0$df_trace) / df else NA_real_
    c_b_auto <- if (df_b > 0) (tr_sat$tr_h1 - tr_sat$tr_base) / df_b else NA_real_
    if (is.finite(c_m_auto) && c_m_auto > 0) {
      scaling <- if (is.finite(c_b_auto) && c_b_auto > 0) c(c_m_auto, c_b_auto) else c_m_auto
    } else {
      warning("jaba_fit_indices: computed Yuan-Bentler scaling factor is non-positive; skipping MLR indices",
        call. = FALSE)
    }
  }
  if (!is.null(scaling)) {
    sc <- as.numeric(scaling)
    if (!length(sc) %in% c(1L, 2L) || any(!is.finite(sc)) || any(sc <= 0)) {
      stop("jaba_fit_indices: `scaling` must be 1 or 2 positive finite numbers", call. = FALSE)
    }
    c_m <- sc[1L]
    c_b <- if (length(sc) == 2L) sc[2L] else sc[1L]
    chisq_mlr <- chisq / c_m
    chisq_b_mlr <- chisq_b / c_b
    den_cfi_mlr <- max(chisq_mlr - df, chisq_b_mlr - df_b, 0)
    cfi_mlr <- if (den_cfi_mlr == 0) 1 else 1 - max(chisq_mlr - df, 0) / den_cfi_mlr
    tli_mlr <- if (df > 0 && df_b > 0 && abs((chisq_b_mlr / df_b) - 1) > 1e-12) {
      ((chisq_b_mlr / df_b) - (chisq_mlr / df)) / ((chisq_b_mlr / df_b) - 1)
    } else {
      NA_real_
    }
    rmsea_mlr <- if (df > 0) sqrt(max(chisq_mlr - df, 0) / (df * n)) else NA_real_
    ci_mlr <- if (df > 0) rmsea_interval(chisq_mlr, df, n) else c(NA_real_, NA_real_)
    res <- c(res,
      scaling = c_m,
      chisq_MLR = chisq_mlr,
      pvalue_MLR = if (df > 0) stats::pchisq(chisq_mlr, df, lower.tail = FALSE) else NA_real_,
      CFI_MLR = cfi_mlr,
      TLI_MLR = min(tli_mlr, 1),
      RMSEA_MLR = rmsea_mlr,
      RMSEA_MLR_lower = ci_mlr[1],
      RMSEA_MLR_upper = ci_mlr[2])
  }
  res
}

# 90% 信賴區間：非中心參數 λ 使 P(χ²_df(λ) ≤ 觀察值) = 0.95 與 0.05，RMSEA = sqrt(λ / (df n))
rmsea_interval <- function(chisq, df, n) {
  solve_ncp <- function(prob) {
    f <- function(lam) stats::pchisq(chisq, df, ncp = lam) - prob
    if (f(0) < 0) return(0)
    hi <- max(10, chisq)
    while (f(hi) > 0) hi <- hi * 2
    stats::uniroot(f, c(0, hi), tol = 1e-10)$root
  }
  c(sqrt(solve_ncp(0.95) / (df * n)), sqrt(solve_ncp(0.05) / (df * n)))
}

# 飽和模式的對數概似與動差：y 對 [1, x] 的多變量迴歸，殘差共變異不設限（沒有 x 時就是多變量常態）。
# 有缺失時用 EM（FIML 的 H1）：x 完整，所以 M 步的 B 是對補值後 y 的最小平方解，一步就是精確的
mvn_saturated_fit <- function(y, x = matrix(0, nrow(y), 0), tol = 1e-10, max_iter = 5000) {
  n <- nrow(y)
  p <- ncol(y)
  xd <- cbind(1, x)
  xtx <- crossprod(xd)
  obs <- !is.na(y)
  loglik_at <- function(mu, sigma) {
    sum(vapply(seq_len(n), \(i) {
      o <- obs[i, ]
      if (!any(o)) return(0)
      d <- y[i, o] - mu[i, o]
      s <- sigma[o, o, drop = FALSE]
      -0.5 * (sum(o) * log(2 * pi) + as.numeric(determinant(s)$modulus) + sum(d * solve(s, d)))
    }, numeric(1)))
  }
  if (all(obs)) {
    b <- solve(xtx, crossprod(xd, y))
    mu <- xd %*% b
    res <- y - mu
    sigma <- crossprod(res) / n
    return(list(ll = loglik_at(mu, sigma), mu = mu, sigma = sigma))
  }
  y_fill <- apply(y, 2, \(v) ifelse(is.na(v), mean(v, na.rm = TRUE), v))
  b <- solve(xtx, crossprod(xd, y_fill))
  sigma <- diag(apply(y, 2, \(v) stats::var(v, na.rm = TRUE)), p)
  ll_old <- -Inf
  converged <- FALSE
  for (it in seq_len(max_iter)) {
    mu <- xd %*% b
    y_hat <- y
    c_sum <- matrix(0, p, p)
    for (i in seq_len(n)) {
      o <- obs[i, ]
      if (all(o)) next
      m <- !o
      if (any(o)) {
        w <- sigma[m, o, drop = FALSE] %*% solve(sigma[o, o, drop = FALSE])
        y_hat[i, m] <- mu[i, m] + as.vector(w %*% (y[i, o] - mu[i, o]))
        c_sum[m, m] <- c_sum[m, m] + sigma[m, m, drop = FALSE] - w %*% sigma[o, m, drop = FALSE]
      } else {
        y_hat[i, m] <- mu[i, m]
        c_sum[m, m] <- c_sum[m, m] + sigma[m, m, drop = FALSE]
      }
    }
    b <- solve(xtx, crossprod(xd, y_hat))
    res <- y_hat - xd %*% b
    sigma <- (crossprod(res) + c_sum) / n
    ll <- loglik_at(xd %*% b, sigma)
    if (abs(ll - ll_old) < tol * (1 + abs(ll))) {
      converged <- TRUE
      break
    }
    ll_old <- ll
  }
  if (!converged) {
    warning(sprintf("jaba_fit_indices: saturated EM did not converge within %d iterations", max_iter), call. = FALSE)
  }
  list(ll = ll, mu = xd %*% b, sigma = sigma)
}

mvn_saturated_loglik <- function(y, x = matrix(0, nrow(y), 0), tol = 1e-10, max_iter = 5000) {
  mvn_saturated_fit(y, x, tol = tol, max_iter = max_iter)$ll
}

#' Huber-White and cluster-robust sandwich covariance (Mplus MLR / TYPE = COMPLEX)
#'
#' Computes the sandwich covariance matrix \eqn{V_{\text{sand}} = H^{-1} B H^{-1}},
#' robust standard errors, and the Mplus / Yuan-Bentler model scaling correction
#' factor \eqn{c_0 = \text{tr}(H^{-1} B) / k} from unit-level scores of
#' [jaba_casewise()]. Supplying `cluster` aggregates scores within clusters
#' (Mplus `CLUSTER IS` / `TYPE = COMPLEX`).
#'
#' @param fit A `jaba_fit` from [jaba_ml()].
#' @param cluster Optional vector of length equal to the number of units in
#'   `fit`, giving cluster membership for cluster-robust SEs.
#' @param weights Optional positive numeric vector of unit-level sampling
#'   weights (length equal to the number of units).
#' @param q Optional quadrature points passed to [jaba_casewise()].
#' @param finite_sample Logical; if `TRUE` (default), applies the small-sample
#'   factor `G / (G - 1)` where `G` is the number of units or clusters.
#' @return A list of class `"jaba_sandwich"` with `vcov`, `se`, `se_model`,
#'   `meat`, `scaling`, `df_trace`, `n_units`, and `n_clusters`.
#' @export
jaba_sandwich <- function(fit, cluster = NULL, weights = NULL, q = NULL, finite_sample = TRUE) {
  if (!inherits(fit, "jaba_fit")) stop("jaba_sandwich: needs a jaba_fit from jaba_ml()", call. = FALSE)
  # 純 Laplace 配適：常態觀測（CFA / SEM / LGM）用 q = 2 即對二次導數精確且快 2.5 倍以上（支援至 10 因子）；
  # 非常態純 Laplace（GLMM）用 q = 3；避開 q = 1（漏掉 -1/2 ∂log|H_i|）與高維 7^d 格點爆炸
  if (is.null(q) && is.null(fit$model$sr_adaptive) &&
      length(fit$model$layers$sr) == 0L && length(fit$model$layers$random) > 0L) {
    ir <- fit$model$ir
    obs_dists <- if (!is.null(ir)) {
      unique(vapply(ir$decls, \(d) if (isTRUE(d$stoch) && !is.null(d$lhs) && isTRUE(ir$vars[[d$lhs]]$is_data)) d$dist else "", character(1)))
    } else character()
    obs_dists <- obs_dists[nzchar(obs_dists)]
    q <- if (length(obs_dists) > 0L && all(obs_dists %in% c("dnorm", "dmnorm", "dmnorm_rows"))) 2L else 3L
  }
  cw <- jaba_casewise(fit, q = q)
  S <- cw$scores
  n_u <- nrow(S)
  k <- ncol(S)
  if (!is.null(weights)) {
    w <- as.numeric(weights)
    if (length(w) != n_u || any(!is.finite(w)) || any(w < 0)) {
      stop(sprintf("jaba_sandwich: `weights` must be a non-negative numeric vector of length %d", n_u), call. = FALSE)
    }
    S <- S * w
  }
  if (!is.null(cluster)) {
    if (length(cluster) != n_u) {
      stop(sprintf("jaba_sandwich: `cluster` must have length %d (matching jaba_casewise units)", n_u), call. = FALSE)
    }
    S_g <- rowsum(S, group = cluster, reorder = FALSE)
    G <- nrow(S_g)
  } else {
    S_g <- S
    G <- n_u
  }
  if (G < 2L) stop("jaba_sandwich: need at least 2 units/clusters", call. = FALSE)
  adj <- if (isTRUE(finite_sample)) G / (G - 1) else 1
  B <- adj * crossprod(S_g)
  H_inv <- vcov(fit)
  V_sand <- H_inv %*% B %*% H_inv
  V_sand <- 0.5 * (V_sand + t(V_sand))
  dimnames(V_sand) <- dimnames(H_inv)
  df_trace <- sum(H_inv * B)
  structure(list(
    vcov = V_sand,
    se = sqrt(pmax(diag(V_sand), 0)),
    se_model = sqrt(pmax(diag(H_inv), 0)),
    meat = B,
    scaling = if (k > 0L) df_trace / k else NA_real_,
    df_trace = df_trace,
    n_units = n_u,
    n_clusters = G
  ), class = "jaba_sandwich")
}

# 飽和 MVN（H1）與基準獨立常態（H_base）的 whitened score trace tr(I^{-1} B)
mvn_saturated_trace <- function(y, x, sat, cluster = NULL, weights = NULL, finite_sample = TRUE) {
  n <- nrow(y)
  p <- ncol(y)
  r <- y - sat$mu
  # Whitened residuals Z = r %*% chol(Sigma)^{-1}, so Z^T Z / n = I_p
  L <- chol(sat$sigma)
  Z <- t(backsolve(L, t(r), transpose = TRUE))
  xd <- cbind(1, x)
  Qx <- qr.Q(qr(xd))
  m <- ncol(Qx)

  # 1. Regression / mean whitened scores: Qx[, b] * Z[, j] (n x (m * p))
  S_reg <- matrix(0, n, m * p)
  col_idx <- 1L
  for (b in seq_len(m)) {
    for (j in seq_len(p)) {
      S_reg[, col_idx] <- Qx[, b] * Z[, j]
      col_idx <- col_idx + 1L
    }
  }
  # 2. Covariance diagonal whitened scores: (Z^2 - 1) / sqrt(2 * n)
  S_diag <- (Z^2 - 1) / sqrt(2 * n)
  # 3. Covariance off-diagonal whitened scores: Z_a * Z_b / sqrt(n) for a > b
  n_off <- p * (p - 1L) / 2L
  S_off <- if (n_off > 0L) {
    M <- matrix(0, n, n_off)
    c_i <- 1L
    for (a in 2:p) {
      for (b in seq_len(a - 1L)) {
        M[, c_i] <- Z[, a] * Z[, b] / sqrt(n)
        c_i <- c_i + 1L
      }
    }
    M
  } else {
    matrix(0, n, 0L)
  }
  S_h1 <- cbind(S_reg, S_diag, S_off)

  # Baseline independent normal scores
  U <- scale(y, center = TRUE, scale = FALSE)
  sd_b <- sqrt(pmax(colMeans(U^2), 1e-30))
  U <- sweep(U, 2L, sd_b, "/")
  S_base <- cbind(U / sqrt(n), (U^2 - 1) / sqrt(2 * n))

  agg_trace <- function(M) {
    if (!is.null(weights)) M <- M * as.numeric(weights)
    if (!is.null(cluster)) {
      M <- rowsum(M, group = cluster, reorder = FALSE)
    }
    G <- nrow(M)
    adj <- if (isTRUE(finite_sample) && G > 1L) G / (G - 1) else 1
    adj * sum(M^2)
  }
  list(tr_h1 = agg_trace(S_h1), tr_base = agg_trace(S_base))
}

# 由 simulate(fit) 估計模型隱含共變異矩陣（當使用者傳 sigma_hat = "simulate" 時）
sim_implied_cov <- function(fit, p, x = NULL, nsim = 100L) {
  sims <- stats::simulate(fit, nsim = nsim, engine = "ir")
  # 找出維度符合 n x p 的資料變數（若有多個取第一個連續數值矩陣）
  y_nm <- NULL
  first <- sims[[1L]]
  for (nm in names(first)) {
    v <- first[[nm]]
    if (is.matrix(v) && is.numeric(v) && ncol(v) == p) {
      y_nm <- nm
      break
    }
  }
  if (is.null(y_nm)) {
    stop(sprintf("jaba_fit_indices: sigma_hat = \"simulate\" could not find a simulated numeric matrix with %d columns; pass a %d x %d numeric matrix `sigma_hat` directly", p, p, p), call. = FALSE)
  }
  xd <- if (!is.null(x) && ncol(x) > 0L) cbind(1, x) else NULL
  xtx <- if (!is.null(xd)) crossprod(xd) else NULL
  acc <- matrix(0, p, p)
  for (s in seq_len(nsim)) {
    ys <- sims[[s]][[y_nm]]
    if (!is.null(xd)) {
      b <- solve(xtx, crossprod(xd, ys))
      r <- ys - xd %*% b
      acc <- acc + crossprod(r) / nrow(ys)
    } else {
      r <- scale(ys, center = TRUE, scale = FALSE)
      acc <- acc + crossprod(r) / nrow(ys)
    }
  }
  acc / nsim
}
