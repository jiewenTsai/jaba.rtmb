# 探索性因素分析：ML 估計只需要一組可識別的未轉軸負荷（例如上三角為 0、因素獨立、變異數 1），
# 概似對轉軸不變；轉軸是估計後對負荷的確定性轉換（GPArotation），SE 用 delta 法
# （Jennrich 2007：轉軸後的負荷是未轉軸參數的隱函數，數值 Jacobian 從同一個解出發求）

#' Rotate the loadings of an exploratory factor model
#'
#' Fit the exploratory model with any identified unrotated loading matrix (for
#' example zeros above the diagonal, independent standard normal factors), then
#' rotate it here. The likelihood does not depend on the rotation, so the ML
#' fit is the same as in Mplus `TYPE = EFA` or `lavaan::efa()`. Standard errors
#' of the rotated loadings and factor correlations use the delta method: the
#' Jacobian of the rotated solution with respect to the outer parameters,
#' computed numerically with the rotation restarted from the solution's own
#' rotation matrix, times the covariance of the estimates.
#'
#' @param fit A `jaba_fit` from `jaba_ml()`.
#' @param loadings Name of the J x m loading matrix in the model (a variable
#'   whose elements are in `fixed` or set to 0 by declarations).
#' @param resid_sd Optional name of the vector of residual standard deviations
#'   (length J). When given and `standardize = TRUE`, the loadings are
#'   standardized before rotation (as Mplus reports them for continuous
#'   indicators) and the standardized residual variances are returned.
#' @param method `"geomin"` (default, as Mplus), `"oblimin"`, `"quartimin"`,
#'   `"varimax"` or another GPArotation criterion name (`vgQ.<name>`).
#' @param orthogonal Use an orthogonal rotation; `"varimax"` implies it.
#' @param eps Geomin epsilon. Default as Mplus: 0.0001 for two factors, 0.001
#'   for three, 0.01 for four or more.
#' @param standardize See `resid_sd`.
#' @param target A J x m target matrix for target (ESEM) rotation; required when `method = "target"` (or `"targetQ"`, `"targetT"`).
#' @param n_starts Random starts of the rotation (the best criterion is kept).
#' @param se Compute delta-method standard errors.
#' @return A list with `loadings`, `phi` (factor correlations), their `se_*`,
#'   `resid_var` and `se_resid_var` (when `resid_sd` is given), and the
#'   rotation `criterion`.
#' @export
jaba_rotate <- function(fit, loadings, resid_sd = NULL, method = "geomin", orthogonal = FALSE, eps = NULL,
                        standardize = !is.null(resid_sd), target = NULL, n_starts = 30, se = TRUE) {
  if (!requireNamespace("GPArotation", quietly = TRUE)) stop("jaba_rotate: needs the GPArotation package")
  # GPForth/GPFoblq 用的是準則名稱（vgQ.<名稱>）；geominQ/geominT/targetQ/targetT 換回準則名稱與方向
  if (method %in% c("geominQ", "geominT")) {
    orthogonal <- orthogonal || method == "geominT"
    method <- "geomin"
  } else if (method %in% c("targetQ", "targetT")) {
    orthogonal <- orthogonal || method == "targetT"
    method <- "target"
  }
  if (identical(method, "target") && is.null(target)) {
    stop("jaba_rotate: `target` matrix is required for target (ESEM) rotation", call. = FALSE)
  }
  orthogonal <- orthogonal || method %in% c("varimax", "quartimax", "entropy")
  base <- function(par) {
    f2 <- fit
    f2$par <- par
    v <- jaba_values(f2)
    lam <- as.matrix(v[[loadings]])
    if (is.null(resid_sd)) return(list(lam = lam, psi = NULL))
    psi <- if (is.character(resid_sd) && length(resid_sd) == 1L && resid_sd %in% c("logit", "probit")) {
      rep(if (resid_sd == "logit") pi^2 / 3 else 1.0, nrow(lam))
    } else {
      as.numeric(v[[resid_sd]])^2
    }
    if (standardize) {
      sd_y <- sqrt(rowSums(lam^2) + psi)
      lam <- lam / sd_y
      psi <- psi / sd_y^2
    }
    list(lam = lam, psi = psi)
  }
  b0 <- base(fit$par)
  m <- ncol(b0$lam)
  if (m < 2) stop("jaba_rotate: needs at least two factors")
  if (is.null(eps)) eps <- if (m == 2) 1e-4 else if (m == 3) 1e-3 else 1e-2
  crit <- if (identical(method, "target")) "pst" else method
  method_args <- if (crit == "geomin") {
    list(delta = eps)
  } else if (crit == "pst") {
    tmat <- as.matrix(target)
    wmat <- ifelse(is.na(tmat), 0, 1)
    tmat[is.na(tmat)] <- 0
    list(W = wmat, Target = tmat)
  } else {
    list()
  }
  gpf <- if (orthogonal) GPArotation::GPForth else GPArotation::GPFoblq
  rotate_from <- function(lam, tmat, eps_conv = 1e-6, maxit = 1000) {
    suppressWarnings(gpf(lam, Tmat = tmat, method = crit, methodArgs = method_args, eps = eps_conv, maxit = maxit))
  }
  # 多個隨機起點：先用寬鬆的收斂標準找出準則最小的解，只把它加細到 1e-10
  local_seed(1)
  starts <- c(list(diag(m)), lapply(seq_len(n_starts), \(s) GPArotation::Random.Start(m)))
  sols <- lapply(starts, \(t0) tryCatch(rotate_from(b0$lam, t0, 1e-5, 1000), error = function(e) NULL))
  sols <- Filter(Negate(is.null), sols)
  if (length(sols) == 0) stop("jaba_rotate: the rotation failed from every start", call. = FALSE)
  best <- sols[[which.min(vapply(sols, \(s) min(s$Table[, 2]), numeric(1)))]]
  best <- rotate_from(b0$lam, best$Th, 1e-9, 5000)
  if (isFALSE(best$convergence)) {
    warning("jaba_rotate: the rotation did not converge; the rotated loadings may not be at the criterion minimum",
      call. = FALSE)
  }
  # 符號：每個因素的負荷和為正
  sgn <- sign(colSums(best$loadings))
  sgn[sgn == 0] <- 1
  fix_sign <- function(sol, sgn) {
    lam <- sweep(sol$loadings, 2, sgn, `*`)
    phi <- if (is.null(sol$Phi)) diag(m) else sol$Phi * outer(sgn, sgn)
    list(lam = lam, phi = phi)
  }
  rot <- fix_sign(best, sgn)
  out <- list(loadings = rot$lam, phi = rot$phi, resid_var = b0$psi, criterion = min(best$Table[, 2]),
    method = crit, eps = if (crit == "geomin") eps else NULL)
  if (!se) return(out)
  # delta 法：從最佳解的轉軸矩陣出發重新轉，保持同一個局部解
  g <- function(par) {
    b <- base(par)
    sol <- rotate_from(b$lam, best$Th, 1e-7, 500)
    r <- fix_sign(sol, sgn)
    c(as.vector(r$lam), r$phi[lower.tri(r$phi)], b$psi)
  }
  # Jacobian 和 jaba_delta() 一樣用 Richardson 外插（每次轉軸都從最佳解出發，很快收斂）；
  # 共變異用 vcov()：加權配適是三明治，停在界限上的參數是 NA（它們的導數不是 0 時 SE 是 NA）
  jac <- richardson_jacobian(g, as.numeric(fit$par), outer_labels(fit$model))
  vcov_par <- unname(vcov(fit))
  ok <- which(is.finite(diag(vcov_par)))
  used <- which(colSums(abs(jac)) > 0)
  missing_se <- setdiff(used, ok)
  if (length(missing_se) > 0) {
    warning(sprintf("jaba_rotate: %s %s no standard error (see summary(fit)); the SEs that depend on it are NA",
      paste(outer_labels(fit$model)[missing_se], collapse = ", "), if (length(missing_se) == 1) "has" else "have"),
      call. = FALSE)
  }
  v <- jac[, ok, drop = FALSE] %*% vcov_par[ok, ok, drop = FALSE] %*% t(jac[, ok, drop = FALSE])
  if (length(missing_se) > 0) {
    bad_rows <- rowSums(abs(jac[, missing_se, drop = FALSE])) > 0
    v[bad_rows, ] <- NA
    v[, bad_rows] <- NA
  }
  se_all <- sqrt(pmax(diag(v), 0))
  se_all[is.na(diag(v))] <- NA_real_
  n_lam <- length(rot$lam)
  n_phi <- m * (m - 1) / 2
  out$se_loadings <- matrix(se_all[seq_len(n_lam)], nrow(rot$lam), m)
  se_phi <- matrix(0, m, m)
  se_phi[lower.tri(se_phi)] <- se_all[n_lam + seq_len(n_phi)]
  out$se_phi <- se_phi + t(se_phi)
  if (!is.null(b0$psi)) out$se_resid_var <- se_all[n_lam + n_phi + seq_along(b0$psi)]
  out
}
