# 三個估計入口：jaba_ml()（在 jaba.R）、jaba_elgm()、jaba_mcmc()
# 實作在 bayes.R（jaba_aghq、jaba_stan）與 mcmc.R（jaba_mh、jaba_gibbs），都不匯出

# 一步完成：第一個引數是 jaba_model() 的模式描述（而不是 jaba() 建好的模式）時，先用 data 與其餘引數建模
model_or_build <- function(model, data, args, caller, bayes = FALSE) {
  if (inherits(model, "jaba_model")) {
    if (!is.null(data) || length(args) > 0) {
      stop(caller, ": `model` is already built by jaba(); give `data` and model settings to jaba(), not here",
        call. = FALSE)
    }
    return(model)
  }
  if (is.null(data)) data <- list()
  if (bayes) args$bayes <- TRUE else if (is.null(args$bayes)) args$bayes <- FALSE
  do.call(jaba, c(list(code = model, data = data), args), quote = TRUE)
}

# jaba_ml() 的結果也可以直接交給 jaba_elgm()、jaba_mcmc()：用它的模式，起始值用它的估計值
from_fit <- function(model, start, caller) {
  if (!inherits(model, "jaba_fit")) return(list(model = model, start = start))
  if (!is.null(model$weights)) {
    stop(caller, ": weights are not available for the Bayesian estimators; use jaba_ml(weights = )", call. = FALSE)
  }
  list(model = model$model, start = if (is.null(start)) model$par else start)
}

# 使用者給的 start：長度要對，名稱照 obj$par
check_outer_start <- function(model, start, caller) {
  if (is.null(start)) return(NULL)
  n_par <- length(model$obj$par)
  if (inherits(start, "jaba_fit")) start <- start$par
  if (!is.numeric(start) || length(start) != n_par) {
    stop(sprintf("%s: `start` must have %d numbers, one per outer parameter (as coef(fit) gives them)", caller,
      n_par), call. = FALSE)
  }
  stats::setNames(as.numeric(start), names(model$obj$par))
}

# 需要先驗的估計器：模式不是 bayes = TRUE 時，用同樣的設定重建
as_bayes <- function(model, caller) {
  if (!inherits(model, "jaba_model")) stop(caller, ": `model` must come from jaba()", call. = FALSE)
  if (isTRUE(model$bayes)) {
    model$bayes_default <- NULL
    return(model)
  }
  if (identical(model$source$type, "rtmb")) {
    stop(caller, ": this jaba_rtmb() model has no priors; give a function that adds them and bayes = TRUE",
      call. = FALSE)
  }
  if (is.null(model$input)) {
    stop(caller, ": rebuild the model with jaba(..., bayes = TRUE) so the objective includes the priors",
      call. = FALSE)
  }
  message(caller, ": rebuilding the model with bayes = TRUE (adds the priors of the outer parameters); to avoid this, ",
    "build it once with jaba(..., bayes = TRUE)")
  do.call(jaba_build_code, c(model$input, list(bayes = TRUE)), quote = TRUE)
}

# 最大概似的估計器：先驗是 jaba() 預設加的時候，用同樣的設定重建成沒有先驗的。使用者自己寫 bayes = TRUE 時
# 照他的意思，給的是後驗眾數
as_ml <- function(model, caller) {
  if (!inherits(model, "jaba_model") || !isTRUE(model$bayes_default)) return(model)
  message(caller, ": rebuilding the model without the priors of the outer parameters; to avoid this, ",
    "build it once with jaba(..., bayes = FALSE)")
  do.call(jaba_build_code, c(model$input, list(bayes = FALSE)), quote = TRUE)
}

# 貝氏外層的目標函數：sr_adaptive 的模式先找後驗眾數（逐輪更新求積中心），model$obj 是格點固定在眾數的
# 求積磁帶（眾數與其 Hessian 用它算）。另外附上 recentred（見 recentre.R）：每個外層值各自重新放點，
# AGHQ 的節點、MH 的每一步與 SIR 的提案都用它求值（outer_ff()）。固定在眾數的格點離眾數遠時會失準。
# 這樣 ML 與貝氏用同一種內層積分，不會改成 Laplace
freeze_adaptive <- function(model, start = NULL, control = list()) {
  anvl_check_model(model, control)
  if (is.null(model$sr_adaptive)) {
    if (identical(control$backend, "anvl") && !isTRUE(model$obj$jaba_anvl_schur)) {
      model$obj <- anvl_schur_obj(model, device = control$device %||% "cpu")
    }
    return(list(model = model, start = start))
  }
  fit <- adaptive_ml(model, start = start, control = control)
  check_ordered_fit(fit, "jaba")
  frozen <- fit$model
  # 固定格點（peaks.R）對每個外層值都一樣準，不用重新放點
  if (!is.null(frozen$wide_grid)) {
    frozen$skip_grid_check <- TRUE
    return(list(model = frozen, start = fit$par))
  }
  # fit$model$sr_adaptive 是實際用的點數（點數不夠時 adaptive_ml() 會加倍重估）
  q_used <- if (is.null(frozen$sr_adaptive)) model$sr_adaptive else frozen$sr_adaptive
  frozen$sr_frozen <- q_used
  frozen$sr_adaptive <- NULL
  frozen$skip_grid_check <- TRUE
  if (!isTRUE(frozen$sr_laplace)) {
    lap_model <- model
    lap_model$sr_units <- frozen$sr_units
    lap_model$quad_tape <- if (is.null(fit$quad_tape)) frozen$quad_tape else fit$quad_tape
    # 結構化 Laplace 的物件：換求積中心就好，不另錄 TMB 磁帶（稠密的 Laplace 層錄起來很貴）
    frozen$recentred <- if (is_louis(frozen$obj)) {
      louis_recentred(lap_model, frozen$obj)
    } else {
      tryCatch(recentred_ff(lap_model, fit$par, q_used), error = function(e) NULL)
    }
    frozen$quad_tape <- lap_model$quad_tape
  }
  list(model = frozen, start = fit$par)
}

# 把固定的格點（與 recentred 的外推起點）改放在外層值 par。jaba_elgm() 用：freeze_adaptive() 的格點在原尺度的
# 後驗眾數，ELGM 要的是無界尺度（含轉換的 Jacobian）的眾數；兩者差很多時（例如變異數的眾數在邊界 0），
# 固定在原尺度眾數的格點在 u 尺度的眾數附近已經不準。做不到時回傳 NULL
refreeze_adaptive <- function(model, par) {
  if (is.null(model$sr_frozen) || is.null(model$laplace_obj) || isTRUE(model$sr_laplace)) return(NULL)
  lap_model <- model
  lap_model$obj <- model$laplace_obj
  q <- model$sr_frozen
  new_obj <- tryCatch(adaptive_obj(lap_model, par, q), error = function(e) NULL)
  # louis：中心換成 par 下的後驗動差（和 adaptive_ml()、louis_recentred() 相同）
  if (!is.null(new_obj)) louis_moments(new_obj, par)
  if (is.null(new_obj) || !is.finite(as.numeric(new_obj$fn(par)))) return(NULL)
  model$obj <- new_obj
  if (!is.null(model$recentred)) {
    rc <- if (is_louis(new_obj)) {
      louis_recentred(lap_model, new_obj)
    } else {
      tryCatch(recentred_ff(lap_model, par, q, inner = model$recentred$inner), error = function(e) NULL)
    }
    if (is.null(rc)) return(NULL)
    model$recentred <- rc
  }
  model
}

#' Integrate the outer layer by quadrature (ELGM)
#'
#' Following Stringer, Brown and Stafford (2023), the inner layers are
#' integrated inside the objective (Laplace for `laplace()`, a grid sum for `quadrature()` and `grid()`,
#' an exact sum for `enumerate()`), and the outer parameters are integrated by
#' adaptive Gauss-Hermite quadrature (aghq package) on the unconstrained scale
#' (bounded parameters are mapped by log or logit, with the Jacobian included).
#'
#' * `k = 1` is the Gaussian approximation at the posterior mode. It is fast,
#'   but the posterior SDs are often too small (10-30% in the package
#'   examples). It matches INLA's `int.strategy = "eb"` (called empirical Bayes
#'   in INLA and ELGM) in the integration over the outer parameters: one point,
#'   the mode, so the inner-layer summaries and log p(y) are those at the mode
#'   (log p(y) is then the Laplace approximation). It differs in the summary of
#'   the outer parameters themselves: jaba reports the Gaussian from the
#'   Hessian, while INLA computes its hyperparameter marginals separately. It is
#'   not classical empirical Bayes, which treats the outer parameters as known
#'   and gives them no posterior SD.
#' * `k > 1` with the product grid has `k^d` points for `d` outer parameters,
#'   so it suits small `d`. Its error falls in steps: k = 2 and 3 are in the
#'   same rate class as k = 1 (rate class floor((k + 2) / 3); Bilodeau,
#'   Stringer and Tang, 2024), with a smaller constant; k = 4 to 6 are one
#'   class better. So compare k = 3 with k = 5, not with k = 4. INLA's CCD
#'   design is also in the class of k = 1 to 3.
#' * `grid = "sparse"` uses a Smolyak sparse grid of level `k` from mvQuad,
#'   built from the nested Genz-Keister rule (`"nHe"`; Heiss and Winschel,
#'   2008), whose weights are far less negative than those of the
#'   Gauss-Hermite rule (`options(jaba.rtmb.sparse_rule = "GHe")` restores the
#'   old rule). Levels 2 and 3 are in the class of k = 1, level 4 in the
#'   next one. For `d = 16`, level 3 has 513 points and level 4 has 5,057,
#'   instead of `3^16`.
#'
#' The default depends on the number `d` of outer parameters: the product
#' grid with k = 5 for `d <= 3`, with k = 3 for `d <= 6`, and the sparse grid
#' of level 4 beyond (level 3 when level 4 would need more than 10,000
#' points, from `d = 20`), with a message. In `bench/elgm` (in the
#' source) the posterior SDs of these defaults were within 3 to 5% of the
#' reference (eight schools, `d = 2`; a logistic GLMM, `d = 7`; a 2PL,
#' `d = 16`), where the earlier defaults (k = 3, sparse Gauss-Hermite level 3)
#' were 8 to 10% off.
#'
#' Means and SDs come from the grid nodes. Quantiles (`quantiles =`):
#' `"skew"` (default) uses the grid's mean, SD and skewness of each parameter
#' on the estimation scale (Cornish-Fisher) and costs no extra evaluations;
#' `"marginal"` uses aghq's one-dimensional marginals (product grid only,
#' about `d + 1` times the cost of the grid); `"sir"` replaces the means, SDs
#' and quantiles by importance sampling with `sir_draws` draws (one objective
#' evaluation each; the sampler of `$checks`), and prints the effective sample
#' size and the Pareto k.
#'
#' With many outer parameters the grid's SDs can be too small: for a 2PL with
#' 16 outer parameters, the sparse grid of level 4 gave SDs about 4% (level 3:
#' 6%) from importance sampling (`bench/elgm` in the source). Means were
#' within 0.03 SD. When intervals matter at large `d`, use `quantiles = "sir"`
#' (with `cores`) or `jaba_mcmc()`.
#'
#' When a standard deviation of a group effect may be close to zero, its interval is too narrow. In a
#' simulation-based calibration (Poisson model with random intercepts, 15 groups of 6, prior `abs(N(0, 1))` on the
#' SD, two sets of 1,000 data sets, k = 5), the 95\% interval of the SD covered 0.919 and 0.910; the exact posterior
#' covered 0.943 and 0.954 on the same data. The error is at true values below 0.25 (coverage 0.815 and 0.773), where
#' the lower limit is too high; above 0.25 the coverage was within 0.01 of the exact posterior. In nearly all of
#' those cases the tail check reports a problem (`$checks$tail_flagged`). `quantiles = "marginal"` gave 0.928 and 0.934 overall.
#' For such a parameter use `jaba_mcmc()`. The study is in `bench/sbc` in the source.
#'
#' The summary is on the scale of `model$obj$par`: `log_par` variables appear
#' as `log(v)`; `$summary_orig` (also printed) gives them on the original
#' scale, with the posterior mean and SD of `v` itself. `$log_ml` is the log evidence log p(y), priors included.
#'
#' @param model A model from `jaba()`. If it was built with `bayes = FALSE`,
#'   it is rebuilt with `bayes = TRUE` (a message says so). Or a model from
#'   [jaba_model()]: it is then built by `jaba(model, data, ..., bayes = TRUE)`.
#' @param data,... Data and other [jaba()] arguments when `model` comes from
#'   [jaba_model()].
#' @param k Quadrature points per dimension (product grid) or level (sparse
#'   grid). By default 5 for up to 3 outer parameters and 3 for more (product
#'   grid), 4 for the sparse grid (see Details).
#' @param grid `"product"` or `"sparse"`. When neither `k` nor `grid` is
#'   given, the product grid is used up to 6 outer parameters and the sparse
#'   grid beyond (with a message).
#' @param start Optional start for `model$obj$par`; by default the posterior
#'   mode from `jaba_ml()`.
#' @param control Extra `nlminb()` settings for finding the mode, and jaba's
#'   own options: `laplace_engine` and `louis_max_block` (see [jaba_ml()]),
#'   and `laplace_is`, the number of importance-sampling draws for correcting
#'   the Laplace layer (default 0, no correction; see Details).
#' @param max_points Refuse grids with more points than this.
#' @param quantiles How the 2.5%, 50% and 97.5% quantiles are found:
#'   `"skew"`, `"marginal"` or `"sir"` (see Details).
#' @param sir_draws Number of importance-sampling draws for
#'   `quantiles = "sir"`.
#' @param cores Evaluate the grid points on this many cores
#'   (`parallel::mclapply()`; not on Windows). Worth it when one evaluation is
#'   slow, for example a large `quadrature()` layer.
#' @param check_draws Number of importance-sampling draws for the check of
#'   log p(y) in `$checks` (each draw costs one evaluation, like a grid
#'   point). 0 skips the check.
#' The grid is centred at the posterior mode on the unconstrained scale (with
#' the Jacobian of the transformation), which can be far from the mode on the
#' original scale: for a variance whose original-scale mode is 0, the
#' quadrature of the latent variables is re-placed at the unconstrained mode
#' before the grid is built.
#'
#' `$checks` (also printed) holds the distance to the mode in joint standard
#' errors (`newton_decrement`) and the largest gradient there; `hess_cond`,
#' the ratio of the largest to the smallest eigenvalue of the Hessian scaled
#' to unit diagonal (large values mean a nearly unidentified combination of
#' parameters; the condition number in Skrondal and Rabe-Hesketh's sense is
#' its square root, also printed); the number of grid points with a
#' non-finite log posterior; `tail_ratio`, the drop of the log posterior 2 and
#' 3 SDs either side of the mode along each parameter (the others at their
#' conditional modes), divided by the Gaussian drop z^2 / 2, with the
#' parameters outside 0.7 to 1.4 in `tail_flagged`; for grids of up to 500
#' points with d >= 2, `order_change`, the change in log p(y) when the
#' parameters are taken in reverse order (the grid is placed by a Cholesky
#' factor, so it depends on the order; 0 for a Gaussian posterior); and a
#' separate estimate of log p(y) by importance
#' sampling: `check_draws` draws at the mode, scaled by the inverse Hessian,
#' from an equal mixture of a Gaussian and a t with 6 degrees of freedom, in
#' antithetic pairs. It reports the estimate, its SE, the
#' difference from the grid (`$log_ml_change`, printed also in SEs) and the
#' Pareto k of the weights (Vehtari et al., 2024). The estimate is reliable when k is below
#' `min(1 - 1 / log10(check_draws), 0.7)`. When the grid differs from it by
#' more than 0.1 (and 3 SE), use a larger `k` or check with `jaba_mcmc()`.
#' With 200 draws the error of the estimate is about 0.02 to 0.05, so the check
#' catches differences of about 0.15 or more; smaller grid errors (0.06 for a
#' 2PL with 16 outer parameters) need more draws.
#' The draws use a fixed seed and leave the random-number state unchanged.
#'
#' With a dense Laplace layer of many dimensions (for example random item
#' parameters with `theta` by `quadrature()`), the Laplace approximation
#' can shift the posterior of the outer parameters, typically the SD of the
#' random effects. `control = list(laplace_is = 400)` corrects it by
#' importance sampling (Kuk, 1999; Skaug and Fournier, 2006): at the mode and
#' one posterior SD either side along each outer parameter, the error of the
#' Laplace approximation is estimated with `laplace_is` draws from the
#' Gaussian of the Laplace layer, shifted block by block towards the exact
#' conditional mean. A quadratic in the outer parameters fitted to these
#' 2d + 1 values is added to the log posterior at every grid point. The
#' constant is left out of `$log_ml`, because it varies more between seeds
#' than the slope does. It needs the structured Laplace layer
#' (`laplace_engine = "louis"` or `backend = "anvl"`, where RTMB
#' computes the correction). `$checks$laplace_is` reports the slope,
#' the curvature, how far the correction moves the mode (in posterior SDs)
#' and the smallest effective sample size per draw.
#'
#' @return An object of class `jaba_bayes` with the summary (`$summary`), the
#'   aghq object (`$quad`), the log evidence (`$log_ml`) and the checks
#'   (`$checks`). Use `jaba_draws()` and `jaba_moment()` on it, and
#'   [jaba_latent()] for the posterior of the latent variables.
#' @examples
#' # A random-intercept model: 20 groups of 6 observations
#' set.seed(1)
#' g <- rep(1:20, each = 6)
#' d <- list(y = 1 + rnorm(20)[g] + rnorm(120), g = g, G = 20)
#' m <- jaba_model({
#'   mu ~ normal(0, 10)
#'   tau ~ half_normal(2)
#'   sigma ~ half_normal(2)
#'   u ~ normal(0, tau, dim = G) |> laplace()
#'   y ~ normal(mu + u[g], sigma, observed = TRUE)
#' })
#' fit <- jaba_elgm(m, d)
#' fit
#' jaba_latent(fit, max_draws = 50)[1:3, ]    # posterior of the group effects
#' @export
jaba_elgm <- function(model, data = NULL, ..., k = NULL, grid = c("product", "sparse"), start = NULL,
                      control = list(), max_points = 1e5, quantiles = c("skew", "marginal", "sir"),
                      cores = 1L, check_draws = 200, sir_draws = 10000) {
  auto_grid <- missing(grid) && is.null(k)
  grid <- match.arg(grid)
  quantiles <- match.arg(quantiles)
  ff <- from_fit(model, start, "jaba_elgm")
  model <- model_or_build(ff$model, data, list(...), "jaba_elgm", bayes = TRUE)
  model <- as_bayes(model, "jaba_elgm")
  start <- check_outer_start(model, ff$start, "jaba_elgm")
  fz <- freeze_adaptive(model, start, control)
  model <- fz$model
  start <- fz$start
  d <- length(model$obj$par)
  # 預設（doc2 E5、E55；bench/elgm/rules.R）：d ≤ 3 用 k = 5 的乘積格點（eight schools 的 SD 誤差 3.1%，
  # k = 3 是 8.9%）；d ≤ 6 用 k = 3（≤ 729 點）；d ≥ 7 用 nHe 稀疏格點 level 4（GLMM d = 7 的 SD 誤差 4.8%，
  # GHe level 3 是 9.6%；2PL d = 16 是 4.3% 對 7.6%）。level 2、3 和 Laplace 同一速率級，所以取 4；
  # 點數超過 1e4（d ≥ 20）時退回 level 3
  if (auto_grid && d >= 7) grid <- "sparse"
  if (is.null(k)) {
    k <- if (grid == "sparse") 4 else if (d <= 3) 5 else 3
    if (grid == "sparse" && sparse_size(d, 4, getOption("jaba.rtmb.sparse_rule", "nHe")) > 1e4) k <- 3
  }
  if (auto_grid && grid == "sparse") {
    message(sprintf(paste0("jaba_elgm: %d outer parameters; using a sparse grid (level %d, about %s points) instead of ",
      "the product grid"), d, k, format(sparse_size(d, k, getOption("jaba.rtmb.sparse_rule", "nHe")), big.mark = ",")))
  }
  if (grid == "product" && k^d > 1e4 && k^d <= max_points) {
    message(sprintf("jaba_elgm: %s grid points; this can take long (grid = \"sparse\" is much cheaper)",
      format(k^d, big.mark = ",")))
  }
  if (quantiles == "marginal" && grid == "sparse") {
    stop("jaba_elgm: quantiles = \"marginal\" needs the product grid; use \"skew\" or \"sir\"", call. = FALSE)
  }
  out <- jaba_aghq(model, k = k, grid = grid, start = start, control = control, max_points = max_points,
    quantiles = quantiles, cores = cores, check_draws = check_draws)
  out$method <- if (k == 1) "ELGM, k = 1 (Gaussian at the mode)" else paste("ELGM,", out$method)
  if (quantiles == "sir" && k > 1) {
    # 重要性抽樣（每個提案點都要算一次目標函數，比格點本身貴很多）：平均、SD 與分位數都用加權的抽樣，
    # 摘要前後一致。d 大時格點的 SD 會偏小（2PL，d = 16，稀疏格點 level 3 與 4 都小 5 到 8%；bench/elgm），
    # 重要性抽樣沒有這個偏誤
    t_sir <- proc.time()[["elapsed"]]
    is <- is_sample(out$optresults, sir_draws, cores = cores, seed = 1)
    out$sec <- out$sec + proc.time()[["elapsed"]] - t_sir
    if (is.null(is)) {
      warning("jaba_elgm: the importance weights are all zero or not finite; the summary uses the grid", call. = FALSE)
    } else {
      tr <- outer_transform(out$model$lower, out$model$upper)
      x_is <- t(apply(is$u, 1, tr$to_x))
      if (ncol(is$u) == 1) x_is <- matrix(x_is, ncol = 1)
      w <- exp(is$lw - max(is$lw))
      w <- w / sum(w)
      m <- colSums(w * x_is)
      out$summary$mean <- m
      out$summary$sd <- sqrt(pmax(colSums(w * x_is^2) - m^2, 0))
      qs <- apply(x_is, 2, weighted_quantile, w = w, probs = c(0.025, 0.5, 0.975))
      out$summary$q025 <- qs[1, ]
      out$summary$q500 <- qs[2, ]
      out$summary$q975 <- qs[3, ]
      out$is <- list(x = x_is, w = w, n_draw = is$n_draw, ess = is$ess, pareto_k = is$pareto_k, k_max = is$k_max)
      out$quantile_source <- sprintf(paste0("means, SDs and quantiles by importance sampling (%d draws, ESS %.0f, ",
        "Pareto k %.2f)"), is$n_draw, is$ess, is$pareto_k)
      if (isTRUE(is$pareto_k > is$k_max)) {
        warning(sprintf(paste0("jaba_elgm: the importance weights have Pareto k %.2f (above %.2f), so the ",
          "importance-sampling summary is not reliable; check with jaba_mcmc()"), is$pareto_k, is$k_max),
          call. = FALSE)
      }
    }
  }
  out$summary_orig <- orig_scale_summary(out)
  out
}

# log_par 參數（摘要裡標成 log(v)）在原尺度的摘要：平均與 SD 是 exp(log v) 的後驗動差（不是 exp(平均)），
# 分位數是 log 尺度分位數取 exp
orig_scale_summary <- function(x) {
  sm <- x$summary
  is_log <- grepl("^log\\(", sm$par)
  if (!any(is_log)) return(NULL)
  par_orig <- sub("^log\\((.*)\\)$", "\\1", sm$par[is_log])
  if (!is.null(x$draws)) {
    dr <- exp(x$draws[, is_log, drop = FALSE])
    m1 <- colMeans(dr)
    sd1 <- apply(dr, 2, stats::sd)
  } else if (!is.null(x$is)) {
    ex <- exp(x$is$x[, is_log, drop = FALSE])
    m1 <- colSums(x$is$w * ex)
    sd1 <- sqrt(pmax(colSums(x$is$w * ex^2) - m1^2, 0))
  } else if (isTRUE(x$k == 1)) {
    mu <- sm$mean[is_log]
    s2 <- sm$sd[is_log]^2
    m1 <- exp(mu + s2 / 2)
    sd1 <- sqrt((exp(s2) - 1) * exp(2 * mu + s2))
  } else {
    pick <- which(is_log)
    m1 <- jaba_moment(x, \(p) exp(p[pick]))
    m2 <- jaba_moment(x, \(p) exp(2 * p[pick]))
    sd1 <- sqrt(pmax(m2 - m1^2, 0))
  }
  data.frame(par = par_orig, mean = unname(m1), sd = unname(sd1), q025 = exp(sm$q025[is_log]),
    q500 = exp(sm$q500[is_log]), q975 = exp(sm$q975[is_log]), row.names = NULL)
}

#' Sample the outer layer by MCMC
#'
#' The inner layers stay integrated inside the objective, as in `jaba_elgm()`;
#' MCMC replaces the quadrature of the outer layer.
#'
#' * `method = "mh"` (default): random-walk Metropolis-Hastings on the
#'   unconstrained scale (the MCMC-INLA structure of Gomez-Rubio and Rue,
#'   2018). The proposal covariance is the inverse Hessian at the posterior
#'   mode; the step size is adapted during warmup towards an acceptance rate of
#'   0.234. Each step costs one evaluation of the objective (one inner
#'   optimization when there is a Laplace layer). Needs no Stan. It is not
#'   the Gibbs sampler of JAGS: it samples only the outer parameters. `chains`
#'   chains (default 4) run from the mode, the later ones jittered by two
#'   posterior SDs; the summary gives the effective sample size (`ess`, over
#'   all chains; aim for 400 or more) and split R-hat (`rhat`; aim for below
#'   1.01). Draws are in `$draws`, with the chain of each row in `$chain`.
#' * `method = "stan"`: NUTS through `tmbstan::tmbstan()`. With
#'   `laplace = FALSE` (default) the Laplace layer is sampled too; with
#'   `laplace = TRUE` it stays Laplace-integrated. Grids and classes are
#'   always integrated inside the objective.
#' * `method = "gibbs"` (chosen automatically when `gibbs` is given): for
#'   discrete outer parameters such as a change point. Write them in the
#'   model with their prior (`cp ~ dcat(pi[1:K])`), give a starting value in
#'   `data` when calling `jaba()`, and list their possible values in `gibbs`.
#'   One model is built per combination of values; each iteration draws every
#'   discrete parameter from its exact conditional, then takes `mh_steps` MH
#'   steps for the continuous ones. The number of models is the product of the
#'   numbers of values, so keep it to a few discrete parameters. For a discrete
#'   latent variable per person, use `|> enumerate()` in [jaba_model()] instead.
#'
#' @param model A model from `jaba()`. If it was built with `bayes = FALSE`,
#'   it is rebuilt with `bayes = TRUE` (a message says so). Or a model from
#'   [jaba_model()]: it is then built by `jaba(model, data, ..., bayes = TRUE)`.
#' @param data Data when `model` comes from [jaba_model()].
#' @param method `"mh"`, `"stan"` or `"gibbs"`.
#' @param iter Total iterations per chain, warmup included. Default 6000 for
#'   `"mh"` and `"gibbs"`, 2000 for `"stan"`.
#' @param warmup Warmup iterations. Default 1000 for `"mh"` and `"gibbs"`,
#'   `iter / 2` for `"stan"`.
#' @param thin Keep every `thin`-th draw after warmup.
#' @param seed Random seed; the global RNG state is restored on exit.
#' @param gibbs For `"gibbs"`: named list of the possible values of each
#'   discrete parameter, for example `list(cp = 1:20)`.
#' @param chains Number of chains for `"mh"` and `"stan"`.
#' @param laplace For `"stan"`: keep the Laplace layer Laplace-integrated.
#' @param start,control For `"mh"`: optional start for `model$obj$par`, and
#'   `nlminb()` settings for finding the mode.
#' @param mh_steps For `"gibbs"`: MH steps for the continuous parameters per
#'   iteration.
#' @param max_models For `"gibbs"`: refuse more combinations than this.
#' @param ... When `model` comes from [jaba_model()]: other [jaba()]
#'   arguments. When `model` is built: for `"stan"`, further arguments for
#'   `tmbstan()` (for example `cores`).
#' @return An object of class `jaba_bayes` with the draws (`$draws`, on the
#'   scale of `model$obj$par`) and a summary with effective sample sizes. For
#'   `"gibbs"` also the posterior frequencies of the discrete values
#'   (`$discrete`); for `"stan"` the stanfit (`$stanfit`).
#' @examples
#' # A random-intercept model: 20 groups of 6 observations
#' set.seed(1)
#' g <- rep(1:20, each = 6)
#' d <- list(y = 1 + rnorm(20)[g] + rnorm(120), g = g, G = 20)
#' m <- jaba_model({
#'   mu ~ normal(0, 10)
#'   tau ~ half_normal(2)
#'   sigma ~ half_normal(2)
#'   u ~ normal(0, tau, dim = G) |> laplace()
#'   y ~ normal(mu + u[g], sigma, observed = TRUE)
#' })
#' \donttest{
#' fit <- jaba_mcmc(m, d, iter = 8000, warmup = 1000, chains = 2, seed = 1)
#' fit
#' }
#' @export
jaba_mcmc <- function(model, data = NULL, ..., method = c("mh", "stan", "gibbs"), iter = NULL, warmup = NULL,
                      thin = 1, seed = 1, gibbs = NULL, chains = 4, laplace = FALSE, start = NULL, control = list(),
                      mh_steps = 1, max_models = 500) {
  if (missing(method) && !is.null(gibbs)) method <- "gibbs"
  method <- match.arg(method)
  ff <- from_fit(model, start, "jaba_mcmc")
  model <- ff$model
  start <- ff$start
  # 模式已建好時，... 是給 tmbstan() 的；否則是給 jaba() 的
  stan_args <- list()
  if (inherits(model, "jaba_model")) {
    stan_args <- list(...)
    if (!is.null(data)) stop("jaba_mcmc: give `data` to jaba(), not here", call. = FALSE)
  } else {
    model <- model_or_build(model, data, list(...), "jaba_mcmc", bayes = method != "gibbs")
  }
  if (method == "stan") {
    if (is.null(iter)) iter <- 2000
    if (is.null(warmup)) warmup <- floor(iter / 2)
    model <- as_bayes(model, "jaba_mcmc")
    # tmbstan 要 TMB 的磁帶：Laplace 層一律用 TMB（R/louis.R 的物件不能給 tmbstan）
    if (identical(control$laplace_engine, "louis") || identical(control$backend, "anvl")) {
      stop("jaba_mcmc: method = \"stan\" needs TMB's tape; laplace_engine = \"louis\" and backend = \"anvl\" ",
        "cannot be used with it", call. = FALSE)
    }
    control$laplace_engine <- "tmb"
    fz <- freeze_adaptive(model, control = control)
    model <- fz$model
    # 格點固定在 u 尺度的眾數（tmbstan 在無界尺度上抽樣），不是原尺度的眾數
    if (!is.null(model$recentred)) model <- outer_mode(model, fz$start, control, "jaba_mcmc")$model
    if (!is.null(model$sr_frozen)) {
      message("jaba_mcmc: with method = \"stan\" the quadrature of the latent variables stays centred at the ",
        "posterior mode (tmbstan needs one fixed tape); far from the mode it can be off. method = \"mh\" ",
        "re-centres it at each value")
    }
    out <- do.call(jaba_stan, c(list(model, chains = chains, iter = iter, warmup = warmup, seed = seed,
      laplace = laplace, thin = thin), stan_args))
    out$summary_orig <- orig_scale_summary(out)
    return(out)
  }
  if (is.null(iter)) iter <- 6000
  if (is.null(warmup)) warmup <- 1000
  if (method == "mh") {
    model <- as_bayes(model, "jaba_mcmc")
    start <- check_outer_start(model, start, "jaba_mcmc")
    fz <- freeze_adaptive(model, start, control)
    model <- fz$model
    # 起點與提議分布（眾數的 Hessian）用 u 尺度的眾數：原尺度的眾數可能在邊界（變異數 0），
    # 那裡的 Hessian 給的步長太小，鏈走不動（eight schools 的 mu：R-hat 14）
    mo <- outer_mode(model, outer_start(model, fz$start, control)$par, control, "jaba_mcmc")
    model <- mo$model
    st <- outer_transform(model$lower, model$upper)$to_x(mo$opt$par)
    names(st) <- names(model$obj$par)
    runs <- lapply(seq_len(chains), \(ch) jaba_mh(model, iter = iter, warmup = warmup, thin = thin, start = st,
      seed = seed + ch - 1, control = control, jitter = if (ch == 1) 0 else 2))
    # u 尺度眾數的 log 後驗（find_mode 是對 −fn 最小化），lp_check() 的參照
    lp_mode <- -mo$opt$objective
    if (chains == 1) {
      out <- runs[[1]]
      out$lp_check <- lp_check(out$lp, NULL, lp_mode, length(st))
      out$summary_orig <- orig_scale_summary(out)
      return(mcmc_warnings(out))
    }
    out <- runs[[1]]
    out$draws <- do.call(rbind, lapply(runs, `[[`, "draws"))
    out$chain <- rep(seq_len(chains), vapply(runs, \(r) nrow(r$draws), integer(1)))
    out$lp <- unlist(lapply(runs, `[[`, "lp"))
    out$accept <- vapply(runs, `[[`, numeric(1), "accept")
    out$step <- vapply(runs, `[[`, numeric(1), "step")
    out$n_inf <- vapply(runs, `[[`, numeric(1), "n_inf")
    out$sec <- sum(vapply(runs, `[[`, numeric(1), "sec"))
    out$method <- sprintf("random-walk MH, %d chains (acceptance %s)", chains,
      paste(sprintf("%.2f", out$accept), collapse = ", "))
    out$summary <- mcmc_summary(out$draws, out$chain)
    out$lp_check <- lp_check(out$lp, out$chain, lp_mode, length(st))
    out$summary_orig <- orig_scale_summary(out)
    return(mcmc_warnings(out))
  }
  if (is.null(gibbs)) {
    stop("jaba_mcmc: method = \"gibbs\" needs `gibbs`, for example gibbs = list(cp = 1:20)", call. = FALSE)
  }
  if (!inherits(model, "jaba_model") || is.null(model$input)) {
    stop("jaba_mcmc: `model` must come from jaba()", call. = FALSE)
  }
  input <- model$input
  gvars <- names(gibbs)
  missing_start <- setdiff(gvars, names(input$data))
  if (length(missing_start) > 0) {
    stop(sprintf("jaba_mcmc: give a starting value of %s in `data` when calling jaba()",
      paste(missing_start, collapse = ", ")), call. = FALSE)
  }
  inits <- utils::modifyList(input$inits, input$data[gvars])
  data <- input$data[setdiff(names(input$data), gvars)]
  layer_args <- input[setdiff(names(input), c("code", "data", "constants", "inits"))]
  do.call(jaba_gibbs, c(list(code = input$code, gibbs = gibbs, data = data, constants = input$constants,
    inits = inits), layer_args, list(iter = iter, warmup = warmup, thin = thin, mh_steps = mh_steps, seed = seed,
    max_models = max_models)), quote = TRUE)
}
