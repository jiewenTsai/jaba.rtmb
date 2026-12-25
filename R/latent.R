# 潛在變數（random、sr）的後驗：對外層後驗平均（Stringer, Brown & Stafford, 2023, 第 3.3 節的混合）。
#
#   p(u | y) = ∫ p(u | θ, y) p(θ | y) dθ ≈ Σ_j w_j p(u | θ_j, y)
#
# θ_j、w_j 是 ELGM 格點的節點與正規化權重（或 MCMC 的抽樣，權重相等）。每個節點上，各單位的條件後驗
# p(u | θ_j, y) 用和 jaba_casewise() 相同的逐單位適應性 Gauss–Hermite 求平均與變異（不是只取 Laplace 的
# 眾數與曲率），再用全變異公式混合：
#   E[u | y] = Σ_j w_j m_j，Var[u | y] = Σ_j w_j (v_j + m_j²) − E[u | y]²
# 分位數用常態混合 Σ_j w_j N(m_j, v_j) 的 CDF 反解。

#' Posterior of the latent variables, averaged over the outer posterior
#'
#' For a `jaba_elgm()` result, the posterior of each latent element (the
#' Laplace and quadrature variables) is the mixture over the quadrature nodes of the
#' outer parameters, following Stringer, Brown and Stafford (2023): at each
#' node, the conditional posterior of every unit is integrated by adaptive
#' Gauss–Hermite quadrature (as in [jaba_casewise()]), and the node results are
#' combined with the normalized quadrature weights. For a `jaba_mcmc()` result
#' the nodes are (thinned) draws with equal weights. This accounts for the
#' uncertainty in the outer parameters, which plug-in values at the mode
#' (`jaba_casewise()`) ignore.
#'
#' When students are nested in schools and a school's product grid would
#' exceed `max_points`, each node uses the nested quadrature of
#' [jaba_casewise()] (the school effects on their own grid, each student's
#' latent variables on a grid conditional on the school node), so the cost
#' does not grow with the school size.
#'
#' Quantiles are those of the normal mixture with the node means and
#' variances. Sparse grids have negative weights; the mixture is then not a
#' proper distribution and the quantiles are `NA`.
#'
#' @param fit A `jaba_bayes` from [jaba_elgm()] or [jaba_mcmc()] (`"mh"` or
#'   `"stan"`).
#' @param q Gauss–Hermite points per latent dimension of a unit, at each node.
#' @param max_draws For MCMC results, the number of draws used (thinned evenly).
#' @param cores Nodes evaluated in parallel with [parallel::mclapply()] (1 on
#'   Windows).
#' @param max_points Largest grid per unit (`q^d`).
#' @return A data frame with one row per latent element: `node`, `mean`, `sd`,
#'   `q025`, `q500`, `q975`, the plug-in values at the mode (`mean_mode`,
#'   `sd_mode`) and `unit`. The share of the posterior variance that comes from
#'   the outer parameters is `1 - sd_mode^2 / sd^2` (roughly).
#' @references Stringer, A., Brown, P., & Stafford, J. (2023). Fast, scalable
#'   approximations to posterior distributions in extended latent Gaussian
#'   models. *Journal of Computational and Graphical Statistics*, 32(1), 84-98.
#' @export
jaba_latent <- function(fit, q = 7, max_draws = 200, cores = 1L, max_points = 2000) {
  if (!inherits(fit, "jaba_bayes")) {
    stop("jaba_latent: needs a result of jaba_elgm() or jaba_mcmc(); for jaba_ml() fits use jaba_casewise()",
      call. = FALSE)
  }
  model <- fit$model
  if (is.null(model$ir)) stop("jaba_latent: needs a model built from jaba_model() code", call. = FALSE)
  if (!is.null(fit$models)) stop("jaba_latent: Gibbs results (discrete outer parameters) are not supported", call. = FALSE)
  if (length(c(model$layers$random, model$layers$sr)) == 0) {
    stop("jaba_latent: the model has no continuous latent variable (quadrature(), grid() or laplace()); for marginalized ",
      "classes use post_class()", call. = FALSE)
  }
  nodes <- latent_nodes(fit, max_draws)
  if (!is.null(model$laplace_obj)) model$obj <- model$laplace_obj
  # 每個外層節點都呼叫 fn()：結束時還原 obj 的狀態（E3）
  state <- eng_state_save(model$obj)
  on.exit(eng_state_restore(model$obj, state), add = TRUE)
  mode_x <- fit[["mode"]]
  if (is.null(mode_x)) mode_x <- colMeans(nodes$x)
  names(mode_x) <- names(model$obj$par)
  lap <- unit_laplace(model, mode_x)
  # 學生巢套在學校、學校的乘積格點太大時：巢狀求積（同 jaba_casewise()；nested.R）。
  # 被積函數值的磁帶錄一次（輸入是外層值與格點上的潛在值），每個節點重算格點、只換輸入
  ns <- use_nested(model, q, max_points)
  if (!is.null(ns)) {
    g0 <- nested_grid(model, mode_x, q, ns, max_points, lap = lap)
    n_par <- length(mode_x)
    raw_tape <- RTMB::MakeTape(function(z) {
      nested_raw(g0, z[seq_len(n_par)], array(z[-seq_len(n_par)], dim(g0$u_arr)))
    }, c(mode_x, as.vector(g0$u_arr)))
    ul_out <- ns$ul_top
  } else {
    # 逐單位對數概似的磁帶錄一次（輸入是外層值與格點上的潛在值），每個節點只換輸入
    g0 <- unit_grid(model, mode_x, q, max_points, "jaba_latent", lap = lap)
    ll_tape <- unit_ll_tape(g0, mode_x)
    ul_out <- NULL
  }
  # 每個節點只重算各單位的眾數與曲率（內層 Newton）和格點；單位、逐單位的函數只看資料，沿用 g0
  one_nested <- function(x) {
    names(x) <- names(model$obj$par)
    res <- tryCatch({
      g <- nested_grid(model, x, q, ns, max_points, lap = lap)
      rd <- nested_readers(g, as.numeric(raw_tape(c(x, as.vector(g$u_arr)))))
      num <- nested_ll(g, rd$node, rd$top)
      mom <- nested_moments(g, rd$node, rd$top, num$consts)
      list(m = mom$m1, v = pmax(mom$m2 - mom$m1^2, 0), n_fallback = g$n_fallback)
    }, error = function(e) NULL)
    if (is.null(res) || !all(is.finite(res$m))) return(NULL)
    res
  }
  one <- if (!is.null(ns)) one_nested else function(x) {
    names(x) <- names(model$obj$par)
    res <- tryCatch({
      uq <- if (isTRUE(g0$wide)) g0 else {
        lap$fn(x)
        mode <- eng_last_par(lap)[eng_random_index(lap)]
        hess <- eng_inner_hessian(lap, eng_last_par(lap))
        unit_quadrature(mode, hess, g0$ul$elem_unit, g0$n_unit, q)
      }
      g <- utils::modifyList(g0, uq[c("u_mat", "log_c", "ref", "log_det", "n_t", "n_fallback")])
      pt <- unit_post(g, x, vals = ll_tape(c(x, as.vector(g$u_mat))))
      w <- pt$post[g$ul$elem_unit, , drop = FALSE]
      m <- rowSums(w * g$u_mat)
      v <- pmax(rowSums(w * g$u_mat^2) - m^2, 0)
      list(m = m, v = v, n_fallback = g$n_fallback)
    }, error = function(e) NULL)
    if (is.null(res) || !all(is.finite(res$m))) return(NULL)
    res
  }
  ref <- one(mode_x)
  if (is.null(ref)) stop("jaba_latent: the latent posterior could not be computed at the mode", call. = FALSE)
  rows <- lapply(seq_len(nrow(nodes$x)), \(j) nodes$x[j, ])
  cores <- if (.Platform$OS.type == "windows") 1L else max(1L, as.integer(cores))
  # fork 之後每個行程各自用 lap（TMB 物件不跨行程共享，所以安全）
  res <- if (cores > 1 && length(rows) > cores) parallel::mclapply(rows, one, mc.cores = cores) else lapply(rows, one)
  ok <- !vapply(res, is.null, logical(1))
  if (!all(ok)) {
    warning(sprintf("jaba_latent: the latent posterior failed at %d of %d nodes; they are dropped and the weights renormalized",
      sum(!ok), length(ok)), call. = FALSE)
  }
  w <- nodes$w[ok]
  w <- w / sum(w)
  m_mat <- do.call(cbind, lapply(res[ok], `[[`, "m"))
  v_mat <- do.call(cbind, lapply(res[ok], `[[`, "v"))
  mean_u <- as.vector(m_mat %*% w)
  var_u <- as.vector((v_mat + m_mat^2) %*% w) - mean_u^2
  if (any(var_u < 0)) {
    warning("jaba_latent: the sparse grid gives a negative variance for some elements; SD set to NA", call. = FALSE)
  }
  sd_u <- ifelse(var_u < 0, NA_real_, sqrt(pmax(var_u, 0)))
  probs <- c(0.025, 0.5, 0.975)
  qs <- if (any(w < 0)) {
    matrix(NA_real_, length(mean_u), 3)
  } else {
    t(vapply(seq_along(mean_u), \(i) mixture_quantile(m_mat[i, ], sqrt(v_mat[i, ]), w, probs), numeric(3)))
  }
  ul <- if (!is.null(ul_out)) ul_out else unit_labels(model$ir, c(model$layers$random, model$layers$sr),
    model$layers$marginalize, model$idx)
  data.frame(node = ul$elem_name, mean = mean_u, sd = sd_u, q025 = qs[, 1], q500 = qs[, 2], q975 = qs[, 3],
    mean_mode = ref$m, sd_mode = sqrt(ref$v), unit = ul$elem_unit, row.names = NULL)
}

# 外層的節點（原尺度，同 model$obj$par）與權重：ELGM 用格點，MCMC 用均勻抽出的抽樣
latent_nodes <- function(fit, max_draws) {
  if (!is.null(fit$quad)) {
    d <- length(fit$mode_u)
    nd <- quad_nodes(fit$quad, d)
    tr <- outer_transform(fit$model$lower, fit$model$upper)
    x <- t(apply(nd$u, 1, tr$to_x))
    if (d == 1) x <- matrix(x, ncol = 1)
    return(list(x = x, w = nd$w / sum(nd$w)))
  }
  if (!is.null(fit$draws)) {
    dr <- as.matrix(fit$draws)
    d <- length(fit$model$obj$par)
    if (ncol(dr) != d) stop("jaba_latent: the draws do not match the outer parameters", call. = FALSE)
    keep <- unique(round(seq(1, nrow(dr), length.out = min(max_draws, nrow(dr)))))
    return(list(x = dr[keep, , drop = FALSE], w = rep(1 / length(keep), length(keep))))
  }
  stop("jaba_latent: this result has neither quadrature nodes nor draws", call. = FALSE)
}

# 常態混合 Σ w_j N(m_j, s_j²) 的分位數：CDF 單調，用 uniroot 在涵蓋所有成分的區間內反解
mixture_quantile <- function(m, s, w, probs) {
  s <- pmax(s, 1e-12)
  cdf <- function(z) sum(w * stats::pnorm(z, m, s))
  lo <- min(m - 10 * s)
  hi <- max(m + 10 * s)
  vapply(probs, \(p) stats::uniroot(\(z) cdf(z) - p, c(lo, hi), tol = 1e-10)$root, numeric(1))
}
