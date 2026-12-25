# 逐單位的邊際對數概似、case-wise score、IPC 與 IPCR
#
# 單位：潛在變數（random、sr、marginalize）經由資料連在一起的最小群組。
# 例如每人一個 theta 時單位是人；學生 theta 巢套在學校 u 時單位是學校。
# 每個單位的積分用適應性 Gauss–Hermite：以 Laplace 的眾數為中心、後驗共變異的 Cholesky 為尺度。

#' Case-wise log-likelihoods, scores and individual parameter contributions
#'
#' Splits the marginal log-likelihood of a fitted model into one term per
#' independent unit, and differentiates each term with respect to the outer
#' parameters. A unit is the smallest group of latent variables
#' (integrated or summed out) that the data connect. With one latent variable per
#' person the units are the persons; with students nested in schools they are
#' the schools.
#'
#' Each unit's integral is computed by adaptive Gauss–Hermite quadrature: the
#' grid is centered at the unit's Laplace mode and scaled by the Cholesky factor
#' of its posterior covariance, both at the estimates. With `q = 1` this is the
#' Laplace approximation. The scores are exact derivatives of these terms
#' (Fisher's identity with the quadrature weights).
#'
#' @param fit A `jaba_fit` from [jaba_ml()].
#' @param q Gauss–Hermite points per latent dimension of a unit. `NULL`
#'   (default) uses the points of the fit when the latent variables were
#'   integrated by adaptive quadrature (`quadrature()`), so the case-wise
#'   terms add up to the fitted log-likelihood and the scores sum to zero at
#'   the estimates (and the IPCs average to the estimates); otherwise 7.
#'   With 7 points against a 10-point fit the score sums were 3e-3 to 7e-3
#'   in a 1-dimensional 2PL and Rasch model. For fits by Laplace or a fixed
#'   grid the case-wise terms use a different integration than the fit, so
#'   the scores do not sum exactly to zero (`q = 1` gives the Laplace terms).
#' @param max_points Largest grid per unit (`q^d`); larger grids stop with an
#'   error.
#' @return A list with
#'   * `loglik`: one marginal log-likelihood per unit;
#'   * `loglik_other`: the part of the log-likelihood that belongs to no unit
#'     (data without latent variables), usually 0;
#'   * `loglik_total`, `loglik_fit`: their sum and the fitted value, for a check;
#'   * `scores`: units × outer parameters (on the estimation scale, see
#'     `names(fit$par)`), derivatives of `loglik`;
#'   * `ipc`: individual parameter contributions,
#'     `par + n * H^{-1} score_i`, with H the Hessian of the negative
#'     log-likelihood and n the number of units;
#'   * `eap`, `post_sd`: posterior means and SDs of the latent elements given
#'     the estimates (the outer parameters treated as known);
#'   * `post_sd_total`, `outer_share`: the posterior SD with the uncertainty of
#'     the estimates added (Kass & Steffey, 1989, eq. 3.8:
#'     `post_sd^2 + d' V d`, with `d` the derivative of the EAP with respect
#'     to the outer parameters and `V = vcov(fit)`), and the share of that
#'     variance due to the estimates. With few units per parameter the share
#'     is large and an ELGM fit ([jaba_elgm()], [jaba_latent()]) integrates
#'     the outer parameters instead of this first-order correction;
#'   * `latent_moments`: for each latent variable with a `dnorm(m, s)` prior
#'     whose `m` and `s` are the same for all elements, `mean_eap` =
#'     (mean EAP − m) / s and `total_var` = (mean posterior variance +
#'     variance of the EAPs) / s². When an affine change of the latent
#'     variable can be absorbed by the other parameters (2PL, GRM: not Rasch
#'     with slopes fixed at 1), these are 0 and 1 at the maximum likelihood
#'     estimate under exact integration (Schilling & Bock, 2005), so their
#'     distance from 0 and 1 measures the quadrature error; `NULL` when no
#'     variable qualifies;
#'   * `units`: the latent nodes of each unit.
#' @export
jaba_casewise <- function(fit, q = NULL, max_points = 2000) {
  if (!inherits(fit, "jaba_fit")) stop("jaba_casewise: needs a jaba_fit from jaba_ml()", call. = FALSE)
  if (is.null(fit$model$ir)) stop("jaba_casewise: needs a model built from jaba_model() code", call. = FALSE)
  model <- fit$model
  # 預設用配適的點數：逐單位的項才會加回配適的對數概似，score 在估計值的和才是 0（2026-12-06 稽核）
  if (is.null(q)) q <- if (is.numeric(model$sr_adaptive)) model$sr_adaptive else 7
  # adaptive 的配適：格點用建模時的 Laplace 目標函數（atomic 版的目標函數裡沒有 sr 參數）
  model_lap <- model
  if (!is.null(model$laplace_obj)) model_lap$obj <- model$laplace_obj
  # 學生巢套在學校、學校的乘積格點太大時：巢狀求積（nested.R，doc2 E63）
  ns <- use_nested(model_lap, q, max_points)
  if (!is.null(ns)) return(nested_casewise(fit, model_lap, q, ns, max_points))
  g <- unit_grid(model_lap, fit$par, q, max_points, "jaba_casewise")
  n_unit <- g$n_unit
  note_fallback(g$n_fallback, "jaba_casewise")
  pt <- unit_post(g, fit$par)
  sc <- unit_scores(g, fit$par, pt$post)
  labels <- outer_labels(model)
  scores <- sc[seq_len(n_unit), , drop = FALSE]
  colnames(scores) <- labels

  # 外層共變異只算一次（sr 單位 3 維以上時是梯度差分，很貴），IPC 與 V₂ 共用
  cov_fit <- casewise_cov(fit)
  ipc <- ipc_of(fit, scores, labels, cov_fit)

  post <- pt$post
  u_mat <- g$u_mat
  elem_unit <- g$ul$elem_unit
  eap <- rowSums(post[elem_unit, , drop = FALSE] * u_mat)
  post_sd <- sqrt(pmax(rowSums(post[elem_unit, , drop = FALSE] * u_mat^2) - eap^2, 0))
  names(eap) <- names(post_sd) <- g$ul$elem_name
  lm <- tryCatch(latent_moments(fit, eap, post_sd), error = function(e) NULL)
  v2 <- eap_outer_var(fit, g, pt$a_ref, post, cov_fit)
  names(v2) <- g$ul$elem_name
  list(loglik = pt$loglik, loglik_other = pt$loglik_other, loglik_total = sum(pt$loglik) + pt$loglik_other,
    loglik_fit = -fit$nll, scores = scores, score_other = sc[n_unit + 1, ], ipc = ipc, eap = eap,
    post_sd = post_sd, post_sd_total = sqrt(post_sd^2 + v2), outer_share = v2 / (post_sd^2 + v2),
    latent_moments = lm, units = unit_table(g$ul), q = q)
}

# Kass & Steffey (1989) 式 (3.8) 的第二項（doc2 E8 做法 A）：
#   Var(θ_e | y) ≈ E[Var(θ_e | y, ψ)] + Var(E[θ_e | y, ψ]) ≈ post_sd² + δ_e' Cov(ψ̂) δ_e，δ_e = ∂EAP_e/∂ψ。
# 格點凍結在 ψ̂（節點與 log_c 不動），EAP_e(ψ) = Σ_t π_bt(ψ) u_et 是 ψ 的光滑函數，δ 由 AD 一次取得。
# 凍結格點只忽略「格點跟著 ψ 移動」的效果；求積準時，那是求積誤差的量級。
# Cov(ψ̂) 用 ipc_of() 的同一個矩陣；沒有 SE 的參數當成固定（那一欄不算）
eap_outer_var <- function(fit, g, a_ref, post, cov = casewise_cov(fit)) {
  ok <- which(apply(cov, 1, \(r) all(is.finite(r[is.finite(diag(cov))]))) & is.finite(diag(cov)))
  k_lat <- nrow(g$u_mat)
  if (length(ok) == 0 || k_lat == 0) return(rep(0, k_lat))
  n_unit <- g$n_unit
  eu <- g$ul$elem_unit
  inc <- is.finite(g$log_c)
  lc0 <- ifelse(inc, g$log_c, 0)
  eap_fun <- function(th) {
    s <- 0
    num <- 0
    for (t in seq_len(g$n_t)) {
      ll_t <- g$f_unit(g$build_pars(th, g$u_mat[, t]))
      w_t <- inc[, t] * exp(lc0[, t] + ll_t[seq_len(n_unit)] - a_ref)
      s <- s + w_t
      num <- num + w_t[eu] * g$u_mat[, t]
    }
    num / s[eu]
  }
  # δ 是 k_lat × p；wide_jacobian() 用兩次反向，p 次掃描（2PL 1000 人：14 秒 → 3 秒）
  delta <- if (g$n_t <= 200) {
    wide_jacobian(eap_fun, fit$par, k_lat)
  } else {
    # 點很多時分段：∂EAP_e = Σ_t π_t (u_et - EAP_e) ∂ll_t，對 ll 是線性的
    p_e <- post[eu, , drop = FALSE]
    w <- p_e * (g$u_mat - rowSums(p_e * g$u_mat))
    Reduce(`+`, by_chunks(g$n_t, \(k) wide_jacobian(function(th) {
      acc <- 0
      for (t in k) acc <- acc + w[, t] * g$f_unit(g$build_pars(th, g$u_mat[, t]))[eu]
      acc
    }, fit$par, k_lat)))
  }
  delta <- delta[, ok, drop = FALSE]
  pmax(rowSums((delta %*% cov[ok, ok, drop = FALSE]) * delta), 0)
}

# eap_outer_var() 的巢狀版：EAP(ψ) 是凍結的巢狀格點上 nested_moments() 的平均，δ = ∂EAP/∂ψ 由 AD
nested_outer_var <- function(fit, g, consts, cov = casewise_cov(fit)) {
  ok <- which(apply(cov, 1, \(r) all(is.finite(r[is.finite(diag(cov))]))) & is.finite(diag(cov)))
  k_lat <- g$ns$k_h + g$ns$k_sub
  if (length(ok) == 0 || k_lat == 0) return(rep(0, k_lat))
  eap_fun <- function(th) {
    node <- function(t, r) g$f_sub(g$build_pars(th, g$u_arr[, t, r]))
    top <- function(t) g$f_top(g$build_pars(th, g$u_arr[, t, 1]))
    nested_moments(g, node, top, consts)$m1
  }
  delta <- wide_jacobian(eap_fun, fit$par, k_lat)[, ok, drop = FALSE]
  pmax(rowSums((delta %*% cov[ok, ok, drop = FALSE]) * delta), 0)
}

# IPC 與 V₂ 用的外層共變異（加權配適用模式本身的 H^{-1}）
casewise_cov <- function(fit) {
  unname(if (!is.null(fit$cov_model)) fit$cov_model else fit_cov(fit)$cov)
}

# IPC = 估計值 + n H^{-1} s_i。H^{-1} 用 vcov() 的同一個矩陣（加權配適用模式本身的 H^{-1}）：
# 停在界限上的參數那一欄是 NA，其他參數把它當成固定（之前直接 solve(h)，整個矩陣是 NaN、沒有警告）
ipc_of <- function(fit, scores, labels, cov = casewise_cov(fit)) {
  n_unit <- nrow(scores)
  ok <- which(apply(cov, 1, \(r) all(is.finite(r[is.finite(diag(cov))]))) & is.finite(diag(cov)))
  ipc <- matrix(NA_real_, nrow(scores), length(fit$par))
  if (length(ok) > 0) {
    ipc[, ok] <- t(as.numeric(fit$par)[ok] + n_unit * cov[ok, ok, drop = FALSE] %*% t(scores[, ok, drop = FALSE]))
  }
  if (length(ok) < length(fit$par)) {
    warning(sprintf("jaba_casewise: %s %s no standard error (see summary()), so %s IPC column is NA",
      paste(labels[-ok], collapse = ", "), if (length(fit$par) - length(ok) == 1) "has" else "have",
      if (length(fit$par) - length(ok) == 1) "its" else "their"), call. = FALSE)
  }
  colnames(ipc) <- labels
  ipc
}

# jaba_casewise() 的巢狀版：單位是學校，對數概似與 score 來自巢狀求積（nested.R）。
# EAP、後驗 SD 由 nested_moments() 在同一組格點上算；Kass–Steffey 第二項同 eap_outer_var()（格點凍結，δ 由 AD）
nested_casewise <- function(fit, model, q, ns, max_points) {
  g <- nested_grid(model, fit$par, q, ns, max_points)
  note_fallback(g$n_fallback, "jaba_casewise")
  nt <- nested_tape(g, fit$par)
  n_unit <- g$n_top
  sc <- wide_jacobian(nt$tape, fit$par)
  labels <- outer_labels(fit$model)
  scores <- sc[seq_len(n_unit), , drop = FALSE]
  colnames(scores) <- labels
  ll <- nt$ll
  cov_fit <- casewise_cov(fit)
  mom <- nested_moments(g, nt$readers$node, nt$readers$top, nt$consts)
  eap <- mom$m1
  post_sd <- sqrt(pmax(mom$m2 - eap^2, 0))
  names(eap) <- names(post_sd) <- ns$ul_top$elem_name
  v2 <- nested_outer_var(fit, g, nt$consts, cov_fit)
  names(v2) <- ns$ul_top$elem_name
  lm <- tryCatch(latent_moments(fit, eap, post_sd), error = function(e) NULL)
  list(loglik = ll[seq_len(n_unit)], loglik_other = ll[n_unit + 1], loglik_total = sum(ll), loglik_fit = -fit$nll,
    scores = scores, score_other = sc[n_unit + 1, ], ipc = ipc_of(fit, scores, labels, cov_fit), eap = eap,
    post_sd = post_sd, post_sd_total = sqrt(post_sd^2 + v2), outer_share = v2 / (post_sd^2 + v2),
    latent_moments = lm, units = unit_table(ns$ul_top), q = q, nested = TRUE,
    sub_units = data.frame(node = ns$ul_sub$elem_name, sub_unit = ns$ul_sub$elem_unit,
      unit = ns$sub_top[ns$ul_sub$elem_unit]))
}

# PX 型的潛在動差診斷（doc2 E56；Schilling & Bock, 2005, 式 20–21）。
# 先驗 θ ~ N(m, s²) 的 m、s 固定，而模式對 θ 的仿射變換可由其他參數吸收時（2PL、GRM：a、b 跟著變），
# 在 MLE 上 m、s 的分數為 0，也就是
#   平均 EAP = m，平均後驗變異 + EAP 的變異 = s²（全變異公式；變異用 1/n）。
# 積分精確時這是恆等式，偏離量就是求積誤差的量尺（S&B 用它看點數夠不夠）。
# 吸收不了的模式（Rasch 斜率固定為 1 時，s 不能被吸收）偏離是正常的，所以只回報、不警告。
# 只看先驗是 dnorm 且所有元素的 m、s 相同的變數
latent_moments <- function(fit, eap, post_sd) {
  model <- fit$model
  ir <- model$ir
  vals <- jaba_values(fit)
  values <- utils::modifyList(ir$values, vals)
  var_of <- sub("\\[.*$", "", names(eap))
  out <- lapply(unique(var_of), \(v) {
    rows <- ir_var_rows(ir, v)
    if (length(rows) == 0 || !all(ir_row_dist(ir, rows) %in% "dnorm")) return(NULL)
    up <- ir_ancestors(ir, rows)
    vv <- ir_calculate(ir, up[!ir$row_stoch[up]], values)
    m <- vapply(rows, \(g) ir_row_param(ir, g, "mean", vv), numeric(1))
    s <- vapply(rows, \(g) ir_row_param(ir, g, "sd", vv), numeric(1))
    if (!all(is.finite(c(m, s))) || diff(range(m)) > 1e-12 || diff(range(s)) > 1e-12) return(NULL)
    e <- eap[var_of == v]
    p <- post_sd[var_of == v]
    total <- mean(p^2) + mean(e^2) - mean(e)^2
    data.frame(var = v, n = length(e), mean_eap = (mean(e) - m[1]) / s[1], total_var = total / s[1]^2)
  })
  out <- do.call(rbind, out)
  if (is.null(out)) return(NULL)
  rownames(out) <- NULL
  out
}

unit_table <- function(ul) {
  data.frame(unit = seq_len(ul$n_unit),
    nodes = vapply(split(ul$unit_nodes, ul$unit_of_node), paste, character(1), collapse = ", "))
}

# 逐單位求積的格點（jaba_casewise() 與加權估計共用）。在外層參數 par 下，所有連續潛在變數（random、sr）
# 用 Laplace 取眾數與 Hessian；每個單位放 q^d 個 Gauss–Hermite 點，以眾數為中心、後驗共變異的 Cholesky 為尺度。
# marginalize 的離散變數在 f_unit 裡已經加總掉
# lap：已建好的 Laplace 物件（同一個模式在很多外層值求格點時重用，例如 jaba_latent()）
unit_grid <- function(model, par, q, max_points, caller, lap = NULL) {
  obj <- model$obj
  lay <- model$layers
  latent <- c(lay$random, lay$sr)
  if (length(c(latent, lay$marginalize)) == 0) {
    stop(caller, ": the model has no latent variable (quadrature(), grid(), laplace() or enumerate()), so it has no units",
      call. = FALSE)
  }
  ul <- unit_labels(model$ir, latent, lay$marginalize, model$idx)
  n_unit <- ul$n_unit
  f_unit <- model$make_unit_f(ul$unit_gid, n_unit)
  k_lat <- length(ul$elem_unit)
  if (k_lat != sum(lengths(eng_par_list(obj, par)[latent]))) {
    stop(caller, ": latent variables with `map` are not supported", call. = FALSE)
  }

  # 後驗不只一個峰的模式（peaks.R）：每個單位用同一組固定格點
  if (!is.null(model$wide_grid)) {
    uq <- wide_quadrature(model$wide_grid, latent, eng_par_list(obj, par), ul$elem_unit, n_unit)
    return(c(list(ul = ul, n_unit = n_unit, f_unit = f_unit, n_fallback = 0,
      build_pars = casewise_par_builder(list(model = model, par = par), latent)), uq))
  }

  # 中心與尺度：所有連續潛在變數都用 Laplace，取眾數與 Hessian
  mode <- numeric(0)
  hess <- NULL
  if (k_lat > 0) {
    if (is.null(lap)) lap <- unit_laplace(model, par)
    lap$fn(par)
    mode <- eng_last_par(lap)[eng_random_index(lap)]
    hess <- eng_inner_hessian(lap, eng_last_par(lap))
  }
  gh <- gh_rule(q)
  dims <- tabulate(ul$elem_unit, n_unit)
  if (rule_points(max(dims), q) > max_points) {
    hint <- if (caller == "jaba_ml") {
      paste0("With `weights` each unit is integrated by its own grid over all its latent variables, so units with ",
        "many latent variables (such as schools with many students) are not supported")
    } else {
      "Use a smaller `q` (q = 1 is the Laplace approximation) or raise `max_points`"
    }
    stop(sprintf("%s: a unit has %d latent dimensions, so the grid would have %d^%d points. %s", caller, max(dims),
      q, max(dims), hint), call. = FALSE)
  }
  uq <- unit_quadrature(mode, hess, ul$elem_unit, n_unit, q)
  build_pars <- casewise_par_builder(list(model = model, par = par), latent)
  list(ul = ul, n_unit = n_unit, f_unit = f_unit, u_mat = uq$u_mat, log_c = uq$log_c, ref = uq$ref,
    log_det = uq$log_det, n_t = uq$n_t, build_pars = build_pars, n_fallback = uq$n_fallback)
}

# 所有連續潛在變數（random、sr）都當 Laplace 的物件：unit_grid() 用它取各單位的眾數與 Hessian
unit_laplace <- function(model, par) {
  obj <- model$obj
  latent <- c(model$layers$random, model$layers$sr)
  # sr 變數已被積掉，parList() 給 NA：從 0 開始找眾數
  start <- eng_par_list(obj, par)
  for (v in latent) start[[v]][is.na(start[[v]])] <- 0
  RTMB::MakeADFun(model$f, start, random = latent, map = eng_map(obj), silent = TRUE)
}

# 單位內的尺度矩陣 L（L L' = H^{-1}，下三角）。H 不正定（單位的內層眾數沒收斂）時退回對角：
# 單位內的相關被丟掉，所以要計數，由呼叫者提醒
unit_chol <- function(h_b) {
  l_b <- tryCatch(t(chol(solve(h_b))), error = function(err) NULL)
  if (!is.null(l_b) && all(is.finite(l_b))) return(list(l = l_b, fallback = FALSE))
  list(l = diag(1 / sqrt(abs(diag(h_b))), nrow(h_b)), fallback = TRUE)
}

# 每個單位的 Gauss–Hermite 乘積格點：中心 mode、尺度 L_b（unit_grid() 與 atomic 磁帶共用）。
# 回傳格點上的潛在值 u_mat（元素 × 點）、每點的 log 權重 log_c（單位 × 點，維度較低的單位多出的點是 -Inf）、
# 中心點 ref、log|L_b|、點數，以及退回對角尺度的單位數
unit_quadrature <- function(mode, hess, elem_unit, n_unit, q) {
  gh <- gh_rule(q)
  k_lat <- length(elem_unit)
  dims <- tabulate(elem_unit, n_unit)
  use_s7 <- identical(inner_rule(), "stroud7")
  grids <- lapply(setNames(nm = as.character(unique(dims))), \(d) {
    d <- as.integer(d)
    if (d == 0) return(list(x = matrix(0, 1, 0), lc = 0, ref = 1L))
    if (use_s7 && d %in% 3:6) {
      # log_c = log w − log φ(x)：和乘積規則同一種權重（對 N(0, I) 的規則換成對 dx）；第一點是中心
      sr7 <- stroud7_rule(d)
      return(list(x = sr7$x, lc = log(sr7$w) - rowSums(stats::dnorm(sr7$x, log = TRUE)), ref = 1L))
    }
    x <- as.matrix(expand.grid(rep(list(gh$nodes), d)))
    lw <- rowSums(matrix(log(gh$weights)[as.matrix(expand.grid(rep(list(seq_len(q)), d)))], ncol = d))
    lc <- lw - rowSums(stats::dnorm(x, log = TRUE))
    list(x = x, lc = lc, ref = which.max(lw))
  })
  n_t <- max(vapply(grids, \(g) nrow(g$x), integer(1)))
  if (all(dims == 1) && k_lat == n_unit) {
    # 每個單位一維（每人一個 theta）：不用逐單位的迴圈。元素順序就是單位順序
    ord <- order(elem_unit)
    h_d <- as.vector(Matrix::diag(hess))[ord]
    bad <- !(is.finite(h_d) & h_d > 0)
    l <- 1 / sqrt(abs(h_d))
    g1 <- grids[["1"]]
    u_mat <- matrix(0, k_lat, n_t)
    u_mat[ord, ] <- mode[ord] + outer(l, as.vector(g1$x))
    return(list(u_mat = u_mat, log_c = matrix(g1$lc, n_unit, n_t, byrow = TRUE), ref = rep(g1$ref, n_unit),
      log_det = log(l), n_t = n_t, n_fallback = sum(bad)))
  }
  u_mat <- matrix(mode, k_lat, n_t)
  log_c <- matrix(-Inf, n_unit, n_t)
  ref <- integer(n_unit)
  log_det <- numeric(n_unit)
  n_fallback <- 0
  elems <- split(seq_len(k_lat), factor(elem_unit, levels = seq_len(n_unit)))
  for (b in seq_len(n_unit)) {
    g <- grids[[as.character(dims[b])]]
    n_b <- nrow(g$x)
    log_c[b, seq_len(n_b)] <- g$lc
    ref[b] <- g$ref
    e <- elems[[b]]
    if (length(e) == 0) next
    uc <- unit_chol(as.matrix(hess[e, e]))
    n_fallback <- n_fallback + uc$fallback
    log_det[b] <- sum(log(diag(uc$l)))
    u_mat[e, seq_len(n_b)] <- mode[e] + uc$l %*% t(g$x)
  }
  list(u_mat = u_mat, log_c = log_c, ref = ref, log_det = log_det, n_t = n_t, n_fallback = n_fallback)
}

# 退回對角尺度的單位數：提醒一次
note_fallback <- function(n, caller) {
  if (n > 0) {
    message(sprintf(paste0("%s: in %d unit%s the posterior curvature of the latent variables was not positive ",
      "definite, so the quadrature grid used a diagonal scale (within-unit correlations dropped)"), caller, n,
      if (n > 1) "s" else ""))
  }
  invisible()
}

# 固定格點可以有幾千點（曲線很陡時，peaks.R）：一段一段錄，記憶體才不會隨點數成長
# f(k)：一段點 k 的結果。磁帶不在 R 的記憶體裡，R 不會自己回收，所以每段之後收一次
by_chunks <- function(n_t, f, size = 200) {
  if (n_t <= size) return(list(f(seq_len(n_t))))
  lapply(split(seq_len(n_t), (seq_len(n_t) - 1) %/% (size / 2)), \(k) {
    out <- f(k)
    gc(FALSE)
    out
  })
}

# 每個格點的逐單位對數概似 → 單位的邊際對數概似與格點上的後驗權重。
# vals：已算好的逐單位對數概似（(單位數 + 1) × 點，見 unit_ll_tape()），否則在這裡錄磁帶算
unit_post <- function(g, par, vals = NULL) {
  n_unit <- g$n_unit
  if (is.null(vals)) {
    # 只要數值：錄一次「潛在值 → 逐單位的值」，逐點代入
    tape <- RTMB::MakeTape(function(u) g$f_unit(g$build_pars(par, u)), g$u_mat[, 1])
    vals <- vapply(seq_len(g$n_t), \(t) tape(g$u_mat[, t]), numeric(n_unit + 1))
  }
  ll_grid <- matrix(vals, n_unit + 1, g$n_t)
  a <- g$log_c + ll_grid[seq_len(n_unit), , drop = FALSE]
  a_ref <- if (isTRUE(g$wide)) row_max(a) else a[cbind(seq_len(n_unit), g$ref)]
  log_sum <- log(rowSums(exp(a - a_ref)))
  list(loglik = g$log_det + a_ref + log_sum, post = exp(a - a_ref - log_sum), a_ref = a_ref,
    loglik_other = ll_grid[n_unit + 1, 1])
}

# 同 unit_post() 的逐單位對數概似，但格點上的潛在值也是磁帶的輸入：輸入 c(par, u_mat)。
# 格點的形狀（單位、點數）只看資料，所以錄一次可以在很多外層值重用（jaba_latent()）
unit_ll_tape <- function(g, par) {
  n_par <- length(par)
  RTMB::MakeTape(function(z) {
    th <- z[seq_len(n_par)]
    u_all <- z[-seq_len(n_par)]
    k_lat <- nrow(g$u_mat)
    out <- lapply(seq_len(g$n_t), \(t) g$f_unit(g$build_pars(th, u_all[(t - 1) * k_lat + seq_len(k_lat)])))
    do.call(c, out)
  }, c(par, as.vector(g$u_mat)))
}

# score：∂/∂θ log Σ_t c_t p(y, u_t | θ) = Σ_t π_t ∂/∂θ log p(y, u_t | θ)，π 固定在 par。
# 回傳 (單位數 + 1) × 外層參數，最後一列是不屬於任何單位的部分
unit_scores <- function(g, par, post) {
  w_all <- rbind(post, c(1, rep(0, g$n_t - 1)))
  Reduce(`+`, by_chunks(g$n_t, \(k) wide_jacobian(function(th) {
    acc <- 0
    for (t in k) acc <- acc + w_all[, t] * g$f_unit(g$build_pars(th, g$u_mat[, t]))
    acc
  }, par)))
}

# f: R^p -> R^m 在 par 的 Jacobian（m × p）。磁帶的 $jacobian() 每個輸出做一次反向掃描、每次掃整條磁帶，
# 逐單位的輸出（m = 單位數）時成本隨單位數平方成長。m > p 時改用兩次反向：
#   G(v) = ∇_θ Σ_i v_i f_i(θ) = J' v 對 v 是線性的，所以 G 對 v 的 Jacobian 就是 J'，只要 p 次掃描
#   （G 的磁帶約為 f 的 3 倍）。2PL 1000 人：score 12.7 秒 → 1.6 秒，差 1e-15
# 更快的是稀疏 Jacobian（sparse = TRUE，預設）：逐單位的輸出 f_i 只讀單位 i 的資料，TMBad 的 jacfun(sparse = TRUE)
# 對每個輸出只掃它的相依子圖，總成本約為一條 f 的磁帶加上相依分析，和外層參數個數 p 無關。
# MNLFA 1000 人 × 60 參數：score 4.27 秒 → 1.26 秒，差 7e-16（#56，2026-12-07）。
# 輸出共用一大段計算時（每個單位都讀同一個大矩陣的分解），共用的部分每個輸出掃一次，可能反而慢；
# 稀疏版失敗時退回兩次反向
# f 可以是 R 函數或磁帶（MakeTape 的結果可以在另一個 MakeTape 裡呼叫）
wide_jacobian <- function(f, par, n_out = NULL, sparse = TRUE) {
  par0 <- as.numeric(par)
  n_par <- length(par0)
  if (is.null(n_out)) n_out <- length(f(par0))
  if (n_out <= n_par) return(RTMB::MakeTape(function(th) f(th), par0)$jacobian(par0))
  if (sparse) {
    jac <- tryCatch({
      jf <- RTMB::MakeTape(function(th) f(th), par0)$jacfun(sparse = TRUE)
      as.matrix(jf(par0))
    }, error = function(e) NULL)
    if (!is.null(jac) && identical(dim(jac), c(as.integer(n_out), n_par))) return(unname(jac))
  }
  # 輸入順序 (v, θ)：AD 向量放前面（c(數值, AD) 不行，c(AD, 數值) 可以）
  tape_v <- RTMB::MakeTape(function(z) sum(z[seq_len(n_out)] * f(z[n_out + seq_len(n_par)])), c(rep(0, n_out), par0))
  grad_v <- tape_v$jacfun()
  tape_t <- RTMB::MakeTape(function(v) grad_v(c(v, par0))[n_out + seq_len(n_par)], rep(0, n_out))
  t(tape_t$jacobian(rep(0, n_out)))
}

# 加權的負對數擬概似：-Σ_b w_b log ∫ p(y_b, u | θ) du - (不屬於任何單位的部分)。
# 格點固定在建 g 時的中心；a_ref（每個單位在中心點那一項的值）只是避免 exp 溢位的常數
weighted_tape <- function(g, par, w) {
  n_unit <- g$n_unit
  a_ref <- unit_post(g, par)$a_ref
  inc <- is.finite(g$log_c)
  lc0 <- ifelse(inc, g$log_c, 0)
  RTMB::MakeTape(function(th) {
    s <- 0
    other <- 0
    for (t in seq_len(g$n_t)) {
      ll_t <- g$f_unit(g$build_pars(th, g$u_mat[, t]))
      s <- s + inc[, t] * exp(lc0[, t] + ll_t[seq_len(n_unit)] - a_ref)
      if (t == 1) other <- ll_t[n_unit + 1]
    }
    -(sum(w * (g$log_det + a_ref + log(s))) + other)
  }, par)
}

# jaba_ml(weights = ) 的估計：每輪在目前的估計值放格點（中心與尺度固定），對加權擬概似做 nlminb，
# 再換中心，直到擬概似不再改變。標準誤用三明治：H^{-1} (Σ_b w_b^2 s_b s_b') H^{-1}，
# H 是加權擬概似的 Hessian（固定格點下的 AD），s_b 是單位 b 的 score
weighted_ml <- function(model, weights, start = NULL, control = list(), q = NULL, max_rounds = 10, tol = 1e-6) {
  t0 <- proc.time()[["elapsed"]]
  if (is.null(model$ir)) stop("jaba_ml: `weights` needs a model built from jaba_model() code", call. = FALSE)
  if (!is.null(model$laplace_obj)) model$obj <- model$laplace_obj
  if (is.null(q)) q <- if (is.null(model$sr_adaptive)) 7 else model$sr_adaptive
  if (q < 2) {
    stop(paste0("jaba_ml: `weights` need at least 2 quadrature points per dimension (quadrature(points = )); with one point ",
      "and centers fixed within a round the estimate is not the Laplace MLE"), call. = FALSE)
  }
  par <- if (is.null(start)) model$obj$par else start
  names(par) <- names(model$obj$par)
  # 學生巢套在學校、學校的乘積格點太大時：巢狀求積（nested.R，doc2 E63）。單位是學校
  ns <- use_nested(model, q, 2000)
  make_grid <- function(par) {
    if (is.null(ns)) return(unit_grid(model, par, q, 2000, "jaba_ml"))
    g <- nested_grid(model, par, q, ns)
    g$n_unit <- g$n_top
    g$ul <- ns$ul_top
    g
  }
  make_tape <- function(g, par, w) if (is.null(ns)) weighted_tape(g, par, w) else nested_weighted_tape(g, par, w)
  prev <- Inf
  path <- numeric()
  for (r in seq_len(max_rounds)) {
    g <- make_grid(par)
    if (r == 1) weights <- check_unit_weights(weights, g)
    tp <- make_tape(g, par, weights)
    fn <- function(x) as.numeric(tp(x))
    gr <- function(x) as.numeric(tp$jacobian(x))
    opt <- outer_nlminb(par, fn, gr, model$lower, model$upper, control, refine = FALSE)
    if (!is.finite(opt$objective)) {
      stop("jaba_ml: the weighted objective is not finite at the end of round ", r, "; try other `inits`",
        call. = FALSE)
    }
    par <- stats::setNames(opt$par, names(model$obj$par))
    path[paste0("round", r)] <- -opt$objective
    if (abs(opt$objective - prev) < max(tol, 1e-9 * abs(opt$objective))) break
    prev <- opt$objective
    if (r == max_rounds) {
      warning(sprintf(paste0("jaba_ml: the quadrature centers did not settle in %d rounds (the weighted -logLik ",
        "changed by %.3g in the last round); use more points (quadrature(points = ))"), max_rounds,
        abs(diff(utils::tail(path, 2)))), call. = FALSE)
    }
  }
  # 最後一輪：中心放在估計值，在這組格點上再最佳化一次，擬概似、梯度、Hessian 與 score 都用同一組格點
  # （換了格點而不重新最佳化，梯度就不是 0）
  g <- make_grid(par)
  tp <- make_tape(g, par, weights)
  fn <- function(x) as.numeric(tp(x))
  gr <- function(x) as.numeric(tp$jacobian(x))
  opt_f <- tryCatch(outer_nlminb(par, fn, gr, model$lower, model$upper, control), error = function(e) NULL)
  if (!is.null(opt_f) && is.finite(opt_f$objective) && opt_f$objective <= fn(par)) {
    opt_f$convergence <- if (opt$convergence != 0 && opt_f$convergence == 0) 0L else opt$convergence
    opt <- opt_f
    par <- stats::setNames(opt$par, names(model$obj$par))
  }
  note_fallback(g$n_fallback, "jaba_ml")
  nll <- as.numeric(tp(par))
  h <- tp$jacfun()$jacobian(par)
  h <- (h + t(h)) / 2
  if (is.null(ns)) {
    pt <- unit_post(g, par)
    sc <- unit_scores(g, par, pt$post)[seq_len(g$n_unit), , drop = FALSE]
    # 不屬於任何單位的資料（權重 1）：沒有逐單位的 score，用它自己的資訊矩陣（模式正確時 = score 的外積）
    other_tape <- RTMB::MakeTape(function(th) -g$f_unit(g$build_pars(th, g$u_mat[, 1]))[g$n_unit + 1], par)
  } else {
    nt <- nested_tape(g, par)
    sc <- wide_jacobian(nt$tape, par)[seq_len(g$n_unit), , drop = FALSE]
    other_tape <- nested_weighted_tape(g, par, numeric(g$n_unit))
  }
  h_other <- other_tape$jacfun()$jacobian(par)
  meat <- crossprod(sc * weights) + (h_other + t(h_other)) / 2
  # 停在界限上的參數：當成固定在估計值，其餘參數照常算（和未加權的 summary() 相同）
  n_par <- length(par)
  at_b <- which(at_bound(par, model$lower, model$upper))
  keep <- setdiff(seq_len(n_par), at_b)
  h_inv <- matrix(NA_real_, n_par, n_par)
  cov <- matrix(NA_real_, n_par, n_par)
  if (length(keep) > 0) {
    hk_inv <- tryCatch(solve(h[keep, keep, drop = FALSE]), error = function(e) NULL)
    if (!is.null(hk_inv)) {
      h_inv[keep, keep] <- hk_inv
      cov[keep, keep] <- hk_inv %*% meat[keep, keep, drop = FALSE] %*% hk_inv
    }
  }
  opt$objective <- nll
  opt$par <- par
  new_fit(model, opt, proc.time()[["elapsed"]] - t0, gr = gr,
    extra = list(refine_convergence = opt$refine_convergence, n_nan_eval = opt$n_nan_eval, weights = weights,
      cov = cov, cov_model = h_inv, weighted_path = path, q = q))
}

check_unit_weights <- function(w, g) {
  n_unit <- g$n_unit
  if (is.numeric(w) && !is.null(dim(w)) && sum(dim(w) > 1) <= 1) w <- as.vector(w)
  if (!is.numeric(w) || !is.null(dim(w)) || length(w) != n_unit || any(!is.finite(w)) || any(w < 0)) {
    shown <- utils::head(unit_table(g$ul)$nodes, 3)
    stop(sprintf(paste0("jaba_ml: `weights` must be %d non-negative numbers, one per unit (the smallest groups of ",
      "latent variables that the data connect), in this order: %s, ..."), n_unit,
      paste(sprintf("(%s)", shown), collapse = ", ")), call. = FALSE)
  }
  if (all(w == 0)) stop("jaba_ml: all `weights` are 0; at least one unit needs a positive weight", call. = FALSE)
  as.numeric(w)
}

#' Individual parameter contribution regression
#'
#' Regresses the individual parameter contributions of [jaba_casewise()] on
#' unit-level covariates, one linear model per outer parameter (Arnold,
#' Oberski, Brandmaier & Voelkle, 2020). A covariate effect on a parameter's
#' contributions indicates that the parameter differs with the covariate.
#'
#' @param fit A `jaba_fit` from [jaba_ml()].
#' @param covariates A data frame with one row per unit, in the order of
#'   `jaba_casewise(fit)$units`.
#' @param parameters Which outer parameters (labels or positions); default all.
#' @param casewise Optional result of [jaba_casewise()], to avoid recomputing.
#' @param ... Passed to [jaba_casewise()].
#' @return A data frame with one row per parameter and term: estimate, SE,
#'   t statistic and p-value (ordinary least squares).
#' @export
jaba_ipcr <- function(fit, covariates, parameters = NULL, casewise = NULL, ...) {
  if (is.null(casewise)) casewise <- jaba_casewise(fit, ...)
  ipc <- casewise$ipc
  covariates <- as.data.frame(covariates)
  if (nrow(covariates) != nrow(ipc)) {
    stop(sprintf("jaba_ipcr: `covariates` has %d rows, the model has %d units", nrow(covariates), nrow(ipc)),
      call. = FALSE)
  }
  if (is.null(parameters)) parameters <- colnames(ipc)
  if (is.numeric(parameters)) parameters <- colnames(ipc)[parameters]
  out <- lapply(parameters, \(p) {
    d <- covariates
    d$.ipc <- ipc[, p]
    co <- summary(stats::lm(.ipc ~ ., data = d))$coefficients
    data.frame(parameter = p, term = rownames(co), estimate = co[, 1], se = co[, 2], statistic = co[, 3],
      p_value = co[, 4], row.names = NULL)
  })
  do.call(rbind, out)
}

# Gauss–Hermite 法則（機率論版，對標準常態）：Golub–Welsch
gh_rule <- function(q) {
  if (q == 1) return(list(nodes = 0, weights = 1))
  off <- sqrt(seq_len(q - 1))
  jm <- matrix(0, q, q)
  jm[cbind(seq_len(q - 1), 2:q)] <- off
  jm[cbind(2:q, seq_len(q - 1))] <- off
  e <- base::eigen(jm, symmetric = TRUE)
  ord <- order(e$values)
  list(nodes = e$values[ord], weights = e$vectors[1, ord]^2)
}

# 7 次完全對稱求積規則，權重函數 N(0, I_d)，d = 3–6（doc2 E61、E62；doc1 §3.6）。
# 軌道 {0}、{±r e_i}、{±s e_i ± s e_j}、{(±t, ..., ±t)}，共 2^d + 2d² + 1 點（d = 3／4／5／6：27／49／83／137），
# 這是 Stroud (1971) E_n^{r²} 7-1 的軌道結構。和乘積 q = 4 一樣對 7 次多項式精確，所以在 Bilodeau et al. 的
# 速率類 r = 2，但點數少很多（乘積 q = 4：64／256／1,024／4,096）。
# 半徑與權重由動差方程解出（R = r²、S = s²、T = t²，W1 = 2 w1，W3 = 2^d w3）：
#   x1²x2²x3²：W3 T³ = 1；x1⁴x2²：4 w2 S³ = 2；x1²x2²：4 w2 S² + W3 T² = 1，所以 S = 2T / (T − 1)；
#   x1²、x1⁴、x1⁶：W1 R^k + 4(d − 1) w2 S^k + W3 T^k = 1、3、15，消去 W1、R 後剩 T 的一條方程。
# 每個 d 有兩個根，取 T 最小的那個（最大半徑較小；d = 3 時 4.4 對 7.1）。d = 3–6 時所有權重為正；
# d = 7 中心權重為負，d ≥ 8 沒有解（W1 R³ = 16 − 2d ≤ 0），所以只用到 d = 6。
# 回傳 x（點 × d）與 w（和為 1）；單項式精確度見 tests/testthat/test-l3-quadrature-rules.R
stroud7_rule <- function(d) {
  if (!d %in% 3:6) stop("stroud7_rule: d must be 3 to 6", call. = FALSE)
  parts <- function(tt) {
    c(1 - (d - 1) * (tt - 1)^2 / (2 * tt^2) - 1 / tt^2, 3 - (d - 1) * (tt - 1) / tt - 1 / tt, 16 - 2 * d)
  }
  f <- function(tt) {
    p <- parts(tt)
    p[2]^2 - p[1] * p[3]
  }
  grid <- seq(1.0001, 50, length.out = 5000)
  fv <- vapply(grid, f, numeric(1))
  i <- which(diff(sign(fv)) != 0)[1]
  tt <- stats::uniroot(f, grid[c(i, i + 1)], tol = 1e-15)$root
  p <- parts(tt)
  rr <- p[3] / p[2]
  ss <- 2 * tt / (tt - 1)
  w1 <- p[1] / rr / 2
  w2 <- 1 / (2 * ss^3)
  w3 <- 1 / tt^3 / 2^d
  w0 <- 1 - 2 * d * w1 - 2 * d * (d - 1) * w2 - 2^d * w3
  ax <- do.call(rbind, lapply(seq_len(d), \(i) {
    e <- matrix(0, 2, d)
    e[, i] <- c(-1, 1) * sqrt(rr)
    e
  }))
  pr <- do.call(rbind, lapply(utils::combn(d, 2, simplify = FALSE), \(ij) {
    e <- matrix(0, 4, d)
    e[, ij] <- as.matrix(expand.grid(c(-1, 1), c(-1, 1))) * sqrt(ss)
    e
  }))
  cube <- as.matrix(expand.grid(rep(list(c(-1, 1)), d))) * sqrt(tt)
  x <- rbind(numeric(d), ax, pr, unname(cube))
  w <- c(w0, rep(w1, nrow(ax)), rep(w2, nrow(pr)), rep(w3, nrow(cube)))
  list(x = unname(x), w = w)
}

# sr 變數連成的單位中最大的維度（ad_hessian() 用）；算不出來時 NA
sr_max_unit_dim <- function(ir, sr, idx) {
  tryCatch({
    ul <- unit_labels(ir, sr, character(), idx)
    max(tabulate(ul$elem_unit, ul$n_unit))
  }, error = function(e) NA_integer_)
}

# 一個 d 維單位的格點數
rule_points <- function(d, q) {
  if (identical(inner_rule(), "stroud7") && d %in% 3:6) 2^d + 2 * d^2 + 1 else q^d
}

# 內層多維單位的規則：options(jaba.rtmb.inner_rule = "product"（預設，每維 q 點的乘積）或 "stroud7"
# （3–6 維的單位改用 7 次球面規則，q 只用在其他維度）)
inner_rule <- function() {
  opt <- getOption("jaba.rtmb.inner_rule", "product")
  if (!is.character(opt) || length(opt) != 1 || !opt %in% c("product", "stroud7")) {
    warning("jaba.rtmb: options(jaba.rtmb.inner_rule) must be \"product\" or \"stroud7\"; using \"product\"", call. = FALSE)
    opt <- "product"
  }
  opt
}

# 單位標記：潛在節點經由確定性節點與資料連起來的群組（union-find）。
# 從潛在節點沿邊往下傳；資料或外層參數這類隨機節點不往下傳（它們的值是常數）
unit_labels <- function(ir, latent, marginalize = character(), idx = NULL) {
  jaba.ir::ir_unit_labels(ir, latent, marginalize, idx)
}

# 由外層參數 th（可以是 AD）與潛在值 u 組出目標函數的參數清單；有 map 時照因子水準展開
casewise_par_builder <- function(fit, latent) {
  obj <- fit$model$obj
  base <- eng_par_list(obj, fit$par)
  map <- eng_map(obj)
  par_names <- names(fit$par)
  lat_len <- vapply(latent, \(v) length(base[[v]]), integer(1))
  lat_off <- cumsum(c(0, lat_len))
  fixed_vars <- setdiff(names(base), latent)
  function(th, u) {
    "[<-" <- RTMB::ADoverload("[<-")
    pl <- base
    for (v in fixed_vars) {
      th_v <- th[par_names == v]
      fm <- map[[v]]
      if (is.null(fm)) {
        pl[[v]] <- th_v
      } else {
        val <- RTMB::AD(base[[v]])
        sel <- !is.na(fm)
        if (any(sel)) val[sel] <- th_v[as.integer(factor(fm[sel]))]
        pl[[v]] <- val
      }
    }
    for (j in seq_along(latent)) pl[[latent[j]]] <- u[lat_off[j] + seq_len(lat_len[j])]
    pl
  }
}

# sr 的單位結構：只看資料，和外層值無關，所以 adaptive_ml() 算一次存在 model$sr_units，每輪重用
# （2PL 3000 人每次重算約 0.4 秒，是每輪重錄磁帶時間的四分之一）。
# 單位內的元素依資料筆數排序：L 是下三角，單位內排第 k 的元素用到 x_1..x_k，所以每筆資料的格點維度由它
# 用到的元素中排最後的決定。資料多的變數排前面（例如 z1 進 8 題、z2 只進 2 題：z1 在前時 6 題只需 1 維格點）。
# 排反了 SR 的磁帶會大好幾倍（d07 三層類別 CFA 第 2 輪超過 20 GB，std::bad_alloc）
sr_unit_info <- function(model) {
  if (!is.null(model$sr_units)) return(model$sr_units)
  ul <- unit_labels(model$ir, model$layers$sr, character(), model$idx)
  elem_dep <- elem_data_counts(model$ir, ul)
  units <- lapply(split(seq_along(ul$elem_unit), ul$elem_unit), \(e) e[order(-elem_dep[e])])
  list(ul = ul, elem_dep = elem_dep, units = units, one_dim = all(lengths(units) == 1))
}

# 每個單位的尺度 L（L L' = H^{-1}）的非零元素：i、j 是 sr 元素的位置，d 標示對角。
# 每個單位一維時不跑逐單位的迴圈（1 / sqrt(h)，H 不正定時取絕對值並計數，和 unit_chol() 相同）
unit_scale <- function(h_sr, info) {
  if (info$one_dim) {
    e <- unlist(info$units, use.names = FALSE)
    h_d <- as.vector(Matrix::diag(h_sr))[e]
    bad <- !(is.finite(h_d) & h_d > 0)
    trip <- data.frame(i = e, j = e, x = 1 / sqrt(abs(h_d)), d = TRUE)
    return(list(trip = trip, n_fallback = sum(bad)))
  }
  n_fallback <- 0
  parts <- lapply(info$units, \(e) {
    uc <- unit_chol(as.matrix(h_sr[e, e]))
    l_b <- uc$l
    nz <- which(lower.tri(l_b, diag = TRUE), arr.ind = TRUE)
    n_fallback <<- n_fallback + uc$fallback
    cbind(e[nz[, 1]], e[nz[, 2]], l_b[nz], nz[, 1] == nz[, 2])
  })
  m <- do.call(rbind, parts)
  list(trip = data.frame(i = m[, 1], j = m[, 2], x = m[, 3], d = m[, 4] == 1), n_fallback = n_fallback)
}

# 適應性 Gauss–Hermite 的目標函數：sr 變數寫成 u = 眾數 + L x，x 在 q 點 GH 格點上用 TMB 的 SR 加總。
# 眾數與 L（每個單位後驗共變異的 Cholesky）在外層參數 par 下由 Laplace 目標函數 model$obj 取得，
# 這一輪內固定（gllamm 的做法）。random 變數仍用 Laplace
adaptive_obj <- function(model, par, q) {
  lap <- model$obj
  lay <- model$layers
  sr <- lay$sr
  lap$fn(par)
  lp <- eng_last_par(lap)
  rnd <- eng_random_index(lap)
  hess <- eng_inner_hessian(lap, lp)
  start <- eng_par_list(lap, par)
  k_sr <- sum(lengths(start[sr]))
  # 隨機效果在 last.par 裡依參數清單的順序排（不一定是 random 在前、sr 在後）：照名稱取 sr 的位置，依 sr 的順序
  rnd_names <- names(lp)[rnd]
  pos <- unlist(lapply(sr, \(v) which(rnd_names == v)))
  mode <- lp[rnd][pos]
  h_sr <- hess[pos, pos]
  # 結構化 Laplace（R/louis.R）：control$laplace_engine 與 louis_max_block，見 louis_dispatch()
  lo <- louis_dispatch(model, par, q, lap, lp, hess, start, pos, mode)
  if (!is.null(lo)) return(lo)
  if (identical(model$quad_tape, "atomic")) {
    return(adaptive_obj_atomic(model, par, q, lap, lp, hess, start, pos, mode))
  }
  if (identical(model$quad_tape, "lse")) {
    return(adaptive_obj_atomic(model, par, q, lap, lp, hess, start, pos, mode, inline = TRUE))
  }
  sc <- unit_scale(h_sr, sr_unit_info(model))
  trip <- sc$trip
  n_fallback <- sc$n_fallback
  l_mat <- Matrix::sparseMatrix(i = trip$i, j = trip$j, x = trip$x, dims = c(k_sr, k_sr))
  log_det <- sum(log(trip$x[trip$d]))
  sr_len <- lengths(start[sr])
  sr_off <- cumsum(c(0, sr_len))
  f <- model$f
  f_agq <- function(pars) {
    x_all <- do.call(c, unname(pars[sr]))
    u <- mode + as.vector(l_mat %*% x_all)
    for (j in seq_along(sr)) pars[[sr[j]]] <- u[sr_off[j] + seq_len(sr_len[j])]
    f(pars) - log_det
  }
  gh <- gh_rule(q)
  srq <- structure(list(x = gh$nodes, w = gh$weights / stats::dnorm(gh$nodes), method = "marginal_sr"),
    class = "SR")
  for (v in sr) start[[v]][] <- 0
  obj <- RTMB::MakeADFun(f_agq, start, random = c(lay$random, sr),
    integrate = eng_sr_integrate(stats::setNames(rep(list(srq), length(sr)), sr), lengths(start[sr])),
    map = eng_map(lap), silent = TRUE)
  obj$n_fallback <- n_fallback
  obj$jaba_sr_dim <- max(lengths(sr_unit_info(model)$units))
  obj$jaba_laplace <- length(lay$random) > 0
  obj
}

# 固定格點的目標函數：sr 變數直接放在格點 grid 上（不置中、不縮放），同建模時的 sr_grid（TMB::SR）
# grid：一個向量（所有 sr 變數共用）或以變數命名的清單
fixed_grid_obj <- function(model, par, grid = seq(-7, 7, 0.2)) {
  lap <- model$obj
  lay <- model$layers
  sr <- lay$sr
  start <- eng_par_list(lap, par)
  for (v in sr) start[[v]][] <- 0
  obj <- RTMB::MakeADFun(model$f, start, random = c(lay$random, sr),
    integrate = eng_sr_integrate(lapply(stats::setNames(sr, sr), \(v) TMB::SR(sr_grid_of(grid, v))), lengths(start[sr])),
    map = eng_map(lap), silent = TRUE)
  obj$jaba_sr_dim <- max(lengths(sr_unit_info(model)$units))
  obj$jaba_grid_evals <- sum(model$ir$row_obs) * max(lengths(if (is.list(grid)) grid else list(grid)))
  obj
}

# 適應性求積的中心發散時（adaptive_ml()）：找出一直在動的參數，單位 1–2 維時用固定格點估一次，
# 兩個估計值都用 2q 點、各自置中的適應性求積重算 -logLik，取較好的。回傳固定格點的配適，或 NULL（保留原結果）。
# 都會發警告
grid_fallback <- function(model, base, fit, start0, par_path, ll_path, control) {
  q <- model$sr_adaptive
  labels <- outer_labels(model)
  n_r <- length(par_path)
  moved <- abs(par_path[[n_r]] - start0)
  moving <- labels[order(-moved)][seq_len(sum(moved > 3))]
  moving_txt <- if (length(moving) > 0) {
    sprintf("%s moved by more than 3 from the starting values (", paste(utils::head(moving, 5), collapse = ", "))
  } else {
    "no parameter moved by more than 3 from the starting values ("
  }
  head_txt <- sprintf(paste0("jaba_ml: the quadrature centers did not settle in %d rounds, and -logLik grew from %.4f ",
    "(round %d) to %.4f; %sestimation scale), as when an estimate runs to infinity (for example the slope of an ",
    "item that splits the persons almost perfectly, a Heywood case). "), length(ll_path), -max(ll_path[-1]),
    which.max(ll_path[-1]) + 1, -utils::tail(ll_path, 1), moving_txt)
  advice <- "Priors (method = \"map\" or \"bayes\") or an upper bound (jaba(upper = )) keep such estimates finite."
  ul <- model$sr_units$ul
  dim_u <- max(tabulate(ul$elem_unit))
  if (dim_u > 2 || 70^dim_u * ul$n_unit > 4e6) {
    warning(head_txt, "A fixed-grid check is too large for these units; keeping the last round. ", advice, call. = FALSE)
    return(NULL)
  }
  m_g <- base
  m_g$obj <- tryCatch(fixed_grid_obj(model, fit$par), error = function(e) NULL)
  fit_g <- if (is.null(m_g$obj)) NULL else tryCatch(suppressWarnings(jaba_ml(m_g, start = start0, control = control)),
    error = function(e) NULL)
  ev <- function(p) tryCatch(as.numeric(adaptive_obj(model, p, 2 * q)$fn(p)), error = function(e) NA_real_)
  nll_a <- ev(fit$par)
  nll_g <- if (is.null(fit_g)) NA_real_ else ev(fit_g$par)
  if (!is.finite(nll_g) || (is.finite(nll_a) && nll_a <= nll_g)) {
    warning(head_txt, sprintf(paste0("A fixed-grid fit was not better (-logLik %.4f against %.4f, both with %d points ",
      "centered at each estimate); keeping the last round. "), nll_g, nll_a, 2 * q), advice, call. = FALSE)
    return(NULL)
  }
  warning(head_txt, sprintf(paste0("A fixed grid (`grid()`, nodes -7 to 7 by 0.2) fits better: -logLik %.4f against ",
    "%.4f (both with %d points centered at each estimate); returning the fixed-grid fit. "), nll_g, nll_a, 2 * q),
    advice, call. = FALSE)
  fit_g$model$sr_adaptive <- NULL
  fit_g$model$skip_grid_check <- NULL
  fit_g$model$laplace_obj <- model$obj
  fit_g$model$sr_units <- model$sr_units
  fit_g$grid_fallback <- c(nll_adaptive = nll_a, nll_grid = nll_g, q_check = 2 * q)
  fit_g$adaptive_path <- ll_path
  fit_g$rounds_settled <- FALSE
  fit_g
}

# 適應性求積的磁帶有多大（粗估）：資料節點在格點上的計算次數。
# L 是下三角，單位內依資料筆數排序後，只依賴排第 k 個元素的資料要在 q^k 個點上計算；
# 這裡假設 L 是滿的（第 2 輪以後通常如此），所以是上界。資料筆數逐元素算（缺失的作答不算）
quad_memory_evals <- function(model, q) {
  info <- sr_unit_info(model)
  ul <- info$ul
  elem_dep <- info$elem_dep
  per_unit <- vapply(split(elem_dep, ul$elem_unit), \(d) {
    d <- sort(d, decreasing = TRUE)
    sum(d * q^seq_along(d))
  }, numeric(1))
  sum(per_unit)
}

# 每個潛在元素（純量節點名稱）直接影響的資料節點數。NA 的作答不是資料，不算
elem_data_counts <- function(ir, ul) {
  vapply(ul$elem_gid, \(g) {
    if (is.na(g)) return(0)
    sum(ir$row_obs[ir_dependents(ir, g)])
  }, numeric(1), USE.NAMES = FALSE)
}

# 估計前先粗估求積要多少記憶體，超過可用記憶體的一半就警告（TMB 記憶體不夠時不報錯，只回 NaN）。
# 每次格點計算的位元組數是實測的：沒有 Laplace 層時約 1.3 KB（二維 dordlogit），每多一個 Laplace 變數
# 約加 7 到 10 KB（外面那層 Laplace 要對隨機效果錄 Hessian），取 9 KB。d07（3 個 Laplace 變數，10 點）估 7.6 GB，實測 8 GB
quad_memory_estimate <- function(model, q) {
  evals <- tryCatch(quad_memory_evals(model, q), error = function(e) NA_real_)
  per_eval <- 1500 + 9000 * length(model$layers$random)
  avail <- available_memory_gb()
  list(gb = evals * per_eval / 2^30, per_eval = per_eval, avail = avail, limit = memory_limit_gb(avail))
}

quad_memory_check <- function(model, q, est = quad_memory_estimate(model, q)) {
  gb <- est$gb
  if (!is.finite(gb)) return(NA_real_)
  per_eval <- est$per_eval
  avail <- est$avail
  limit <- est$limit
  if (gb > limit) {
    q_ok <- q
    while (q_ok > 2 && tryCatch(quad_memory_evals(model, q_ok - 1), error = function(e) Inf) * per_eval / 2^30 > limit) {
      q_ok <- q_ok - 1
    }
    q_ok <- max(2, q_ok - 1)
    fewer <- if (q_ok < q) sprintf("use fewer points (quadrature(points = %d)), or ", q_ok) else ""
    warning(sprintf(paste0("jaba_ml: the quadrature (%d points per dimension) may need about %s GB (a rough ",
      "estimate)%s. If TMB prints std::bad_alloc or the objective becomes NaN, memory ran out: %sintegrate some ",
      "variables with |> laplace()."), q, format(signif(gb, 2)),
      if (is.finite(avail)) sprintf(", and %s GB is available", format(signif(avail, 3))) else "", fewer),
      call. = FALSE)
  }
  gb
}

# 可用記憶體（GB）：MemAvailable、ulimit -v 與 cgroup 的上限（容器裡 /proc/meminfo 報的是主機的）取最小；
# 讀不到時 Inf。記憶體檢查（固定格點的 sr 與適應性求積）共用
available_memory_gb <- function() {
  if (.Platform$OS.type != "unix") return(Inf)
  mem <- tryCatch({
    x <- readLines("/proc/meminfo", warn = FALSE)
    as.numeric(gsub("[^0-9]", "", x[grepl("^MemAvailable", x)])) / 2^20
  }, error = function(e) NA_real_, warning = function(w) NA_real_)
  ul <- tryCatch(suppressWarnings(as.numeric(system("ulimit -v", intern = TRUE))) / 2^20,
    error = function(e) NA_real_, warning = function(w) NA_real_)
  cg <- tryCatch({
    f <- c("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")
    f <- f[file.exists(f)]
    if (length(f) == 0) NA_real_ else suppressWarnings(as.numeric(readLines(f[1], warn = FALSE)[1])) / 2^30
  }, error = function(e) NA_real_)
  vals <- c(mem, ul, cg)
  vals <- vals[is.finite(vals) & vals > 0]
  if (length(vals) == 0) Inf else min(vals)
}

# 警告的門檻：可用記憶體的一半，讀不到時 8 GB
memory_limit_gb <- function(avail = available_memory_gb()) {
  if (is.finite(avail)) 0.5 * avail else 8
}

# 適應性求積的 atomic 版：把「整個模式在一個格點上的逐單位對數概似」錄成一個 atomic（只錄一次），
# 每個格點呼叫一次。磁帶裡只有一份模式加上每個格點的輸入輸出，不再是 q^d 份展開的運算，
# 記憶體因此和點數幾乎無關（代價：每筆資料在單位的完整 q^d 格點上計算，沒有依資料排序省下的部分）。
# sr 值在每一輪固定（中心 + L x_t 是常數），所以 sr 不再是參數；random 仍用 Laplace。
# TMB 把 atomic 當成稠密的：有 random（Laplace）時太慢，只在沒有 Laplace 層時使用（atomic_ok()）
# inline = TRUE（"lse"）：同一個格點與權重，但每個節點直接呼叫逐單位的函數，不包成 atomic。
# 有 Laplace 層時用：TMB 的 integrate = SR 疊在 Laplace 下面時，記憶體與時間爆增（TPPCM 題目參數 Laplace、
# 500 人 10 題：146 秒、10 GB）；把求積寫成明的 log-sum-exp、只把 random 交給 TMB 的 Laplace，
# 是同一個近似（2026-12-06 原型：3.3 秒、0.86 GB，-logLik 差 3e-3 來自格點不同）。
# atomic 則讓 TMB 把它當成稠密的，Laplace 每一步都要穿過整個模式（慢約 9–50 倍）
adaptive_obj_atomic <- function(model, par, q, lap, lp, hess, start, pos, mode, inline = FALSE) {
  lay <- model$layers
  sr <- lay$sr
  ul <- sr_unit_info(model)$ul
  n_unit <- ul$n_unit
  k_sr <- length(ul$elem_unit)
  uq <- unit_quadrature(mode, hess[pos, pos], ul$elem_unit, n_unit, q)
  u_mat <- uq$u_mat
  log_c <- uq$log_c
  ref <- uq$ref
  log_det <- uq$log_det
  n_t <- uq$n_t
  # atomic 的輸入：非 sr 參數（外層 + random，攤平成向量）接上 sr 的值
  nm_other <- setdiff(names(start), sr)
  len_other <- lengths(start[nm_other])
  off_other <- cumsum(c(0, len_other))
  sr_len <- lengths(start[sr])
  sr_off <- cumsum(c(0, sr_len))
  n_other <- sum(len_other)
  f_unit <- model$make_unit_f(ul$unit_gid, n_unit)
  unpack <- function(v) {
    "[<-" <- RTMB::ADoverload("[<-")
    pl <- start
    for (j in seq_along(nm_other)) {
      val <- RTMB::AD(start[[nm_other[j]]])
      val[] <- v[off_other[j] + seq_len(len_other[j])]
      pl[[nm_other[j]]] <- val
    }
    for (j in seq_along(sr)) {
      val <- RTMB::AD(start[[sr[j]]])
      val[] <- v[n_other + sr_off[j] + seq_len(sr_len[j])]
      pl[[sr[j]]] <- val
    }
    pl
  }
  # 目前的外層值與 random 的眾數
  cur <- eng_par_list(lap, par, lp)
  v_other <- unlist(lapply(nm_other, \(k) as.vector(cur[[k]])), use.names = FALSE)
  tape <- RTMB::MakeTape(function(v) f_unit(unpack(v)), c(v_other, u_mat[, 1]))
  # a_ref：目前值下每個單位在中心點那一項的值，只是避免 exp 溢位的常數
  ll_now <- vapply(seq_len(n_t), \(t) tape(c(v_other, u_mat[, t]))[seq_len(n_unit)], numeric(n_unit))
  a_now <- log_c + matrix(ll_now, n_unit, n_t)
  a_ref <- a_now[cbind(seq_len(n_unit), ref)]
  at <- if (inline) NULL else tape$atomic()
  inc <- is.finite(log_c)
  lc0 <- ifelse(inc, log_c, 0)
  # inline：sr 變數放上第 t 個節點的值（常數），其餘參數照原樣
  at_inline <- function(pars, u) {
    for (j in seq_along(sr)) pars[[sr[j]]] <- u[sr_off[j] + seq_len(sr_len[j])]
    f_unit(pars)
  }
  f_atomic <- function(pars) {
    v <- if (inline) NULL else do.call(c, lapply(nm_other, \(k) as.vector(pars[[k]])))
    acc <- 0
    other <- 0
    for (t in seq_len(n_t)) {
      ll_t <- if (inline) at_inline(pars, u_mat[, t]) else at(c(v, u_mat[, t]))
      acc <- acc + inc[, t] * exp(lc0[, t] + ll_t[seq_len(n_unit)] - a_ref)
      if (t == 1) other <- ll_t[n_unit + 1]
    }
    -(sum(log_det + a_ref + log(acc)) + other)
  }
  start_other <- start[nm_other]
  for (k in intersect(lay$random, nm_other)) start_other[[k]][] <- cur[[k]]
  map <- eng_map(lap)
  map <- map[setdiff(names(map), sr)]
  random <- intersect(lay$random, nm_other)
  make <- function() {
    o <- RTMB::MakeADFun(f_atomic, start_other, random = if (length(random) > 0) random else NULL, map = map,
      silent = TRUE)
    o$fn(o$par)
    o
  }
  # 稠密的 Laplace 區塊：用壓縮的 Hessian 磁帶（見 eng_with_hess_compress()）
  dense <- inline && length(random) > 0 && eng_dense_block(hess, setdiff(seq_len(nrow(hess)), pos), pos)
  obj <- if (dense) eng_with_hess_compress(make) else make()
  obj$jaba_hess_compress <- dense
  obj$jaba_laplace <- length(random) > 0
  obj$n_fallback <- uq$n_fallback
  obj
}

# 適應性求積錄成哪一種磁帶：展開（快、記憶體和點數成正比）或 atomic（記憶體小、較慢）。
# options(jaba.rtmb.quad_tape = "expand" / "atomic") 可以指定；預設 "auto"：展開的預估超過可用記憶體的一半，
# 而且模式適合 atomic（沒有 marginalize、沒有 Laplace 層）時才用 atomic
quad_tape_choice <- function(model, q) {
  opt <- getOption("jaba.rtmb.quad_tape", "auto")
  if (!is.character(opt) || length(opt) != 1 || !opt %in% c("auto", "expand", "atomic", "lse")) {
    warning("jaba_ml: options(jaba.rtmb.quad_tape) must be \"auto\", \"expand\", \"atomic\" or \"lse\"; using \"auto\"",
      call. = FALSE)
    opt <- "auto"
  }
  # 有 Laplace 層：預設把求積寫成明的 log-sum-exp（見 adaptive_obj_atomic(inline = TRUE)）
  lse_ok <- lse_available(model)
  if (identical(opt, "lse") && !lse_ok$ok) {
    warning("jaba_ml: options(jaba.rtmb.quad_tape = \"lse\") is not available for this model (", lse_ok$why,
      "); using \"auto\"", call. = FALSE)
    opt <- "auto"
  }
  if (identical(opt, "lse") || (identical(opt, "auto") && lse_ok$ok && length(model$layers$random) > 0)) {
    return(list(tape = "lse", gb = NA_real_))
  }
  ok <- atomic_ok(model)
  if (identical(opt, "atomic")) {
    if (!ok$ok) {
      warning("jaba_ml: options(jaba.rtmb.quad_tape = \"atomic\") is not available for this model (", ok$why,
        "); using the expanded tape", call. = FALSE)
      return(list(tape = "expand", gb = NA_real_))
    }
    return(list(tape = "atomic", gb = NA_real_))
  }
  if (identical(opt, "expand")) return(list(tape = "expand", gb = quad_memory_check(model, q)))
  est <- quad_memory_estimate(model, q)
  if (is.finite(est$gb) && est$gb > est$limit && ok$ok) {
    message(sprintf(paste0("jaba_ml: the expanded quadrature tape (%d points per dimension) may need about %s GB; ",
      "using the memory-saving tape instead (slower; options(jaba.rtmb.quad_tape = \"expand\") to override)"), q,
      format(signif(est$gb, 2))))
    return(list(tape = "atomic", gb = est$gb))
  }
  list(tape = "expand", gb = quad_memory_check(model, q, est))
}

# 明的 log-sum-exp 需要的條件：同 atomic_ok()，但可以有 Laplace 層
lse_available <- function(model) {
  lay <- model$layers
  if (length(lay$marginalize) > 0) return(list(ok = FALSE, why = "it has enumerate() variables"))
  if (isTRUE(model$bayes)) return(list(ok = FALSE, why = "it was built with bayes = TRUE"))
  if (is.null(model$make_unit_f)) return(list(ok = FALSE, why = "it was not built from jaba_model() code"))
  if (any(lay$sr %in% names(eng_map(model$obj)))) return(list(ok = FALSE, why = "a quadrature() variable has fixed values"))
  list(ok = TRUE, why = "")
}

atomic_ok <- function(model) {
  lay <- model$layers
  if (length(lay$marginalize) > 0) return(list(ok = FALSE, why = "it has enumerate() variables"))
  if (isTRUE(model$bayes)) return(list(ok = FALSE, why = "it was built with bayes = TRUE"))
  if (is.null(model$make_unit_f)) return(list(ok = FALSE, why = "it was not built from jaba_model() code"))
  if (any(lay$sr %in% names(eng_map(model$obj)))) return(list(ok = FALSE, why = "a quadrature() variable has fixed values"))
  # 有 Laplace 層時不用：TMB 把 atomic 當成稠密的，內層 Newton 每一步都要穿過整個模式。
  # 實測（2 維 dordlogit、300 人、30 校的 Laplace）每次 fn + gr 41.9 秒（展開 0.85 秒），記憶體也沒有比較少
  if (length(lay$random) > 0) {
    return(list(ok = FALSE, why = "it has a laplace() layer, where the memory-saving tape is about 50 times slower"))
  }
  list(ok = TRUE, why = "")
}

# jaba_ml() 的適應性版本：Laplace 起步，再逐輪更新中心
adaptive_ml <- function(model, start = NULL, control = list(), max_rounds = 10, tol = 1e-6, check_q = TRUE,
                        par_tol = 1e-4) {
  t0 <- proc.time()[["elapsed"]]
  # 從 adaptive 的配適結果重新開始（jaba_ml(fit$model, start = fit$par)）：fit$model$obj 是求積的目標函數，
  # 換回建模時的 Laplace 目標函數（每輪的中心要用它的眾數與曲率）
  if (!is.null(model$laplace_obj)) model$obj <- model$laplace_obj
  # Laplace 層的引擎（R/louis.R）：control 有給就換，沒給沿用模式上記的（從 fit$model 重新估計時）
  lc <- louis_control(control)
  if (!is.null(control$laplace_engine) || is.null(model$laplace_engine)) model$laplace_engine <- lc$engine
  if (!is.null(control$louis_max_block) || is.null(model$louis_max_block)) model$louis_max_block <- lc$max_block
  if (!is.null(control$backend) || is.null(model$louis_backend)) model$louis_backend <- lc$backend
  # anvl：編譯好的核心在 model$anvl_cache（環境），這次配適裡重建物件（2q 檢查、重估）與之後的 refit 共用
  if (model$louis_backend == "anvl") {
    anvl_check_model(model, list(backend = "anvl", laplace_engine = model$laplace_engine))
    if (!is.environment(model$anvl_cache)) model$anvl_cache <- new.env(parent = emptyenv())
  }
  base <- model
  base$sr_adaptive <- NULL
  # 讓 jaba_ml() 跳過固定格點的檢查
  base$skip_grid_check <- TRUE
  # 不先做 Laplace 估計：θ 資訊少時（例如 LSAT6 的 2PL）Laplace 的外層會發散（a → 1e45），
  # 從那裡開始的求積也救不回來。改成從起始值開始：每輪以目前的估計值找各單位的眾數與曲率，
  # 在那裡放求積點、估計，再換中心，直到概似不再改變
  fit <- list(par = if (is.null(start)) base$obj$par else start)
  start0 <- fit$par
  par_path <- list()

  # 每個單位一個點、中心在一輪內固定時，估計的是聯合眾數的固定點，不是 Laplace 的 MLE
  # （150 群的 logistic 模式實測 tau 12.3，glmer 的 Laplace 1.80）：q = 1 直接用 Laplace
  if (model$sr_adaptive == 1) {
    message("jaba_ml: one quadrature point per dimension is the Laplace approximation; fitting with Laplace")
    fit <- jaba_ml(base, start = start, control = control)
    fit$model$sr_laplace <- TRUE
    return(fit)
  }
  ll_path <- numeric()
  prev <- -Inf
  prev_par <- NULL
  rounds_done <- FALSE
  model$sr_units <- sr_unit_info(model)
  base$sr_units <- model$sr_units
  choice <- quad_tape_choice(model, model$sr_adaptive)
  model$quad_tape <- choice$tape
  mem_gb <- choice$gb
  # louis：同一個點數的物件只建一次，之後每輪只換求積中心（動差中心，不重錄磁帶）。TMB 的物件每輪重建
  obj_keep <- NULL
  for (r in seq_len(max_rounds)) {
    m_r <- base
    # 動差中心關掉時（options(jaba.rtmb.louis_moments = FALSE)）中心要靠重建物件換到新的聯合眾數，不重用
    reuse <- r > 1 && !is.null(obj_keep) && identical(obj_keep$q_req, model$sr_adaptive) &&
      !isFALSE(getOption("jaba.rtmb.louis_moments"))
    m_r$obj <- if (reuse) obj_keep else adaptive_obj(model, fit$par, model$sr_adaptive)
    if (r == 1 && !is.finite(check_start_objective(m_r, fit$par, "jaba_ml", stop_on_fail = FALSE))) {
      # 起始值下各單位的眾數或曲率壞掉（求積的目標函數是 NaN）：先用 Laplace 估一次，從那裡開始求積
      lap_fit <- tryCatch(suppressWarnings(jaba_ml(base, start = fit$par, control = control)),
        error = function(e) NULL)
      if (!is.null(lap_fit) && is.finite(lap_fit$nll)) {
        message("jaba_ml: the quadrature could not start at the starting values; starting from the Laplace estimate")
        fit$par <- lap_fit$par
        m_r$obj <- adaptive_obj(model, fit$par, model$sr_adaptive)
      }
    }
    # louis：使用者沒給起點時，先把超參數配到起點的內層眾數上（hyper_fit()），目標函數變小才換。
    # TPPCM 隨機題目 400 × 10：內層求解 141 次降到約一半（E37）
    if (r == 1 && is.null(start) && !is.null(m_r$obj$hyper_fit)) {
      f0 <- tryCatch(as.numeric(m_r$obj$fn(fit$par)), error = function(e) NA_real_)
      p1 <- m_r$obj$hyper_fit(fit$par, model$lower %||% -Inf, model$upper %||% Inf)
      f1 <- if (is.null(p1)) NA_real_ else tryCatch(as.numeric(m_r$obj$fn(p1)), error = function(e) NA_real_)
      if (isTRUE(f1 < f0)) fit$par <- p1
    }
    # louis：建物件時的中心是 (ψ, θ) 的聯合眾數，換成 ψ̂ 下的後驗動差（moment_centre()，L05）。
    # 重用的物件先記下上一輪的中心：新中心下不能求值時換回去，「保留上一輪」才真的是上一輪的格點
    saved_centre <- if (reuse) m_r$obj$centre()
    louis_moments(m_r$obj, fit$par)
    if (r == 1) fit$par <- louis_warmup(m_r$obj, fit$par, model$lower %||% -Inf, model$upper %||% Inf)
    if (r > 1 && !is.finite(check_start_objective(m_r, fit$par, "jaba_ml", stop_on_fail = FALSE))) {
      # 新中心下的求積目標函數在上一輪的估計值是 NaN：保留上一輪的結果
      # 常見原因是記憶體：新中心的 L 有非對角項時，SR 的磁帶可能大好幾倍（TMB 印出 std::bad_alloc 後回 NaN）
      msg <- sprintf(paste0("jaba_ml: the quadrature could not be re-centered in round %d (the objective is not ",
        "finite there; if TMB printed std::bad_alloc, memory ran out: use fewer points, ",
        "quadrature(points = ), or |> laplace()); keeping round %d"), r, r - 1)
      # 第 1 輪的中心是起始值下的眾數：估計值可能離最大概似很遠（d07 實測 −logLik 高 298）
      if (r == 2) {
        warning(msg, ", whose grid is centered at the starting values; the estimate may be far from the ",
          "maximum. Try other `inits`, or more points (quadrature(points = ))", call. = FALSE)
      } else {
        message(msg)
      }
      if (!is.null(saved_centre)) m_r$obj$set_centre(saved_centre$mode, saved_centre$h)
      break
    }
    # 中間輪的格點中心還沒到位，-logLik 可能暫時是負的（實測第 4 輪 -39.5，最後一輪 206.79 和 glmer 相同）：
    # 這一輪的警告不轉給使用者，最後的結果再檢查一次
    fit <- withCallingHandlers(jaba_ml(m_r, start = fit$par, control = control), warning = function(w) {
      if (grepl("cannot be negative", conditionMessage(w))) invokeRestart("muffleWarning")
    })
    if (!is.null(m_r$obj$moment_centre)) obj_keep <- m_r$obj
    ll_path[paste0("round", r)] <- -fit$nll
    par_path[[r]] <- fit$par
    if (abs(-fit$nll - prev) < max(tol, 1e-9 * abs(fit$nll))) {
      rounds_done <- TRUE
      break
    }
    # 中心固定、逐輪更新是固定點迭代 T(c)：下一輪的移動約是這一輪的 rho 倍，
    # rho = dT/dc = −[∂²F/∂θ²]⁻¹ ∂²F/∂θ∂c · dc/dθ 是估計值對格點中心的敏感度（2PL 實測約 0.004）。
    # 這個收斂論證是 jaba 自己的（讀書筆記 doc1 §3.5–3.6）。Schilling & Bock (2005) 只是在一個 E 步內
    # 固定格點的先例，沒有這個論證；Rabe-Hesketh, Skrondal & Pickles (2005) 是「走一步 Newton 再重新置中」的先例。
    # 所以第 2 輪起參數幾乎不動時，下一輪只會再確認一次，省下一次重錄。
    # log-lik 的改變也要小，避免 rho 接近 1 時（例如變異數往 0 漂）太早停
    move <- if (is.null(prev_par)) Inf else max(abs(fit$par - prev_par) / pmax(1, abs(fit$par)))
    if (r >= 2 && move < par_tol && abs(-fit$nll - prev) < 0.01) {
      rounds_done <- TRUE
      break
    }
    prev <- -fit$nll
    prev_par <- fit$par
  }
  warn_negative_nll(model, fit$nll)
  unsettled <- !rounds_done && length(ll_path) == max_rounds
  # 後驗不只一個峰（theta^2）：放在一個峰附近的點漏掉其他的峰（peaks.R）
  scan_at <- \(par) tryCatch(scan_peaks(model, par), error = function(e) NULL)
  scan <- if (is.finite(fit$nll)) scan_at(fit$par)
  if (is.finite(fit$nll)) {
    wide <- peak_check(model, base, fit, start0, control, scan)
    if (!is.null(wide)) {
      wide$sec_fit <- proc.time()[["elapsed"]] - t0
      return(wide)
    }
  }
  # 固定點迭代正常時，第 2 輪起概似會上升或持平。輪數用完而概似反而一路下降（> 0.5）：中心跟著發散的估計值跑，
  # 例如某題的斜率跑向無限大（2PL 4 題、150 人：log a 到 8.9、b 到 −2035，−logLik 從 381 變 462）。
  # 改用不依賴中心的固定格點估一次，兩個估計值都用 2q 點、各自置中重算，取較好的（grid_fallback()）
  if (unsettled && length(ll_path) >= 3 && max(ll_path[-1]) - utils::tail(ll_path, 1) > 0.5) {
    fb <- grid_fallback(model, base, fit, start0, par_path, ll_path, control)
    if (!is.null(fb)) {
      scan <- scan_at(fb$par)
      wide <- if (!is.null(scan)) steep_check(model, base, fb, start0, control, scan)
      if (!is.null(wide)) fb <- wide
      fb$sec_fit <- proc.time()[["elapsed"]] - t0
      return(fb)
    }
    unsettled <- FALSE
  }
  # 求積點夠不夠：在估計值用兩倍點數重算一次。差超過 0.01 時（每單位資料少、變異大，例如每人 4 個二元反應、
  # sigma 約 2），用兩倍點數再估一次；點數太多（記憶體）時只提醒
  if (check_q && is.finite(fit$nll)) {
    q <- model$sr_adaptive
    ul <- model$sr_units$ul
    dim_u <- max(tabulate(ul$elem_unit))
    # 兩個點數的差用 SE 衡量（E4）：另一個點數的目標函數在估計值的梯度，配上這個點數的 Hessian，
    # Newton 減量就是另一個點數的估計值離這裡幾個聯合 SE（見 converge.R；讀書筆記 doc1 §7.3）。
    # 以前看兩個目標函數在同一點的 -logLik 差。doc1 §3.4 的界：兩者之差在估計值附近「處處」不超過 ε 時，
    # 估計值最多移動 2√ε 個 SE（F̃(θ̃) ≤ F̃(θ̂) 推得 F(θ̃) − F(θ̂) ≤ 2ε，再用 F − F̂ ≈ ν²/2）。
    # 但一個點上的差不是附近的上界：差幾乎是常數時（求積誤差多半如此）眾數不動，差在變時一個點又可能低估。
    # 估計值要問的是移動，所以直接比梯度。
    # 門檻 0.1 SE：求積誤差造成的偏誤遠小於抽樣誤差（doc1 §7.1 的誤差預算）。內層求積是指數收斂，
    # q/2 與 q 差 Δ 時 q 本身的誤差約 Δ²（doc1 §7.1），所以二維時比 q/2 是保守的
    free_q <- !at_bound(fit$par, model$lower, model$upper, tol = 1e-4)
    h_q <- tryCatch(outer_hessian(fit$model$obj, fit$par, which(free_q)), error = function(e) NULL)
    # summary()／vcov() 重用（fit_outer_hessian()）；obj_env 確認目標函數還是同一個
    if (!is.null(h_q)) {
      fit$outer_hess <- list(par = fit$par, free = which(free_q), h = h_q, obj_env = fit$model$obj$env)
    }
    shift_se <- function(obj_other) {
      if (is.null(h_q) || is.null(obj_other)) return(NA_real_)
      g <- tryCatch(as.numeric(obj_other$gr(fit$par))[free_q], error = function(e) NULL)
      if (is.null(g)) return(NA_real_)
      newton_decrement(g, h_q)
    }
    se_tol <- 0.1
    # 二維以上時點數是 (2q)^d，記憶體吃不消（2 維 GRM 的 20 × 20 點已超過 20 GB）：只在一維時加倍重估，
    # 二維時改用一半的點數比較，差很多就提醒
    if (dim_u > 1) {
      q_low <- max(2, ceiling(q / 2))
      obj_low <- tryCatch(adaptive_obj(model, fit$par, q_low), error = function(e) NULL)
      if (!is.null(obj_low)) louis_moments(obj_low, fit$par)
      nll_low <- if (is.null(obj_low)) NA_real_ else tryCatch(as.numeric(obj_low$fn(fit$par)), error = function(e) NA_real_)
      se_low <- shift_se(obj_low)
      fit$quad_check <- c(q = q, nll = fit$nll, nll_low = nll_low, shift_se = se_low)
      # 沒有 SE 可用（Hessian 不正定）時退回 -logLik 的差
      big <- if (is.finite(se_low)) se_low > se_tol else is.finite(nll_low) && abs(nll_low - fit$nll) > 0.05
      if (big) {
        # 求積誤差大致隨點數幾何遞減：q/2 與 q 的差主要是 q/2 的誤差，q 本身通常小得多
        # （kp08 二維 GRM：8 與 15 點差 0.37，15 點對 RTMB 細格點只差 0.004）
        message(sprintf(paste0("jaba_ml: with %d quadrature points per dimension the estimate would move %.2g joint ",
          "SEs (-logLik %.4f vs %.4f with %d). The error with %d points is usually much smaller than this; to check, ",
          "refit with quadrature(points = %d) (memory grows with the square of the points)"), q_low, se_low, nll_low,
          fit$nll, q, q, q + 5))
      }
    } else if ((2 * q)^dim_u * ul$n_unit <= 4e6) {
      obj_2q <- tryCatch(adaptive_obj(model, fit$par, 2 * q), error = function(e) NULL)
      if (!is.null(obj_2q)) louis_moments(obj_2q, fit$par)
      nll_2q <- if (is.null(obj_2q)) NA_real_ else tryCatch(as.numeric(obj_2q$fn(fit$par)), error = function(e) NA_real_)
      se_2q <- shift_se(obj_2q)
      fit$quad_check <- c(q = q, nll = fit$nll, nll_2q = nll_2q, shift_se = se_2q)
      big <- if (is.finite(se_2q)) se_2q > se_tol else is.finite(nll_2q) && abs(nll_2q - fit$nll) > 0.01
      if (big) {
        message(sprintf(paste0("jaba_ml: with %d quadrature points per dimension the estimate would move %.2g joint ",
          "SEs (-logLik %.4f with %d, %.4f with %d); refitting with %d (quadrature(points = ) sets the number)"), 2 * q, se_2q,
          fit$nll, q, nll_2q, 2 * q, 2 * q))
        model_2q <- model
        model_2q$sr_adaptive <- 2 * q
        fit_2q <- tryCatch(adaptive_ml(model_2q, start = fit$par, control = control, max_rounds = max_rounds,
          tol = tol, check_q = FALSE), error = function(e) {
          message("jaba_ml: the refit with ", 2 * q, " points failed (", conditionMessage(e), "); keeping ", q)
          NULL
        })
        if (!is.null(fit_2q)) return(fit_2q)
      }
    } else {
      fit$quad_check <- c(q = q, nll = fit$nll, nll_2q = NA_real_)
    }
  }
  # 曲線很陡（或斜率跑向無限大）：求積點之間的變化漏掉了（peaks.R）
  if (is.finite(fit$nll)) {
    wide <- steep_check(model, base, fit, start0, control, scan, told = peaks_matter(fit, scan))
    if (!is.null(wide)) {
      wide$adaptive_path <- ll_path
      wide$sec_fit <- proc.time()[["elapsed"]] - t0
      return(wide)
    }
  }
  # 輪數用完：只對回傳的配適警告（點數加倍重估時由那一次自己判斷）
  if (unsettled) {
    warning(sprintf(paste0("jaba_ml: the quadrature centers did not settle in %d rounds (-logLik changed by %.3g in ",
      "the last round). Common causes: too few points (quadrature(points = )), or a variance running to 0 (see summary())"),
      max_rounds, abs(diff(utils::tail(ll_path, 2)))), call. = FALSE)
  }
  note_fallback(if (is.null(fit$model$obj$n_fallback)) 0 else fit$model$obj$n_fallback, "jaba_ml")
  fit$rounds_settled <- !unsettled
  fit$model$sr_adaptive <- model$sr_adaptive
  fit$model$skip_grid_check <- NULL
  fit$model$laplace_obj <- model$obj
  fit$adaptive_path <- ll_path
  fit$quad_memory_gb <- mem_gb
  fit$quad_tape <- model$quad_tape
  fit$laplace_engine <- if (length(model$layers$random) == 0) NULL else if (is_louis(fit$model$obj)) "louis" else "tmb"
  fit$sec_fit <- proc.time()[["elapsed"]] - t0
  fit
}

# 逐單位對數概似的磁帶（輸入外層參數，輸出 n_unit + 1：最後一個是不屬於任何單位的部分）。格點固定在 par
# （求積近似下的逐單位邊際概似），所以它的 Jacobian 就是 jaba_casewise() 的 scores，再微分一次得逐單位 Hessian。
# 三層巢套時用 nested_tape()（E63）。model 是建好的模式，par 是它的外層值
unit_loglik_tape <- function(model, par, q = 7, max_points = 2000, caller = "unit_loglik_tape") {
  model_lap <- model
  if (!is.null(model$laplace_obj)) model_lap$obj <- model$laplace_obj
  ns <- use_nested(model_lap, q, max_points)
  if (!is.null(ns)) {
    g <- nested_grid(model_lap, par, q, ns, max_points)
    return(list(tape = nested_tape(g, par)$tape, n_unit = g$n_top))
  }
  g <- unit_grid(model_lap, par, q, max_points, caller)
  n_unit <- g$n_unit
  a_ref <- unit_post(g, par)$a_ref
  inc <- is.finite(g$log_c)
  lc0 <- ifelse(inc, g$log_c, 0)
  tape <- RTMB::MakeTape(function(th) {
    s <- 0
    other <- 0
    for (t in seq_len(g$n_t)) {
      ll_t <- g$f_unit(g$build_pars(th, g$u_mat[, t]))
      s <- s + inc[, t] * exp(lc0[, t] + ll_t[seq_len(n_unit)] - a_ref)
      if (t == 1) other <- ll_t[n_unit + 1]
    }
    c(g$log_det + a_ref + log(s), other)
  }, par)
  list(tape = tape, n_unit = n_unit)
}

# 逐單位的分數（n_group × p）與負對數概似的 Hessian（p × p × n_group），格點固定在 par。
# group（長度 n_unit，值 1..n_group）先把單位加總成群（例如學生加總到學校）再微分：二次微分的成本是
# 輸出個數 × p 次反向掃描，600 人 × 7 個參數要 25 秒，加總成 30 校後約 1 秒
# rows：只要 Hessian 的這些列（例如只要第二步參數的列），其他列留 NA，成本按比例降低
unit_score_hessian <- function(model, par, group = NULL, rows = NULL, q = 7, max_points = 2000) {
  ut <- unit_loglik_tape(model, par, q, max_points)
  n_unit <- ut$n_unit
  if (is.null(group)) group <- seq_len(n_unit)
  if (length(group) != n_unit) stop("unit_score_hessian: `group` must have one value per unit", call. = FALSE)
  n_group <- max(group)
  members <- split(seq_len(n_unit), factor(group, levels = seq_len(n_group)))
  tape <- if (n_group == n_unit && identical(as.integer(group), seq_len(n_unit))) ut$tape else {
    RTMB::MakeTape(function(th) {
      ll <- ut$tape(th)
      out <- lapply(members, \(i) sum(ll[i]))
      do.call(c, out)
    }, par)
  }
  n_out <- if (identical(tape, ut$tape)) n_unit + 1 else n_group
  p <- length(par)
  if (is.null(rows)) rows <- seq_len(p)
  scores <- wide_jacobian(tape, par, n_out)
  # jacfun() 的輸出是 Jacobian 依欄展開：第 (i, j) 元素在 i + (j - 1) * n_out；只對要的元素再微分一次
  jf <- tape$jacfun()
  keep <- as.vector(outer(seq_len(n_group), (rows - 1) * n_out, "+"))
  j2 <- wide_jacobian(function(th) jf(th)[keep], par, length(keep))
  hess <- array(NA_real_, c(p, p, n_group))
  for (k in seq_along(rows)) hess[rows[k], , ] <- -t(j2[(k - 1) * n_group + seq_len(n_group), , drop = FALSE])
  list(scores = scores[seq_len(n_group), , drop = FALSE], hess = hess, n_unit = n_group)
}
