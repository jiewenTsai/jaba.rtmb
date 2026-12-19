# 貝氏外層：EB（AGHQ k = 1）、AGHQ（ELGM）、tmbstan
# 內層（random 用 Laplace、sr 與 marginalize 精確）已經在 obj$fn 裡積掉；這裡只處理外層參數的後驗。
# 有界的外層參數先轉到無限制尺度 u，加上轉換的 log Jacobian，再交給 aghq；摘要轉回原尺度。

# 逐元素的界限轉換：x = to_x(u)
outer_transform <- function(lower, upper) {
  lo_fin <- is.finite(lower)
  up_fin <- is.finite(upper)
  both <- lo_fin & up_fin
  lo_only <- lo_fin & !up_fin
  up_only <- up_fin & !lo_fin
  width <- upper - lower
  to_x <- function(u) {
    x <- u
    x[lo_only] <- lower[lo_only] + exp(u[lo_only])
    x[up_only] <- upper[up_only] - exp(u[up_only])
    x[both] <- lower[both] + width[both] * stats::plogis(u[both])
    x
  }
  # 眾數剛好在界限上（例如 tau 的 MAP 是下界）時 log(0) = -Inf：先往內移一點，u 才是有限的
  # （之前 jaba_elgm() 報 "infinite or missing values"，MH 的鏈完全不動）
  to_u <- function(x) {
    u <- x
    u[lo_only] <- log(pmax(x[lo_only] - lower[lo_only], 1e-8 * pmax(1, abs(lower[lo_only]))))
    u[up_only] <- log(pmax(upper[up_only] - x[up_only], 1e-8 * pmax(1, abs(upper[up_only]))))
    pr <- (x[both] - lower[both]) / width[both]
    u[both] <- stats::qlogis(pmin(pmax(pr, 1e-10), 1 - 1e-10))
    u
  }
  dx_du <- function(u) {
    d <- rep(1, length(u))
    d[lo_only] <- exp(u[lo_only])
    d[up_only] <- -exp(u[up_only])
    pr <- stats::plogis(u[both])
    d[both] <- width[both] * pr * (1 - pr)
    d
  }
  log_jac <- function(u) {
    pr <- stats::plogis(u[both])
    sum(u[lo_only | up_only]) + sum(log(width[both]) + log(pr) + log1p(-pr))
  }
  dlog_jac <- function(u) {
    d <- rep(0, length(u))
    d[lo_only | up_only] <- 1
    d[both] <- 1 - 2 * stats::plogis(u[both])
    d
  }
  d2x_du2 <- function(u) {
    d <- rep(0, length(u))
    d[lo_only] <- exp(u[lo_only])
    d[up_only] <- -exp(u[up_only])
    pr <- stats::plogis(u[both])
    d[both] <- width[both] * pr * (1 - pr) * (1 - 2 * pr)
    d
  }
  # log Jacobian 的 Hessian 是對角的
  d2log_jac <- function(u) {
    d <- rep(0, length(u))
    pr <- stats::plogis(u[both])
    d[both] <- -2 * pr * (1 - pr)
    d
  }
  list(to_x = to_x, to_u = to_u, dx_du = dx_du, log_jac = log_jac, dlog_jac = dlog_jac,
    d2x_du2 = d2x_du2, d2log_jac = d2log_jac)
}

# aghq 需要的 ff：log 後驗（在 u 尺度，含轉換的 Jacobian）、梯度、Hessian
outer_ff <- function(model, recentre = TRUE) {
  obj <- model$obj
  tr <- outer_transform(model$lower, model$upper)
  # fn：內層求積每個外層值各自重新放點（freeze_adaptive()）；求不出來時退回固定在眾數的格點。
  # gr 與 he 一律用固定格點的 AD 導數：它們只在眾數用到（找眾數、眾數的 Hessian），格點就固定在那裡，
  # 兩個目標函數在那裡相同（outer_mode() 會把格點改放到 u 尺度的眾數）。重新放點的目標函數沒有可用的梯度：
  # 中心跟著外層值移動，只對外層值的偏導數可以錯得很遠（eight schools 的 mu：偏導數 −22，實際約 0）。
  # recentre = FALSE 的 fn 也用固定格點：找眾數時用它，fn 與 gr 一致
  rc <- if (recentre) model$recentred else NULL
  obj_fn <- if (is.null(rc)) obj$fn else function(x) {
    v <- rc$fn(x)
    if (is.finite(v)) v else obj$fn(x)
  }
  obj_gr <- obj$gr
  fn <- function(u) -obj_fn(tr$to_x(u)) + tr$log_jac(u)
  gr <- function(u) -as.vector(obj_gr(tr$to_x(u))) * tr$dx_du(u) + tr$dlog_jac(u)
  # AD 的 Hessian 可用時（沒有 Laplace 層）用連鎖律轉到 u 尺度：
  #   H_u = -(D H_x D + diag(g_x * x'')) + diag(log Jacobian'')，D = diag(dx/du)
  # 否則對梯度做數值差分，步長跟著每個參數的尺度走（見 jaba.R 的 scaled_hessian）
  he <- function(u) {
    x <- tr$to_x(u)
    h_x <- ad_hessian(obj, x)
    if (is.null(h_x)) return(scaled_hessian(gr, u))
    g_x <- as.vector(obj_gr(x))
    dx <- tr$dx_du(u)
    h_u <- -(h_x * outer(dx, dx) + diag(g_x * tr$d2x_du2(u), length(u))) + diag(tr$d2log_jac(u), length(u))
    (h_u + t(h_u)) / 2
  }
  list(ff = list(fn = fn, gr = gr, he = he), transform = tr)
}

check_bayes <- function(model, caller) {
  if (!inherits(model, "jaba_model")) stop(caller, ": `model` must be a jaba_model")
  if (!isTRUE(model$bayes)) {
    stop(caller, ": build the model with jaba(..., bayes = TRUE) so the objective includes the priors")
  }
}

# 起點：使用者給的，否則先做一次後驗眾數（blavaan 有殘差共變時走兩階段）
outer_start <- function(model, start, control) {
  if (!is.null(start)) return(list(par = start, fit = NULL))
  fit <- jaba_ml(model, control = control)
  list(par = fit$par, fit = fit)
}

# 中央差分的梯度（步長隨 |u| 放大）。分母用實際走的距離 up[j] - um[j]，不用 2h：u + h 在浮點數上
# 不一定剛好多 h（Press et al., Numerical Recipes 第 5.7 節；E44）
central_grad <- function(f, u, h = 1e-5) {
  vapply(seq_along(u), \(j) {
    hj <- h * max(1, abs(u[j]))
    up <- u
    um <- u
    up[j] <- up[j] + hj
    um[j] <- um[j] - hj
    (f(up) - f(um)) / (up[j] - um[j])
  }, numeric(1))
}

# 外層後驗在無界 u 尺度（含轉換的 Jacobian）的眾數：ELGM 的格點中心、MH 的提議分布與起點都用它。
# 回傳 list(model, opt)；固定格點的模式（sr_adaptive）可能把格點改放到這個眾數（model 跟著換）
outer_mode <- function(model, x_start, control = list(), caller = "jaba_elgm") {
  tr <- outer_transform(model$lower, model$upper)
  u0 <- tr$to_u(x_start)
  # 同 jaba_ml 的 outer_nlminb（精修與尺度差很多時的重跑），只是在無界的 u 尺度上
  find_mode <- function(prep, u_start, rel_tol = 1e-12) {
    outer_nlminb(u_start, \(u) -prep$ff$fn(u), \(u) -prep$ff$gr(u), rep(-Inf, length(u_start)),
      rep(Inf, length(u_start)), utils::modifyList(list(rel.tol = rel_tol), control), caller = caller)
  }
  opt <- find_mode(outer_ff(model, recentre = FALSE), u0)
  if (!is.null(model$recentred) && all(is.finite(opt$par))) {
    # 固定格點的模式（sr_adaptive）：freeze_adaptive() 把格點放在原尺度的後驗眾數 x_start，但這裡要的是 u 尺度
    # （含 Jacobian）的眾數。兩者通常很近，固定格點在那裡仍準：先用它找（便宜，梯度是精確的 AD 梯度），
    # 再和每個值重新放點的目標函數比一次。差超過 1e-3 時固定格點在新眾數附近已經不準，
    # 例如變異數在原尺度的眾數在邊界 0（eight schools 的 tau：固定格點找到的 tau 是 7e-6，真正的眾數約 5）：
    # 改用重新放點的目標函數找眾數，把格點改放到那裡，再用固定格點精修
    x_mode <- tr$to_x(opt$par)
    gap <- abs(model$recentred$fn(x_mode) - as.numeric(model$obj$fn(x_mode)))
    if (!isTRUE(gap < 1e-3)) {
      # 重新放點的目標函數沒有梯度（見 outer_ff()）：用中央差分。只有固定格點不準時才走這裡
      prep_rc <- outer_ff(model)
      prep_rc$ff$gr <- function(u) central_grad(prep_rc$ff$fn, u)
      # 差分梯度的雜訊約 1e-10（doc1 §9），rel.tol 1e-12 只會讓 nlminb 在雜訊裡打轉：放寬到 1e-8（E44）。
      # 之後在新眾數放固定格點、用 AD 梯度以 1e-12 精修
      opt_rc <- find_mode(prep_rc, opt$par, rel_tol = 1e-8)
      # 格點放到新的眾數，用固定格點精修；精修後眾數又移動時（重新放點的目標函數在舊格點的位置算出來的眾數
      # 不一定準），格點再跟過去，使最後的格點中心就是眾數（眾數的 AD Hessian 才準）
      u_fz <- opt_rc$par
      for (r in 1:3) {
        m_new <- if (all(is.finite(u_fz))) refreeze_adaptive(model, tr$to_x(u_fz)) else NULL
        if (is.null(m_new)) break
        model <- m_new
        opt <- find_mode(outer_ff(model, recentre = FALSE), u_fz)
        if (max(abs(opt$par - u_fz)) < 1e-4) break
        u_fz <- opt$par
      }
    }
  }
  list(model = model, opt = opt)
}

#' Adaptive Gauss-Hermite quadrature for the outer parameters (ELGM)
#'
#' Following Stringer, Brown and Stafford (2023), the random effects are
#' integrated inside the objective (Laplace for `random`, exact for `sr` and
#' `marginalize`), and the remaining outer parameters are integrated with
#' adaptive Gauss-Hermite quadrature from the aghq package. The product grid has
#' `k^d` points for `d` outer parameters, so it only works for small `d`. For
#' larger `d`, `grid = "sparse"` uses a Smolyak sparse grid of level `k` built
#' by mvQuad (passed to aghq as `basegrid`); for `d = 30` level 3 has 1,891
#' points instead of `3^30`. Sparse grids have negative weights, so moments are
#' less stable than with a product grid; check them against `jaba_draws()`.
#' With the product grid, quantiles come from aghq's one-dimensional marginals;
#' with the sparse grid they are `NA` (use `jaba_draws()`).
#'
#' The summary is on the scale of `model$obj$par`, mapped back elementwise from
#' the unconstrained scale: `log_par` variables appear as `log(v)`. The log
#' evidence `$log_ml` = log p(y) includes the priors.
#'
#' @param model A `jaba_model` built with `bayes = TRUE`.
#' @param k Number of quadrature points per dimension (`"product"`, `k^d`
#'   points), or the level of the sparse grid (`"sparse"`).
#' @param grid `"product"` (default) or `"sparse"`.
#' @param start Optional start for `model$obj$par`; by default the posterior
#'   mode from `jaba_ml()`.
#' @param control Extra `nlminb()` settings for finding the mode.
#' @param max_points Refuse grids with more points than this.
#' @return An object of class `jaba_bayes` with the aghq object (`$quad`, on the
#'   unconstrained scale), the log marginal likelihood (`$log_ml`) and a summary
#'   table on the original scale (`$summary`).
#' @noRd
jaba_aghq <- function(model, k = 3, grid = c("product", "sparse"), start = NULL, control = list(),
                      max_points = 1e5, quantiles = c("skew", "marginal", "sir"), cores = 1L, check_draws = 200) {
  check_bayes(model, "jaba_elgm")
  grid <- match.arg(grid)
  quantiles <- match.arg(quantiles)
  if (!requireNamespace("aghq", quietly = TRUE) || !requireNamespace("mvQuad", quietly = TRUE)) {
    stop("jaba_elgm: install the aghq and mvQuad packages")
  }
  d <- length(model$obj$par)
  basegrid <- NULL
  if (grid == "sparse" && k > 1) {
    if (!requireNamespace("mvQuad", quietly = TRUE)) stop("jaba_elgm: grid = \"sparse\" needs the mvQuad package")
    # 一維規則（E55）：預設 "nHe"（巢狀 Hermite，Genz–Keister；和 Heiss & Winschel 2008 的 KPN 相同）。
    # 同 level 的多項式精確度和 "GHe" 相同，但沒有重複節點、Σ|w| 小一到兩個數量級（d = 16 level 4：
    # nHe 2.7 對 GHe 38.9，皆除以 Σw；I 筆記 §3.4、verify_src 第 4 節）。option jaba.sparse_rule = "GHe" 回到舊規則
    rule <- getOption("jaba.sparse_rule", "nHe")
    n_sparse <- sparse_size(d, k, rule)
    if (n_sparse > max_points) {
      stop(sprintf("jaba_elgm: the sparse grid of level %d in %d dimensions has up to %.0f points, more than max_points",
        k, d, n_sparse))
    }
    basegrid <- mvQuad::createNIGrid(d, rule, k, "sparse")
  } else if (k^d > max_points) {
    stop(sprintf("jaba_elgm: k^d = %d^%d grid points is more than max_points; use grid = \"sparse\" or a smaller k (k = 1 is the Gaussian at the mode)",
      k, d))
  }
  t0 <- proc.time()[["elapsed"]]
  st <- outer_start(model, start, control)
  tr <- outer_transform(model$lower, model$upper)
  mo <- outer_mode(model, st$par, control)
  model <- mo$model
  opt <- mo$opt
  prep_mode <- outer_ff(model, recentre = FALSE)
  prep <- outer_ff(model)
  # 眾數的 Hessian 不正定時先分類（E32，見 converge.R 的 hess_classify()）：鞍點就沿負曲率走一步重找一次，
  # 平坦就報錯並列出參數組合，數值雜訊就把那個特徵值換成量到的曲率
  hc <- hess_classify(-prep$ff$he(opt$par), prep$ff$fn, opt$par, outer_labels(model))
  if (hc$status == "saddle") {
    message(sprintf(paste0("jaba_elgm: the point found is a saddle of the log posterior (it rises by %.2g one ",
      "standard error away); searching again from there"), hc$rise))
    mo <- outer_mode(model, tr$to_x(hc$escape), control)
    model <- mo$model
    opt <- mo$opt
    prep_mode <- outer_ff(model, recentre = FALSE)
    prep <- outer_ff(model)
    hc <- hess_classify(-prep$ff$he(opt$par), prep$ff$fn, opt$par, outer_labels(model))
    if (hc$status == "saddle") {
      stop("jaba_elgm: the mode search ends at a saddle of the log posterior twice; give `start` or check the ",
        "priors", call. = FALSE)
    }
  }
  if (hc$status == "noise") {
    warning(sprintf(paste0("jaba_elgm: the Hessian at the mode was not positive definite from numerical error ",
      "(%d direction(s) replaced by the curvature measured one standard error either way); see $checks"),
      hc$n_fixed), call. = FALSE)
  }
  hess <- -hc$h
  # 最後補一步 Newton（converge.R 的 newton_polish()）：外層目標很平時 nlminb 只把眾數定到約 1e-5。
  # Hessian 已經算好，只多一次 fn 與 gr；格點的中心與尺度用補完後的眾數
  pol <- newton_polish(\(u) -prep_mode$ff$fn(u), \(u) -prep_mode$ff$gr(u), opt$par, hc$h)
  if (pol$moved) {
    opt$par <- pol$par
    opt$objective <- pol$objective
  }
  # ψ 層 Laplace 的重要性抽樣修正（control$laplace_is，見 louis.R 的 laplace_is_correction()）：
  # 二次式 c(u) 加到格點節點的 log 後驗；眾數與格點的位置、尺度不變
  n_is <- louis_control(control)$n_is
  lis <- NULL
  if (n_is > 0 && !isTRUE(model$recentred$louis)) {
    stop("jaba_elgm: control = list(laplace_is = ) needs the structured Laplace layer; this model uses TMB's ",
      "(see laplace_engine in ?jaba_ml)", call. = FALSE)
  }
  if (n_is > 0 && k <= 1) {
    warning("jaba_elgm: control$laplace_is has no effect with k = 1 (the grid is only the mode, where the ",
      "correction is 0); use k = 3 or grid = \"sparse\"", call. = FALSE)
  } else if (n_is > 0) {
    lis <- laplace_is_correction(model, opt$par, -hess, tr, n_is, cores)
    if (!is.null(lis)) {
      fn_laplace <- prep$ff$fn
      prep$ff$fn <- function(u) fn_laplace(u) + lis$c_fit(u)
    }
  }
  # 從 ML 估計值起跑時 nlminb 常報 singular convergence（起點已幾乎是眾數）：離眾數不到 1e-3 個聯合 SE
  # （Newton 減量，和參數尺度無關；以前用 max|gradient| < 1e-3）就不算失敗（E31）
  g_mode <- prep_mode$ff$gr(opt$par)
  grad_mode <- max(abs(g_mode))
  nu_mode <- newton_decrement(g_mode, -hess)
  if (opt$convergence != 0 && !(is.finite(nu_mode) && nu_mode < nu_tol)) {
    warning(sprintf(paste0("jaba_elgm: finding the posterior mode did not converge (%s; the estimate is %.2g joint ",
      "SEs from the mode by the Newton decrement); the summaries may be off"), opt$message, nu_mode), call. = FALSE)
  }
  # 格點節點與重要性抽樣會在眾數以外呼叫 fn()，改寫 obj 的 last.par.best 等狀態（見 engine_tmb.R）。
  # 先把最佳點設在眾數（找眾數時它可能停在別處），結束時還原成這個狀態，
  # 之後的 sdreport() 與內層起點才不會落在某個節點上（E3）
  tryCatch(eng_set_best(model$obj, tr$to_x(opt$par)), error = function(e) NULL)
  state <- eng_state_save(model$obj)
  on.exit(eng_state_restore(model$obj, state), add = TRUE)
  optres <- list(ff = prep$ff, mode = opt$par, hessian = -hess, convergence = opt$convergence)
  if (quantiles == "marginal" && is.null(basegrid) && k > 1) {
    # aghq 的一維邊際：每一維在其餘 d − 1 維再建一次格點，成本約 (d + 1) 倍
    # method_summaries = "correct"：aghq 0.4.1 的預設取 "reuse"（重用格點節點），Bilodeau et al. (2024) 的
    # 邊際速率只對 "correct"（每個邊際重新適應）成立（E1）
    # "correct" 在每個一維節點重新找其餘維度的條件眾數；尾巴上的條件 Hessian 可能不正定，mvQuad 的 rescale
    # 就失敗（eight schools 實測）。這時退回 "reuse" 並說明
    quad <- tryCatch(aghq::aghq(prep$ff, k = k, startingvalue = opt$par, optresults = optres,
      control = aghq::default_control(method_summaries = "correct")), error = function(e) e)
    if (inherits(quad, "error")) {
      warning(paste0("jaba_elgm: the re-adapted one-dimensional marginals failed (", conditionMessage(quad),
        "); using the marginals that reuse the joint grid, which have no convergence guarantee. ",
        "Consider quantiles = \"sir\""), call. = FALSE)
      quad <- aghq::aghq(prep$ff, k = k, startingvalue = opt$par, optresults = optres)
    }
    log_ml <- aghq::get_log_normconst(quad)
  } else {
    # 只做正規化：動差和分位數都從格點節點算（見 aghq_summary()）；節點可以分到多核心求值
    quad <- grid_normalize(optres, k = k, basegrid = basegrid, cores = cores)
    log_ml <- quad$lognormconst
  }
  checks <- elgm_checks(optres, grad_mode, quad, cores, check_draws, nu_mode, outer_labels(model))
  checks$hess_fixed <- hc$n_fixed
  if (!is.null(lis)) checks$laplace_is <- lis[setdiff(names(lis), "c_fit")]
  # 順序敏感度（E47，見 elgm_checks.R）：格點不大時反轉參數順序再算一次 log p(y)
  if (d >= 2 && k > 1 && checks$n_nodes <= 500) {
    checks$order_change <- order_check(optres, k, basegrid, cores) - log_ml
  }
  sec <- proc.time()[["elapsed"]] - t0
  par_names <- outer_labels(model)
  method <- if (is.null(basegrid)) sprintf("AGHQ (k = %d)", k) else
    sprintf("AGHQ (sparse grid, level %d, %d points)", k, nrow(quad$nodesandweights))
  structure(list(model = model, quad = quad, method = method, k = k, grid = grid,
    optresults = optres, log_ml = log_ml, mode_u = opt$par, mode = tr$to_x(opt$par),
    convergence = opt$convergence, summary = aghq_summary(quad, optres, tr, par_names, k, grid, quantiles),
    quantile_source = quantile_label(quantiles, k), quantiles = quantiles, checks = checks, sec = sec),
    class = "jaba_bayes")
}

# ELGM 的檢查：眾數的梯度、尺度化 Hessian 的條件數、非有限的節點數，以及用重要性抽樣另外估一次 log p(y)。
# 以前用較粗的格點比較（k − 2 或 level − 1），但兩個格點的誤差大部分相同，d 大時會低估：
# 2PL（d = 16）level 3 對 level 2 差 0.0035，實際誤差 0.06（bench/elgm）。重要性抽樣的誤差和格點無關
elgm_checks <- function(optres, grad_mode, quad, cores, check_draws = 200, nu_mode = NA_real_, labels = NULL) {
  # 尺度化（對角變 1）後的條件數：和參數的單位無關，大代表某些參數的組合幾乎沒有資訊（接近不可辨識）
  h <- optres$hessian
  dh <- sqrt(abs(diag(h)))
  ev <- tryCatch(eigen(h / outer(dh, dh), symmetric = TRUE, only.values = TRUE)$values, error = function(e) NA_real_)
  cond <- if (all(is.finite(ev)) && min(ev) > 0) max(ev) / min(ev) else Inf
  nw <- if (inherits(quad, "aghq")) aghq::get_nodesandweights(quad) else quad$nodesandweights
  log_ml <- if (inherits(quad, "aghq")) aghq::get_log_normconst(quad) else quad$lognormconst
  is <- tryCatch(is_check(optres, check_draws, cores = cores), error = function(e) NULL)
  # weight_cancel：稀疏格點的相消比 Σ|w p| / Σ w p（乘積格點是 1），見 grid_normalize()
  out <- list(max_grad = grad_mode, newton_decrement = nu_mode, hess_cond = cond,
    n_nonfinite = sum(!is.finite(nw$logpost)), n_nodes = nrow(nw), weight_cancel = quad$cancel %||% 1)
  # 尾巴探測（E45，見 elgm_checks.R）：4d 次求值
  tp <- tryCatch(tail_probe(optres, labels), error = function(e) NULL)
  if (!is.null(tp)) out <- c(out, list(tail_ratio = tp$ratio, tail_flagged = tp$flagged))
  if (is.null(is)) return(out)
  c(out, list(is_draws = is$n_draw, is_log_ml = is$log_ml, is_se = is$se, pareto_k = is$pareto_k,
    pareto_k_max = is$k_max, is_ess = is$ess, log_ml_change = log_ml - is$log_ml))
}

# 重要性抽樣：提案是眾數上、以 Hessian 定尺度的防禦性混合（一半常態、一半 t(6)），成對反號（z 與 −z），
# 權重 = 後驗 / 提案。反號配對消掉權重裡的奇次項（偏態），log p(y) 的 SE 用配對平均算（delta 法）。
# 只用常態提案時，近似常態的後驗最準，但 eight schools 的 log tau 有往 −∞ 的指數尾巴，常態抽不到：
# 估計低了 0.1（5 個 SE），Pareto k 0.47 也沒抓到。混合的 t 成分補上尾巴。
# 200 次抽樣、5 個種子的 RMSE（bench/elgm 的參考值）：eight schools 0.045、GLMM 0.025、2PL 0.050
# （純常態：0.073、0.020、0.020）。Pareto k（PSIS 的診斷，Vehtari et al., 2024）小於
# min(1 − 1 / log10(S), 0.7) 時估計可靠。不動使用者的亂數狀態（固定種子抽完再還原）
is_check <- function(optres, n_draw = 200, cores = 1L) {
  if (is.null(n_draw) || n_draw < 10) return(NULL)
  is <- is_sample(optres, n_draw, cores = cores, seed = 1)
  if (is.null(is)) return(NULL)
  is[c("n_draw", "log_ml", "se", "pareto_k", "k_max", "ess")]
}

# 共用的重要性抽樣（$checks、quantiles = "sir"、jaba_draws(method = "sir")）。提案見 is_check() 的說明；
# inflate 放大提案的變異數。seed = NULL 時用目前的亂數狀態（呼叫者自己設種子）。
# 回傳 u 尺度的抽樣、log 權重（支撐外或 NaN 是 -Inf）、log p(y) 與 SE、Pareto k 與門檻、ESS
is_sample <- function(optres, n_draw, cores = 1L, seed = NULL, df = 6, inflate = 1) {
  n_half <- ceiling(n_draw / 2)
  n_draw <- 2 * n_half
  d <- length(optres$mode)
  # 共變異的因子用 chol(H) 加 backsolve，不先求逆（E43）
  l_mat <- cov_factor(optres$hessian)
  if (is.null(l_mat)) return(NULL)
  l_mat <- l_mat * sqrt(inflate)
  local_seed(seed)
  z <- matrix(stats::rnorm(n_half * d), n_half)
  is_t <- seq_len(n_half) %% 2 == 0
  z[is_t, ] <- z[is_t, ] / sqrt(stats::rchisq(sum(is_t), df) / df)
  z <- rbind(z, -z)
  u <- sweep(z %*% t(l_mat), 2, optres$mode, "+")
  zz <- rowSums(z^2)
  log_g <- -d / 2 * log(2 * pi) - zz / 2
  log_t <- lgamma((df + d) / 2) - lgamma(df / 2) - d / 2 * log(df * pi) - (df + d) / 2 * log1p(zz / df)
  top_q <- pmax(log_g, log_t)
  log_q <- top_q + log(0.5 * exp(log_g - top_q) + 0.5 * exp(log_t - top_q)) - sum(log(diag(l_mat)))
  rows <- lapply(seq_len(n_draw), \(i) u[i, ])
  cores <- if (.Platform$OS.type == "windows") 1L else max(1L, as.integer(cores))
  logpost <- if (cores > 1) {
    unlist(parallel::mclapply(rows, optres$ff$fn, mc.cores = cores))
  } else {
    vapply(rows, optres$ff$fn, numeric(1))
  }
  # log 後驗是 -Inf（支撐外）時權重是 0；NaN 也當 0
  lw <- logpost - log_q
  lw[!is.finite(lw)] <- -Inf
  top <- max(lw)
  if (!is.finite(top)) return(NULL)
  w <- exp(lw - top)
  w_pair <- (w[seq_len(n_half)] + w[n_half + seq_len(n_half)]) / 2
  list(u = u, lw = lw, n_draw = n_draw, log_ml = top + log(mean(w)),
    se = stats::sd(w_pair) / sqrt(n_half) / mean(w_pair), pareto_k = pareto_k(lw[is.finite(lw)]),
    k_max = min(1 - 1 / log10(n_draw), 0.7), ess = sum(w)^2 / sum(w^2))
}

# 加權分位數（權重已正規化）：累積權重第一次到達 p 的值
weighted_quantile <- function(x, w, probs) {
  o <- order(x)
  cw <- cumsum(w[o])
  vapply(probs, \(p) x[o][min(which(cw >= p * cw[length(cw)]))], numeric(1))
}

# PSIS 的 Pareto k：最大的 M = min(0.2 S, 3 sqrt(S)) 個權重，超過門檻的部分配廣義 Pareto 分配
# （Zhang & Stephens, 2009 的估計，加上 Vehtari et al., 2024 的弱資訊修正 (M k + 5) / (M + 10)）
pareto_k <- function(lw) {
  n <- length(lw)
  m <- ceiling(min(0.2 * n, 3 * sqrt(n)))
  if (n < 10 || m < 5) return(NA_real_)
  lw <- sort(lw - max(lw))
  cutoff <- lw[n - m]
  x <- exp(lw[(n - m + 1):n]) - exp(cutoff)
  if (all(x <= 0)) return(NA_real_)
  x <- sort(x)
  n_x <- length(x)
  n_grid <- 30 + floor(sqrt(n_x))
  jj <- seq_len(n_grid)
  xstar <- x[floor(n_x / 4 + 0.5)]
  theta <- 1 / x[n_x] + (1 - sqrt(n_grid / (jj - 0.5))) / 3 / xstar
  prof <- vapply(theta, \(th) {
    k <- mean(log1p(-th * x))
    log(-th / k) - k - 1
  }, numeric(1))
  l_theta <- n_x * prof
  w_theta <- exp(l_theta - max(l_theta))
  w_theta <- w_theta / sum(w_theta)
  theta_hat <- sum(theta * w_theta)
  k <- mean(log1p(-theta_hat * x))
  (n_x * k + 10 * 0.5) / (n_x + 10)
}

# mvQuad 稀疏格點（Smolyak）點數的上界，不建格點就先算出來（d = 30、level 4 實際建格點要好幾分鐘）
#   上界 = Σ_{extra = 0}^{level − 1} [x^extra] (Σ_l m_l x^(l−1))^d
#   GHe（不巢狀）：m_l = l，各層的節點都算（不合併重複）。d ≥ 4 時和 mvQuad 實測相同
#     （d = 5：11、66、286、1001；d = 30：61、1891、39711）；d ≤ 3 時略多
#   nHe（巢狀）：m_l = 每層新增的節點數，一維點數 1, 3, 3, 7, 9, 9, 9, 9, 17, 19（verify_src 第 4 節）的差分
#     1, 2, 0, 4, 2, 0, 0, 0, 8, 2；巢狀時這就是聯集的點數（含理論權重 0 的點）
sparse_size <- function(d, level, rule = "GHe") {
  base <- if (rule == "nHe") {
    nhe_new <- c(1, 2, 0, 4, 2, 0, 0, 0, 8, 2)
    if (level > length(nhe_new)) stop("jaba_elgm: the nHe sparse grid goes up to level 10", call. = FALSE)
    nhe_new[seq_len(level)]
  } else {
    seq_len(level)
  }
  sum(vapply(0:(level - 1), \(extra) sparse_count(d, extra, base), numeric(1)))
}

# [x^extra] (Σ_l base_l x^(l−1))^d，用多項式乘法
sparse_count <- function(d, extra, base = seq_len(extra + 1)) {
  poly <- 1
  base <- c(base, numeric(max(0, extra + 1 - length(base))))[seq_len(extra + 1)]
  for (j in seq_len(d)) {
    nxt <- numeric(extra + 1)
    for (a in seq_along(poly)) {
      for (b in seq_len(extra + 2 - a)) nxt[a + b - 1] <- nxt[a + b - 1] + poly[a] * base[b]
    }
    poly <- nxt
  }
  poly[extra + 1]
}

#' Posterior expectation
#'
#' Computes `E[f(par) | y]`: with the quadrature of a `jaba_elgm()` fit with
#' `k > 1` (product or sparse grid), as the mean over the draws of a
#' `jaba_mcmc()` result, and over Gaussian draws for `jaba_elgm(k = 1)`.
#' `f` may return a vector.
#'
#' By default `f` gets the outer parameter vector on the estimation scale,
#' named by the summary labels (for example `b[2]`, `log(a[1])`): a `log_par`
#' parameter `v` arrives as log(v). So the posterior mean of `a[1]` is
#' `jaba_moment(fit, \(p) exp(p[["log(a[1])"]]))`, not `exp()` of the mean of
#' `log(a[1])`. With `values = TRUE`, `f` gets the list of values on the
#' original scale instead, as in [jaba_delta()]: `\(v) v$a[1]`.
#'
#' @param x A `jaba_bayes` object from `jaba_elgm()` or `jaba_mcmc()`.
#' @param f A function of the named parameter vector (or, with
#'   `values = TRUE`, of the list of values).
#' @param values Pass `f` the original-scale list of [jaba_values()] instead
#'   of the parameter vector.
#' @return The expectation (a vector of the length of `f()`'s value).
#' @export
jaba_moment <- function(x, f, values = FALSE) {
  check_bayes_result(x, "jaba_moment")
  par_names <- outer_labels(x$model)
  # values = TRUE：f 拿到 jaba_values() 那樣的原尺度清單（和 jaba_delta() 相同），否則是估計尺度的具名向量
  g <- if (isTRUE(values)) {
    vf <- values_function(structure(list(model = x$model, par = stats::setNames(numeric(length(par_names)),
      names(x$model$obj$par))), class = "jaba_fit"))
    function(p) f(vf(as.numeric(p)))
  } else {
    function(p) f(stats::setNames(as.numeric(p), par_names))
  }
  # MCMC 的抽樣、或 k = 1（高斯近似）：對抽樣取平均
  if (!is.null(x$draws) || is.null(x$quad) || x$k == 1) {
    dr <- if (!is.null(x$draws)) x$draws else jaba_draws(x, method = "gaussian")
    vals <- apply(dr, 1, g)
    if (is.null(dim(vals))) return(mean(vals))
    return(rowMeans(vals))
  }
  tr <- outer_transform(x$model$lower, x$model$upper)
  # 逐節點加權（和 aghq_summary() 同一組節點與權重）
  nd <- quad_nodes(x$quad, length(par_names))
  values <- apply(nd$u, 1, \(u) g(tr$to_x(as.numeric(u))))
  if (is.null(dim(values))) return(sum(values * nd$w))
  as.vector(values %*% nd$w)
}

# 貝氏結果才有後驗；傳錯物件時說清楚
check_bayes_result <- function(x, caller) {
  if (inherits(x, "jaba_bayes")) return(invisible(TRUE))
  hint <- if (inherits(x, "jaba_fit")) {
    "; this is a jaba_ml() fit: pass it to jaba_elgm() or jaba_mcmc() first, or use jaba_delta() for ML"
  } else {
    ""
  }
  stop(sprintf("%s: needs a result of jaba_elgm() or jaba_mcmc(), not a %s%s", caller, class(x)[1], hint),
    call. = FALSE)
}

# 外層參數的顯示名稱：log_par 標成 log(v)，pd_par 標成 chol(v)，ddirch 標成 alr(v)，和 obj$par 的尺度一致
#   多元素變數加上位置：log(a[1])、b[2]；矩陣用 nimble 的節點名稱（例如 b[2, 1]）
outer_labels <- function(model) {
  nm <- names(model$obj$par)
  lab <- nm
  ir <- model$ir
  for (v in unique(nm)) {
    sel <- which(nm == v)
    elem <- v
    if (length(sel) > 1 || !is.null(eng_map(model$obj)[[v]])) {
      # 估計元素的名稱（依參數向量的順序）
      nodes <- if (is.null(ir) || is.null(ir$vars[[v]])) character() else ir_elem_names(ir, v, model$idx[[v]])
      pos <- free_positions(model$obj, v)
      elem <- if (length(pos) == length(sel) && length(nodes) >= max(pos) &&
        !v %in% c(model$layers$pd_par, model$layers$simplex_par, model$layers$ordered_par)) {
        nodes[pos]
      } else if (v %in% model$layers$ordered_par && !is.null(ir$layer$transform[[v]]$info$blocks)) {
        blks_o <- ir$layer$transform[[v]]$info$blocks
        ord_pos <- unlist(blks_o, use.names = FALSE)
        if (length(ord_pos) == length(sel) && length(nodes) >= max(ord_pos)) {
          unlist(lapply(blks_o, \(b) {
            bn <- nodes[b]
            if (length(bn) > 1L) c(bn[1L], sprintf("log_gap(%s)", bn[-1L])) else bn
          }), use.names = FALSE)
        } else {
          sprintf("ordered(%s[%d])", v, seq_along(sel))
        }
      } else {
        sprintf("%s[%d]", v, seq_along(sel))
      }
    }
    lab[sel] <- if (v %in% model$layers$log_par) sprintf("log(%s)", elem) else
      if (v %in% model$layers$pd_par) sprintf("chol(%s)", elem) else
      if (v %in% model$layers$simplex_par) sprintf("alr(%s)", elem) else
      if (identical(model$ir$layer$transform[[v]]$kind, "logit")) sprintf("logit(%s)", elem) else elem
  }
  make.unique(lab)
}

# 同 aghq::normalize_logpost()（aghq 0.4.1）：GHe 格點依眾數與 Hessian 縮放，在每個節點算 log 後驗，
# 再加權 log-sum-exp 得 log p(y)。差別只在節點的求值可以用 parallel::mclapply() 分到多核心
# （fork 後各行程有自己的 TMB 物件；Windows 上 cores 只能是 1）。回傳結構和 aghq 相同
grid_normalize <- function(optres, k, basegrid = NULL, cores = 1L) {
  d <- length(optres$mode)
  thegrid <- if (is.null(basegrid)) {
    mvQuad::createNIGrid(dim = d, type = "GHe", level = k, ndConstruction = "product")
  } else {
    with(basegrid, mvQuad::createNIGrid(dim = dim, type = type, level = level, ndConstruction = ndConstruction))
  }
  # 稀疏格點的重複節點與零權重節點（E53）：mvQuad 只在節點浮點值完全相同時合併，GH 的中間節點是 ±1e-16
  # 而不是 0，所以同一點常出現好幾次（d = 16 level 4 約 8%）；另有理論上權重為 0 的點（d = 5 level 4：
  # 151 點中 40 點）。在標準化的格點上用容差合併、丟掉零權重，每個點只求值一次。仿射的 rescale 不改變分組
  base_nodes <- matrix(mvQuad::getNodes(thegrid), ncol = d)
  base_w <- as.vector(mvQuad::getWeights(thegrid))
  mvQuad::rescale(thegrid, m = optres$mode, C = Matrix::forceSymmetric(chol2inv(chol(optres$hessian))), dec.type = 2)
  nodes <- matrix(mvQuad::getNodes(thegrid), ncol = d)
  weights <- as.vector(mvQuad::getWeights(thegrid))
  key <- apply(round(base_nodes, 10) + 0, 1, paste, collapse = ",")
  grp <- match(key, unique(key))
  first <- !duplicated(grp)
  nodes <- nodes[first, , drop = FALSE]
  weights <- as.vector(tapply(weights, grp, sum))
  w_base <- as.vector(tapply(base_w, grp, sum))
  keep <- abs(w_base) > 1e-12 * sum(abs(w_base))
  nodes <- nodes[keep, , drop = FALSE]
  weights <- weights[keep]
  rows <- lapply(seq_len(nrow(nodes)), \(i) nodes[i, ])
  cores <- if (.Platform$OS.type == "windows") 1L else max(1L, as.integer(cores))
  logpost <- if (cores > 1 && length(rows) > cores) {
    unlist(parallel::mclapply(rows, optres$ff$fn, mc.cores = cores))
  } else {
    vapply(rows, optres$ff$fn, numeric(1))
  }
  nw <- as.data.frame(nodes)
  names(nw) <- paste0("theta", seq_len(d))
  nw$weights <- weights
  nw$logpost <- logpost
  ok <- is.finite(logpost)
  if (!all(ok)) {
    warning(sprintf("jaba_elgm: the log posterior is not finite at %d of %d grid points; they get weight 0",
      sum(!ok), length(ok)), call. = FALSE)
  }
  lw <- logpost[ok] + log(abs(nw$weights[ok]))
  sg <- sign(nw$weights[ok])
  top <- max(lw)
  signed_sum <- sum(sg * exp(lw - top))
  # 帶號總和 ≤ 0：負權重的項壓過正的，代表後驗離高斯太遠、這個格點近似極粗（Heiss & Winschel 2008 §3.4）。
  # 以前 log() 給 NaN、沒有說明（E54）
  if (!is.finite(signed_sum) || signed_sum <= 0) {
    stop(paste0("jaba_elgm: the sparse grid's signed sum of weights times posterior is not positive, so the grid ",
      "cannot approximate this posterior (it is far from Gaussian). Use grid = \"product\", a higher level, ",
      "or jaba_mcmc()"), call. = FALSE)
  }
  lognormconst <- top + log(signed_sum)
  nw$logpost_normalized <- logpost - lognormconst
  nw$logpost_normalized[!ok] <- -Inf
  # 相消比 κ = Σ|w p| / Σ w p：乘積格點是 1；稀疏格點大時，節點重用的動差與分位數不可靠
  cancel <- sum(exp(lw - top)) / signed_sum
  list(nodesandweights = nw, grid = thegrid, lognormconst = lognormconst, cancel = cancel)
}

# aghq 一維邊際的分位數（u 尺度）。aghq::compute_quantiles() 用左黎曼和累加內插的密度，CDF 的右端
# 不一定是 1（小 k、偏態大時差得多，H1 筆記的一維試算），分位數因此偏移。這裡用梯形法累加，
# 再除以總面積，讓 CDF 從 0 到 1（E49）
marginal_quantiles <- function(marg, probs) {
  pc <- aghq::compute_pdf_and_cdf(marg)
  theta <- pc$theta
  pdf <- pc$pdf
  ok <- is.finite(pdf)
  theta <- theta[ok]
  pdf <- pdf[ok]
  n <- length(theta)
  if (n < 2) return(rep(NA_real_, length(probs)))
  area <- cumsum(c(0, (pdf[-1] + pdf[-n]) / 2 * diff(theta)))
  if (!is.finite(area[n]) || area[n] <= 0) return(rep(NA_real_, length(probs)))
  cdf <- area / area[n]
  stats::approx(cdf, theta, xout = probs, ties = "ordered")$y
}

# 格點節點（u 尺度）與正規化後的權重：Σ w = 1。稀疏格點的權重可以是負的
quad_nodes <- function(quad, d) {
  nw <- if (inherits(quad, "aghq")) aghq::get_nodesandweights(quad) else quad$nodesandweights
  list(u = as.matrix(nw[, seq_len(d), drop = FALSE]), w = exp(nw$logpost_normalized) * nw$weights)
}

quantile_label <- function(quantiles, k) {
  if (k == 1) return(NULL)
  switch(quantiles, skew = "u-scale moments with a skewness correction (Cornish-Fisher)",
    marginal = "aghq one-dimensional marginals", sir = "importance sampling")
}

# 後驗摘要（原尺度）
#   k > 1：平均與 SD 用格點節點的加權動差（原尺度）。分位數依 quantiles：
#     skew：u 尺度的平均、SD、偏態給 Cornish–Fisher 分位數，再逐元素轉回原尺度（轉換單調），不用多算目標函數
#     marginal：aghq 的一維邊際（乘積格點；成本約 (d + 1) 倍）
#     sir：SIR 抽樣（jaba_draws()，每個提議點都要算一次目標函數）
#   k = 1：求積只有一點，動差會退化；改用 u 尺度的高斯近似，每個邊際用 1 維 Gauss–Hermite 算原尺度的動差
aghq_summary <- function(quad, optres, tr, par_names, k, grid = "product", quantiles = "skew") {
  u_mode <- optres$mode
  d <- length(u_mode)
  probs <- c(0.025, 0.5, 0.975)
  if (k == 1) {
    cov_u <- tryCatch(chol2inv(chol(optres$hessian)), error = function(e) NULL)
    if (is.null(cov_u) || any(!is.finite(diag(cov_u))) || any(diag(cov_u) <= 0)) {
      stop(paste0("jaba_elgm: the Hessian of the log posterior at the mode is not positive definite, so the ",
        "Gaussian approximation (k = 1) has no covariance; check the model, or use jaba_mcmc()"), call. = FALSE)
    }
    sd_u <- sqrt(diag(cov_u))
    gh <- gh_rule(31)
    one <- function(j, g) {
      vapply(u_mode[j] + sd_u[j] * gh$nodes, \(uj) {
        u <- u_mode
        u[j] <- uj
        g(tr$to_x(u)[j])
      }, numeric(1))
    }
    mean_x <- vapply(seq_along(u_mode), \(j) sum(gh$weights * one(j, identity)), numeric(1))
    mean_x2 <- vapply(seq_along(u_mode), \(j) sum(gh$weights * one(j, \(v) v^2)), numeric(1))
    var_x <- mean_x2 - mean_x^2
    qu <- lapply(seq_along(u_mode), \(j) u_mode[j] + sd_u[j] * stats::qnorm(probs))
  } else {
    nd <- quad_nodes(quad, d)
    x_nodes <- t(apply(nd$u, 1, tr$to_x))
    if (d == 1) x_nodes <- matrix(x_nodes, ncol = 1)
    mean_x <- colSums(nd$w * x_nodes)
    var_x <- colSums(nd$w * x_nodes^2) - mean_x^2
    if (quantiles == "marginal" && inherits(quad, "aghq")) {
      qu <- lapply(quad$marginals, marginal_quantiles, probs = probs)
    } else {
      # u 尺度的動差 → Cornish–Fisher：z + (z² − 1) γ / 6
      m_u <- colSums(nd$w * nd$u)
      c_u <- sweep(nd$u, 2, m_u)
      v_u <- colSums(nd$w * c_u^2)
      g_u <- colSums(nd$w * c_u^3) / pmax(v_u, 1e-300)^1.5
      g_u[!is.finite(g_u)] <- 0
      z <- stats::qnorm(probs)
      qu <- lapply(seq_len(d), \(j) {
        if (!is.finite(v_u[j]) || v_u[j] <= 0) return(rep(NA_real_, 3))
        m_u[j] + sqrt(v_u[j]) * (z + (z^2 - 1) * g_u[j] / 6)
      })
    }
  }
  # Smolyak 權重有負值：變異數可能算成負的，給 NA 並警告，不要靜默變成 0
  if (any(var_x < 0)) {
    warning(sprintf("jaba_elgm: the sparse grid gives a negative variance for %s; SD set to NA, use jaba_draws()",
      paste(par_names[var_x < 0], collapse = ", ")), call. = FALSE)
  }
  sd_x <- ifelse(var_x < 0, NA_real_, sqrt(pmax(var_x, 0)))
  # u → x 是單調的，但只有上界時 x = upper − exp(u) 是遞減：轉回後要排序，q025 才不會和 q975 對調
  # （jaba.torch 研究組 2026-12-07 回報，normal(..., upper = 0) 這類只有上界的參數）
  q_mat <- t(vapply(seq_along(qu), \(j) {
    q_x <- vapply(qu[[j]], \(qq) {
      if (!is.finite(qq)) return(NA_real_)
      u <- u_mode
      u[j] <- qq
      tr$to_x(u)[j]
    }, numeric(1))
    if (all(is.finite(q_x))) q_x <- sort(q_x)
    q_x
  }, numeric(3)))
  data.frame(par = par_names, mean = mean_x, sd = sd_x, q025 = q_mat[, 1], q500 = q_mat[, 2], q975 = q_mat[, 3],
    row.names = NULL)
}

#' Full Bayes with tmbstan
#'
#' Runs NUTS on the outer parameters through `tmbstan::tmbstan()`. With
#' `laplace = TRUE` the `random` layer stays Laplace-integrated (ELGM-style
#' hybrid); with `laplace = FALSE` (default) the `random` effects are sampled
#' as well. `sr` and `marginalize` are always integrated exactly inside the
#' objective. Bounds come from the model.
#'
#' Long runs (many chains or iterations) can take minutes to hours.
#'
#' @param model A `jaba_model` built with `bayes = TRUE`.
#' @param chains,iter,warmup,seed Passed to `tmbstan()`.
#' @param laplace Keep the `random` layer Laplace-integrated.
#' @param init Passed to `tmbstan()`; `"par"` starts from the model's
#'   starting values.
#' @param ... Further arguments for `tmbstan()` (for example `cores`,
#'   `control`).
#' @return An object of class `jaba_bayes` with the stanfit (`$stanfit`) and a
#'   summary table of the outer parameters (`$summary`).
#' @noRd
jaba_stan <- function(model, chains = 4, iter = 2000, warmup = floor(iter / 2), seed = 1, laplace = FALSE,
                      init = "par", ...) {
  check_bayes(model, "jaba_mcmc")
  if (!requireNamespace("tmbstan", quietly = TRUE)) stop("jaba_mcmc: method = \"stan\" needs the tmbstan package")
  obj <- model$obj
  lower <- model$lower
  upper <- model$upper
  n_random <- length(eng_random_index(obj))
  rnd <- eng_random_index(obj)
  outer_pos <- if (n_random > 0) setdiff(seq_along(eng_full_par(obj)), rnd) else seq_along(obj$par)
  # 沒有內層時兩者相同；tmbstan 1.2.1 的 laplace = TRUE 會執行 last.par.best[-NULL] 而出錯（E2）
  if (laplace && n_random == 0) {
    message("jaba_mcmc: the model has no `random` or `sr` layer, so laplace = TRUE is the same as FALSE; using FALSE")
    laplace <- FALSE
  }
  # 外層參數不一定排在前面（jaba_rtmb() 的參數清單可以先列 random）：界限依位置放
  if (!laplace && n_random > 0) {
    lower_full <- rep(-Inf, length(eng_full_par(obj)))
    upper_full <- rep(Inf, length(eng_full_par(obj)))
    lower_full[outer_pos] <- lower
    upper_full[outer_pos] <- upper
    lower <- lower_full
    upper <- upper_full
  }
  # init = "par"：第 1 條鏈從 u 尺度的後驗眾數開始，其餘從眾數用 N(0, 4 H⁻¹) 抖開（E25；和 jaba_mh() 的
  # jitter = 2 相同的 proposal_chol()）。四條鏈同一個起點時，翻號、類別標籤交換這類多峰會被 R-hat 漏掉：
  # 每條鏈都在同一個峰裡，R-hat 是完美的 1.00（doc1 §6.3(4)，Hanada & Matsuura Fig. 6.9）。
  # laplace = FALSE 時 random 的起點是眾數處的內層眾數
  if (identical(init, "par")) {
    init <- tryCatch(stan_inits(model, chains, laplace, seed), error = function(e) {
      init_vec <- if (laplace) obj$par else eng_full_par(obj)
      rep(list(unname(init_vec)), chains)
    })
    # tmbstan 把起始值轉成純量時，Stan 要的是長度 1 的向量，只有一個參數會失敗
    # （"no more scalars to read"）；這時改用 Stan 的隨機起點
    if (length(init[[1]]) == 1) init <- "random"
  }
  t0 <- proc.time()[["elapsed"]]
  fit <- tmbstan::tmbstan(obj, chains = chains, iter = iter, warmup = warmup, seed = seed, laplace = laplace,
    lower = lower, upper = upper, init = init, ...)
  sec <- proc.time()[["elapsed"]] - t0
  draws <- as.matrix(fit)
  cols <- if (laplace) seq_along(obj$par) else outer_pos
  outer <- draws[, cols, drop = FALSE]
  colnames(outer) <- outer_labels(model)
  smry <- rstan::summary(fit)$summary[cols, , drop = FALSE]
  # 欄名和 MH 的摘要相同（ess），print() 的「ESS 低於 400」提醒才看得到
  summary_tab <- data.frame(par = outer_labels(model), mean = colMeans(outer), sd = apply(outer, 2, stats::sd),
    q025 = apply(outer, 2, stats::quantile, 0.025), q500 = apply(outer, 2, stats::median),
    q975 = apply(outer, 2, stats::quantile, 0.975), ess = smry[, "n_eff"], rhat = smry[, "Rhat"],
    mcse = smry[, "se_mean"], row.names = NULL)
  structure(list(model = model, stanfit = fit, method = sprintf("tmbstan (NUTS, laplace = %s)", laplace),
    summary = summary_tab, draws = outer, sec = sec, k = NA), class = "jaba_bayes")
}

# tmbstan 每條鏈的起點（見 jaba_stan()）。tmbstan 在原尺度（有界）上收起始值
stan_inits <- function(model, chains, laplace, seed) {
  obj <- model$obj
  tr <- outer_transform(model$lower, model$upper)
  mo <- outer_mode(model, obj$par, list(), "jaba_mcmc")
  u_mode <- mo$opt$par
  r_prop <- proposal_chol(outer_ff(model)$ff, u_mode)
  local_seed(seed)
  lapply(seq_len(chains), \(ch) {
    u <- if (ch == 1) u_mode else u_mode + 2 * as.vector(stats::rnorm(length(u_mode)) %*% r_prop)
    x <- tr$to_x(u)
    if (laplace) return(unname(x))
    # random 放在這個外層值的內層眾數（不是 jitter 前的）
    obj$fn(x)
    full <- eng_last_par(obj)
    full[setdiff(seq_along(full), eng_random_index(obj))] <- x
    unname(full)
  })
}

#' Draws of the outer parameters
#'
#' * `jaba_mcmc()` results: the MCMC draws.
#' * `method = "gaussian"` (default for `jaba_elgm(k = 1)`): draws from the Gaussian
#'   approximation on the unconstrained scale, mapped back (this is what EB
#'   assumes).
#' * `method = "sir"` (default for `jaba_elgm()` with `k > 1`): sampling
#'   importance resampling. The proposal is centred at the mode with the
#'   inverse Hessian, inflated by `inflate`, as an equal mixture of a Gaussian
#'   and a t with 6 degrees of freedom, drawn in antithetic pairs (the same
#'   sampler as the check in `$checks`). The weights use the model's log
#'   posterior (inner layers already integrated). `5 * n` proposals are drawn
#'   and `n` resampled; attribute `ess` is the effective sample size of the
#'   `5 * n` weights, so it can exceed `n`, and attribute `pareto_k` the
#'   Pareto k of the weights.
#'
#' Variables in `log_par` stay on the log scale and `pd_par` on the
#' log-Cholesky scale, as in `model$obj$par`.
#'
#' @param x A `jaba_bayes`.
#' @param n Number of draws for `jaba_elgm()` results.
#' @param method `"auto"`, `"gaussian"` or `"sir"` (`jaba_elgm()` results only).
#' @param inflate Variance inflation of the importance proposal.
#' @param seed Random seed; the global RNG state is restored on exit.
#' @param cores Evaluate the SIR proposals on this many cores
#'   (`parallel::mclapply()`; not on Windows).
#' @return A matrix, one row per draw.
#' @export
jaba_draws <- function(x, n = 4000, method = c("auto", "gaussian", "sir"), inflate = 1.5, seed = 1, cores = 1L) {
  check_bayes_result(x, "jaba_draws")
  if (!is.null(x$draws)) {
    if (!missing(n) || !missing(method)) warning("jaba_draws: `n` and `method` are ignored for jaba_mcmc() results")
    return(x$draws)
  }
  method <- match.arg(method)
  local_seed(seed)
  # SIR 在每個提案點呼叫 fn()：結束時還原 obj 的狀態（E3）
  state <- eng_state_save(x$model$obj)
  on.exit(eng_state_restore(x$model$obj, state), add = TRUE)
  if (method == "auto") method <- if (x$k == 1) "gaussian" else "sir"
  use_sir <- method == "sir"

  tr <- outer_transform(x$model$lower, x$model$upper)
  d <- length(x$mode_u)
  ess <- NA_real_
  k_hat <- NA_real_
  if (use_sir) {
    is <- is_sample(x$optresults, 5 * n, cores = cores, inflate = inflate)
    if (is.null(is)) stop("jaba_draws: the importance weights are all zero or not finite", call. = FALSE)
    ess <- is$ess
    k_hat <- is$pareto_k
    if (ess < n / 10 || isTRUE(k_hat > is$k_max)) {
      warning(sprintf(paste0("jaba_draws: SIR effective sample size %.0f of %d proposals, Pareto k %.2f; the draws ",
        "may be poor (check with jaba_mcmc())"), ess, is$n_draw, k_hat), call. = FALSE)
    }
    pick <- sample.int(is$n_draw, n, replace = TRUE, prob = exp(is$lw - max(is$lw)))
    u_prop <- is$u[pick, , drop = FALSE]
  } else {
    z <- matrix(stats::rnorm(n * d), n, d)
    u_prop <- sweep(z %*% t(cov_factor(x$optresults$hessian)), 2, x$mode_u, "+")
  }
  out <- t(apply(u_prop, 1, tr$to_x))
  if (d == 1) out <- matrix(out, ncol = 1)
  colnames(out) <- outer_labels(x$model)
  attr(out, "ess") <- ess
  attr(out, "pareto_k") <- k_hat
  out
}

#' @export
print.jaba_bayes <- function(x, digits = 4, ...) {
  cat("jaba", x$method, "\n")
  if (!is.null(x$model$layers)) describe_layers(x$model)
  if (!is.null(x$log_ml)) {
    cat(sprintf("  log evidence log p(y) %.4f (includes the priors)\n", x$log_ml))
    if (has_flat_prior(x$model)) {
      cat("  note: a prior is improper (dflat), so log p(y) is defined only up to a constant; do not compare it across models\n")
    }
  }
  cat(sprintf("  %.2f s\n", x$sec))
  print(x$summary, digits = digits, row.names = FALSE)
  for (v in names(x$discrete)) {
    tab <- x$discrete[[v]]
    tab <- tab[tab$prob > 0, , drop = FALSE]
    cat(sprintf("  %s (posterior frequencies):\n", v))
    print(tab, digits = digits, row.names = FALSE)
  }
  if (!is.null(x$quantile_source)) {
    cat("  quantiles:", x$quantile_source, "\n")
  }
  if (!is.null(x$summary_orig)) {
    cat("  on the original scale (mean and SD of v itself, not exp of the log-scale mean):\n")
    print(x$summary_orig, digits = digits, row.names = FALSE)
  }
  ck <- x$checks
  if (!is.null(ck)) {
    # E6：hess_cond 是縮放後 Hessian 的特徵值「比」；Skrondal (§5.2.5) 的條件數是比的平方根，兩個都印
    cat(sprintf(paste0("  checks: distance to the mode %.2g joint SEs (Newton decrement; max |gradient| %.2g); ",
      "scaled Hessian eigenvalue ratio %.3g (square root %.3g)\n"), ck$newton_decrement %||% NA_real_, ck$max_grad,
      ck$hess_cond, sqrt(ck$hess_cond)))
    if (!is.null(ck$pareto_k)) {
      # E46：格點與 IS 的差以 IS 的 SE 為單位（z 分數）。SE 只在 Pareto k 低於門檻時可信
      cat(sprintf(paste0("  importance sampling (%d draws at the mode): log p(y) %.4f (SE %.2g), the grid ",
        "differs by %.3g (%.1f SE); Pareto k %.2f\n"), ck$is_draws, ck$is_log_ml, ck$is_se, ck$log_ml_change,
        ck$log_ml_change / ck$is_se, ck$pareto_k))
      if (isTRUE(ck$pareto_k > ck$pareto_k_max)) {
        cat(sprintf(paste0("  note: Pareto k is above %.2f, so the importance-sampling check is not reliable: the ",
          "posterior is far from Gaussian (check with jaba_mcmc())\n"), ck$pareto_k_max))
      } else if (isTRUE(abs(ck$log_ml_change) > max(0.1, 3 * ck$is_se))) {
        cat(paste0("  note: log p(y) on the grid differs from importance sampling; use a larger k (product grid) ",
          "or level (sparse grid), or check with jaba_mcmc() (the summaries may change too)\n"))
      }
    }
    if (ck$n_nonfinite > 0) cat(sprintf("  note: %d of %d grid points had a non-finite log posterior (weight 0)\n",
      ck$n_nonfinite, ck$n_nodes))
    # 相消比大：正負權重的項大量相消，log p(y) 可能仍準，但由節點算的 SD 與分位數不可靠（doc1 §9 第 4 項）。
    # 對精確的高斯，GHe 稀疏格點的比值本身就是 Σ|w|：d = 5 level 3 是 41、d = 16 level 4 是 4991（該例 SD 平均
    # 低 4.1%）；nHe 在 d = 16 level 4 是 129（SD 平均低 1.4%，和高斯 k = 1 相當）。門檻放在 1000
    if (isTRUE(ck$weight_cancel > 1000)) {
      cat(sprintf(paste0("  note: the sparse grid's positive and negative terms cancel (ratio %.3g); means, SDs ",
        "and quantiles from the nodes may be off. Use quantiles = \"sir\" or jaba_draws(method = \"sir\")\n"),
        ck$weight_cancel))
    }
  }
  # E45：尾巴探測標出的參數。k 小時 GH 只對「高斯乘低次多項式」精確，分位數在這些軸上最不準
  if (length(ck$tail_flagged) > 0) {
    cat(sprintf(paste0("  note: the log posterior is not Gaussian 2-3 SDs from the mode along %s (see ",
      "$checks$tail_ratio)%s\n"), paste(ck$tail_flagged, collapse = ", "),
      if (isTRUE(x$k <= 5) && !isTRUE(x$quantiles == "sir")) "; consider quantiles = \"sir\"" else ""))
  }
  # E47：反轉參數順序後 log p(y) 變得比 IS 的 SE 還多
  if (is.numeric(ck$order_change) && isTRUE(abs(ck$order_change) > (ck$is_se %||% 0.01))) {
    cat(sprintf(paste0("  note: reversing the order of the parameters changes log p(y) by %.3g (the grid is placed ",
      "by a Cholesky factor, so it depends on the order); use a larger k\n"), ck$order_change))
  }
  if (!is.null(ck$laplace_is)) {
    li <- ck$laplace_is
    cat(sprintf(paste0("  Laplace layer corrected by importance sampling (%d draws at %d points): the correction moves ",
      "the mode by up to %.2g posterior SDs; smallest ESS/draws %.2f\n"), li$n_draw, 2L * length(li$slope) + 1L,
      max(abs(li$shift_sd)), li$ess))
    if (isTRUE(li$ess < 0.05)) {
      cat("  note: the importance weights are very uneven, so the correction is noisy; use more draws (laplace_is)\n")
    }
  }
  if (isTRUE(x$k == 1)) cat("  note: Gaussian approximation; SDs may be too small. Check with jaba_elgm(k = 3) or jaba_draws(method = \"sir\").\n")
  if (!is.null(x$summary$rhat) && any(x$summary$rhat > 1.01, na.rm = TRUE)) {
    cat("  note: some R-hat values are above 1.01; run more iterations (iter =)\n")
  }
  if (!is.null(x$summary$ess) && any(x$summary$ess < 400, na.rm = TRUE)) {
    cat("  note: some effective sample sizes are below 400; run more iterations (iter =)\n")
  }
  # E23：眾數減去樣本 log 後驗的平均。後驗近似常態時 −2 (lp − lp_mode) ~ χ²_d，平均 d/2（doc1 §6.3）
  lc <- x$lp_check
  if (!is.null(lc) && is.finite(lc$gap)) {
    cat(sprintf(paste0("  log posterior: the mode is %.2f above the mean of the draws (about d/2 = %.1f when the ",
      "posterior is near Gaussian)\n"), lc$gap, lc$gap_ref))
    if (lc$gap < 0) {
      cat("  note: the draws are on average above the mode, so the mode search missed the maximum\n")
    }
  }
  invisible(x)
}

# 外層有平坦（improper）先驗
has_flat_prior <- function(model) {
  ir <- model$ir
  if (is.null(ir)) return(FALSE)
  rows <- ir_var_rows(ir, intersect(model$layers$fixed, names(ir$vars)))
  rows <- rows[ir$row_stoch[rows]]
  any(ir_row_dist(ir, rows) %in% c("dflat", "dhalfflat"))
}
