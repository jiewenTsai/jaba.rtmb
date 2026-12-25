# 潛在變數的後驗不只一個峰（logit = b + a * theta^2、abs(theta)、展開模式）：
# 適應性求積把點放在一個峰附近，另一個峰的質量就漏掉，對數概似可以差 0.1 到 0.7 而沒有任何訊息。
# 每次適應性求積收斂後，在估計值沿潛在變數的整個範圍掃一次，數峰：
# - 每個單位只有一個求積變數、沒有 Laplace 層：改用涵蓋所有峰的固定格點重估（數字是對的）
# - 其他情形：警告
# 同一次掃描也給積分的對照值（一維時）：theta 的曲線很陡時（plogis(k * theta)、斜率跑向無限大）只有一個峰，
# 但求積點之間的台階漏掉了。steep_check() 比較兩者，差太多時同樣改用固定格點

# 求積元素的先驗平均與 SD（dnorm 以外的分配是 NA）
sr_prior_scale <- function(model, vals, gids) {
  ir <- model$ir
  up <- ir_ancestors(ir, gids)
  vv <- ir_calculate(ir, up[!ir$row_stoch[up]], utils::modifyList(ir$values, vals))
  is_norm <- ir_row_dist(ir, gids) %in% "dnorm"
  get <- \(nm) vapply(seq_along(gids), \(i) if (!is_norm[i]) NA_real_ else
    tryCatch(as.numeric(ir_row_param(ir, gids[i], nm, vv))[1], error = \(e) NA_real_), numeric(1))
  list(mean = get("mean"), sd = get("sd"))
}

# 在外層值 par 掃描。回傳 list(n_multi = 不只一個峰的單位數, n_unit, vars, ll = 積掉後的對數概似（一維時）,
# grid = 每個 sr 變數涵蓋全部峰的格點)，或 NULL（掃不了）
# dens：掃描點的密度倍數。沒有求積變數時掃 Laplace 的變數
scan_peaks <- function(model, par, max_dim = 6, dens = 1) {
  ir <- model$ir
  latent <- c(model$layers$random, model$layers$sr)
  sr <- if (length(model$layers$sr) > 0) model$layers$sr else model$layers$random
  ul <- unit_labels(ir, sr, model$layers$marginalize, model$idx)
  elem_unit <- ul$elem_unit
  n_unit <- ul$n_unit
  dims <- tabulate(elem_unit, n_unit)
  if (max(dims) > max_dim || anyNA(ul$elem_gid)) return(NULL)
  lap <- unit_laplace(model, par)
  lap$fn(par)
  full <- eng_last_par(lap)
  rnd <- eng_random_index(lap)
  hess <- eng_inner_hessian(lap, full)
  u_mode <- unname(full[rnd])
  # last.par 的順序照參數清單；照 latent 的順序排
  pos <- unlist(lapply(latent, \(v) which(names(full)[rnd] == v)))
  h_d <- as.vector(Matrix::diag(hess))[pos]
  u_mode <- u_mode[pos]
  if (!all(is.finite(u_mode))) return(NULL)
  is_sr <- length(u_mode) - length(elem_unit) + seq_along(elem_unit)
  h_d <- h_d[is_sr]
  width <- ifelse(is.finite(h_d) & h_d > 0, 1 / sqrt(abs(h_d)), NA)
  vals <- transform_values(ir, fit_full_par(list(model = model, par = par)))$values[model$layers$fixed]
  ps <- sr_prior_scale(model, vals, ul$elem_gid)
  width <- ifelse(is.na(width), ifelse(is.na(ps$sd), 1, ps$sd), pmin(width, ps$sd, na.rm = TRUE))
  center <- u_mode[is_sr]
  lo <- pmin(center - 8 * width, ps$mean - 8 * ps$sd, na.rm = TRUE)
  hi <- pmax(center + 8 * width, ps$mean + 8 * ps$sd, na.rm = TRUE)
  n_pt <- min(1001, max(33, ceiling(max((hi - lo) / width) * 2) + 1)) * dens
  f_unit <- model$make_unit_f(ul$unit_gid, n_unit)
  build <- casewise_par_builder(list(model = model, par = par), latent)
  tape <- RTMB::MakeTape(function(u) f_unit(build(par, u)), u_mode)
  # 單位內的第幾個元素
  slot <- stats::ave(seq_along(elem_unit), elem_unit, FUN = seq_along)
  multi <- rep(FALSE, n_unit)
  for (j in seq_len(max(dims))) {
    e <- which(slot == j)
    b <- elem_unit[e]
    ll <- vapply(seq_len(n_pt), \(t) {
      u <- u_mode
      u[is_sr[e]] <- lo[e] + (hi[e] - lo[e]) * (t - 1) / (n_pt - 1)
      v <- tape(u)
      c(v[b], v[n_unit + 1])
    }, numeric(length(e) + 1))
    other <- ll[length(e) + 1, 1]
    ll <- ll[seq_along(e), , drop = FALSE]
    ll[!is.finite(ll)] <- -Inf
    multi[b] <- multi[b] | apply(ll, 1, has_peaks)
  }
  out <- list(n_multi = sum(multi), n_unit = n_unit, n_pt = n_pt, vars = unique(sub("\\[.*$", "", ul$elem_name)))
  if (max(dims) == 1) {
    top <- row_max(ll)
    integral <- \(k) sum(top + log(rowSums(exp(ll[, k, drop = FALSE] - top)) * (hi[e] - lo[e]) * k_step(k) / (n_pt - 1))) + other
    k_step <- \(k) if (length(k) > 1) k[2] - k[1] else 1
    out$ll <- integral(seq_len(n_pt))
    # 只用一半的點也給同一個值，掃描才夠細
    out$own <- abs(out$ll - integral(seq(1, n_pt, 2)))
  }
  var_of <- rep(sr, lengths(eng_par_list(lap, par)[sr]))
  out$range <- lapply(stats::setNames(sr, sr), \(v) {
    s <- var_of == v
    c(lo = min(lo[s]), hi = max(hi[s]), step = min(width[s]) / 2)
  })
  out
}

row_max <- function(x) x[cbind(seq_len(nrow(x)), max.col(x, ties.method = "first"))]

# 一列對數密度有沒有兩個以上算得上的峰：高度在最高峰的 12 以內，兩峰之間至少低 0.05
has_peaks <- function(x) {
  x <- x[is.finite(x) & x > max(x) - 14]
  n <- length(x)
  if (n < 3) return(FALSE)
  # 從左到右、從右到左的最高點，較低者比目前的值高多少，就是谷的深度
  left <- cummax(x)
  right <- rev(cummax(rev(x)))
  valley <- pmin(left, right) - x
  any(valley > 0.05 & pmin(left, right) > max(x) - 12)
}

wide_grid_of <- function(range, dens = 1) {
  lapply(range, \(r) {
    n <- min(601, max(61, ceiling((r[["hi"]] - r[["lo"]]) / r[["step"]]) + 1)) * dens
    seq(r[["lo"]], r[["hi"]], length.out = n)
  })
}
# 現有的格點 g 對新的範圍夠不夠寬、夠不夠細
wide_grid_ok <- function(g, range) {
  all(mapply(\(x, r) min(x) <= r[["lo"]] * 0.9 + mean(x) * 0.1 && max(x) >= r[["hi"]] * 0.9 + mean(x) * 0.1 &&
    diff(x[1:2]) <= 2 * r[["step"]], g, range[names(g)]))
}

# 掃描看到不只一個峰，而且積分和求積的結果不同
peaks_matter <- \(fit, scan) !is.null(scan) && scan$n_multi > 0 && !isTRUE(abs(scan$ll + fit$nll) < 0.001)

# 適應性求積的結果 fit：只有一個峰時回傳 NULL（沿用 fit），否則回傳固定格點的結果或警告
peak_check <- function(model, base, fit, start0, control, scan) {
  if (is.null(scan) || scan$n_multi == 0) return(NULL)
  what <- sprintf("the distribution of `%s` given the data has more than one peak in %d of %d units",
    paste(scan$vars, collapse = "`, `"), scan$n_multi, scan$n_unit)
  if (is.null(scan$ll) || length(model$layers$random) > 0) {
    warning(sprintf(paste0("jaba_ml: %s. The quadrature points sit around one peak, so the log-likelihood and the ",
      "estimates can be wrong. Check with cond_gibbs() of the package jaba"), what), call. = FALSE)
    return(NULL)
  }
  if (!peaks_matter(fit, scan)) return(NULL)
  wide <- wide_refit(model, base, fit, start0, control, scan, tol = 0.001)
  if (is.null(wide)) {
    warning(sprintf(paste0("jaba_ml: %s. Quadrature points around one peak miss the others, and a fixed grid did not ",
      "give a stable value either, so the log-likelihood and the estimates can be wrong. Check with cond_gibbs() of ",
      "the package jaba"), what), call. = FALSE)
    return(NULL)
  }
  message(sprintf("jaba_ml: %s, so quadrature points around one peak would miss the others; using a fixed grid (%s)", what,
    grid_text(wide$model$wide_grid)))
  wide
}

grid_text <- \(grid) paste(sprintf("%s: %d points from %.3g to %.3g", names(grid), lengths(grid), vapply(grid, min, 0),
  vapply(grid, max, 0)), collapse = "; ")

# 用涵蓋整個後驗的固定格點重估，加密到積分不再改變（和掃描的積分差在 tol 以內）。
# 斜率跑向無限大時台階落在兩個格點之間，再密也到不了 tol：差在 accept 以內的最好一次也可以用。都做不到時回傳 NULL
wide_refit <- function(model, base, fit, start0, control, scan, tol, start_dens = 1, accept = tol) {
  refit <- function(start, grid) {
    m <- base
    m$obj <- fixed_grid_obj(model, start, grid)
    suppressWarnings(jaba_ml(m, start = start, control = control))
  }
  range <- scan$range
  best <- NULL
  kept <- NULL
  error_of <- \() if (is.null(scan$ll)) Inf else abs(scan$ll + best$nll)
  # 有折角的後驗（abs()）梯形法的誤差是格距的平方：一般的密度不夠時加密
  for (dens in c(1, 4, 12, 48)[c(1, 4, 12, 48) >= start_dens]) {
    for (r in 1:4) {
      grid <- wide_grid_of(range, dens)
      if (r == 1 && too_many_points(model, grid)) return(kept$fit)
      # 第一輪也從原來的起始值估一次：適應性求積可能停在不好的地方
      starts <- if (is.null(best)) list(fit$par, start0) else list(best$par)
      fits <- lapply(starts, \(s) tryCatch(refit(s, grid), error = function(e) NULL))
      fits <- Filter(\(f) !is.null(f) && is.finite(f$nll), fits)
      if (length(fits) == 0) break
      best <- fits[[which.min(vapply(fits, `[[`, numeric(1), "nll"))]]
      scan <- tryCatch(scan_peaks(model, best$par, dens = 2 * dens), error = function(e) NULL)
      if (is.null(scan) || wide_grid_ok(grid, scan$range)) break
      range <- scan$range
    }
    if (is.null(best)) break
    err <- error_of()
    if (isTRUE(err < min(accept, kept$err))) kept <- list(err = err, fit = wide_result(best, model, grid))
    if (isTRUE(err < tol)) break
  }
  kept$fit
}

wide_result <- function(best, model, grid) {
  best$model$wide_grid <- grid
  best$model$sr_adaptive <- NULL
  best$model$skip_grid_check <- NULL
  best$model$laplace_obj <- model$obj
  best$model$sr_units <- model$sr_units
  best$rounds_settled <- TRUE
  best
}

# 只有 sr 時 TMB::SR 的記憶體隨資料筆數成長，和格點數無關，但時間隨格點數成長：太大就不加密
too_many_points <- \(model, grid) sum(model$ir$row_obs) * max(lengths(grid)) > 2e7

# 積分差多少才算錯。求積可以重估成對的值，門檻小（一般的 2PL、7 點以上，差在 0.01 以內）；
# Laplace 只能警告，差 0.1（資料多時每單位 0.001，最多 1）以上才說
integral_tol <- \(n_unit, laplace = FALSE) {
  if (laplace) max(0.1, min(1, 0.001 * n_unit)) else max(0.02, min(0.5, 0.0002 * n_unit))
}

# 估計值上的積分（掃描的梯形法），加密到自己的誤差（own）比 tol 或比和 nll 的差小得多為止。
# 回傳掃描結果，或 NULL（多維、算不出來、曲線幾乎是跳的，加密了還是分不出來）。scan：已經做過的 dens = 1 的掃描
scan_integral <- function(model, par, nll, tol, scan) {
  for (dens in c(1, 4, 16, 64)) {
    if (dens > 1) {
      if (dens * scan$n_pt * sum(model$ir$row_obs) > 1e8) return(NULL)
      n_pt <- scan$n_pt
      scan <- tryCatch(scan_peaks(model, par, max_dim = 1, dens = dens), error = function(e) NULL)
      if (!is.null(scan)) scan$n_pt <- n_pt
    }
    if (is.null(scan$ll) || !is.finite(scan$ll)) return(NULL)
    if (scan$own < max(tol, abs(scan$ll + nll)) / 5) return(c(scan, list(dens = dens)))
  }
  NULL
}

# 求積的結果 fit 在估計值和細格點的積分差太多時：用固定格點重估，不行就警告差多少。沒問題時回傳 NULL
# told：peak_check() 已經說過結果不可靠。要由呼叫者給：粗的掃描看不到峰、加密後才看到時，還沒有人說過
steep_check <- function(model, base, fit, start0, control, scan, told = FALSE) {
  bends <- curved_in(model$ir, model$layers$sr, bends_only = TRUE)
  if (length(model$layers$random) > 0) {
    if (bends) warn_unchecked(model$layers$sr)
    return(NULL)
  }
  tol <- integral_tol(model$sr_units$ul$n_unit)
  one_dim <- !is.null(scan$ll)
  if (one_dim) scan <- scan_integral(model, fit$par, fit$nll, tol, scan)
  if (is.null(scan$ll)) {
    if (one_dim && bends && !told) warn_unchecked(model$layers$sr)
    return(if (!one_dim) finer_check(model, fit, scan, bends))
  }
  gap <- -fit$nll - scan$ll
  if (abs(gap) <= tol || told) return(NULL)
  what <- sprintf(paste0("jaba_ml: the quadrature points are too far apart for the distribution of `%s` given the data ",
    "(steep curves or bends), and the log-likelihood at the estimate is %.2g too %s"),
    paste(scan$vars, collapse = "`, `"), abs(gap), if (gap > 0) "high" else "low")
  wide <- wide_refit(model, base, fit, start0, control, scan, tol = tol / 5, start_dens = min(scan$dens, 4),
    accept = tol)
  # 和模式的起始值比：點數加倍重估時 start0 是上一次的估計值
  far <- outer_labels(model)[abs((wide %||% fit)$par - model$obj$par) > 5]
  if (!is.null(wide)) {
    what <- paste0(what, "; using a fixed grid (", grid_text(wide$model$wide_grid), ")")
    if (length(far) == 0 || isTRUE(model$bayes)) {
      message(what)
    } else {
      warning(what, ". ", paste(utils::head(far, 5), collapse = ", "), " moved far from the starting values, as when an ",
        "estimate runs to infinity: do not interpret them. Priors, method = \"map\", keep them finite", call. = FALSE)
    }
    return(wide)
  }
  warning(what, sprintf(". A fixed grid did not give a stable value either, so the estimates can be wrong too.%s Use more points, |> quadrature(points = )%s",
    if (length(far) == 0) "" else sprintf(" %s moved far from the starting values, as when an estimate runs to infinity.",
      paste(utils::head(far, 5), collapse = ", ")),
    if (isTRUE(model$bayes)) "" else ", or priors that keep the estimates finite, method = \"map\""), call. = FALSE)
  NULL
}

# 每單位兩維以上：用 1.5 倍的點數在估計值重算（只求值，不重估）。差太多時，二維的再用細格點量真正差多少
# （曲線很陡時，多幾個求積點也還是錯的，兩者的差會低估），然後警告
# bends：式子裡有潛在變數的 max()、min()、abs()，兩種點數可能差不多地錯，二維的一律和細格點比
finer_check <- function(model, fit, scan, bends = FALSE) {
  q <- model$sr_adaptive
  ul <- model$sr_units$ul
  dim_u <- max(tabulate(ul$elem_unit))
  tol <- integral_tol(ul$n_unit)
  if (dim_u < 2) return(NULL)
  # 固定格點的結果（grid()、grid_fallback()）沒有點數可以加，直接和細格點比
  adaptive <- is.null(fit$grid_fallback) && !is.null(q)
  gap <- 0
  checked <- FALSE
  if (adaptive) {
    q_fine <- ceiling(1.5 * q)
    if (q_fine^dim_u <= 1500) gap <- -fit$nll - tryCatch(quadrature_ll(model, fit$par, q_fine), error = function(e) NA_real_)
    checked <- q_fine^dim_u <= 1500 && is.finite(gap)
    if (!isTRUE(abs(gap) > tol) && !bends) return(NULL)
  }
  size <- sprintf("differs by %.2g from the value with %d points", abs(gap), ceiling(1.5 * q))
  if (dim_u == 2 && !is.null(scan)) {
    box <- tryCatch(box_integral(model, fit$par, scan), error = function(e) NULL)
    if (!is.null(box) && is.finite(box$ll) && box$own < max(tol, abs(box$ll + fit$nll))) {
      checked <- TRUE
      gap <- -fit$nll - box$ll
      size <- sprintf("is about %.2g too %s", abs(gap), if (gap > 0) "high" else "low")
    }
  }
  if (bends && !checked) warn_unchecked(model$layers$sr)
  if (!isTRUE(abs(gap) > tol)) return(NULL)
  warning(sprintf(paste0("jaba_ml: the %s are too far apart for the distribution of `%s` given the data: the ",
    "log-likelihood at the estimate %s, and the estimates can be wrong too. Use more %s, or ",
    "check with cond_ecm() of the package jaba"), if (is.null(q)) "grid nodes" else "quadrature points",
    paste(unique(sub("\\[.*$", "", ul$elem_name)), collapse = "`, `"), size,
    if (is.null(q)) "nodes, |> grid(nodes = )" else "points, |> quadrature(points = )"), call. = FALSE)
  NULL
}

warn_unchecked <- function(vars, how = "quadrature points") {
  warning(sprintf(paste0("jaba_ml: the model has max(), min() or abs() of `%s`. %s can miss the bend, and here the integral could ",
    "not be compared with a fine grid, so the log-likelihood and the estimates can be off. Check with cond_gibbs() of the ",
    "package jaba"), paste(vars, collapse = "`, `"), sub("^(.)", "\\U\\1", how, perl = TRUE)), call. = FALSE)
}

# grid() 的結果：和估計值上的細格點積分比較，差太多就警告差多少。格點是使用者給的，不重估。
# outside：格點範圍太窄造成的差（check_sr_range() 已經警告過的），不重複說
check_grid_integral <- function(model, par, nll, outside = 0) {
  ir <- model$ir
  sr <- model$layers$sr
  bends <- curved_in(ir, sr, bends_only = TRUE)
  # 有範圍的分配（uniform()、exponential()）：掃描會走到範圍外
  whole <- all(vapply(unlist(lapply(sr, \(v) latent_decls(ir, v))), \(k) {
    sp <- decl_support(ir, k)
    identical(c(sp$lo, sp$hi), c(-Inf, Inf))
  }, logical(1)))
  scan <- if (whole && length(model$layers$random) == 0) {
    tryCatch(scan_peaks(model, par, max_dim = 2), error = function(e) NULL)
  }
  if (is.null(scan)) {
    if (bends) warn_unchecked(sr, "grid nodes")
    return(invisible())
  }
  if (is.null(model$sr_units)) model$sr_units <- sr_unit_info(model)
  if (is.null(scan$ll)) return(invisible(finer_check(model, list(par = par, nll = nll), scan, bends)))
  tol <- integral_tol(scan$n_unit)
  scan <- scan_integral(model, par, nll, tol, scan)
  if (is.null(scan)) {
    if (bends) warn_unchecked(sr, "grid nodes")
    return(invisible())
  }
  gap <- -nll - scan$ll
  if (abs(gap) <= tol || abs(gap + outside) <= tol) return(invisible())
  warning(sprintf(paste0("jaba_ml: the grid is too coarse for the distribution of `%s` given the data: the log-likelihood at the ",
    "estimate is %.2g too %s, and the estimates can be wrong too. Use more nodes, |> grid(nodes = ), or |> quadrature()"),
    paste(scan$vars, collapse = "`, `"), abs(gap), if (gap > 0) "high" else "low"), call. = FALSE)
  invisible(gap)
}

# 二維單位的積分：涵蓋整個後驗的方格點（梯形法）。own：只用一半的格線時的差
box_integral <- function(model, par, scan) {
  ul <- model$sr_units$ul
  n_unit <- ul$n_unit
  latent <- model$layers$sr
  slot <- stats::ave(seq_along(ul$elem_unit), ul$elem_unit, FUN = seq_along)
  r <- do.call(rbind, scan$range[sub("\\[.*$", "", ul$elem_name)])
  n_g <- 2 * min(80, max(32, ceiling(max((r[, "hi"] - r[, "lo"]) / r[, "step"]) / 2))) + 1
  if (n_g^2 * sum(model$ir$row_obs) > 2e8 || any(tabulate(ul$elem_unit, n_unit) != 2)) return(NULL)
  f_unit <- model$make_unit_f(ul$unit_gid, n_unit)
  build <- casewise_par_builder(list(model = model, par = par), latent)
  tape <- RTMB::MakeTape(function(u) f_unit(build(par, u)), (r[, "lo"] + r[, "hi"]) / 2)
  step <- (r[, "hi"] - r[, "lo"]) / (n_g - 1)
  at <- expand.grid(i = seq_len(n_g), j = seq_len(n_g))
  vals <- vapply(seq_len(nrow(at)), \(k) tape(r[, "lo"] + step * (ifelse(slot == 1, at$i[k], at$j[k]) - 1)), numeric(n_unit + 1))
  ll <- vals[seq_len(n_unit), , drop = FALSE]
  ll[!is.finite(ll)] <- -Inf
  vol <- as.vector(rowsum(log(step), ul$elem_unit))
  top <- row_max(ll)
  half <- at$i %% 2 == 1 & at$j %% 2 == 1
  full <- sum(top + log(rowSums(exp(ll - top))) + vol)
  coarse <- sum(top + log(rowSums(exp(ll[, half, drop = FALSE] - top))) + vol) + 2 * n_unit * log(2)
  list(ll = full + vals[n_unit + 1, 1], own = abs(full - coarse))
}

# 估計值上 q 點求積的對數概似，一次算一個點（不佔記憶體）
quadrature_ll <- function(model, par, q) {
  g <- unit_grid(model, par, q, Inf, "jaba_ml")
  p <- unit_post(g, par)
  sum(p$loglik) + p$loglik_other
}

# Laplace 層：只看眾數附近的曲率。每個單位一個潛在變數時和細格點的積分比較，差太多就警告；
# 多維時只在式子裡有潛在變數的平方、絕對值、相乘時掃有沒有兩個峰
check_laplace_integral <- function(fit) {
  model <- fit$model
  if (length(model$layers$random) == 0 || length(model$layers$sr) > 0 || is.null(model$ir) ||
      isTRUE(model$skip_grid_check) || !is.null(fit$weights)) return(invisible())
  curved <- curved_in(model$ir, model$layers$random)
  scan <- tryCatch(scan_peaks(model, fit$par, max_dim = if (curved) 6 else 1), error = function(e) NULL)
  bends <- curved && curved_in(model$ir, model$layers$random, bends_only = TRUE)
  if (is.null(scan)) {
    if (bends) warn_unchecked(model$layers$random, "the Laplace approximation")
    return(invisible())
  }
  vars <- paste(scan$vars, collapse = "`, `")
  if (curved && scan$n_multi > 0) {
    warning(sprintf(paste0("jaba_ml: the distribution of `%s` given the data has more than one peak in %d of %d units. ",
      "The Laplace approximation sees one peak only, so the log-likelihood and the estimates can be wrong. Use ",
      "|> quadrature() for `%s`"), vars, scan$n_multi, scan$n_unit, vars), call. = FALSE)
    return(invisible())
  }
  if (is.null(scan$ll) && bends) warn_unchecked(model$layers$random, "the Laplace approximation")
  if (is.null(scan$ll) || !isTRUE(abs(scan$ll + fit$nll) > integral_tol(scan$n_unit, TRUE))) return(invisible())
  tol <- integral_tol(scan$n_unit, TRUE)
  scan <- scan_integral(model, fit$par, fit$nll, tol, scan)
  gap <- if (is.null(scan)) 0 else -fit$nll - scan$ll
  if (abs(gap) > tol) {
    warning(sprintf(paste0("jaba_ml: the Laplace approximation is not accurate here, because each element of `%s` has little ",
      "data: the log-likelihood at the estimate is %.2g too %s. The estimates, mainly standard deviations and slopes, can be ",
      "off too. Use |> quadrature() for `%s`"), vars, abs(gap), if (gap > 0) "high" else "low", vars), call. = FALSE)
  }
}

bend_fns <- c("abs", "max", "min", "pmax", "pmin")

# 式子裡有沒有潛在變數的平方、相乘、折角（bends_only：只看折角，自訂函數裡面的也算）
curved_in <- function(ir, latent, bends_only = FALSE) {
  if (is.null(ir)) return(FALSE)
  dep <- latent
  own <- names(Filter(\(f) any(called_funs(body(f)) %in% bend_fns), as.list(ir$own_funs)))
  repeat {
    new <- unlist(lapply(ir$decls, \(d) if (d$type == "determ" && any(all.vars(d$rhs) %in% dep)) d$target))
    if (all(new %in% dep)) break
    dep <- union(dep, new)
  }
  has <- \(e) any(all.vars(e) %in% dep)
  curved <- function(e) {
    if (!is.call(e) || !has(e)) return(FALSE)
    fn <- as.character(e[[1]])[1]
    a <- call_args(e)
    if (fn %in% c(bend_fns, own) && any(vapply(a, has, logical(1)))) return(TRUE)
    if (!bends_only) {
      if (fn %in% c("^", "pow", "cos", "sin", "log_mix", "log_mix_k") && has(a[[1]])) return(TRUE)
      if (fn %in% c("*", "inprod") && length(a) == 2 && has(a[[1]]) && has(a[[2]])) return(TRUE)
    }
    # 索引裡的變數不算
    if (fn == "[") a <- list()
    any(vapply(a, curved, logical(1)))
  }
  any(vapply(ir$decls, \(d) curved(d$rhs), logical(1)))
}

# unit_quadrature() 的固定格點版：所有單位同一組點，梯形權重
wide_quadrature <- function(grid, latent, par_list, elem_unit, n_unit) {
  n_t <- max(lengths(grid))
  len <- vapply(latent, \(v) length(par_list[[v]]), integer(1))
  # 變數的格點點數不同時，短的補上權重 0 的點
  u_mat <- do.call(rbind, lapply(latent, \(v) {
    g <- grid[[v]]
    matrix(c(g, rep(g[length(g)], n_t - length(g))), len[[v]], n_t, byrow = TRUE)
  }))
  lc <- do.call(rbind, lapply(latent, \(v) {
    g <- grid[[v]]
    matrix(c(rep(log(diff(g[1:2])), length(g)), rep(-Inf, n_t - length(g))), len[[v]], n_t, byrow = TRUE)
  }))
  log_c <- matrix(0, n_unit, n_t)
  log_c[elem_unit, ] <- lc
  list(u_mat = u_mat, log_c = log_c, ref = rep(1L, n_unit), log_det = numeric(n_unit), n_t = n_t, wide = TRUE)
}
