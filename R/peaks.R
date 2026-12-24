# 潛在變數的後驗不只一個峰（logit = b + a * theta^2、abs(theta)、展開模式）：
# 適應性求積把點放在一個峰附近，另一個峰的質量就漏掉，對數概似可以差 0.1 到 0.7 而沒有任何訊息。
# 每次適應性求積收斂後，在估計值沿潛在變數的整個範圍掃一次，數峰：
# - 每個單位只有一個求積變數、沒有 Laplace 層：改用涵蓋所有峰的固定格點重估（數字是對的）
# - 其他情形：警告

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
  out <- list(n_multi = sum(multi), n_unit = n_unit, vars = unique(sub("\\[.*$", "", ul$elem_name)))
  if (max(dims) == 1) {
    top <- row_max(ll)
    out$ll <- sum(top + log(rowSums(exp(ll - top)) * (hi[e] - lo[e]) / (n_pt - 1))) + other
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

# 適應性求積的結果 fit：只有一個峰時回傳 NULL（沿用 fit），否則回傳固定格點的結果或警告
peak_check <- function(model, base, fit, start0, control) {
  scan <- tryCatch(scan_peaks(model, fit$par), error = function(e) NULL)
  if (is.null(scan) || scan$n_multi == 0) return(NULL)
  what <- sprintf("the distribution of `%s` given the data has more than one peak in %d of %d units",
    paste(scan$vars, collapse = "`, `"), scan$n_multi, scan$n_unit)
  if (is.null(scan$ll) || length(model$layers$random) > 0) {
    warning(sprintf(paste0("jaba_ml: %s. The quadrature points sit around one peak, so the log-likelihood and the ",
      "estimates can be wrong. Check with cond_gibbs() of the package jaba"), what), call. = FALSE)
    return(NULL)
  }
  if (abs(scan$ll + fit$nll) < 0.001) return(NULL)
  refit <- function(start, grid) {
    m <- base
    m$obj <- fixed_grid_obj(model, start, grid)
    suppressWarnings(jaba_ml(m, start = start, control = control))
  }
  range <- scan$range
  best <- NULL
  stable <- \() !is.null(scan) && isTRUE(abs(scan$ll + best$nll) < 0.001)
  # 有折角的後驗（abs()）梯形法的誤差是格距的平方：一般的密度不夠時加密
  for (dens in c(1, 4, 12)) {
    for (r in 1:4) {
      grid <- wide_grid_of(range, dens)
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
    if (is.null(best) || stable()) break
  }
  if (is.null(best) || !stable()) {
    warning(sprintf(paste0("jaba_ml: %s. Quadrature points around one peak miss the others, and a fixed grid did not ",
      "give a stable value either, so the log-likelihood and the estimates can be wrong. Check with cond_gibbs() of ",
      "the package jaba"), what), call. = FALSE)
    return(NULL)
  }
  message(sprintf("jaba_ml: %s, so quadrature points around one peak would miss the others; using a fixed grid (%s)", what,
    paste(sprintf("%s: %d points from %.3g to %.3g", names(grid), lengths(grid), vapply(grid, min, 0), vapply(grid, max, 0)),
      collapse = "; ")))
  best$model$wide_grid <- grid
  best$model$sr_adaptive <- NULL
  best$model$skip_grid_check <- NULL
  best$model$laplace_obj <- model$obj
  best$model$sr_units <- model$sr_units
  best$rounds_settled <- TRUE
  best
}

# Laplace 層：只看眾數附近的曲率。式子裡有潛在變數的平方、絕對值、相乘時才掃（一般的 GLMM 只有一個峰，不花這個時間）
warn_laplace_peaks <- function(fit) {
  model <- fit$model
  if (length(model$layers$random) == 0 || length(model$layers$sr) > 0 || is.null(model$ir) ||
      isTRUE(model$skip_grid_check) || !curved_in(model$ir, model$layers$random)) return(invisible())
  scan <- tryCatch(scan_peaks(model, fit$par), error = function(e) NULL)
  if (is.null(scan) || scan$n_multi == 0) return(invisible())
  warning(sprintf(paste0("jaba_ml: the distribution of `%s` given the data has more than one peak in %d of %d units. ",
    "The Laplace approximation sees one peak only, so the log-likelihood and the estimates can be wrong. Use ",
    "|> quadrature() for `%s`"), paste(scan$vars, collapse = "`, `"), scan$n_multi, scan$n_unit,
    paste(scan$vars, collapse = "`, `")), call. = FALSE)
}

curved_in <- function(ir, latent) {
  dep <- latent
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
    if (fn %in% c("^", "pow", "abs", "cos", "sin", "log_mix", "log_mix_k") && has(a[[1]])) return(TRUE)
    if (fn %in% c("*", "inprod") && length(a) == 2 && has(a[[1]]) && has(a[[2]])) return(TRUE)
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
