# 有折點的概似（dald：asymmetric_laplace() 與 double_exponential()）的外層最佳化。
# nlminb 用二次模型決定步長，目標函數在 x = mu 有折點時常停在最低點附近（false convergence）：
# 一個分量迴歸例子的係數和 quantreg::rq() 差 0.0065。BFGS 配弱 Wolfe 條件的二分線搜尋不需要可微，
# 在折點的函數上照樣走到底（Lewis & Overton, 2013, Nonsmooth optimization via quasi-Newton methods,
# Mathematical Programming, 141, 135-163）。同一個例子和 rq() 差在 1e-11。

# 模型裡有沒有用到有折點的密度，而且外層看得到折點（沒有 Laplace 層：那一層需要二階導數）
has_kink <- function(model) {
  ir <- model$ir
  if (is.null(ir) || length(model$layers$random) > 0) return(FALSE)
  any(vapply(ir$decls, \(d) identical(d$dist, "dald"), logical(1)))
}

# 未知數的 max()、min()、abs()：連續但有折角（沒有 Laplace 層時）
has_bend <- function(model) {
  if (is.null(model$ir) || length(model$layers$random) > 0) return(FALSE)
  curved_in(model$ir, c(model$layers$fixed, model$layers$sr), bends_only = TRUE)
}

# 資料的概似有折點：估計值落在折點上，Hessian 看不到折點帶來的曲率（只剩先驗的），反過來當 SE 是錯的
has_data_kink <- function(model) {
  ir <- model$ir
  if (is.null(ir) || length(model$layers$random) > 0) return(FALSE)
  rows <- which(ir$row_obs)
  length(rows) > 0 && any(ir_row_dist(ir, rows) %in% "dald")
}

# 一次 BFGS：界外的點當成 Inf，線搜尋自己退回來。線搜尋找不到下降的點時停下（在折點上的正常結束方式）
nonsmooth_bfgs <- function(par, fn, gr, lower, upper, maxit = 1000, c1 = 1e-4, c2 = 0.9) {
  n <- length(par)
  ident <- diag(n)
  f_at <- function(z) {
    if (any(z < lower | z > upper)) return(Inf)
    v <- suppressWarnings(as.numeric(fn(z)))
    if (is.finite(v)) v else Inf
  }
  x <- as.numeric(par)
  f <- f_at(x)
  g <- as.numeric(gr(x))
  n_iter <- 0L
  if (!is.finite(f) || !all(is.finite(g))) return(list(par = x, objective = f, iterations = n_iter))
  h_inv <- ident / max(1, sqrt(sum(g^2)))
  first <- TRUE
  while (n_iter < maxit) {
    d <- -as.numeric(h_inv %*% g)
    slope <- sum(g * d)
    if (!is.finite(slope) || slope >= 0) break
    lo <- 0
    hi <- Inf
    step <- 1
    found <- FALSE
    for (k in seq_len(60)) {
      x_new <- x + step * d
      f_new <- f_at(x_new)
      if (f_new > f + c1 * step * slope) {
        hi <- step
      } else {
        g_new <- as.numeric(gr(x_new))
        if (!all(is.finite(g_new))) {
          hi <- step
        } else if (sum(g_new * d) < c2 * slope) {
          lo <- step
        } else {
          found <- TRUE
          break
        }
      }
      step <- if (is.finite(hi)) (lo + hi) / 2 else 2 * lo
    }
    if (!found) break
    n_iter <- n_iter + 1L
    s <- x_new - x
    y <- g_new - g
    sy <- sum(s * y)
    if (sy > 0) {
      if (first) h_inv <- ident * sy / sum(y^2)
      first <- FALSE
      left <- ident - tcrossprod(s, y) / sy
      h_inv <- left %*% h_inv %*% t(left) + tcrossprod(s) / sy
    }
    x <- x_new
    f <- f_new
    g <- g_new
  }
  list(par = x, objective = f, iterations = n_iter)
}

# 折點上梯度不是 0，收斂不能看梯度。改成直接量：沿每個座標與 20 個固定的隨機方向、三種步長往兩邊走，
# 回傳目標函數最多還能降多少（0 代表哪裡都不能降）。方向以各參數的大小為單位
nonsmooth_drop <- function(par, objective, fn, lower, upper) {
  n <- length(par)
  local_seed(1)
  dirs <- cbind(diag(n), matrix(stats::rnorm(20 * n), n))
  dirs <- dirs * pmax(abs(par), 1e-2)
  best <- objective
  for (j in seq_len(ncol(dirs))) for (h in c(1e-2, 1e-4, 1e-6)) for (sgn in c(-1, 1)) {
    z <- par + sgn * h * dirs[, j]
    if (any(z < lower | z > upper)) next
    v <- suppressWarnings(as.numeric(fn(z)))
    if (is.finite(v)) best <- min(best, v)
  }
  objective - best
}

# 從起始值與 nlminb 停下的地方各走一次，再從最好的點重新開始（換掉走完的 Hessian 近似），直到不再下降
nonsmooth_refine <- function(opt, par0, fn, gr, lower, upper) {
  lower <- rep_len(lower %||% -Inf, length(par0))
  upper <- rep_len(upper %||% Inf, length(par0))
  best <- list(par = as.numeric(opt$par), objective = as.numeric(opt$objective), iterations = 0L)
  total <- 0L
  take <- function(start) {
    o <- nonsmooth_bfgs(start, fn, gr, lower, upper)
    total <<- total + o$iterations
    if (is.finite(o$objective) && o$objective < best$objective) best <<- o
  }
  take(par0)
  local_seed(1)
  for (r in seq_len(10)) {
    before <- best$objective
    # 停在折點上時梯度只是其中一側的，走不動：先離開一點點
    take(best$par + 1e-3 * pmax(abs(best$par), 1e-2) * stats::rnorm(length(par0)))
    if (before - best$objective <= 1e-10 * max(1, abs(before))) break
  }
  drop <- nonsmooth_drop(best$par, best$objective, fn, lower, upper)
  opt$par <- stats::setNames(best$par, names(opt$par))
  opt$objective <- best$objective
  opt$kink_iterations <- total
  opt$kink_drop <- drop
  if (drop <= 1e-8 * max(1, abs(best$objective))) {
    opt$message_nlminb_kink <- opt$message
    opt$message <- "nonsmooth BFGS: no lower value nearby"
    opt$convergence <- 0L
  } else {
    opt$message <- sprintf("nonsmooth BFGS: the objective can still drop by %.2g nearby", drop)
    opt$convergence <- 1L
  }
  opt
}
