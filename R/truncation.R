# 截斷先驗與資料：T(分配, L, U)（jaba_model() 的 lower =、upper =）與 dunif() 的範圍
# - 每一列的界限（界限可以是數字、式子、資料向量，或由資料算出的變數）
# - log(F(U) - F(L))，全程在 log 尺度：分佈尾端的機率到 1e-300 以下也不會變成 log(0)
# - 估計的參數：界限交給外層最佳化與抽樣（default_bounds()）；界限讀到未知數的停下來說明

# 式子 e 讀到的未知數（經過決定性變數往上找）。資料、常數、只由它們算出的變數不算
bound_unknowns <- function(ir, e, skip = character(), seen = character()) {
  out <- character()
  for (v in setdiff(all.vars(e), c(skip, seen))) {
    if (v %in% names(ir$inputs) && !anyNA(ir$inputs[[v]])) next
    ks <- which(vapply(ir$decls, \(d) identical(d$target, v), logical(1)))
    for (k in ks) {
      d <- ir$decls[[k]]
      out <- c(out, if (d$type == "stoch") v else bound_unknowns(ir, d$rhs, decl_index_names(d), c(seen, v)))
    }
  }
  unique(out)
}

# 由資料算出的界限變數：先算出數值（ir$values 裡還是空的），名稱換成 .num_<變數>，錄帶時才是一般數值
bound_numeric <- function(ir, e, skip = character()) {
  vars <- setdiff(all.vars(e), c(skip, names(ir$inputs)))
  vars <- vars[vars %in% names(ir$vars)]
  if (length(vars) == 0) return(list(expr = e, values = list()))
  rows <- unlist(lapply(vars, \(v) ir_var_rows(ir, v)))
  rows <- c(rows, ir_ancestors(ir, rows))
  vals <- ir_calculate(ir, rows[!ir$row_stoch[rows]])
  new <- paste0(".num_", vars)
  list(expr = do.call(substitute, list(e, stats::setNames(lapply(new, as.name), vars))),
    values = stats::setNames(vals[vars], new))
}

# 宣告 k 的範圍式子：T() 的 lower_／upper_ 與 dunif 的 min／max，各是 list(what, expr)
range_exprs <- function(d) {
  a <- as.list(d$rhs)
  list(
    lower = c(if (isTRUE(d$truncated)) list(a$lower_), if (identical(d$dist, "dunif")) list(a$min)),
    upper = c(if (isTRUE(d$truncated)) list(a$upper_), if (identical(d$dist, "dunif")) list(a$max)))
}
has_range <- function(d) d$type == "stoch" && (isTRUE(d$truncated) || identical(d$dist, "dunif"))

# 宣告 k 每一列的支撐：分配本身的範圍和 T()、dunif() 的界的交集。
# 界限讀到未知數時 unknown 是那些名稱（那一端是 NA）
decl_row_support <- function(ir, k) {
  d <- ir$decls[[k]]
  n <- length(ir_decl_rows(ir, k))
  base <- if (d$dist %in% positive_dists) c(0, Inf) else if (d$dist == "dbeta") c(0, 1) else c(-Inf, Inf)
  out <- list(lower = rep(base[1], n), upper = rep(base[2], n), unknown = character(), side = character())
  if (!has_range(d)) return(out)
  ex <- range_exprs(d)
  skip <- decl_index_names(d)
  for (side in names(ex)) {
    for (e in ex[[side]]) {
      if (is.null(e)) next
      unk <- bound_unknowns(ir, e, skip)
      if (length(unk) > 0) {
        out$unknown <- union(out$unknown, unk)
        out$side <- union(out$side, side)
        out[[side]][] <- NA_real_
        next
      }
      be <- bound_numeric(ir, e, skip)
      env <- list2env(c(ir$inputs, be$values), parent = ir_fun_env())
      v <- if (is.numeric(e)) rep(as.numeric(e), n) else vapply(seq_len(n), \(r) {
        x <- tryCatch(as.numeric(eval(be$expr, as.list(as.data.frame(d$grid[r, , drop = FALSE])), env)),
          error = \(err) NA_real_)
        if (length(x) == 1) x else NA_real_
      }, numeric(1))
      if (anyNA(v)) {
        stop(sprintf("jaba.rtmb: the %s bound of `%s` has no value in: %s", side,
          ir_row_name(ir, ir_decl_rows(ir, k)[which(is.na(v))[1]]), stmt_text(d)), call. = FALSE)
      }
      out[[side]] <- if (side == "lower") pmax(out[[side]], v) else pmin(out[[side]], v)
    }
  }
  bad <- which(!is.na(out$lower) & !is.na(out$upper) & out$lower >= out$upper)
  if (length(bad) > 0) {
    stop(sprintf("jaba.rtmb: `%s` has no possible value: its lower bound is %g and its upper bound is %g",
      ir_row_name(ir, ir_decl_rows(ir, k)[bad[1]]), out$lower[bad[1]], out$upper[bad[1]]), call. = FALSE)
  }
  out
}

# 變數 v 的元素 el 各自的支撐（沒有先驗宣告的元素是整條實數線）
elem_support <- function(ir, v, el) {
  g <- ir$def[[v]][el] %||% rep(NA_integer_, length(el))
  g[!is.na(g) & !ir$row_stoch[g]] <- NA_integer_
  out <- list(lower = rep(-Inf, length(el)), upper = rep(Inf, length(el)), dist = rep(NA_character_, length(el)),
    ranged = rep(FALSE, length(el)))
  k_of <- ir$row_decl[g]
  for (k in unique(k_of[!is.na(k_of)])) {
    s <- which(!is.na(k_of) & k_of == k)
    sp <- decl_row_support(ir, k)
    r <- g[s] - ir$gid0[k]
    out$lower[s] <- sp$lower[r]
    out$upper[s] <- sp$upper[r]
    out$dist[s] <- ir$decls[[k]]$dist
    out$ranged[s] <- has_range(ir$decls[[k]])
  }
  out
}

stmt_text <- function(d) gsub("\\s+", " ", paste(deparse(d$code), collapse = " "))

# 範圍有限的潛在變數：說明原因，並給出用標準常態 z 改寫的式子（逐一和暴力積分比對過）
bounded_latent_message <- function(d, sp, laplace) {
  v <- d$target
  nm <- c(dnorm = "normal", dlnorm = "lognormal", dexp = "exponential", dgamma = "gamma", dbeta = "beta",
    dt = "student_t", dunif = "uniform", dweib = "weibull", dlogis = "logistic")[d$dist]
  a <- as.list(d$rhs)[-1]
  idx <- decl_index_names(d)
  txt <- function(e) {
    if (is.null(e)) return("")
    # 只用迴圈指標取元素的（m[i]）寫回向量 m
    if (is.call(e) && identical(e[[1]], as.name("[")) && all(vapply(as.list(e)[-(1:2)], \(i) is.name(i) &&
        as.character(i) %in% idx, logical(1)))) e <- e[[2]]
    out <- if (is.numeric(e)) format(e) else paste(deparse(e), collapse = " ")
    if (is.call(e) || (is.numeric(e) && e < 0)) paste0("(", out, ")") else out
  }
  is_inf <- \(e) is.null(e) || identical(eval_const(e), -Inf) || identical(eval_const(e), Inf)
  zero <- \(e) identical(eval_const(e), 0)
  lo <- if (d$dist == "dunif") a$min else a$lower_
  hi <- if (d$dist == "dunif") a$max else a$upper_
  has_lo <- !is_inf(lo)
  has_hi <- !is_inf(hi)
  form <- NULL
  if (d$dist == "dunif") {
    form <- if (zero(lo)) sprintf("%s * pnorm(z)", txt(hi)) else
      sprintf("%s + (%s - %s) * pnorm(z)", txt(lo), txt(hi), txt(lo))
  } else if (d$dist == "dexp" && !isTRUE(d$truncated)) {
    form <- sprintf("-log(pnorm(-z)) / %s", txt(a$rate))
  } else if (d$dist == "dlnorm" && !isTRUE(d$truncated)) {
    form <- sprintf("exp(%s%s * z)", if (zero(a$meanlog)) "" else paste(txt(a$meanlog), "+ "), txt(a$sdlog))
  } else if (d$dist == "dnorm" && has_lo != has_hi) {
    # 只用離界限遠的那一尾的機率：直接寫 1 - pnorm() 在尾端會變成 0
    std <- identical(eval_const(a$mean), 0) && identical(eval_const(a$sd), 1)
    form <- if (has_lo && std && zero(lo)) {
      "-qnorm(0.5 * pnorm(-z))"
    } else if (has_lo && std) {
      sprintf("-qnorm(pnorm(-%s) * pnorm(-z))", txt(lo))
    } else if (std) {
      sprintf("qnorm(pnorm(%s) * pnorm(z))", txt(hi))
    } else if (has_lo && zero(lo) && zero(a$mean)) {
      sprintf("-%s * qnorm(0.5 * pnorm(-z))", txt(a$sd))
    } else if (has_lo) {
      sprintf("%s - %s * qnorm(pnorm((%s - %s) / %s) * pnorm(-z))", txt(a$mean), txt(a$sd), txt(a$mean), txt(lo), txt(a$sd))
    } else {
      sprintf("%s + %s * qnorm(pnorm((%s - %s) / %s) * pnorm(z))", txt(a$mean), txt(a$sd), txt(hi), txt(a$mean), txt(a$sd))
    }
  }
  range <- if (length(sp$unknown) > 0) sprintf("a range that depends on `%s`", paste(sp$unknown, collapse = "`, `")) else
    sprintf("the range [%s, %s]", format(sp$lo), format(sp$hi))
  why <- if (laplace) "the Laplace approximation" else "adaptive quadrature"
  sprintf(paste0("jaba.rtmb: the %sprior of `%s` has %s, but `%s` is integrated by %s, which works on the whole ",
    "real line. The likelihood would be wrong. %sUse cond_gibbs() of the package jaba%s"),
    if (is.na(nm)) "" else paste0(nm, "() "), v, range, v, why,
    if (is.null(form)) "" else sprintf(paste0("Write `%s` as a function of a standard normal variable: ",
      "z ~ normal(0, 1) with the same size and integration, then %s <- %s. "), v, v, form),
    if (is.null(form)) ", or a prior on the whole real line" else " if you want to keep the model as it is")
}

# 式子是常數時的值（-Inf 之類），否則 NULL
eval_const <- function(e) if (length(all.vars(e)) == 0) tryCatch(as.numeric(eval(e, baseenv())), error = \(err) NULL)

# 估計的參數與資料的範圍檢查（潛在變數見 check_latent_support()）
check_ranges <- function(ir, fixed) {
  for (k in seq_along(ir$decls)) {
    d <- ir$decls[[k]]
    if (!has_range(d)) next
    is_data <- d$kind == "lik"
    if (!is_data && !d$target %in% fixed) next
    # 資料的 dunif(0, b) 有自己的說明（build.R 的 stmt_row()）
    if (is_data && !isTRUE(d$truncated) && length(bound_unknowns(ir, d$rhs, decl_index_names(d))) > 0) next
    sp <- decl_row_support(ir, k)
    if (length(sp$unknown) > 0) {
      stop(sprintf(paste0("jaba.rtmb: the %s bound of `%s` depends on `%s`, which is estimated. The range of `%s` would ",
        "then move with the estimate, which is not supported here. Give the bound as a number or as data%s. Statement: %s"),
        paste(sp$side, collapse = " and "), d$target,
        paste(sp$unknown, collapse = "`, `"), d$target,
        if (is_data) "" else ", or use cond_gibbs() of the package jaba", stmt_text(d)), call. = FALSE)
    }
    if (!is_data) next
    # 資料要在自己的範圍內：範圍外的機率是 0，密度式卻是有限的
    rows <- ir_decl_rows(ir, k)
    for (r in which(ir$row_obs[rows])) {
      x <- as.numeric(ir$values[[d$target]] %||% ir$inputs[[d$target]])[ir_row_elems(ir, rows[r])]
      if (any(x < sp$lower[r] | x > sp$upper[r], na.rm = TRUE)) {
        stop(sprintf("jaba.rtmb: the data value %s = %g is outside its range [%g, %g], which has probability 0: %s",
          ir_row_name(ir, rows[r]), x[1], sp$lower[r], sp$upper[r], stmt_text(d)), call. = FALSE)
      }
    }
  }
  invisible(TRUE)
}

# fix() 的值：在範圍的界限上照用，超出範圍的先驗密度是 0，停下來說明
check_fixed_values <- function(ir, fix) {
  for (v in names(fix)) {
    el <- which(!is.na(fix[[v]]))
    if (length(el) == 0 || is.null(ir$def[[v]])) next
    x <- as.numeric(fix[[v]])[el]
    sp <- elem_support(ir, v, el)
    bad <- which(x < sp$lower | x > sp$upper)
    # beta() 在 logit 尺度上估計，0 和 1 沒有值
    held <- which(sp$dist %in% "dbeta" & x %in% c(0, 1))
    if (length(bad) == 0 && length(held) > 0) {
      stop_fixed_scale(ir_row_name(ir, ir$def[[v]][el[held[1]]]), x[held[1]], v, "logit")
    }
    if (length(bad) == 0) next
    j <- bad[1]
    g <- ir$def[[v]][el[j]]
    stop(sprintf(paste0("jaba.rtmb: fix() sets %s to %g, outside the range [%g, %g] of its prior, where the density ",
      "is 0. Fix it at a value in the range, or change the range"), ir_row_name(ir, g), x[j], sp$lower[j], sp$upper[j]),
      call. = FALSE)
  }
}

# 固定的值是估計尺度上的無限大
stop_fixed_scale <- function(name, value, v, kind) {
  stop(sprintf(paste0("jaba.rtmb: fix() sets %s to %g, the end of the range of its prior, and `%s` is estimated on the ",
    "%s scale, where that is infinite. Give `%s` a prior such as %s, which can be fixed there, or leave the term out for that element"),
    name, value, v, kind, v, if (kind == "logit") "uniform(0, 1)" else "normal(0, 1, lower = 0)"), call. = FALSE)
}

# 目標函數在起始值不是有限值，而且 fix() 把某個值固定在範圍的端點（SD = 0）：先說這件事，inits 幫不上忙
stop_if_fixed_edge <- function(model, caller, val) {
  ir <- model$ir
  for (v in names(model$fix)) {
    el <- which(!is.na(model$fix[[v]]))
    if (length(el) == 0 || is.null(ir$def[[v]])) next
    x <- as.numeric(model$fix[[v]])[el]
    sp <- elem_support(ir, v, el)
    j <- which(x == sp$lower | x == sp$upper)[1]
    if (is.na(j)) next
    stop(sprintf(paste0("%s: the objective is %s at the starting values, and fix() holds %s at %g, the end of the range of its ",
      "prior. A distribution with a standard deviation or a rate of 0 has no density. Leave that term out of the model, or ",
      "fix it inside the range"), caller, format(val), ir_row_name(ir, ir$def[[v]][el[j]]), x[j]), call. = FALSE)
  }
}

# 起始值要在範圍裡面：截斷與 dunif 的參數，超出的搬進來（使用者給的 inits 也是，會說明）。
# fix() 固定住的元素不是起始值，不動
starts_in_range <- function(ir, fixed, user = character(), fix = list()) {
  for (v in fixed) {
    if (!any(vapply(ir$decls, \(d) identical(d$target, v) && has_range(d), logical(1)))) next
    el <- ir_est_elems(ir, v)
    sp <- elem_support(ir, v, el)
    x <- as.numeric(ir$values[[v]])[el]
    out <- which(sp$ranged & !is.na(x) & !is.na(sp$lower) & !is.na(sp$upper) & (x <= sp$lower | x >= sp$upper))
    if (!is.null(fix[[v]])) out <- out[is.na(as.numeric(fix[[v]])[el[out]])]
    if (length(out) == 0) next
    lo <- sp$lower[out]
    hi <- sp$upper[out]
    # 單邊有界：離界限一個單位（界限的數值大時照比例）
    gap <- pmax(1, 0.1 * abs(ifelse(is.finite(lo), lo, ifelse(is.finite(hi), hi, 0))))
    ir$values[[v]][el[out]] <- ifelse(is.finite(lo) & is.finite(hi), (lo + hi) / 2, ifelse(is.finite(lo), lo + gap, hi - gap))
    if (v %in% user) {
      message(sprintf("jaba.rtmb: %d starting value%s of `%s` outside the range of its prior; moved inside", length(out),
        if (length(out) == 1) "" else "s", v))
    }
  }
  ir
}

# ---- ordered() ----

# |> ordered()：每個區塊裡相鄰兩個元素的位置（低的、高的）
ordered_index <- function(ir, ordered, fixed) {
  ordered <- ordered[intersect(names(ordered), fixed)]
  lapply(stats::setNames(nm = names(ordered)), \(v) {
    b <- ir_var_transform(ir, v, ordered = ordered[[v]])$info$blocks
    list(low = unlist(lapply(b, utils::head, -1)), high = unlist(lapply(b, `[`, -1)))
  })
}

# 遞增時是 0，不遞增時是 -Inf（那裡的密度是 0）。sign() 的導數是 0，所以遞增的範圍裡導數不變
order_log <- function(x, b) sum(log((1 + sign(x[b$high] - x[b$low])) / 2))

# 起始值要遞增；估計值停在兩個元素相等的地方時，眾數在範圍的邊界上，沒有標準誤也不是一般的眾數：停下來說明
check_ordered_start <- function(ir, ordered, fixed) {
  for (v in names(b <- ordered_index(ir, ordered, fixed))) {
    x <- as.numeric(ir$values[[v]])
    if (any(x[b[[v]]$high] <= x[b[[v]]$low], na.rm = TRUE)) {
      stop(sprintf("jaba.rtmb: `%s` is ordered(), so its starting values in `inits` must be strictly increasing", v),
        call. = FALSE)
    }
  }
}

check_ordered_fit <- function(fit, caller) {
  model <- fit$model
  if (length(model$ordered) == 0 || !all(is.finite(fit$par))) return(invisible())
  b <- ordered_index(model$ir, model$ordered, model$layers$fixed)
  vals <- transform_values(model$ir, fit_full_par(fit))$values
  for (v in names(b)) {
    x <- as.numeric(vals[[v]])
    gap <- x[b[[v]]$high] - x[b[[v]]$low]
    # 最佳化停在邊界前一點點：和整個變數的散布比
    tied <- which(gap < 1e-4 * max(1, diff(range(x, na.rm = TRUE))))
    if (length(tied) == 0) next
    stop(sprintf(paste0("%s: `%s` is ordered(), but the estimates of %s[%d] and %s[%d] end up equal (%.4g), as when the ",
      "data want the other order. They are on the edge of the allowed values and have no standard error. Leave out ordered(), ",
      "or use cond_gibbs() of the package jaba"), caller, v, v, b[[v]]$low[tied[1]], v, b[[v]]$high[tied[1]],
      x[b[[v]]$low[tied[1]]]), call. = FALSE)
  }
  invisible()
}

# 打散的起點：ordered() 的區塊裡重新排成遞增
sort_ordered <- function(model, x) {
  if (length(model$ordered) == 0 || length(eng_map(model$obj)) > 0) return(x)
  par_var <- names(model$obj$par)
  for (v in intersect(names(model$ordered), par_var)) {
    for (b in ir_var_transform(model$ir, v, ordered = model$ordered[[v]])$info$blocks) {
      at <- which(par_var == v)[match(b, model$idx[[v]])]
      if (!anyNA(at)) x[at] <- sort(x[at])
    }
  }
  x
}

# 自由參數的完整向量（map 固定住的元素也在內），名稱是變數
fit_full_par <- function(fit) {
  par_list <- eng_par_list(fit$model$obj, fit$par)
  unlist(lapply(names(par_list), \(v) stats::setNames(as.vector(par_list[[v]]), rep(v, length(par_list[[v]])))))
}

# ---- log(F(U) - F(L)) ----

# log(F(b) - F(a))：由兩端各自的 log 下尾、log 上尾算（一般數值），取不會相減失準的那一邊
num_log_mass <- function(low_a, low_b, up_a, up_b) {
  sub <- \(x, y) x + ifelse(y - x > -log(2), log(-expm1(y - x)), log1p(-exp(y - x)))
  ifelse(low_a > log(0.5), sub(up_a, up_b), sub(low_b, low_a))
}

# 標準常態的 log(Phi(b) - Phi(a))。區間在右尾時翻到左尾再相減；sign() 的導數是 0，翻轉不影響任何一階導數。
# 換邊的位置取 0.1234567：剛好在 0 換邊時，中心的起始值 0 會落在換邊點上，二階導數不對
norm_log_mass <- function(a, b) {
  s <- -sign((a + b) / 2 - 0.1234567)
  h <- (b - a) / 2
  m <- s * (a + b) / 2
  RTMB::logspace_sub(RTMB::pnorm(m + h, log.p = TRUE), RTMB::pnorm(m - h, log.p = TRUE))
}

# t 分配的 P(T <= x)，x = (q - mu) / sigma，用不完全 beta 函數。|x| > 1 時直接算尾端的機率（不會相減失準），
# 否則從 1/2 往兩邊算（x = 0 時導數才對）。兩個式子都在帶子上，w 選一個，另一個的輸入換成常數。
# x 加 1e-10：q 剛好等於 mu 時 x^2 的平方根沒有導數，值的誤差約 4e-11
t_cdf <- function(q, df, mu, sigma) {
  x <- (q - mu) / sigma + 1e-10
  s <- sign(x)
  w <- (1 + sign(x * x - 1)) / 2
  far <- w * x * x + (1 - w) * 4
  near <- (1 - w) * x * x + w * 0.25
  half <- 0 * df + 0.5
  tail <- 0.5 * RTMB::pbeta(df / (df + far), df / 2, half)
  mid <- 0.5 * RTMB::pbeta(near / (df + near), half, df / 2)
  w * ((1 - s) / 2 * tail + (1 + s) / 2 * (1 - tail)) + (1 - w) * (0.5 + s * mid)
}

# 每個分配三個函數：low(b) = log F(b)、high(a) = log(1 - F(a))、mid(a, b) = log(F(b) - F(a))。
# num 是參數都是數字時用的精確版（gamma、beta、t 的 AD 版沒有 log 尺度的尾端）：num(q, 下尾?, ...) = log 機率
norm_like <- function(z) {
  list(range = c(-Inf, Inf),
    low = \(b, ...) RTMB::pnorm(z(b, ...), log.p = TRUE),
    high = \(a, ...) RTMB::pnorm(-z(a, ...), log.p = TRUE),
    mid = \(a, b, ...) norm_log_mass(z(a, ...), z(b, ...)))
}
# 生存函數是 exp(-H(q)) 的分配（指數、Weibull）
hazard_like <- function(H) {
  list(range = c(0, Inf),
    low = \(b, ...) RTMB::logspace_sub(0 * H(b, ...), -H(b, ...)),
    high = \(a, ...) -H(a, ...),
    mid = \(a, b, ...) -H(a, ...) + RTMB::logspace_sub(0 * H(a, ...), H(a, ...) - H(b, ...)))
}
log_mass_table <- list(
  dnorm = norm_like(\(q, mean, sd) (q - mean) / sd),
  dlnorm = utils::modifyList(norm_like(\(q, meanlog, sdlog) (log(q) - meanlog) / sdlog), list(range = c(0, Inf))),
  dshash = norm_like(\(q, mu, sigma, nu, tau) sinh(tau * asinh((q - mu) / sigma) - nu)),
  dlogis = list(range = c(-Inf, Inf),
    low = \(b, location, scale) ord_links$logit$low((b - location) / scale),
    high = \(a, location, scale) ord_links$logit$high((a - location) / scale),
    mid = \(a, b, location, scale) ord_links$logit$mid((b - location) / scale, (a - location) / scale)),
  dexp = hazard_like(\(q, rate) q * rate),
  dweib = hazard_like(\(q, shape, scale) (q / scale)^shape),
  dgamma = list(range = c(0, Inf),
    low = \(b, shape, scale) log(RTMB::pgamma(b, shape, scale = scale)),
    high = \(a, shape, scale) log(1 - RTMB::pgamma(a, shape, scale = scale)),
    mid = \(a, b, shape, scale) log(RTMB::pgamma(b, shape, scale = scale) - RTMB::pgamma(a, shape, scale = scale)),
    num = \(q, lower, shape, scale) stats::pgamma(q, shape, scale = scale, lower.tail = lower, log.p = TRUE)),
  dbeta = list(range = c(0, 1),
    low = \(b, shape1, shape2) log(RTMB::pbeta(b, shape1, shape2)),
    high = \(a, shape1, shape2) log(RTMB::pbeta(1 - a, shape2, shape1)),
    mid = \(a, b, shape1, shape2) log(RTMB::pbeta(b, shape1, shape2) - RTMB::pbeta(a, shape1, shape2)),
    num = \(q, lower, shape1, shape2) stats::pbeta(q, shape1, shape2, lower.tail = lower, log.p = TRUE)),
  dt = list(range = c(-Inf, Inf),
    low = \(b, df, mu, sigma) log(t_cdf(b, df, mu, sigma)),
    high = \(a, df, mu, sigma) log(t_cdf(-a, df, -mu, sigma)),
    mid = \(a, b, df, mu, sigma) log(t_cdf(b, df, mu, sigma) - t_cdf(a, df, mu, sigma)),
    num = \(q, lower, df, mu, sigma) stats::pt((q - mu) / sigma, df, lower.tail = lower, log.p = TRUE))
)

# 產生的程式呼叫的 .lm_<分配>(lo, hi, 參數...)：逐元素；lo、hi 是數字，無限的一端不進計算（否則導數是 NaN）
log_mass_fun <- function(spec) {
  force(spec)
  function(lo, hi, ...) {
    "[<-" <- RTMB::ADoverload("[<-")
    args <- list(...)
    n <- max(length(lo), length(hi), lengths(args))
    at <- \(x, s) if (length(x) == 1) x else x[s]
    lo <- rep_len(as.numeric(lo), n)
    hi <- rep_len(as.numeric(hi), n)
    ad <- any(vapply(args, inherits, logical(1), "advector"))
    out <- if (ad) RTMB::AD(numeric(n)) else numeric(n)
    has_lo <- lo > spec$range[1]
    has_hi <- hi < spec$range[2]
    use <- function(s, f, ...) do.call(f, c(list(...), lapply(args, at, s)))
    if (!ad && !is.null(spec$num)) {
      s <- seq_len(n)
      p <- \(q, lower) use(s, spec$num, q, lower)
      return(num_log_mass(p(lo, TRUE), p(hi, TRUE), p(lo, FALSE), p(hi, FALSE)))
    }
    s <- which(has_hi & !has_lo)
    if (length(s) > 0) out[s] <- use(s, spec$low, hi[s])
    s <- which(has_lo & !has_hi)
    if (length(s) > 0) out[s] <- use(s, spec$high, lo[s])
    s <- which(has_lo & has_hi)
    if (length(s) > 0) out[s] <- use(s, spec$mid, lo[s], hi[s])
    out
  }
}

# log(F(hi) - F(lo)) 的呼叫式；兩端都沒有界時是 NULL
log_mass_call <- function(dist, args, lo, hi, d, what) {
  spec <- log_mass_table[[dist]]
  if (is.null(spec)) stop("jaba.rtmb: ", what, " is not supported for ", dist, "(): ", stmt_text(d), call. = FALSE)
  none <- \(b, val, op) is.numeric(b) && length(b) == 1 && op(b, val)
  if (none(lo, spec$range[1], `<=`) && none(hi, spec$range[2], `>=`)) return(NULL)
  args <- args[!(names(args) %in% c("lower_", "upper_", "x") | startsWith(names(args), "."))]
  as.call(c(list(as.name(paste0(".lm_", dist)), lo, hi), args))
}
