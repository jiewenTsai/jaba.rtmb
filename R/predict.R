# fitted()、residuals()、predict()：在估計值上照 IR 的計算順序走一遍（同 simulate.R 的順向抽樣），
# 觀測變數不抽，改算分配的期望值與變異數。潛在變數放在它們的條件位置（眾數或 EAP），
# 或（latent = "population"）放在先驗的平均。加總掉的類別用後驗（或先驗）機率加權。

# 每個分配的期望值 m 與變異數 v。dald 的 m 是 mu（tau 分量），不是平均：分量迴歸要的就是它
ir_moments <- list(
  dnorm = \(a) list(m = a$mean, v = a$sd^2),
  dlnorm = \(a) {
    m <- exp(a$meanlog + a$sdlog^2 / 2)
    list(m = m, v = expm1(a$sdlog^2) * m^2)
  },
  dbern = \(a) list(m = a$prob, v = a$prob * (1 - a$prob)),
  dbern_3pl = \(a) {
    p <- a$g + (1 - a$g) * stats::plogis(a$eta)
    list(m = p, v = p * (1 - p))
  },
  dbin = \(a) list(m = a$size * a$prob, v = a$size * a$prob * (1 - a$prob)),
  dpois = \(a) list(m = a$lambda, v = a$lambda),
  dexp = \(a) list(m = 1 / a$rate, v = 1 / a$rate^2),
  dgamma = \(a) list(m = a$shape * a$scale, v = a$shape * a$scale^2),
  dbeta = \(a) {
    s <- a$shape1 + a$shape2
    list(m = a$shape1 / s, v = a$shape1 * a$shape2 / (s^2 * (s + 1)))
  },
  dunif = \(a) list(m = (a$min + a$max) / 2, v = (a$max - a$min)^2 / 12),
  dlogis = \(a) list(m = a$location, v = a$scale^2 * pi^2 / 3),
  dt = \(a) list(m = ifelse(a$df > 1, a$mu, NA_real_), v = ifelse(a$df > 2, a$sigma^2 * a$df / (a$df - 2), NA_real_)),
  dweib = \(a) {
    m <- a$scale * gamma(1 + 1 / a$shape)
    list(m = m, v = a$scale^2 * gamma(1 + 2 / a$shape) - m^2)
  },
  dnegbin = \(a) {
    m <- a$size * (1 - a$prob) / a$prob
    list(m = m, v = m / a$prob)
  },
  dnegbin_log = \(a) {
    m <- exp(a$log_mu)
    list(m = m, v = m + m^2 / a$size)
  },
  dald = \(a) list(m = a$mu, v = a$sigma^2 * (1 - 2 * a$tau + 2 * a$tau^2) / (a$tau^2 * (1 - a$tau)^2)),
  dinvgamma = \(a) {
    # 這裡的 rate 是 1 / x 的 Gamma 的 scale 的倒數（同 sim_draw$dinvgamma）
    b <- 1 / a$rate
    m <- ifelse(a$shape > 1, b / (a$shape - 1), NA_real_)
    list(m = m, v = ifelse(a$shape > 2, m^2 / (a$shape - 2), NA_real_))
  },
  dzipois = \(a) list(m = (1 - a$zi) * a$lambda, v = (1 - a$zi) * a$lambda * (1 + a$zi * a$lambda)),
  dzipois_logit = \(a) {
    zi <- stats::plogis(a$logit_zi)
    lambda <- exp(a$log_lambda)
    list(m = (1 - zi) * lambda, v = (1 - zi) * lambda * (1 + zi * lambda))
  },
  dzinb = \(a) {
    mu <- a$size * (1 - a$prob) / a$prob
    list(m = (1 - a$zi) * mu, v = (1 - a$zi) * mu * (1 + mu * (a$zi + 1 / a$size)))
  },
  # x = mu + sigma * sinh((asinh(z) + nu) / tau)，z 標準常態：對 z 數值積分
  dshash = \(a) {
    n <- max(lengths(a))
    a <- lapply(a, rep_len, n)
    z <- stats::qnorm((seq_len(4000) - 0.5) / 4000)
    s <- vapply(seq_len(n), \(i) {
      x <- sinh((asinh(z) + a$nu[i]) / a$tau[i])
      c(mean(x), mean(x^2) - mean(x)^2)
    }, numeric(2))
    list(m = a$mu + a$sigma * s[1, ], v = a$sigma^2 * s[2, ])
  }
)

# 一列一個向量的分配
ir_moments_row <- list(
  dmnorm = \(a) list(m = as.vector(a$mean), v = diag(as.matrix(a$cov)))
)

# 名義類別：類別代碼的平均沒有意義
ir_nominal <- c("dcat", "dcatlogit")

# 有限類別的機率：n × K
ir_cat_probs <- function(dist, a, n) {
  if (dist == "dcat") {
    p <- as.numeric(a$prob)
    return(matrix(p / sum(p), n, length(p), byrow = TRUE))
  }
  dens <- vec_dist[[dist]]
  n_cat <- do.call(sim_n_cat[[dist]], a)
  lp <- vapply(seq_len(n_cat), \(k) rep_len(as.numeric(do.call(dens, c(list(rep(k, n)), a))), n), numeric(n))
  p <- exp(matrix(lp, n, n_cat))
  p / rowSums(p)
}

# 截斷在 [lo, hi] 的常態
ir_moments_tnorm <- function(a, lo, hi) {
  al <- (lo - a$mean) / a$sd
  be <- (hi - a$mean) / a$sd
  z <- stats::pnorm(be) - stats::pnorm(al)
  pa <- stats::dnorm(al)
  pb <- stats::dnorm(be)
  t1 <- (pa - pb) / z
  t2 <- (ifelse(is.finite(al), al * pa, 0) - ifelse(is.finite(be), be * pb, 0)) / z
  list(m = a$mean + a$sd * t1, v = a$sd^2 * (1 + t2 - t1^2))
}

# 走一遍 IR。values：各變數的值（估計值與資料）；targets：要期望值的變數；place：改放在先驗平均的潛在變數。
# 回傳 values（含算好的決定性變數）、每個 target 的 m、v、（要機率時）prob
ir_expect <- function(ir, values, targets, outer, place = character(), want_prob = FALSE) {
  plan <- ir_sim_plan(ir)
  fun_env <- list2env(utils::modifyList(vec_fun, .jaba_reg$fun %||% list()), parent = baseenv())
  env <- list2env(c(ir$inputs[setdiff(names(ir$inputs), names(values))], values), parent = fun_env)
  blank <- \(v) rep(NA_real_, length(values[[v]]))
  out_m <- lapply(stats::setNames(targets, targets), blank)
  out_v <- out_m
  out_p <- list()
  for (gs in plan$groups) {
    k <- ir$row_decl[gs[1]]
    d <- ir$decls[[k]]
    v <- d$target
    if (d$type == "stoch" && !v %in% c(targets, place)) next
    if (d$type == "stoch" && v %in% targets) {
      # 觀測代碼（設限）那一列不是資料的期望值
      if (identical(d$dist, "dinterval")) next
    }
    rows <- gs - ir$gid0[k]
    elems <- plan$row_elems[gs]
    vec <- plan$vec_ok[k] && all(lengths(elems) == 1)
    if (d$type == "determ") {
      x <- env[[v]]
      if (vec) {
        x[unlist(elems)] <- rep_len(as.vector(ir_sim_eval(d$rhs, d, rows, env, TRUE)), length(rows))
      } else {
        for (r in seq_along(rows)) x[elems[[r]]] <- as.vector(ir_sim_eval(d$rhs, d, rows[r], env, FALSE))
      }
      assign(v, x, envir = env)
      next
    }
    dist <- d$dist
    all_args <- as.list(d$rhs)[-1]
    bounds <- all_args[intersect(names(all_args), c("lower_", "upper_"))]
    arg_exprs <- ir_dist_args(d)
    if (length(bounds) > 0 && dist != "dnorm") {
      stop(sprintf("the mean of a truncated %s() is not available (`%s`)", dist, v), call. = FALSE)
    }
    is_cat <- dist %in% ir_sim_discrete
    if (!is_cat && !dist %in% c(names(ir_moments), names(ir_moments_row))) {
      stop(sprintf("no mean is known for %s() (`%s`)", dist, v), call. = FALSE)
    }
    # 整組一次，或一列一次
    blocks <- if (vec && !dist %in% names(ir_moments_row)) list(seq_along(rows)) else as.list(seq_along(rows))
    for (b in blocks) {
      el <- unlist(elems[b])
      n <- length(el)
      one <- \(e) {
        val <- ir_sim_eval(e, d, rows[b], env, vec)
        if (vec) as.vector(val) else val
      }
      a <- lapply(arg_exprs, one)
      if (is_cat) {
        p <- ir_cat_probs(dist, a, n)
        cats <- seq_len(ncol(p))
        mo <- list(m = as.vector(p %*% cats))
        mo$v <- as.vector(p %*% cats^2) - mo$m^2
        if (dist %in% ir_nominal) mo <- list(m = NA_real_, v = NA_real_)
        if (want_prob && v %in% targets) {
          old <- out_p[[v]]
          if (is.null(old)) old <- matrix(NA_real_, length(values[[v]]), ncol(p))
          if (ncol(old) < ncol(p)) old <- cbind(old, matrix(NA_real_, nrow(old), ncol(p) - ncol(old)))
          old[el, cats] <- p
          out_p[[v]] <- old
        }
      } else if (dist %in% names(ir_moments_row)) {
        mo <- ir_moments_row[[dist]](a)
      } else if (length(bounds) > 0) {
        bd <- lapply(bounds, one)
        mo <- ir_moments_tnorm(a, bd$lower_ %||% -Inf, bd$upper_ %||% Inf)
      } else {
        mo <- ir_moments[[dist]](a)
      }
      if (v %in% targets) {
        out_m[[v]][el] <- rep_len(as.vector(mo$m), n)
        out_v[[v]][el] <- rep_len(as.vector(mo$v), n)
      }
      if (v %in% place) {
        x <- env[[v]]
        x[el] <- rep_len(as.vector(mo$m), n)
        assign(v, x, envir = env)
      }
    }
  }
  list(m = out_m, v = out_v, prob = out_p, env = env)
}

# 潛在變數在資料下的位置：只有 Laplace 層時是內層的條件眾數（lme4 的 ranef() 同一個量），有求積層時是 EAP
latent_position <- function(fit) {
  model <- fit$model
  ir <- model$ir
  lay <- model$layers
  if (length(c(lay$random, lay$sr)) == 0) return(list())
  if (length(lay$sr) == 0) {
    obj <- model$laplace_obj %||% model$obj
    obj$fn(fit$par)
    pl <- eng_par_list(obj, fit$par, eng_last_par(obj))
    # 隨機效果不變換，直接放回變數裡（其餘元素是資料或決定性的值）
    return(lapply(stats::setNames(lay$random, lay$random), \(v) {
      x <- ir$values[[v]]
      x[model$idx[[v]]] <- as.vector(pl[[v]])
      x
    }))
  }
  eap <- suppressWarnings(jaba_casewise(fit))$eap
  vars <- c(lay$random, lay$sr)
  lapply(stats::setNames(vars, vars), \(v) {
    x <- ir$values[[v]]
    idx <- match(ir_elem_names(ir, v, seq_along(x)), names(eap))
    x[!is.na(idx)] <- eap[idx[!is.na(idx)]]
    x
  })
}

# 類別的每一種可能：labels 是 N × K（categorical，一欄一類）或 N × 2^K（二元屬性，一欄一種組合）的欄意義。
# 回傳清單，每個元素是把 z 整個放在那一種可能的值
class_settings <- function(ir, v, n_col) {
  x <- ir$values[[v]]
  dims <- ir$vars[[v]]$dims
  dist <- unique(ir_row_dist(ir, ir_var_rows(ir, v)))
  if (all(dist %in% ir_nominal)) {
    return(lapply(seq_len(n_col), \(k) {
      x[] <- k
      x
    }))
  }
  n_att <- if (length(dims) > 1) dims[2] else 1
  grid <- as.matrix(expand.grid(rep(list(0:1), n_att)))
  if (nrow(grid) != n_col) stop("the classes of `", v, "` have an unknown layout", call. = FALSE)
  lapply(seq_len(n_col), \(k) {
    x[] <- rep(grid[k, ], each = length(x) / n_att)
    x
  })
}

# 觀測變數 y 的每個元素屬於類別變數 z 的哪一列（單位）；和 z 無關的是 NA
class_unit_of <- function(ir, y, z) {
  n_unit <- ir$vars[[z]]$dims[1]
  z_rows <- ir_var_rows(ir, z)
  out <- rep(NA_integer_, length(ir$values[[y]]))
  for (g in ir_var_rows(ir, y)) {
    up <- intersect(ir_stoch_parents(ir, g), z_rows)
    if (length(up) == 0) next
    unit <- unique((unlist(lapply(up, \(r) ir_row_elems(ir, r))) - 1L) %% n_unit + 1L)
    if (length(unit) > 1) stop(sprintf("`%s` depends on the classes of several units", y), call. = FALSE)
    out[ir_row_elems(ir, g)] <- unit
  }
  out
}

# 類別的先驗機率（latent = "population"）：N × 欄數，欄同 post_class()
class_prior <- function(ir, v, ex, n_col) {
  n_unit <- ir$vars[[v]]$dims[1]
  if (!is.null(ex$prob[[v]])) return(ex$prob[[v]])
  p1 <- matrix(ex$m[[v]], n_unit)
  grid <- as.matrix(expand.grid(rep(list(0:1), ncol(p1))))
  out <- vapply(seq_len(nrow(grid)), \(k) {
    apply(p1, 1, \(p) prod(ifelse(grid[k, ] == 1, p, 1 - p)))
  }, numeric(n_unit))
  matrix(out, n_unit)
}

# 期望值的本體：fit 可以帶別的 model（predict(newdata =)），position 是潛在變數的位置（NULL 是先驗平均）
expect_fit <- function(fit, position, pc, want_prob = FALSE) {
  model <- fit$model
  ir <- model$ir
  lay <- model$layers
  latent <- c(lay$random, lay$sr)
  values <- ir$values
  est <- fit_values(fit, internal = TRUE)
  for (v in names(est)) values[[v]] <- est[[v]]
  for (v in names(position)) values[[v]] <- position[[v]]
  place <- if (is.null(position)) latent else character()
  obs <- unique(unlist(lapply(ir$decls, \(d) if (d$kind == "lik" && !identical(d$dist, "dinterval")) d$target)))
  obs <- setdiff(obs, latent)
  if (length(obs) == 0) stop("the model has no observed variable with a distribution", call. = FALSE)
  z <- lay$marginalize
  if (length(z) == 0) return(ir_expect(ir, values, obs, place = place, want_prob = want_prob)[c("m", "v", "prob")])
  if (length(z) > 1) stop("models with more than one summed-out variable are not covered", call. = FALSE)
  if (is.null(pc)) {
    ex <- ir_expect(ir, values, z, place = place, want_prob = TRUE)
    pc <- class_prior(ir, z, ex)
  }
  unit <- lapply(stats::setNames(obs, obs), \(y) class_unit_of(ir, y, z))
  sets <- class_settings(ir, z, ncol(pc))
  runs <- lapply(sets, \(x) {
    values[[z]] <- x
    ir_expect(ir, values, obs, place = place, want_prob = want_prob)
  })
  out <- list(m = list(), v = list(), prob = list())
  for (y in obs) {
    w <- pc[ifelse(is.na(unit[[y]]), 1L, unit[[y]]), , drop = FALSE]
    w[is.na(unit[[y]]), ] <- rep(c(1, rep(0, ncol(pc) - 1)), each = sum(is.na(unit[[y]])))
    m <- 0
    m2 <- 0
    p <- 0
    for (k in seq_along(runs)) {
      mk <- runs[[k]]$m[[y]]
      m <- m + w[, k] * mk
      m2 <- m2 + w[, k] * (runs[[k]]$v[[y]] + mk^2)
      if (!is.null(runs[[k]]$prob[[y]])) p <- p + w[, k] * runs[[k]]$prob[[y]]
    }
    out$m[[y]] <- m
    out$v[[y]] <- m2 - m^2
    if (is.matrix(p)) out$prob[[y]] <- p
  }
  out
}

# 照資料的形狀；只有一個觀測變數時直接回傳它
shape_like_data <- function(x, ir) {
  out <- lapply(stats::setNames(names(x), names(x)), \(v) {
    d <- ir$vars[[v]]$dims
    if (length(d) > 1) array(x[[v]], d) else as.vector(x[[v]])
  })
  if (length(out) == 1) out[[1]] else out
}

shape_prob <- function(p, ir) {
  out <- lapply(stats::setNames(names(p), names(p)), \(v) {
    d <- ir$vars[[v]]$dims
    if (length(d) > 1) array(p[[v]], c(d, ncol(p[[v]]))) else p[[v]]
  })
  if (length(out) == 1) out[[1]] else out
}

# newdata：換掉原本資料裡的同名項目，重建模式（外層參數的個數要一樣）。
# 沒給觀測變數時放一個佔位的值（只用來決定長度）
predict_model <- function(object, newdata) {
  model <- object$model
  args <- model$input
  if (is.null(args)) stop("predict(): `newdata` needs a model built by jaba()", call. = FALSE)
  old <- c(as.list(args$data), as.list(args$constants))
  newdata <- as.list(newdata)
  unknown <- setdiff(names(newdata), names(old))
  if (is.null(names(newdata)) || length(unknown) > 0) {
    stop(sprintf("predict(): `newdata` must be named like the data of the fit (%s)%s", paste(names(old), collapse = ", "),
      if (length(unknown) > 0) paste0("; not there: ", paste(unknown, collapse = ", ")) else ""), call. = FALSE)
  }
  n_of <- \(x) if (is.null(dim(x))) length(x) else nrow(x)
  obs <- unique(unlist(lapply(model$ir$decls, \(d) if (d$kind == "lik") d$target)))
  fill <- setdiff(intersect(obs, names(old)), names(newdata))
  resized <- character()
  for (y in fill) {
    twins <- Filter(\(v) n_of(old[[v]]) == n_of(old[[y]]), names(newdata))
    n_new <- unique(vapply(twins, \(v) n_of(newdata[[v]]), numeric(1)))
    if (length(n_new) > 1) {
      stop(sprintf("predict(): the lengths in `newdata` disagree (%s)", paste(n_new, collapse = ", ")), call. = FALSE)
    }
    if (length(n_new) == 0 || n_new == n_of(old[[y]])) next
    x <- old[[y]]
    x[is.na(x)] <- x[!is.na(x)][1]
    pos <- rep_len(seq_len(n_of(x)), n_new)
    newdata[[y]] <- if (is.null(dim(x))) x[pos] else x[pos, , drop = FALSE]
    resized <- c(resized, y)
  }
  put <- \(x) {
    x <- as.list(x)
    hit <- intersect(names(x), names(newdata))
    x[hit] <- newdata[hit]
    x
  }
  args$data <- put(args$data)
  args$constants <- put(args$constants)
  args$bayes <- isTRUE(model$bayes)
  new <- tryCatch(suppressWarnings(suppressMessages(do.call(jaba_build_code, args, quote = TRUE))), error = \(e) {
    stop("predict(): the model cannot be built with `newdata`: ", conditionMessage(e),
      ". Sizes such as the number of rows are data too: give them in `newdata`", call. = FALSE)
  })
  if (!identical(names(new$obj$par), names(object$par))) {
    stop("predict(): with `newdata` the model has other parameters than the fit (for example another number of ",
      "predictors or fixed groups)", call. = FALSE)
  }
  # 觀測變數自己當預測變數時（自我迴歸），佔位的值會進到期望值裡
  lagged <- Filter(\(y) any(new$ir$reads$var %in% y), resized)
  if (length(lagged) > 0) {
    stop(sprintf("predict(): `%s` is also a predictor in the model (for example a lag); give it in `newdata`",
      lagged[1]), call. = FALSE)
  }
  new
}

#' Fitted values, residuals and predictions
#'
#' The mean of every observed variable at the estimates. `fitted()` and
#' `predict()` without `newdata` give the same values.
#'
#' With `latent = "conditional"` the latent variables are placed at their
#' values given the data: the conditional modes when all are integrated by
#' Laplace (as in `lme4::fitted()`), the posterior means of
#' [jaba_casewise()] when some are integrated by quadrature. This is the mean
#' of `y` at one point of the latent variable, not an average over its
#' posterior; for nonlinear models the two differ. With
#' `latent = "population"` they are placed at the mean of their distribution
#' (0 for a centered random effect; `re.form = NA` in lme4), which in a
#' nonlinear model is not the marginal mean of `y`.
#'
#' Classes that are summed out are averaged: the mean of each class is
#' weighted by the posterior class probabilities ([post_class()]), or by the
#' prior ones for `"population"`.
#'
#' For ordered categories the value is the expected category number, 1 to K.
#' Unordered categories have no mean (`NA`); use `type = "prob"`. For
#' `asymmetric_laplace()` the value is the modelled quantile, not the mean.
#' Truncated distributions other than the normal, `loglik()` outcomes and
#' registered densities are not covered (an error).
#'
#' @param object A `jaba_fit` from [jaba_ml()].
#' @param newdata Optional named list (or data frame) that replaces entries of
#'   the data of the fit. Entries not named keep their old values. Sizes used
#'   in the model, such as the number of rows, are data too. The observed
#'   variable can be left out. With `latent = "conditional"` the latent
#'   variables keep their values from the fit, so their number must not
#'   change: the group indices in `newdata` refer to the groups of the fit.
#' @param latent `"conditional"` (default) or `"population"`, see Details.
#' @param type For `predict()`: `"response"` (default) the mean, `"prob"` the
#'   category probabilities (categorical outcomes). For `residuals()`:
#'   `"response"` is `y` minus the fitted value, `"pearson"` divides by the
#'   standard deviation of `y` at the fitted value.
#' @param ... Unused.
#' @return An array in the shape of the observed variable, or a named list of
#'   them when the model has several. `type = "prob"` adds a last dimension
#'   for the categories. Residuals of missing values are `NA`.
#' @examples
#' set.seed(1)
#' x <- rnorm(50)
#' y <- 1 + 2 * x + rnorm(50)
#' m <- jaba_model({
#'   a ~ normal(0, 10)
#'   b ~ normal(0, 10)
#'   s ~ half_normal(5)
#'   y ~ normal(a + b * x, s, observed = TRUE)
#' })
#' fit <- jaba(m, data = list(y = y, x = x), method = "ml")
#' all.equal(fitted(fit), unname(fitted(lm(y ~ x))), tolerance = 1e-5)
#' predict(fit, newdata = list(x = c(0, 1)))
#' @export
predict.jaba_fit <- function(object, newdata = NULL, latent = c("conditional", "population"),
                             type = c("response", "prob"), ...) {
  latent <- match.arg(latent)
  type <- match.arg(type)
  ex <- predict_moments(object, newdata, latent, type == "prob", "predict()")
  if (type == "response") return(shape_like_data(ex$m, ex$ir))
  if (length(ex$prob) == 0) {
    stop("predict(): type = \"prob\" is for categorical outcomes; the mean of a binary outcome is its probability",
      call. = FALSE)
  }
  shape_prob(ex$prob, ex$ir)
}

predict_moments <- function(object, newdata, latent, want_prob, caller) {
  if (is.null(object$model$ir)) {
    stop(caller, ": needs a model built from jaba_model() code", call. = FALSE)
  }
  lay <- object$model$layers
  has_latent <- length(c(lay$random, lay$sr)) > 0
  position <- if (latent == "conditional") latent_position(object) else if (has_latent) NULL else list()
  pc <- if (latent == "conditional" && length(lay$marginalize) > 0) post_class(object) else NULL
  if (!is.null(newdata)) {
    new <- predict_model(object, newdata)
    dims_of <- \(m, vars) lapply(m$ir$vars[vars], `[[`, "dims")
    vars <- c(lay$random, lay$sr, lay$marginalize)
    if (latent == "conditional" && !identical(dims_of(object$model, vars), dims_of(new, vars))) {
      stop(caller, ": `newdata` changes the number of latent values (", paste(vars, collapse = ", "),
        "), and the new ones have no estimate; use latent = \"population\"", call. = FALSE)
    }
    object$model <- new
  }
  ex <- tryCatch(expect_fit(object, position, pc, want_prob), error = \(e) {
    stop(caller, ": ", conditionMessage(e), call. = FALSE)
  })
  ex$ir <- object$model$ir
  ex
}

#' @rdname predict.jaba_fit
#' @export
fitted.jaba_fit <- function(object, latent = c("conditional", "population"), ...) {
  ex <- predict_moments(object, NULL, match.arg(latent), FALSE, "fitted()")
  shape_like_data(ex$m, ex$ir)
}

#' @rdname predict.jaba_fit
#' @export
residuals.jaba_fit <- function(object, type = c("response", "pearson"), latent = c("conditional", "population"), ...) {
  type <- match.arg(type)
  ex <- predict_moments(object, NULL, match.arg(latent), FALSE, "residuals()")
  ir <- ex$ir
  res <- lapply(stats::setNames(names(ex$m), names(ex$m)), \(v) {
    y <- as.numeric(ir$values[[v]])
    y[!as.vector(ir$observed[[v]])] <- NA
    r <- y - ex$m[[v]]
    if (type == "pearson") r / sqrt(ex$v[[v]]) else r
  })
  shape_like_data(res, ir)
}
