# IR 的順向抽樣（simulate(engine = "ir")）：不經過 RTMB 的帶子，直接依 IR 的計算順序抽
#
# - 資料變數（含缺失的元素）與潛在變數（Laplace、格點、加總掉的離散）從各自的分配抽；
# - 其餘隨機變數是參數（含重新參數化的，例如序位門檻），放在估計值；
# - 決定性列照算。
# 所以 RTMB 不能模擬的模式（marginalize 的類別、dcat 資料、分組的多變量常態列）也能抽。
#
# 計畫：所有列依拓撲層級分組；同一層、同一個宣告的列彼此不相依，參數式子只用逐元素的運算時整組一次算
# （x[a, b] 改成 x[cbind(a, b)]），否則逐列算。

# ---- 每個分配的抽樣：n 個，參數是已求值的清單（長度 1 或 n）----
ir_rdist <- list(
  dnorm = \(n, a) stats::rnorm(n, a$mean, a$sd),
  dlnorm = \(n, a) stats::rlnorm(n, a$meanlog, a$sdlog),
  dbern = \(n, a) stats::rbinom(n, 1, a$prob),
  dbern_3pl = \(n, a) stats::rbinom(n, 1, a$g + (1 - a$g) * stats::plogis(a$eta)),
  dbin = \(n, a) stats::rbinom(n, a$size, a$prob),
  dpois = \(n, a) stats::rpois(n, a$lambda),
  dexp = \(n, a) stats::rexp(n, a$rate),
  dgamma = \(n, a) stats::rgamma(n, a$shape, scale = a$scale),
  dbeta = \(n, a) stats::rbeta(n, a$shape1, a$shape2),
  dunif = \(n, a) stats::runif(n, a$min, a$max),
  dlogis = \(n, a) stats::rlogis(n, a$location, a$scale),
  dt = \(n, a) a$mu + a$sigma * stats::rt(n, a$df),
  dweib = \(n, a) stats::rweibull(n, a$shape, a$scale),
  dnegbin = \(n, a) stats::rnbinom(n, size = a$size, prob = a$prob),
  dnegbin_log = \(n, a) stats::rnbinom(n, size = a$size, mu = exp(a$log_mu)),
  dshash = \(n, a) sim_draw$dshash(n, a$mu, a$sigma, a$nu, a$tau),
  dald = \(n, a) sim_draw$dald(n, a$mu, a$sigma, a$tau),
  dinvgamma = \(n, a) sim_draw$dinvgamma(n, a$shape, a$rate),
  dzipois = \(n, a) sim_draw$dzipois(n, a$lambda, a$zi),
  dzipois_logit = \(n, a) sim_draw$dzipois(n, exp(a$log_lambda), stats::plogis(a$logit_zi)),
  dzinb = \(n, a) ifelse(stats::runif(n) < a$zi, 0L, stats::rnbinom(n, size = a$size, prob = a$prob)),
  # PC prior：sd ~ Exp(lambda)；精準度 = 1 / sd^2
  dpc_sd = \(n, a) stats::rexp(n, -log(a$alpha) / a$u),
  dpc_prec = \(n, a) 1 / stats::rexp(n, -log(a$alpha) / a$u)^2
)

# 一列一個向量或矩陣的分配：回傳這一列左邊的所有元素（行優先）
ir_rdist_row <- list(
  dmnorm = \(a) as.vector(a$mean + t(chol(as.matrix(a$cov))) %*% stats::rnorm(length(a$mean))),
  ddirch = \(a) {
    g <- stats::rgamma(length(a$alpha), a$alpha)
    g / sum(g)
  },
  dwish = \(a) as.vector(stats::rWishart(1, a$df, as.matrix(a$scale))[, , 1]),
  dinvwish = \(a) as.vector(solve(stats::rWishart(1, a$df, solve(as.matrix(a$scale)))[, , 1])),
  # 設限代碼：0 若 t <= c[1]，k 若 c[k] < t <= c[k + 1]
  dinterval = \(a) findInterval(a$t, a$c, left.open = TRUE)
)

# 有限類別的分配：類別數與 log P(x = k)（用 vec_dist 的密度本身）
ir_rdist_discrete <- function(dist, a, n) {
  if (dist == "dcat") {
    p <- as.numeric(a$prob)
    return(sample.int(length(p), n, replace = TRUE, prob = p / sum(p)))
  }
  dens <- vec_dist[[dist]]
  n_cat <- do.call(sim_n_cat[[dist]], a)
  draw_discrete(n, n_cat, \(k) do.call(dens, c(list(k), a)))
}

ir_sim_discrete <- c("dcat", "dordlogit", "dordprobit", "dpcm", "dtppcm", "dcatlogit")

# 參數式子能不能整組一次算：只有逐元素的函數、沒有範圍索引
ir_sim_vec_ok <- function(e) {
  if (!is.call(e)) return(TRUE)
  fn <- as.character(e[[1]])
  if (identical(fn, "[")) {
    idx <- as.list(e)[-(1:2)]
    bad <- vapply(idx, \(ix) identical(ix, quote(expr = )) || (is.call(ix) && identical(ix[[1]], as.name(":"))),
      logical(1))
    if (any(bad)) return(FALSE)
    return(all(vapply(idx, ir_sim_vec_ok, logical(1))))
  }
  if (!fn %in% c(elementwise_fns, "ifelse")) return(FALSE)
  all(vapply(as.list(e)[-1], ir_sim_vec_ok, logical(1)))
}

# 整組一次算的式子：多維索引 x[a, b] → x[cbind(a, b)]（逐元素，不是子矩陣）
ir_sim_vec_expr <- function(e) {
  if (!is.call(e)) return(e)
  args <- lapply(as.list(e)[-1], ir_sim_vec_expr)
  if (identical(e[[1]], as.name("[")) && length(args) > 2) {
    return(call("[", args[[1]], as.call(c(list(as.name("cbind")), args[-1]))))
  }
  as.call(c(list(e[[1]]), args))
}

# 每一列定義的元素（左邊變數內的位置），一次建好
ir_sim_row_elems <- function(ir) {
  out <- vector("list", ir_n_rows(ir))
  for (v in names(ir$def)) {
    d <- ir$def[[v]]
    e <- which(!is.na(d))
    if (length(e) == 0) next
    parts <- split(e, d[e])
    out[as.integer(names(parts))] <- parts
  }
  out
}

# 抽樣計畫：依拓撲層級與宣告分組
ir_sim_plan <- function(ir) {
  if (!is.null(ir$cache$sim_plan)) return(ir$cache$sim_plan)
  gids <- seq_len(ir_n_rows(ir))
  lev <- ir_row_levels(ir, gids)
  key <- paste(lev, ir$row_decl, sep = ":")
  ord <- order(lev, ir$row_decl, gids)
  groups <- split(gids[ord], factor(key[ord], levels = unique(key[ord])))
  vec_ok <- vapply(ir$decls, \(d) {
    exprs <- if (d$type == "determ") list(d$rhs) else as.list(d$rhs)[-1]
    all(vapply(exprs, ir_sim_vec_ok, logical(1)))
  }, logical(1))
  plan <- list(groups = unname(groups), vec_ok = vec_ok, row_elems = ir_sim_row_elems(ir))
  assign("sim_plan", plan, envir = ir$cache)
  plan
}

# 一個式子在一組列（rows：宣告內的列號）上的值
ir_sim_eval <- function(e, d, rows, env, vec) {
  index <- as.list(as.data.frame(d$grid[rows, , drop = FALSE]))
  if (vec) return(eval(ir_sim_vec_expr(e), index, env))
  eval(e, index, env)
}

# 截斷：超出 [lower_, upper_] 的重抽，最多 200 輪
ir_sim_truncate <- function(draw, n, lo, hi) {
  x <- draw(seq_len(n))
  for (it in 1:200) {
    bad <- which(x < lo | x > hi)
    if (length(bad) == 0) return(x)
    x[bad] <- draw(bad)
  }
  stop("jaba.rtmb: simulate(): could not draw inside the truncation bounds", call. = FALSE)
}

# 順向抽一組資料。values：各變數現值（外層參數已放估計值）；outer：不抽的隨機變數（外層參數）
ir_simulate_once <- function(ir, values, outer) {
  plan <- ir_sim_plan(ir)
  fun_env <- list2env(utils::modifyList(vec_fun, .jaba_reg$fun %||% list()), parent = baseenv())
  env <- list2env(c(ir$inputs[setdiff(names(ir$inputs), names(values))], values), parent = fun_env)
  for (gs in plan$groups) {
    k <- ir$row_decl[gs[1]]
    d <- ir$decls[[k]]
    if (d$type == "stoch" && d$target %in% outer) next
    rows <- gs - ir$gid0[k]
    elems <- plan$row_elems[gs]
    one_each <- all(lengths(elems) == 1)
    vec <- plan$vec_ok[k] && one_each
    x <- env[[d$target]]
    if (d$type == "determ") {
      if (vec) {
        x[unlist(elems)] <- rep_len(as.vector(ir_sim_eval(d$rhs, d, rows, env, TRUE)), length(rows))
      } else {
        for (r in seq_along(rows)) x[elems[[r]]] <- as.vector(ir_sim_eval(d$rhs, d, rows[r], env, FALSE))
      }
      assign(d$target, x, envir = env)
      next
    }
    dist <- d$dist
    arg_exprs <- ir_dist_args(d)
    all_args <- as.list(d$rhs)[-1]
    bounds <- all_args[intersect(names(all_args), c("lower_", "upper_"))]
    eval_args <- function(exprs, rr, v) lapply(exprs, \(e) {
      val <- ir_sim_eval(e, d, rr, env, v)
      if (v) as.vector(val) else val
    })
    if (vec && (dist %in% names(ir_rdist) || dist %in% ir_sim_discrete)) {
      a <- eval_args(arg_exprs, rows, TRUE)
      n <- length(rows)
      draw <- if (dist %in% ir_sim_discrete) {
        \(i) ir_rdist_discrete(dist, lapply(a, \(v) if (length(v) == n) v[i] else v), length(i))
      } else {
        \(i) ir_rdist[[dist]](length(i), lapply(a, \(v) if (length(v) == n) v[i] else v))
      }
      vals <- if (length(bounds) > 0) {
        b <- eval_args(bounds, rows, TRUE)
        ir_sim_truncate(draw, n, rep_len(b$lower_ %||% -Inf, n), rep_len(b$upper_ %||% Inf, n))
      } else {
        draw(seq_len(n))
      }
      x[unlist(elems)] <- vals
    } else {
      for (r in seq_along(rows)) {
        a <- eval_args(arg_exprs, rows[r], FALSE)
        draw <- if (dist %in% names(ir_rdist_row)) {
          \(i) ir_rdist_row[[dist]](a)
        } else if (dist %in% ir_sim_discrete) {
          \(i) ir_rdist_discrete(dist, a, 1)
        } else if (dist %in% names(ir_rdist)) {
          \(i) ir_rdist[[dist]](length(elems[[r]]), a)
        } else {
          stop(sprintf("simulate(): this model cannot be simulated: no way to draw from %s() (`%s`)", dist, d$target), call. = FALSE)
        }
        vals <- if (length(bounds) > 0) {
          b <- eval_args(bounds, rows[r], FALSE)
          ir_sim_truncate(draw, length(elems[[r]]), b$lower_ %||% -Inf, b$upper_ %||% Inf)
        } else {
          draw(1)
        }
        x[elems[[r]]] <- vals
      }
    }
    assign(d$target, x, envir = env)
  }
  lapply(stats::setNames(names(values), names(values)), \(v) env[[v]])
}

# simulate(engine = "ir") 的本體：回傳 nsim 組變數值（全部變數）
ir_simulate <- function(fit, nsim) {
  model <- fit$model
  ir <- model$ir
  if (is.null(ir)) stop("simulate(): needs a model built from BUGS code or the embedded syntax", call. = FALSE)
  values <- ir$values
  est <- fit_values(fit, internal = TRUE)
  for (v in names(est)) values[[v]] <- est[[v]]
  stoch <- unique(vapply(Filter(\(d) d$type == "stoch", ir$decls), \(d) d$target, character(1)))
  outer <- setdiff(stoch, sim_drawn_vars(model))
  lapply(seq_len(nsim), \(r) ir_simulate_once(ir, values, outer))
}

# 模擬時抽的變數：資料變數（含缺失的元素）與潛在變數；其餘隨機變數都是參數，留在估計值。
# 不能只看 layers$fixed：重新參數化的變數（序位門檻 cut 由 jaba_c1_cut 與間距算出）不在裡面
sim_drawn_vars <- function(model) {
  lay <- model$layers
  c(lay$random, lay$sr, lay$marginalize, names(Filter(\(x) isTRUE(x$data), model$ir$vars)))
}

# RTMB 的 obj$simulate() 抽不對的模式：回傳原因，可以抽時回傳 NULL
# - 加總掉的離散潛在變數：帶子上沒有類別，每個類別的密度輪流覆蓋觀測值，留下最後一類的抽樣；
# - 截斷的變數：RTMB 的密度抽的是沒有截斷的分配（截斷只是目標函數裡另外減掉的常數）
rtmb_sim_blocker <- function(model) {
  if (length(model$layers$marginalize) > 0) return("summed-out discrete latent variables")
  drawn <- sim_drawn_vars(model)
  trunc <- Filter(\(d) {
    d$type == "stoch" && d$target %in% drawn && any(c("lower_", "upper_") %in% names(as.list(d$rhs)))
  }, model$ir$decls)
  if (length(trunc) > 0) return(sprintf("a truncated variable (`%s`)", trunc[[1]]$target))
  NULL
}
