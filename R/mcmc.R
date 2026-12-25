# 外層 MCMC：內層（random 用 Laplace、sr 與 marginalize 精確）已經在 obj$fn 裡積掉，
# 這裡只抽外層參數（MCMC-INLA 的結構：Gómez-Rubio & Rue, 2018）。
# jaba_mh：連續外層，隨機漫步 MH，在無限制尺度 u 上提案。
# jaba_gibbs：離散外層（例如變點），每個值錄一個帶子；離散的條件分配直接列舉後抽，連續的用 MH。

# 失敗的內層最佳化當成機率 0（拒絕），不要讓整條鏈中斷
safe_log_post <- function(fn) {
  function(u) {
    val <- tryCatch(suppressWarnings(fn(u)), error = function(e) -Inf)
    if (!is.finite(val)) val <- -Inf
    val
  }
}

# 一步隨機漫步 MH；回傳新狀態與是否接受
mh_step <- function(u, lp, log_post, chol_prop, step) {
  z <- stats::rnorm(length(u))
  u_new <- u + step * as.vector(z %*% chol_prop)
  lp_new <- log_post(u_new)
  log_r <- lp_new - lp
  # 目前的值是 -Inf 時任何有限的提案都接受（之前 log_r = Inf 不是有限值，鏈永遠不動）
  accept <- is.finite(lp_new) && (!is.finite(lp) || log(stats::runif(1)) < log_r)
  if (accept) return(list(u = u_new, lp = lp_new, accept = TRUE, inf = FALSE))
  list(u = u, lp = lp, accept = FALSE, inf = !is.finite(lp_new))
}

# 提案的共變異：眾數處 Hessian 的反矩陣（u 尺度）。回傳右因子 R（z %*% R 的共變異是 H⁻¹），
# 用 chol(H) 加 backsolve，不先求逆（E43）。H 不正定時：數值雜訊就把壞的特徵值換成量到的曲率
# （hess_classify()）；鞍點或平坦方向時提案沒有好的尺度，才退回單位矩陣
proposal_chol <- function(ff, u) {
  hess <- -ff$he(u)
  fac <- if (all(is.finite(hess))) cov_factor(hess) else NULL
  if (is.null(fac) && all(is.finite(hess))) {
    hc <- tryCatch(hess_classify(hess, ff$fn, u, caller = "jaba_mcmc"), error = function(e) NULL)
    if (!is.null(hc) && hc$status == "noise") {
      warning(sprintf(paste0("jaba_mcmc: the Hessian at the mode was not positive definite from numerical error; ",
        "%d direction(s) of the proposal use the curvature measured one standard error either way"), hc$n_fixed),
        call. = FALSE)
      fac <- cov_factor(hc$h)
    }
  }
  if (is.null(fac)) {
    warning("jaba_mcmc: the Hessian at the mode is not positive definite; using an identity proposal", call. = FALSE)
    return(diag(length(u)))
  }
  t(fac)
}

mcmc_summary <- function(draws, chain = NULL) {
  if (is.null(chain)) chain <- rep(1L, nrow(draws))
  by_chain <- split(seq_len(nrow(draws)), chain)
  ess <- if (requireNamespace("coda", quietly = TRUE)) {
    coda::effectiveSize(coda::as.mcmc.list(lapply(by_chain, \(r) coda::mcmc(draws[r, , drop = FALSE]))))
  } else {
    rep(NA_real_, ncol(draws))
  }
  out <- data.frame(par = colnames(draws), mean = colMeans(draws), sd = apply(draws, 2, stats::sd),
    q025 = apply(draws, 2, stats::quantile, 0.025), q500 = apply(draws, 2, stats::median),
    q975 = apply(draws, 2, stats::quantile, 0.975), ess = unname(ess), row.names = NULL)
  if (length(by_chain) > 1) out$rhat <- apply(draws, 2, split_rhat, by_chain = by_chain)
  # 分箱的 MCSE 與 τ_int（E22，見 mcse.R）；SD 與分位數的 MCSE 在 attr(, "mcse")
  mt <- mcse_table(draws, chain)
  out$mcse <- mt$mcse
  out$tau <- mt$tau
  attr(out, "mcse") <- mt
  out
}

# split R-hat（Gelman et al., BDA3 §11.4）：每條鏈切成兩半，比較半鏈之間與之內的變異
split_rhat <- function(x, by_chain) {
  halves <- unlist(lapply(by_chain, \(r) {
    n <- length(r)
    h <- floor(n / 2)
    list(x[r[seq_len(h)]], x[r[h + seq_len(h)]])
  }), recursive = FALSE)
  n <- length(halves[[1]])
  means <- vapply(halves, mean, numeric(1))
  vars <- vapply(halves, stats::var, numeric(1))
  w <- mean(vars)
  b <- n * stats::var(means)
  sqrt(((n - 1) / n * w + b / n) / w)
}

# 亂數種子：設定後在呼叫者離開時還原全域 RNG，函數不改變使用者之後的亂數
local_seed <- function(seed, envir = parent.frame()) {
  if (is.null(seed)) return(invisible())
  had_seed <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  old <- if (had_seed) get(".Random.seed", envir = globalenv()) else NULL
  restore <- function() {
    if (had_seed) assign(".Random.seed", old, envir = globalenv())
    if (!had_seed && exists(".Random.seed", envir = globalenv(), inherits = FALSE)) rm(".Random.seed", envir = globalenv())
  }
  do.call(on.exit, list(call("(", as.call(list(restore))), add = TRUE), envir = envir)
  set.seed(seed)
  invisible()
}

check_iter <- function(iter, warmup, thin, caller) {
  ok <- is.numeric(iter) && is.numeric(warmup) && is.numeric(thin) && warmup >= 0 && thin >= 1 && iter - warmup >= thin
  if (!ok) stop(caller, ": need warmup >= 0, thin >= 1 and iter - warmup >= thin (iter counts warmup)")
  invisible()
}

#' Random-walk Metropolis-Hastings for the outer parameters
#'
#' Samples the outer parameters with the inner layers integrated inside the
#' objective (Laplace for `laplace()`, a grid sum for `quadrature()` and `grid()`, an exact sum for
#' `enumerate()`), as in MCMC-INLA (Gómez-Rubio and Rue, 2018). Proposals are
#' Gaussian on the unconstrained scale with covariance equal to the inverse
#' Hessian at the posterior mode; the step size is adapted during warmup
#' towards an acceptance rate of 0.234 and then held fixed. Each step costs one
#' evaluation of the objective (one inner optimization when there is a
#' Laplace layer).
#'
#' The draws target the same approximate posterior as `jaba_aghq()`; MH only
#' removes the Gaussian or quadrature approximation of the outer layer. For a
#' handful of outer parameters `jaba_aghq()` is usually faster; MH is meant for
#' checking it, and as the continuous step of `jaba_gibbs()`.
#'
#' @param model A `jaba_model` built with `bayes = TRUE`.
#' @param iter Total number of iterations, warmup included (as in `jaba_stan()`).
#' @param warmup Number of warmup iterations; the step size is adapted here and
#'   the draws are discarded.
#' @param thin Keep every `thin`-th draw after warmup.
#' @param start Optional start for `model$obj$par`; by default the posterior
#'   mode from `jaba_ml()`.
#' @param seed Random seed. The global RNG state is restored on exit, so the
#'   call does not change later random numbers; `NULL` uses the current state.
#' @param control Extra `nlminb()` settings for finding the mode.
#' @return An object of class `jaba_bayes` with the draws (`$draws`, on the
#'   scale of `model$obj$par`), the acceptance rate (`$accept`) and a summary
#'   table with effective sample sizes from coda.
#' @noRd
jaba_mh <- function(model, iter = 6000, warmup = 1000, thin = 1, start = NULL, seed = 1, control = list(),
                    jitter = 0) {
  check_bayes(model, "jaba_mcmc")
  check_iter(iter, warmup, thin, "jaba_mcmc")
  local_seed(seed)
  n_iter <- iter - warmup
  burn <- warmup
  t0 <- proc.time()[["elapsed"]]
  outer <- outer_ff(model)
  tr <- outer$transform
  log_post <- safe_log_post(outer$ff$fn)
  st <- outer_start(model, start, control)
  # 軌跡上的每一步都呼叫 fn()：結束時把 obj 的狀態還原成起點時的樣子（E3）
  state <- eng_state_save(model$obj)
  on.exit(eng_state_restore(model$obj, state), add = TRUE)
  u <- tr$to_u(st$par)
  chol_prop <- proposal_chol(outer$ff, u)
  d <- length(u)
  # 多條鏈：從眾數附近分散開始（jitter 倍的後驗 SD），R-hat 才有檢查的意義
  if (jitter > 0) u <- u + jitter * as.vector(stats::rnorm(d) %*% chol_prop)
  step <- 2.38 / sqrt(d)
  lp <- log_post(u)
  if (!is.finite(lp)) {
    lp <- log_post(tr$to_u(st$par))
    if (!is.finite(lp)) {
      stop("jaba_mcmc: the log posterior is not finite at the starting values; give other `start`", call. = FALSE)
    }
    u <- tr$to_u(st$par)
  }
  n_keep <- floor(n_iter / thin)
  draws <- matrix(NA_real_, n_keep, d)
  # 每個保留樣本的 log 後驗（u 尺度，含 Jacobian）：熱化檢查用（E23）
  lp_keep <- numeric(n_keep)
  n_acc <- 0
  n_inf <- 0
  for (it in seq_len(burn + n_iter)) {
    res <- mh_step(u, lp, log_post, chol_prop, step)
    u <- res$u
    lp <- res$lp
    if (it <= burn) {
      step <- step * exp((as.numeric(res$accept) - 0.234) / sqrt(it))
      next
    }
    n_acc <- n_acc + res$accept
    n_inf <- n_inf + res$inf
    keep <- it - burn
    if (keep %% thin == 0) {
      draws[keep / thin, ] <- tr$to_x(u)
      lp_keep[keep / thin] <- lp
    }
  }
  sec <- proc.time()[["elapsed"]] - t0
  colnames(draws) <- outer_labels(model)
  accept <- n_acc / n_iter
  structure(list(model = model, method = sprintf("random-walk MH (acceptance %.2f)", accept),
    summary = mcmc_summary(draws), draws = draws, lp = lp_keep, accept = accept, step = step, n_inf = n_inf,
    sec = sec, k = NA), class = "jaba_bayes")
}

#' Gibbs sampling over discrete outer parameters
#'
#' For discrete parameters such as a change point or a model indicator, which
#' have no gradient and cannot go into `fixed`. Write them in the BUGS code
#' with their prior as usual (for example `cp ~ dcat(pi[1:K])`) and list their
#' possible values in `gibbs`. One `jaba_model` is built for each combination
#' of values, with the discrete parameters passed as data, so the objective of
#' each includes the prior of the discrete parameters.
#'
#' Each iteration (1) draws every discrete parameter from its exact
#' conditional given the others and the continuous outer parameters (one
#' objective evaluation per candidate value), then (2) takes `mh_steps`
#' random-walk MH steps for the continuous outer parameters given the
#' discrete ones. The inner layers stay integrated as in `jaba_mh()`.
#'
#' The number of models is the product of the numbers of values, so this is
#' meant for a few discrete parameters with tens of values each. Building the
#' models dominates the cost for small data. When one discrete parameter
#' affects independent groups of the data (a latent class per person), use
#' `enumerate()` instead: it sums exactly in one evaluation.
#'
#' @param code BUGS code (`quote({ ... })`).
#' @param gibbs Named list: for each discrete parameter, its possible values.
#' @param data,constants,inits,... Passed to `jaba()` (with `bayes = TRUE`).
#'   `inits` may hold starting values of the discrete parameters; otherwise the
#'   first value is used.
#' @param iter,warmup,thin,seed As in `jaba_mh()`.
#' @param mh_steps MH steps for the continuous parameters per iteration.
#' @param max_models Refuse more combinations than this.
#' @return An object of class `jaba_bayes` with the draws of the continuous
#'   outer parameters and the discrete ones (`$draws`), the posterior
#'   frequencies of the discrete values (`$discrete`), the built models
#'   (`$models`) and the time spent building them (`$sec_build`).
#' @noRd
jaba_gibbs <- function(code, gibbs, data = list(), constants = list(), inits = list(), ..., iter = 6000,
                       warmup = 1000, thin = 1, mh_steps = 1, seed = 1, max_models = 500) {
  if (!is.list(gibbs) || is.null(names(gibbs)) || any(names(gibbs) == "")) {
    stop("jaba_mcmc: `gibbs` must be a named list of possible values, for example list(cp = 1:20)")
  }
  grid <- expand.grid(gibbs, KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  if (nrow(grid) > max_models) {
    stop(sprintf("jaba_mcmc: %d combinations of the discrete values exceed max_models = %d", nrow(grid), max_models))
  }
  check_iter(iter, warmup, thin, "jaba_mcmc")
  local_seed(seed)
  n_iter <- iter - warmup
  burn <- warmup
  gvars <- names(gibbs)
  inits_cont <- inits[setdiff(names(inits), gvars)]
  t0 <- proc.time()[["elapsed"]]
  models <- lapply(seq_len(nrow(grid)), \(r) {
    data_r <- utils::modifyList(data, as.list(grid[r, , drop = FALSE]))
    jaba_build_code(code, data = data_r, constants = constants, inits = inits_cont, bayes = TRUE, ...)
  })
  sec_build <- proc.time()[["elapsed"]] - t0
  par_names <- names(models[[1]]$obj$par)
  same_par <- vapply(models, \(md) identical(names(md$obj$par), par_names), logical(1))
  if (!all(same_par)) stop("jaba_mcmc: the outer parameters differ between values of the discrete parameters")
  lp_gibbs <- vapply(models, \(md) gibbs_log_prior(md$ir, gvars), numeric(1))
  posts <- lapply(seq_along(models), \(r) {
    outer <- outer_ff(models[[r]])
    lp_r <- lp_gibbs[r]
    fn_r <- safe_log_post(outer$ff$fn)
    list(fn = function(u) fn_r(u) + lp_r, ff = outer$ff, tr = outer$transform)
  })

  # 起點：離散參數用 inits（沒有就取第一個值），連續參數用該組合的後驗眾數
  start_val <- lapply(setNames(gvars, gvars), \(v) if (!is.null(inits[[v]])) inits[[v]] else gibbs[[v]][1])
  row_now <- which(Reduce(`&`, lapply(gvars, \(v) grid[[v]] == start_val[[v]])))
  if (length(row_now) != 1) stop("jaba_mcmc: the starting value of the discrete parameters is not among `gibbs`")
  fit0 <- jaba_ml(models[[row_now]])
  tr <- posts[[row_now]]$tr
  u <- tr$to_u(fit0$par)
  chol_prop <- proposal_chol(posts[[row_now]]$ff, u)
  d <- length(u)
  step <- 2.38 / sqrt(d)
  lp <- posts[[row_now]]$fn(u)

  n_keep <- floor(n_iter / thin)
  draws <- matrix(NA_real_, n_keep, d + length(gvars))
  lp_keep <- numeric(n_keep)
  n_acc <- 0
  n_mh <- 0
  n_inf <- 0
  t1 <- proc.time()[["elapsed"]]
  for (it in seq_len(burn + n_iter)) {
    # (1) 每個離散參數：列舉候選值，從精確的條件分配抽
    for (v in gvars) {
      others <- setdiff(gvars, v)
      match_others <- rep(TRUE, nrow(grid))
      for (o in others) match_others <- match_others & grid[[o]] == grid[[o]][row_now]
      cand <- which(match_others)
      lp_cand <- vapply(cand, \(r) posts[[r]]$fn(u), numeric(1))
      w <- exp(lp_cand - max(lp_cand))
      row_now <- cand[sample.int(length(cand), 1, prob = w)]
    }
    # (2) 連續參數：給定離散值的 MH
    lp <- posts[[row_now]]$fn(u)
    for (s in seq_len(mh_steps)) {
      res <- mh_step(u, lp, posts[[row_now]]$fn, chol_prop, step)
      u <- res$u
      lp <- res$lp
      if (it <= burn) {
        n_adapt <- (it - 1) * mh_steps + s
        step <- step * exp((as.numeric(res$accept) - 0.234) / sqrt(n_adapt))
      } else {
        n_acc <- n_acc + res$accept
        n_inf <- n_inf + res$inf
        n_mh <- n_mh + 1
      }
    }
    if (it <= burn) next
    keep <- it - burn
    if (keep %% thin == 0) {
      draws[keep / thin, ] <- c(tr$to_x(u), unlist(grid[row_now, ]))
      lp_keep[keep / thin] <- lp
    }
  }
  sec <- proc.time()[["elapsed"]] - t1
  colnames(draws) <- c(outer_labels(models[[1]]), gvars)
  cont <- draws[, seq_len(d), drop = FALSE]
  discrete <- lapply(setNames(gvars, gvars), \(v) {
    tab <- table(factor(draws[, v], levels = gibbs[[v]]))
    data.frame(value = gibbs[[v]], prob = as.vector(tab) / nrow(draws))
  })
  accept <- n_acc / n_mh
  structure(list(model = models[[1]], models = models, grid = grid,
    method = sprintf("Gibbs (discrete: %s) + random-walk MH (acceptance %.2f)", paste(gvars, collapse = ", "), accept),
    summary = mcmc_summary(cont), discrete = discrete, draws = draws, lp = lp_keep,
    lp_check = lp_check(lp_keep), accept = accept, step = step, n_inf = n_inf, sec = sec,
    sec_build = sec_build, k = NA), class = "jaba_bayes")
}

# 離散參數當資料傳進每個模式，它的先驗列沒有要估計的上游，不在目標函數裡：
# 在 IR 上算 log p(離散值) 加回去（只在先驗的參數都是常數時成立）
gibbs_log_prior <- function(ir, gvars) {
  rows <- ir_var_rows(ir, gvars)
  rows <- rows[ir$row_stoch[rows]]
  up <- setdiff(ir_stoch_parents(ir, rows), rows)
  up <- up[!ir$row_obs[up]]
  if (length(up) > 0) {
    stop("jaba_mcmc: the prior of the `gibbs` variables depends on other unknowns (",
      paste(utils::head(vapply(up, \(g) ir_row_name(ir, g), character(1)), 3), collapse = ", "),
      "); only priors with constant parameters are supported", call. = FALSE)
  }
  det_up <- ir_ancestors(ir, rows)
  values <- ir_calculate(ir, det_up[!ir$row_stoch[det_up]])
  sum(vapply(rows, \(g) ir_row_logdens(ir, g, values), numeric(1)))
}
