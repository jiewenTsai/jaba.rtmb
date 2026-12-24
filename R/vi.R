# 變分層：每個單位的連續潛在變數用一個完整共變異的高斯分配 q_i(z) = N(m_i, L_i L_i') 近似，
# 外層參數與 (m, L) 一起最大化 ELBO。內層積分的三種做法是同一個式子：節點 z_ik = c_i + L_i x_k，
#   sr（固定格點）：c = 0、L 固定，log sum w exp(l)          → 邊際概似
#   sr_adaptive：c = 眾數、L = chol(H^-1)，log sum w exp(l)  → 邊際概似
#   jaba_vi：c = m、L 都是參數，sum w l + log|L| + 常數        → ELBO（下界）
# -ELBO = sum_k w_k f(psi, z = m + L x_k) - sum log diag(L) - K / 2 (1 + log 2 pi)，f = -log p(y, z | psi)。
# 節點 x_k 所有單位共用（K 維 GH 乘積格點，或固定的標準常態抽樣），所以期望值就是 f 在每個節點的加權和

#' Variational estimation of the outer parameters (Gaussian q per unit)
#'
#' Replaces the integral over the continuous latent variables (`random` and
#' `sr`) by a Gaussian variational approximation: each unit (the smallest
#' group of latent variables that the data connect, a person in an IRT model)
#' gets its own `q_i(z) = N(m_i, L_i L_i')` with a full covariance, and the
#' outer parameters are estimated together with all `m_i` and `L_i` by
#' maximizing the evidence lower bound (ELBO). The likelihood is the one jaba
#' generates from the model; nothing is written by hand.
#'
#' The expectation over `q` is computed with nodes shared by all units, and
#' each term of the model (each density in the model) gets the cheapest
#' rule that is exact enough for it. With `method = "gh"`:
#' \itemize{
#'   \item a term that uses one latent element `z_e` (an item loading on one
#'     dimension) is averaged over the marginal `N(m_e, Sigma_ee)` with a 1-D
#'     Gauss–Hermite rule of `q` points;
#'   \item a normal prior of the latent variables whose parameters contain no
#'     latent variables is quadratic in `z`, and `2 d` sigma points give its
#'     expectation exactly;
#'   \item any other term (for example an item loading on several
#'     dimensions) uses the `d`-dimensional product rule, `q^d` points.
#' }
#' The model is evaluated `q + 2 d` times when there are no terms of the last
#' kind, whatever `d` is. Write the model with the latent variable that the
#' data use (`theta[i, 1:K] ~ dmnorm(mu, cov = Sigma)`) rather than as a
#' linear map of standard-normal variables: the ELBO is the same, but each
#' item then depends on one element. `method = "draws"` uses `S` fixed
#' standard-normal draws for every term (DADVI, Giordano et al., 2024): the
#' estimates are conditional on the draws (`seed`). The rules are exact for a
#' Gaussian model with `q >= 2`.
#'
#' The ELBO is a lower bound on the log-likelihood, so `logLik()`, `AIC()` and
#' `anova()` do not apply. The standard errors invert the Schur complement of
#' the Hessian of -ELBO in the outer parameters (the curvature of the ELBO
#' profiled over `m` and `L`). For a Gaussian model `q` is the exact
#' posterior, and the estimates, the ELBO and the standard errors equal those
#' of maximum likelihood.
#'
#' Starting values: the outer parameters from `start`, from the `jaba_fit`
#' given as `model`, or from the model; `m_i` and `L_i` from the Laplace
#' approximation at those values (the conditional mode and the Cholesky factor
#' of the inverse Hessian of each unit). Starting from `jaba_ml()` avoids local
#' optima in which a loading collapses to 0.
#'
#' Optimizers: `"lbfgs"` (default, `optim()` L-BFGS-B) keeps only the last
#' gradients, so its cost stays low when there are thousands of `m_i` and
#' `L_i`; the standard errors then come from finite differences of the
#' gradient. `"newton"` tapes the gradient and the sparse Hessian of -ELBO
#' once with RTMB and takes damped Newton steps (Levenberg damping and step
#' halving), usually fewer than 10, and the Hessian at the solution gives the
#' standard errors; it converges more tightly, but building the Hessian tape
#' can take longer than the whole L-BFGS-B fit. If Newton stops before
#' convergence, `nlminb()` continues from where it stopped. `"nlminb"` gives
#' the same estimates, but with many units it spends most of its time in its
#' own dense quasi-Newton algebra (several times slower).
#'
#' When several fits run in parallel (for example a simulation with one
#' worker per core), set the BLAS to one thread in every worker
#' (`RhpcBLASctl::blas_set_num_threads(1)`, or `OPENBLAS_NUM_THREADS=1` before
#' R starts): a multithreaded BLAS in every worker oversubscribes the cores and
#' can make each fit many times slower.
#'
#' @param model A model from [jaba()], a `jaba_fit` from [jaba_ml()] (its
#'   model, with its estimates as the start), or a model from [jaba_model()].
#' @param data,... Data and other [jaba()] arguments when `model` comes from
#'   [jaba_model()].
#' @param method `"gh"` (Gauss–Hermite product nodes) or `"draws"` (fixed
#'   standard-normal draws).
#' @param q Gauss–Hermite points per dimension for `method = "gh"`.
#' @param S Number of draws for `method = "draws"`.
#' @param seed Seed of the draws.
#' @param start Optional start for `model$obj$par`.
#' @param control Extra `nlminb()` settings (used by `optimizer = "nlminb"`
#'   and when Newton hands over to `nlminb()`).
#' @param se Compute standard errors (default `TRUE`).
#' @param max_nodes Refuse product rules or draws larger than this (the model
#'   is evaluated at every node, so memory and time grow with it).
#' @param optimizer `"lbfgs"` (default), `"newton"` (sparse Hessian from
#'   RTMB) or `"nlminb"`; see Details.
#' @return An object of class `c("jaba_vi", "jaba_fit")`: `par` (outer
#'   estimates; `summary()`, `vcov()`, `jaba_delta()` and
#'   `summary(scale = "original")` work as for `jaba_ml()`), `elbo`,
#'   `convergence`, `max_grad`, `cov`, and `vi` with the settings and the
#'   table `latent` (mean and SD of `q` for every latent element, with its
#'   unit).
#' @export
jaba_vi <- function(model, data = NULL, ..., method = c("gh", "draws"), q = 7, S = 200, seed = 1, start = NULL,
                    control = list(), se = TRUE, max_nodes = 3000, optimizer = c("lbfgs", "newton", "nlminb")) {
  method <- match.arg(method)
  optimizer <- match.arg(optimizer)
  ff <- from_fit(model, start, "jaba_vi")
  model <- as_ml(model_or_build(ff$model, data, list(...), "jaba_vi"), "jaba_vi")
  start <- check_outer_start(model, ff$start, "jaba_vi")
  t0 <- proc.time()[["elapsed"]]
  setup <- vi_setup(model, start, method, q, S, seed, max_nodes)
  obj_vi <- setup$obj
  n_outer <- setup$n_outer
  lower <- c(model$lower, rep(-Inf, length(obj_vi$par) - n_outer))
  upper <- c(model$upper, rep(Inf, length(obj_vi$par) - n_outer))
  nlminb_ctrl <- utils::modifyList(list(iter.max = 5000, eval.max = 10000), control)
  if (optimizer == "newton" && identical(setup$tape, "atomic")) {
    # atomic 磁帶對 TMBad 是一整塊，Hessian 會變成稠密的
    message("jaba_vi: optimizer = \"newton\" needs the expanded tape; using \"lbfgs\"")
    optimizer <- "lbfgs"
  }
  hess_at <- NULL
  if (optimizer == "newton") {
    nt <- vi_newton(setup, lower, upper)
    if (is.null(nt)) {
      optimizer <- "nlminb"
    } else {
      opt <- nt$opt
      hess_at <- nt$hess_at
      if (opt$convergence != 0) {
        message("jaba_vi: Newton stopped before convergence (", opt$message, "); continuing with nlminb")
        opt <- outer_nlminb(opt$par, obj_vi$fn, obj_vi$gr, lower, upper, nlminb_ctrl, caller = "jaba_vi")
      }
    }
  }
  if (optimizer == "lbfgs") opt <- vi_lbfgs(obj_vi, lower, upper, nlminb_ctrl)
  if (optimizer == "nlminb") opt <- outer_nlminb(obj_vi$par, obj_vi$fn, obj_vi$gr, lower, upper, nlminb_ctrl,
    caller = "jaba_vi")
  sec <- proc.time()[["elapsed"]] - t0
  if (!is.finite(opt$objective)) {
    stop("jaba_vi: the ELBO is not finite at the end of the optimization; try other starting values", call. = FALSE)
  }
  x <- opt$par
  outer_idx <- seq_len(n_outer)
  psi <- stats::setNames(x[outer_idx], names(model$obj$par))
  grad <- as.numeric(obj_vi$gr(x))
  free <- c(!at_bound(psi, model$lower, model$upper, tol = 1e-4), rep(TRUE, length(x) - n_outer))
  max_grad <- if (any(free)) max(abs(grad[free])) else 0
  cov <- if (!se) {
    matrix(NA_real_, n_outer, n_outer)
  } else if (!is.null(hess_at)) {
    vi_cov(setup, x, model, hess = hess_at(x))
  } else {
    vi_cov(setup, x, model)
  }
  lat <- vi_latent_table(setup, x)
  fit <- structure(list(model = model, opt = opt, par = psi, nll = NA_real_, elbo = -opt$objective,
    convergence = opt$convergence, max_grad = max_grad, sec_fit = sec, cov = cov, n_nan_eval = opt$n_nan_eval,
    vi = list(method = method, optimizer = optimizer, tape = setup$tape, q = if (method == "gh") q else NA,
      S = if (method == "draws") S else NA,
      seed = if (method == "draws") seed else NA, n_nodes = setup$n_t, d_max = setup$d_max, latent = lat,
      par_vi = x[-outer_idx])),
    class = c("jaba_vi", "jaba_fit"))
  if (opt$convergence != 0) {
    warning("jaba_vi: the optimizer did not report convergence (", opt$message, "); give control = ",
      "list(iter.max = ) a larger value, try another `optimizer`, or start from jaba_ml()", call. = FALSE)
  }
  fit
}

# Newton 法：-ELBO 的梯度與稀疏 Hessian 都由 TMBad 的磁帶給（MakeTape -> jacfun() -> jacfun(sparse = TRUE)）。
# 每步解 (H + lam I) d = g，H 非正定或 d 不是下降方向時 lam 加倍；步長從 1 減半到 -ELBO 下降。
# 碰到界限的參數（梯度指向界外）那一步固定不動。收斂時的 Hessian 直接給 SE（Schur 補數）。
# 磁帶和 obj$fn 不一致時回傳 NULL（改用 nlminb）
vi_newton <- function(setup, lower, upper, max_iter = 100, tol = 1e-6) {
  obj <- setup$obj
  x <- obj$par
  unpack <- vi_unpacker(setup$par_list, setup$map_outer, length(x))
  if (is.null(unpack)) return(NULL)
  tape <- RTMB::MakeTape(function(v) setup$f_vi(unpack(v)), x)
  f_x <- tape(x)
  f_obj <- obj$fn(x)
  if (!isTRUE(abs(f_x - f_obj) <= 1e-8 * max(1, abs(f_obj)))) return(NULL)
  grad_tape <- tape$jacfun()
  hess_tape <- grad_tape$jacfun(sparse = TRUE)
  hess_at <- function(v) Matrix::forceSymmetric(hess_tape(v))
  n_f <- 1L
  n_g <- 0L
  conv <- 1L
  msg <- "iteration limit reached"
  n_iter <- 0L
  for (iter in seq_len(max_iter)) {
    g <- as.vector(grad_tape(x))
    n_g <- n_g + 1L
    if (any(!is.finite(g))) {
      msg <- "the gradient is not finite"
      break
    }
    free <- !((x <= lower & g > 0) | (x >= upper & g < 0))
    if (max(abs(g[free])) < tol) {
      conv <- 0L
      msg <- "gradient below tolerance"
      break
    }
    h <- hess_at(x)
    if (!all(free)) h <- h[free, free]
    g_free <- g[free]
    lam <- 0
    step_free <- NULL
    while (lam < 1e12) {
      step_free <- tryCatch(as.vector(Matrix::solve(h + Matrix::Diagonal(sum(free), lam), g_free)),
        error = function(e) NULL)
      if (!is.null(step_free) && all(is.finite(step_free)) && sum(step_free * g_free) > 0) break
      step_free <- NULL
      lam <- max(2 * lam, 1e-3)
    }
    if (is.null(step_free)) {
      msg <- "no descent direction"
      break
    }
    step <- numeric(length(x))
    step[free] <- step_free
    t <- 1
    repeat {
      x_new <- pmin(pmax(x - t * step, lower), upper)
      f_new <- tape(x_new)
      n_f <- n_f + 1L
      if (isTRUE(f_new <= f_x) || t < 1e-10) break
      t <- t / 2
    }
    if (!isTRUE(f_new <= f_x)) {
      msg <- "the line search found no decrease"
      break
    }
    x <- x_new
    f_x <- f_new
    n_iter <- iter
  }
  opt <- list(par = stats::setNames(x, names(obj$par)), objective = f_x, convergence = conv, message = msg,
    iterations = n_iter, evaluations = c("function" = n_f, gradient = n_g), n_nan_eval = 0)
  list(opt = opt, hess_at = hess_at)
}

# 平坦向量 -> 參數清單（AD），照 MakeADFun 的 map：同一層級共用一個值，NA 固定在起始值。
# 向量長度和 obj$par 不同時回傳 NULL
vi_unpacker <- function(par_list, map, n_par) {
  nms <- names(par_list)
  idx <- lapply(nms, \(nm) if (nm %in% names(map)) as.integer(map[[nm]]) else seq_along(par_list[[nm]]))
  n_free <- vapply(nms, \(nm) if (nm %in% names(map)) nlevels(map[[nm]]) else length(par_list[[nm]]), integer(1))
  off <- cumsum(c(0, n_free))
  if (off[length(off)] != n_par) return(NULL)
  function(v) {
    "[<-" <- RTMB::ADoverload("[<-")
    pl <- par_list
    for (j in seq_along(nms)) {
      val <- RTMB::AD(par_list[[j]])
      ok <- !is.na(idx[[j]])
      val[ok] <- v[off[j] + idx[[j]][ok]]
      pl[[j]] <- val
    }
    pl
  }
}

# L-BFGS-B：只記最近幾步的梯度，不做稠密的準牛頓矩陣運算（參數多時比 nlminb 快）
vi_lbfgs <- function(obj, lower, upper, nlminb_ctrl = list()) {
  # optim 遇到非有限的目標值就中斷；記住最後一個有限的點，中斷時從那裡改用 nlminb（它會退回去重試）
  last <- new.env()
  last$par <- obj$par
  fn <- function(p) {
    v <- obj$fn(p)
    if (is.finite(v)) last$par <- p
    v
  }
  o <- tryCatch(stats::optim(obj$par, fn, obj$gr, method = "L-BFGS-B", lower = lower, upper = upper,
    control = list(maxit = 10000, factr = 1, pgtol = 0, lmm = 20)), error = function(e) NULL)
  if (is.null(o)) {
    message("jaba_vi: L-BFGS-B hit a non-finite ELBO; continuing with nlminb from the last finite point")
    return(outer_nlminb(last$par, obj$fn, obj$gr, lower, upper, nlminb_ctrl, caller = "jaba_vi"))
  }
  # 容忍度設到 0，所以 L-BFGS-B 通常在線搜尋到數值極限時停下（碼 52）。梯度相對於目標值已經很小
  # （1e-3，或目標值很大時 1e-6 |f|）就當作收斂
  g_tol <- max(1e-3, 1e-6 * abs(o$value))
  if (identical(o$convergence, 52L) && grepl("LNSRCH", o$message %||% "") &&
    isTRUE(max(abs(obj$gr(o$par))) < g_tol)) {
    o$convergence <- 0L
  }
  list(par = o$par, objective = o$value, convergence = o$convergence, message = o$message %||% "",
    iterations = o$counts[[2]], evaluations = o$counts, n_nan_eval = 0)
}

# 建立變分目標函數：單位、起始值（Laplace）、節點、RTMB 物件
vi_setup <- function(model, start, method, q, S, seed, max_nodes) {
  if (is.null(model$ir)) stop("jaba_vi: needs a model built from jaba_model() code", call. = FALSE)
  lay <- model$layers
  latent <- c(lay$random, lay$sr)
  if (length(latent) == 0) {
    stop("jaba_vi: the model has no continuous latent variables (`random` or `sr`) to approximate", call. = FALSE)
  }
  obj <- model$obj
  map <- eng_map(obj)
  if (any(latent %in% names(map))) {
    stop("jaba_vi: latent variables with `map` are not supported", call. = FALSE)
  }
  vi_names <- c("vi_m", "vi_logd", "vi_off")
  base <- eng_par_list(obj, obj$par)
  if (any(vi_names %in% names(base))) {
    stop("jaba_vi: the names vi_m, vi_logd and vi_off are used internally; rename those variables", call. = FALSE)
  }
  psi0 <- if (is.null(start)) obj$par else start
  ul <- unit_labels(model$ir, latent, lay$marginalize, model$idx)
  elem_unit <- ul$elem_unit
  k <- length(elem_unit)
  dims <- tabulate(elem_unit, ul$n_unit)
  d_max <- max(dims)

  # 起始值：在 psi0 下的 Laplace 眾數與每個單位 H^-1 的 Cholesky
  st <- eng_par_list(obj, psi0)
  for (v in latent) st[[v]][is.na(st[[v]])] <- 0
  lap <- RTMB::MakeADFun(model$f, st, random = latent, map = map, silent = TRUE)
  val <- tryCatch(as.numeric(lap$fn(psi0)), error = function(e) NaN)
  if (!is.finite(val)) {
    stop("jaba_vi: the Laplace approximation used for the starting values is not finite at the start; give ",
      "`start` (for example a jaba_ml() fit)", call. = FALSE)
  }
  lp <- eng_last_par(lap)
  mode_list <- eng_par_list(lap, psi0, lp)
  mode <- unlist(lapply(latent, \(v) as.vector(mode_list[[v]])), use.names = FALSE)
  rnd_names <- names(lp)[eng_random_index(lap)]
  pos <- unlist(lapply(latent, \(v) which(rnd_names == v)))
  hess <- eng_inner_hessian(lap, lp)[pos, pos]
  if (length(mode) != k) stop("jaba_vi: internal error, latent elements and units do not match", call. = FALSE)

  elems <- split(seq_len(k), factor(elem_unit, levels = seq_len(ul$n_unit)))
  logd <- numeric(k)
  pos_in_unit <- integer(k)
  off_row <- integer(0)
  off_col <- integer(0)
  off_val <- numeric(0)
  n_fallback <- 0
  for (e in elems) {
    if (length(e) == 0) next
    uc <- unit_chol(as.matrix(hess[e, e]))
    n_fallback <- n_fallback + uc$fallback
    logd[e] <- log(diag(uc$l))
    pos_in_unit[e] <- seq_along(e)
    if (length(e) > 1) {
      lt <- which(lower.tri(uc$l), arr.ind = TRUE)
      off_row <- c(off_row, e[lt[, 1]])
      off_col <- c(off_col, e[lt[, 2]])
      off_val <- c(off_val, uc$l[lt])
    }
  }
  note_fallback(n_fallback, "jaba_vi")
  n_off <- length(off_val)

  # 每個密度項依它用到幾個潛在元素分成三類，各用最省的規則取 E_q（見 vi_node_plan()）：
  #   1：只用到一個元素 z_e → 對 z_e 的邊際 N(m_e, Sigma_ee) 取一維 GH（q 次模式計算，不論單位有幾維）
  #   2：常態先驗、參數不含潛在變數 → 對 z 是二次式，2 d_max 個 sigma 點就精確
  #   3：其餘（例如題目內多向度）→ d_max 維乘積規則或固定抽樣
  # 不屬於任何單位的項（不含潛在變數）在第一次計算時取一次。method = "draws"、marginalize、bayes 時全部歸第 3 類
  plan <- if (method == "gh") vi_node_plan(model, ul, latent) else NULL
  if (is.null(plan)) {
    f_model <- model$f
    # c(0, AD) 會掉 AD 類別（RTMB），所以用 AD 值乘上 0/1
    f_cls <- function(pars) {
      v <- -f_model(pars)
      c(v, v, v, v) * c(0, 0, 1, 0)
    }
    has <- c(FALSE, FALSE, TRUE)
  } else {
    f_cls <- model$make_unit_f(plan$cls, 3)
    has <- plan$n_cls > 0
  }
  gh <- gh_rule(q)
  if (has[3] && method == "gh") {
    n_prod <- q^d_max
    if (n_prod > max_nodes) {
      stop(sprintf(paste0("jaba_vi: some terms depend on %d latent variables of a unit, so the product rule has ",
        "%d^%d = %s nodes. If the data use linear combinations of standard-normal variables, write the model ",
        "with the latent variable the data use (theta ~ dmnorm(mu, cov = Sigma)); otherwise use ",
        "method = \"draws\", a smaller `q`, or raise `max_nodes`"), d_max, q, d_max,
        format(n_prod, big.mark = ",")), call. = FALSE)
    }
    grid_idx <- as.matrix(expand.grid(rep(list(seq_len(q)), d_max)))
    x_nodes <- matrix(gh$nodes[grid_idx], ncol = d_max)
    w <- apply(matrix(gh$weights[grid_idx], ncol = d_max), 1, prod)
  } else if (has[3]) {
    if (S > max_nodes) stop("jaba_vi: S is larger than `max_nodes`", call. = FALSE)
    local_seed(seed)
    x_nodes <- matrix(stats::rnorm(S * d_max), S, d_max)
    w <- rep(1 / S, S)
  } else {
    x_nodes <- matrix(0, 0, d_max)
    w <- numeric(0)
  }
  # sigma 點：±sqrt(d_max) e_j，權重 1 / (2 d_max)。維度 d < d_max 的單位在 j > d 時落在中心，
  # 一、二、三階動差仍然正確，所以對二次式精確
  x_sig <- sqrt(d_max) * rbind(diag(d_max), -diag(d_max))
  w_sig <- rep(1 / (2 * d_max), 2 * d_max)
  n_prod_t <- nrow(x_nodes)
  # 每個元素在每個節點上的標準化值（元素 × 節點）
  x_elem <- t(x_nodes[, pos_in_unit, drop = FALSE])
  x_sig_elem <- t(x_sig[, pos_in_unit, drop = FALSE])
  agg <- if (n_off > 0) Matrix::sparseMatrix(i = off_row, j = seq_len(n_off), x = 1, dims = c(k, n_off)) else NULL
  # 把非對角項加到所屬的列：分組使每組的列不重複，用索引相加。不用 agg %*%：AD 乘稀疏矩陣在 RTMB
  # 是稠密的矩陣乘法，所有單位會在磁帶上連在一起，稀疏 Hessian 變得很貴
  off_groups <- if (n_off > 0) split(seq_len(n_off), stats::ave(off_row, off_row, FUN = seq_along)) else list()
  add_off <- function(base, v) {
    "[<-" <- RTMB::ADoverload("[<-")
    for (g_idx in off_groups) {
      rows <- off_row[g_idx]
      base[rows] <- base[rows] + v[g_idx]
    }
    base
  }
  n_t <- (if (has[1]) q else 0) + (if (has[2]) 2 * d_max else 0) + n_prod_t
  if (n_t == 0) n_t <- 1
  tape_kind <- vi_tape_choice(model, n_t)

  outer_vars <- setdiff(names(base), latent)
  lat_len <- vapply(latent, \(v) length(st[[v]]), integer(1))
  lat_off <- cumsum(c(0, lat_len))
  const <- k / 2 * (1 + log(2 * pi))
  # atomic 磁帶：把「一次模式計算」（外層參數與潛在值 → 四類的對數概似）錄一次，每個節點呼叫一次。
  # 磁帶裡只有一份模式，記憶體幾乎和節點數無關，代價是每次呼叫都要整份重播（較慢）。
  # jaba_vi 沒有 Laplace 層，所以 TMB 把 atomic 當成稠密的也沒有關係
  at <- NULL
  if (identical(tape_kind, "atomic")) {
    tmpl <- c(eng_par_list(obj, psi0)[outer_vars], st[latent])
    len_o <- vapply(outer_vars, \(v) length(tmpl[[v]]), integer(1))
    off_o <- cumsum(c(0, len_o))
    n_o <- sum(len_o)
    unpack <- function(v) {
      "[<-" <- RTMB::ADoverload("[<-")
      pl <- tmpl
      for (j in seq_along(outer_vars)) {
        val <- RTMB::AD(tmpl[[outer_vars[j]]])
        val[] <- v[off_o[j] + seq_len(len_o[j])]
        pl[[outer_vars[j]]] <- val
      }
      for (j in seq_along(latent)) {
        val <- RTMB::AD(tmpl[[latent[j]]])
        val[] <- v[n_o + lat_off[j] + seq_len(lat_len[j])]
        pl[[latent[j]]] <- val
      }
      pl
    }
    v0 <- c(unlist(lapply(outer_vars, \(v) as.vector(tmpl[[v]])), use.names = FALSE), mode)
    at <- RTMB::MakeTape(function(v) f_cls(unpack(v)), v0)$atomic()
  }
  f_vi <- function(p) {
    pars <- p[outer_vars]
    sd_e <- exp(p$vi_logd)
    if (!is.null(at)) v_outer <- do.call(c, lapply(outer_vars, \(v) as.vector(p[[v]])))
    # 不含潛在變數的項（第 4 格）只取第一次計算的值
    other <- NULL
    acc <- 0
    eval_at <- function(z) {
      if (is.null(at)) {
        for (j in seq_along(latent)) pars[[latent[j]]] <- z[lat_off[j] + seq_len(lat_len[j])]
        ll <- f_cls(pars)
      } else {
        ll <- at(c(v_outer, z))
      }
      if (is.null(other)) other <<- ll[4]
      ll
    }
    l_times <- function(x_t) {
      lx <- sd_e * x_t
      if (n_off > 0) lx <- add_off(lx, p$vi_off * x_t[off_col])
      lx
    }
    if (has[1]) {
      var_e <- sd_e^2
      if (n_off > 0) var_e <- add_off(var_e, p$vi_off^2)
      s_marg <- sqrt(var_e)
      for (t in seq_len(q)) acc <- acc - gh$weights[t] * eval_at(p$vi_m + s_marg * gh$nodes[t])[1]
    }
    if (has[2]) {
      for (t in seq_len(2 * d_max)) acc <- acc - w_sig[t] * eval_at(p$vi_m + l_times(x_sig_elem[, t]))[2]
    }
    for (t in seq_len(n_prod_t)) acc <- acc - w[t] * eval_at(p$vi_m + l_times(x_elem[, t]))[3]
    if (is.null(other)) eval_at(p$vi_m)
    acc - other - sum(p$vi_logd) - const
  }
  par_list <- c(eng_par_list(obj, psi0)[outer_vars], list(vi_m = mode, vi_logd = logd))
  if (n_off > 0) par_list$vi_off <- off_val
  map_outer <- map[intersect(names(map), outer_vars)]
  obj_vi <- RTMB::MakeADFun(f_vi, par_list, map = if (length(map_outer) > 0) map_outer else NULL, silent = TRUE)
  n_outer <- length(obj$par)
  if (!identical(names(obj_vi$par)[seq_len(n_outer)], names(obj$par))) {
    stop("jaba_vi: internal error, the outer parameters are not in the model's order", call. = FALSE)
  }
  list(obj = obj_vi, f_vi = f_vi, par_list = par_list, map_outer = map_outer, n_outer = n_outer, k = k,
    n_off = n_off, off_row = off_row, off_col = off_col, agg = agg, ul = ul, n_t = n_t, d_max = d_max,
    latent = latent, n_cls = if (is.null(plan)) NULL else plan$n_cls, tape = tape_kind)
}

# 每個隨機圖節點（密度項）的類別：1 = 只用到一個潛在元素，2 = 常態先驗且參數不含潛在變數（對 z 二次），
# 3 = 其他用到潛在元素的項，NA = 不含潛在變數。回傳 NULL 表示不分類（全部用乘積規則）
vi_node_plan <- function(model, ul, latent) {
  if (length(model$layers$marginalize) > 0 || isTRUE(model$bayes) || is.null(model$make_unit_f)) return(NULL)
  ir <- model$ir
  n_g <- ir_n_rows(ir)
  # 每列用到幾個潛在元素：從每個元素往下找到下一層隨機列（含自己的列）。
  # 從元素本身出發（讀到這個元素的列），不從它所在的列出發：z[i, 1:2] 是一列，但 z[i, 1] 只被一部分的項讀到
  elem_var <- rep(latent, lengths(model$idx[latent]))
  elem_el <- unlist(model$idx[latent], use.names = FALSE)
  # 讀取表先依（變數, 元素）分組一次；逐元素呼叫 ir_var_readers() 每次都掃整張表（K 4、N 500 時約 7 秒）
  rd <- ir$reads
  in_lat <- rd$var %in% latent
  readers_of <- split(rd$row[in_lat], paste(rd$var[in_lat], rd$elem[in_lat], sep = "\r"))
  n_dep <- integer(n_g)
  for (e in seq_along(elem_var)) {
    readers <- unique(readers_of[[paste(elem_var[e], elem_el[e], sep = "\r")]] %||% integer())
    ids <- ir_dependents(ir, integer(), first = readers, stoch_only = TRUE)
    own <- ul$elem_gid[e]
    if (!is.na(own)) ids <- union(own, ids)
    n_dep[ids] <- n_dep[ids] + 1L
  }
  cls <- rep(NA_integer_, n_g)
  cls[n_dep == 1] <- 1L
  multi <- which(n_dep > 1)
  target_of <- vapply(ir$decls, `[[`, character(1), "target")
  for (g in multi) {
    quad <- FALSE
    dist <- ir$decls[[ir$row_decl[g]]]$dist
    if (!ir$row_obs[g] && grepl("^dm?norm", dist)) {
      par_vars <- target_of[ir$row_decl[ir_stoch_parents(ir, g)]]
      quad <- !any(par_vars %in% latent)
    }
    cls[g] <- if (quad) 2L else 3L
  }
  list(cls = cls, n_cls = tabulate(cls[!is.na(cls)], 3))
}

# 磁帶大小粗估：每次模式計算的位元組數約為隨機節點數乘 1.5 KB（同 quad_memory_estimate() 沒有 Laplace 層時）
vi_memory_gb <- function(model, n_eval) {
  n_stoch <- sum(model$ir$row_stoch)
  n_eval * n_stoch * 1500 / 2^30
}

# 展開（快、記憶體和節點數成正比）或 atomic（記憶體小、較慢）。options(jaba.rtmb.vi_tape = "expand" / "atomic")
# 可以指定；預設 "auto"：展開的預估超過可用記憶體的一半時改用 atomic。有 marginalize 時只能展開
vi_tape_choice <- function(model, n_eval) {
  opt <- getOption("jaba.rtmb.vi_tape", "auto")
  if (!is.character(opt) || length(opt) != 1 || !opt %in% c("auto", "expand", "atomic")) {
    warning("jaba_vi: options(jaba.rtmb.vi_tape) must be \"auto\", \"expand\" or \"atomic\"; using \"auto\"",
      call. = FALSE)
    opt <- "auto"
  }
  atomic_ok <- length(model$layers$marginalize) == 0
  if (identical(opt, "atomic")) {
    if (atomic_ok) return("atomic")
    warning("jaba_vi: options(jaba.rtmb.vi_tape = \"atomic\") is not available with `marginalize`; using the expanded ",
      "tape", call. = FALSE)
    return("expand")
  }
  gb <- vi_memory_gb(model, n_eval)
  avail <- available_memory_gb()
  limit <- memory_limit_gb(avail)
  if (gb <= limit) return("expand")
  if (identical(opt, "auto") && atomic_ok) {
    message(sprintf(paste0("jaba_vi: the expanded tape (%d model evaluations) may need about %s GB; using the ",
      "memory-saving tape instead (slower; options(jaba.rtmb.vi_tape = \"expand\") to override)"), n_eval,
      format(signif(gb, 2))))
    return("atomic")
  }
  warning(sprintf(paste0("jaba_vi: the model is evaluated %d times on the tape, which may need about %s GB (a rough ",
    "estimate)%s. If TMB prints std::bad_alloc or the ELBO becomes NaN, memory ran out: use a smaller `q`, or ",
    "method = \"draws\" with a smaller `S`."), n_eval, format(signif(gb, 2)),
    if (is.finite(avail)) sprintf(", and %s GB is available", format(signif(avail, 3))) else ""), call. = FALSE)
  "expand"
}

# 外層的共變異：-ELBO 的 Hessian 對外層的 Schur 補數之反矩陣（等於 profile 掉 m、L 後的曲率）。
# 有 hess（Newton 收斂時 TMBad 的稀疏 Hessian）就直接用；否則 H_psi,psi 與 H_lambda,psi 用梯度的中央差分
# （外層參數不多），H_lambda,lambda 用著色差分（vi_hess_lambda()）
vi_cov <- function(setup, x, model, hess = NULL) {
  obj <- setup$obj
  n_outer <- setup$n_outer
  n_all <- length(x)
  outer_idx <- seq_len(n_outer)
  lam_idx <- setdiff(seq_len(n_all), outer_idx)
  psi <- x[outer_idx]
  free <- which(!at_bound(psi, model$lower, model$upper))
  cov <- matrix(NA_real_, n_outer, n_outer)
  if (length(free) == 0) return(cov)
  if (!is.null(hess)) {
    h_pp <- as.matrix(hess[free, free, drop = FALSE])
    h_lp <- as.matrix(hess[lam_idx, free, drop = FALSE])
    h_ll <- hess[lam_idx, lam_idx]
  } else {
    cols <- lapply(free, \(j) {
      h <- 1e-5 * max(1, abs(x[j]))
      xp <- x
      xm <- x
      xp[j] <- xp[j] + h
      xm[j] <- xm[j] - h
      (as.numeric(obj$gr(xp)) - as.numeric(obj$gr(xm))) / (2 * h)
    })
    obj$fn(x)
    h_cols <- do.call(cbind, cols)
    h_pp <- h_cols[free, , drop = FALSE]
    h_pp <- (h_pp + t(h_pp)) / 2
    h_lp <- h_cols[lam_idx, , drop = FALSE]
    h_ll <- vi_hess_lambda(setup, x, lam_idx)
  }
  schur <- tryCatch({
    sol <- as.matrix(Matrix::solve(h_ll, h_lp))
    as.matrix(h_pp - crossprod(h_lp, sol))
  }, error = function(e) NULL)
  if (is.null(schur)) {
    warning("jaba_vi: the Hessian of -ELBO in m and L is singular; no standard errors", call. = FALSE)
    return(cov)
  }
  schur <- (schur + t(schur)) / 2
  inv <- tryCatch(solve(schur), error = function(e) NULL)
  if (is.null(inv) || any(!is.finite(diag(inv))) || any(diag(inv) <= 0)) {
    warning("jaba_vi: the profiled Hessian of -ELBO is not positive definite; standard errors are unreliable",
      call. = FALSE)
    if (is.null(inv)) return(cov)
  }
  cov[free, free] <- inv
  cov
}

# H_lambda,lambda：不同單位的 (m, L) 在 -ELBO 裡互不相干（目標是各單位之和），所以 Hessian 是單位區塊對角。
# 把所有單位的同一個局部座標一起擾動，一次梯度差分就得到每個區塊的那一欄（著色差分）：
# 梯度計算次數是單位內參數個數的兩倍（K = 4 時 28 次），不必錄 TMB 的 Hessian 磁帶
# （200 個節點、K = 4 的 MGRM 用 spHess 時 std::bad_alloc）
vi_hess_lambda <- function(setup, x, lam_idx) {
  obj <- setup$obj
  k <- setup$k
  eu <- setup$ul$elem_unit
  pos <- integer(k)
  for (e in split(seq_len(k), eu)) pos[e] <- seq_along(e)
  d_max <- setup$d_max
  # 每個 lambda 參數的單位與局部編號（m：1..d，logd：d_max + 1..d，off：2 d_max + 單位內序號）
  unit_l <- c(eu, eu)
  local_l <- c(pos, d_max + pos)
  if (setup$n_off > 0) {
    off_unit <- eu[setup$off_row]
    off_pos <- stats::ave(seq_along(off_unit), off_unit, FUN = seq_along)
    unit_l <- c(unit_l, off_unit)
    local_l <- c(local_l, 2 * d_max + off_pos)
  }
  n_lam <- length(lam_idx)
  if (length(unit_l) != n_lam) stop("jaba_vi: internal error in the Hessian", call. = FALSE)
  ii <- integer(0)
  jj <- integer(0)
  vv <- numeric(0)
  for (r in sort(unique(local_l))) {
    cols <- which(local_l == r)
    h <- 1e-5 * pmax(1, abs(x[lam_idx[cols]]))
    xp <- x
    xm <- x
    xp[lam_idx[cols]] <- xp[lam_idx[cols]] + h
    xm[lam_idx[cols]] <- xm[lam_idx[cols]] - h
    dg <- (as.numeric(obj$gr(xp)) - as.numeric(obj$gr(xm)))[lam_idx]
    # 第 i 列屬於單位 unit_l[i]：它的值是該單位第 r 個座標那一欄
    col_of_unit <- cols[match(unit_l, unit_l[cols])]
    h_of_unit <- h[match(unit_l, unit_l[cols])]
    ok <- !is.na(col_of_unit)
    ii <- c(ii, which(ok))
    jj <- c(jj, col_of_unit[ok])
    vv <- c(vv, dg[ok] / (2 * h_of_unit[ok]))
  }
  h_ll <- Matrix::sparseMatrix(i = ii, j = jj, x = vv, dims = c(n_lam, n_lam))
  Matrix::forceSymmetric((h_ll + Matrix::t(h_ll)) / 2)
}

# q 的平均與 SD，每個潛在元素一列
vi_latent_table <- function(setup, x) {
  pl <- eng_par_list(setup$obj, x)
  var_e <- exp(2 * pl$vi_logd)
  if (setup$n_off > 0) var_e <- var_e + as.vector(setup$agg %*% (pl$vi_off^2))
  data.frame(node = setup$ul$elem_name, unit = setup$ul$elem_unit, mean = pl$vi_m, sd = sqrt(var_e),
    row.names = NULL)
}

#' @export
print.jaba_vi <- function(x, ...) {
  v <- x$vi
  how <- if (v$method == "gh") sprintf("Gauss-Hermite, %d points per dimension", v$q) else
    sprintf("%d fixed draws, seed %d", v$S, v$seed)
  cat(sprintf("jaba variational fit: ELBO %.6f (a lower bound on logLik), convergence %d, max |gradient| %.2g, %.2f s\n",
    x$elbo, x$convergence, x$max_grad, x$sec_fit))
  cat(sprintf("  q: Gaussian per unit with full covariance (up to %d dimensions); E_q by %s (%d model evaluations)\n",
    v$d_max, how, v$n_nodes))
  # 模式的層次說明照印，但連續潛在變數不是用 Laplace 或格點積掉，而是由 q 近似
  lay_txt <- utils::capture.output(describe_layers(x$model))
  lay_txt <- lay_txt[!grepl("^  integrated out \\((Laplace|quadrature|grid)", lay_txt)]
  cat(paste0(lay_txt, "\n"), sep = "")
  lay <- x$model$layers
  cat(sprintf("  approximated by q:                 %s\n", paste(c(lay$random, lay$sr), collapse = ", ")))
  if (is.finite(x$max_grad) && x$max_grad > 1e-3) {
    cat("  note: the gradient is not near 0, so this may not be the maximum of the ELBO\n")
  }
  cat("  summary() for estimates and standard errors; $vi$latent for the means and SDs of q\n")
  invisible(x)
}
