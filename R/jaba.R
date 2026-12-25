# 使用者介面：jaba() 建模、jaba_ml() 估計、jaba_register() 擴充分配與函數

.jaba_reg <- new.env(parent = emptyenv())
.jaba_reg$dist <- list()
.jaba_reg$fun <- list()

#' Register extra distributions or deterministic functions
#'
#' Distributions are log-density functions whose argument names follow nimble's
#' standardized parameter names (for example `dnorm(x, mean, sd)`), returning an
#' elementwise vector. In the model, the arguments after `x` are the
#' positional parameters, in order. Deterministic functions must be AD-safe.
#'
#' Registering a name jaba already knows (for example `dlogis`) replaces
#' jaba's version.
#'
#' @param dist Named list of log-density functions.
#' @param fun Named list of deterministic functions.
#' @return Invisibly, the names registered.
#' @export
jaba_register <- function(dist = list(), fun = list()) {
  .jaba_reg$dist <- utils::modifyList(.jaba_reg$dist, dist)
  .jaba_reg$fun <- utils::modifyList(.jaba_reg$fun, fun)
  invisible(c(names(dist), names(fun)))
}

#' Build a jaba model
#'
#' The first step of every analysis: `jaba()` builds the layered objective
#' from a model written with [jaba_model()], and an estimator uses it:
#' `jaba_elgm()` (integrate the outer layer by quadrature), `jaba_mcmc()`
#' (sample the outer layer) or `jaba_ml()` (maximize the outer layer). The
#' model is Bayesian unless you ask for maximum likelihood.
#'
#' jaba reads the model into its own description, writes a vectorized RTMB
#' objective, and tapes it with `RTMB::MakeADFun()`. Each unknown is placed in
#' a layer. A pipe in the model, such as `|> quadrature()`, `|> grid()`,
#' `|> laplace()` or `|> enumerate()`, chooses how that unknown is integrated
#' out. For the others jaba chooses:
#' * it treats as latent every unknown whose distribution depends on other
#'   unknowns (`u ~ normal(0, tau, dim = S)`), every discrete unknown and the
#'   missing values of modeled data;
#' * it estimates all other unknowns with a distribution as outer parameters,
#'   on the log scale when the distribution is positive and by log-Cholesky
#'   for a covariance matrix;
#' * it integrates continuous latent variables by adaptive quadrature (10
#'   points per dimension) when the independent units have one or two
#'   dimensions, and by Laplace otherwise; discrete ones are summed exactly.
#'   With `bayes = TRUE`, [jaba_elgm()] and [jaba_mcmc()] keep the adaptive
#'   grid centered at the posterior mode (the nodes are not moved for each
#'   value of the outer parameters);
#' * it picks starting values from the priors when `inits` are missing;
#' * it adds default priors for unknowns that have none: a PC prior (Simpson
#'   et al. 2017) with P(SD > U) = 0.01 for standard deviations and
#'   precisions, N(0, sd = 10 U) for other parameters, Uniform(0, 1) for
#'   probabilities and Dirichlet(1) for class proportions. U is the SD of the
#'   data the parameter affects when those are normal, and 3 otherwise (the
#'   scale of a logit or log link). Under ML their range bounds the estimate,
#'   and their type sets the estimation scale (log for SDs) and the starting
#'   values.
#'
#' `print()` of the model or fit shows what was chosen.
#'
#' `jaba()` does not read BUGS code (JAGS, WinBUGS, nimble). The jabaBugs
#' package does: <https://github.com/jiewenTsai/jabaBugs>.
#'
#' @param code A model from [jaba_model()].
#' @param data Named list or data frame: observed values, covariates and
#'   sizes (such as `N`).
#' @param inits Named list of starting values.
#' @param lower,upper Bounds for the outer parameters, on the estimation scale
#'   (the log scale for parameters estimated on the log scale). One unnamed
#'   number applies to every parameter; a vector as long as `model$obj$par`
#'   gives one bound each; a named vector such as `c(b1 = 0)` bounds only the
#'   named variables (all elements of each) and keeps the default bounds of
#'   the others. `NULL` derives them from the prior support (positive priors
#'   get a lower bound of 1e-8, a beta prior gets (1e-8, 1 - 1e-8), a uniform
#'   prior gets its range, a prior with `lower` or `upper` gets that range,
#'   element by element). Under ML these bounds constrain the estimate. With
#'   the priors in the model your bounds can narrow the range of a prior, not
#'   widen it.
#' @param bayes If `TRUE` (default), the priors of the outer parameters and the
#'   Jacobians of their transformations are part of the objective, so
#'   `-obj$fn` is the log posterior (up to a constant) of the outer
#'   parameters, with the latent variables integrated out. With `FALSE` the
#'   objective is the negative log likelihood. `method = "ml"` and
#'   `method = "vi"` set it to `FALSE`. [jaba_ml()] and [jaba_vi()] rebuild a
#'   model that has its priors by default; when you write `bayes = TRUE`
#'   yourself, they keep the priors and return the posterior mode.
#' @param silent Passed to `MakeADFun()`.
#' @param method Optional. Estimate right away instead of returning the
#'   model:
#'   * `"bayes"` runs [jaba_elgm()], which integrates over the posterior of the
#'     outer parameters;
#'   * `"mcmc"` runs [jaba_mcmc()] with Metropolis-Hastings and `"stan"` with
#'     NUTS (tmbstan);
#'   * `"map"` gives the mode of that posterior, with the latent variables
#'     integrated out (empirical Bayes). It is the mode on the scale that
#'     `coef()` shows: a parameter reported as `log(x)` has its mode on the
#'     log scale;
#'   * `"ml"` runs [jaba_ml()];
#'   * `"vi"` or `"variational"` runs [jaba_vi()].
#' @param ... With `method`: settings for that estimator, such as `k` for
#'   `"bayes"`, `iter` and `chains` for `"mcmc"`, or `q` for `"vi"`. For
#'   `"vi"`, `vi_method = "draws"` selects fixed draws (the `method` argument
#'   of [jaba_vi()]).
#' @return An object of class `jaba_model`; with `method`, the fit (`jaba_fit`
#'   or `jaba_bayes`).
#' @rawNamespace import(jaba.ir, except = c(jaba))
#' @examples
#' # A random-intercept model: 20 groups of 6 observations
#' set.seed(1)
#' g <- rep(1:20, each = 6)
#' d <- list(y = 1 + rnorm(20)[g] + rnorm(120), g = g, G = 20)
#' m <- jaba_model({
#'   mu ~ normal(0, 10)
#'   tau ~ half_normal(2)
#'   sigma ~ half_normal(2)
#'   u ~ normal(0, tau, dim = G) |> laplace()
#'   y ~ normal(mu + u[g], sigma, observed = TRUE)
#' })
#' model <- jaba(m, data = d)
#' model                               # which method integrates which variable
#' fit <- jaba(m, data = d, method = "map")   # the posterior mode, fast
#' summary(fit)
#' \donttest{
#' jaba(m, data = d, method = "bayes")       # the posterior by quadrature
#' }
#' @export
jaba <- function(code, data = list(), inits = list(), lower = NULL, upper = NULL, bayes = TRUE,
                 silent = TRUE, method = NULL, ...) {
  bayes_given <- !missing(bayes)
  if (!inherits(code, "jaba_dsl")) {
    # 測試與黃金值用的內部入口：BUGS 碼照舊交給 jaba_build_code()，引數照原本的位置與名稱對應
    if (isTRUE(getOption("jaba.rtmb.internal_bugs"))) {
      cl <- sys.call()
      cl[[1]] <- jaba_build_code
      return(eval(cl, parent.frame()))
    }
    what <- if (inherits(code, "jaba_model")) {
      "`code` is already a built model; pass it to jaba_ml(), jaba_elgm() or jaba_mcmc()"
    } else {
      paste0("`code` must be a model from jaba_model(). BUGS code (JAGS, WinBUGS, nimble) is read by the ",
        "jabaBugs package: https://github.com/jiewenTsai/jabaBugs")
    }
    stop("jaba.rtmb: ", what, call. = FALSE)
  }
  # 內部建模函數的其他引數（fixed、latent、sr_grid ...）只給 BUGS 碼用；內嵌語法用管線選積分方式
  # 名單寫明，不從 formals() 推：bench/golden 把 jaba_build_code 換成只有 ... 的包裝
  build_only <- c("constants", "fixed", "random", "sr", "marginalize", "pd_par", "log_par", "sr_grid", "integrate",
    "map", "dcat_sum_one", "sr_adaptive", "latent")
  bad <- intersect(names(list(...)), build_only)
  if (length(bad) > 0) {
    stop(sprintf(paste0("jaba.rtmb: %s %s not an argument of jaba(); in jaba_model(), choose how an unknown is ",
      "integrated with a pipe such as |> quadrature() or |> laplace(), fix values with |> fix(), and give ",
      "sizes and constants in `data`"), paste0("`", bad, "`", collapse = ", "),
      if (length(bad) == 1) "is" else "are"), call. = FALSE)
  }
  # 預設是貝氏。"ml" 與 "vi" 對外層做最大概似，使用者自己寫 bayes = TRUE 時才加先驗（後驗眾數）
  # 管線有 |> vi() 時 jaba_build_code() 自己選 "vi"
  if (!bayes_given) {
    way <- if (has_call(code$expr, c("vi", "variational"))) "vi" else if (!is.null(method)) match_method(method) else "none"
    bayes <- !way %in% c("ml", "vi")
  }
  out <- jaba_build_code(code, data = data, inits = inits, lower = lower, upper = upper, bayes = bayes,
    silent = silent, method = method, ...)
  # 記下先驗是預設加的：jaba_ml()、jaba_vi() 拿到這種模式時改建成沒有先驗的（as_ml()）
  if (!bayes_given && inherits(out, "jaba_model")) out$bayes_default <- TRUE
  out
}

# 式子裡有沒有呼叫這些函數（同名的變數不算）
has_call <- function(e, fns) {
  if (!is.call(e)) return(FALSE)
  if (is.name(e[[1]]) && as.character(e[[1]]) %in% fns) return(TRUE)
  any(vapply(as.list(e), \(z) !missing(z) && has_call(z, fns), logical(1)))
}

# 內部建模函數：jaba() 的完整引數。內嵌語法翻成標準形式的式子後也走這裡；BUGS 碼（quote({ ... })、
# 文字、blavaan2bugs() 的規格）只給測試、黃金值和內部重建用，使用者的 BUGS 碼交給 jabaBugs 套件。
# 分層：fixed（外層）、random（Laplace）、sr（格點或適應性求積）、marginalize（離散節點加總）、
# pd_par（log-Cholesky）、log_par（log 尺度）；latent = 簡易介面（自動分層）；sr_adaptive = 每維點數；
# dcat_sum_one = 資料的 dcat 不正規化
jaba_build_code <- function(code, data = list(), constants = list(), inits = list(), fixed = character(),
                            random = character(), sr = character(), marginalize = character(),
                            pd_par = character(), log_par = character(), lower = NULL, upper = NULL,
                            sr_grid = seq(-7, 7, 0.2), integrate = NULL, map = list(), silent = TRUE,
                            bayes = FALSE, dcat_sum_one = FALSE, sr_adaptive = NULL, latent = NULL,
                            method = NULL, ...) {
  # method 給了就直接估計（jaba(code, dat, method = "bayes")）；貝氏方法直接建 bayes = TRUE，不必重建
  est_args <- list(...)
  if (is.null(method) && length(est_args) > 0) {
    stop("jaba.rtmb: unused arguments (", paste(names(est_args), collapse = ", "),
      "); settings for the estimator need `method`, for example method = \"bayes\"", call. = FALSE)
  }
  if (!is.null(method)) {
    method <- match_method(method)
    if (method %in% c("map", "bayes", "mcmc", "stan")) bayes <- TRUE
  }
  # 原始輸入留著：jaba_elgm()、jaba_mcmc() 需要 bayes = TRUE 時，照同樣的設定重建
  input <- list(code = code, data = data, constants = constants, inits = inits, fixed = fixed, random = random,
    sr = sr, marginalize = marginalize, pd_par = pd_par, log_par = log_par, lower = lower, upper = upper,
    sr_grid = sr_grid, integrate = integrate, map = map, silent = silent, dcat_sum_one = dcat_sum_one,
    sr_adaptive = sr_adaptive, latent = latent)
  source_info <- list(type = "bugs")
  dsl_tr <- NULL
  fun_env <- if (inherits(code, "jaba_dsl")) code$env
  # |> cut()：模組化估計，內部分兩步（cut.R；讀書筆記 doc3 §4）
  if (inherits(code, "jaba_dsl") && dsl_has_cut(code)) {
    return(jaba_cut(code, data, constants, inits, method, est_args, silent))
  }
  # R 內嵌語法（dsl.R）：先翻成 BUGS；integrate() 指定的積分方式當作 latent
  if (inherits(code, "jaba_dsl")) {
    tr <- dsl_translate(code, c(constants, data))
    dsl_tr <- tr
    # 只用到資料的式子（例如 rep(1, K)）算好的常數
    constants <- c(constants, tr$constants)
    # censor()：設限值換成 NA 的資料與設限代碼
    for (v in names(tr$data)) {
      if (!is.null(constants[[v]])) constants[[v]] <- tr$data[[v]] else data[[v]] <- tr$data[[v]]
    }
    source_info <- list(type = "dsl", bugs = tr$code)
    code <- tr$code
    # 翻好的碼用不到的資料（長度只用在 dim = 的數、資料框裡多的欄）不往下傳
    used <- all.names(code)
    data <- data[names(data) %in% used]
    constants <- constants[names(constants) %in% used]
    # fix()：固定的元素用 inits 給值，map 讓它們不估計；其餘元素照常（沒給 inits 時從先驗取起始值）
    for (v in names(tr$fix)) {
      fv <- tr$fix[[v]]
      x <- inits[[v]] %||% fv
      x[!is.na(fv)] <- fv[!is.na(fv)]
      inits[[v]] <- x
    }
    map <- utils::modifyList(tr$map, map)
    # 管線給的設定：quadrature(points =)、grid(nodes =)、vi()
    if (is.null(sr_adaptive)) {
      sa <- tr$sr_adaptive
      if (!is.null(sa) && (length(sa) > 1L || anyNA(sa))) sa <- if (all(is.na(sa))) NULL else max(sa, na.rm = TRUE)
      sr_adaptive <- sa
    }
    if (!is.null(tr$sr_grid)) sr_grid <- tr$sr_grid
    if (!is.null(tr$vi)) {
      if (!is.null(method) && method != "vi") {
        stop("jaba.rtmb: the model uses vi(), so give method = \"vi\" or leave `method` out", call. = FALSE)
      }
      method <- "vi"
      est_args <- utils::modifyList(tr$vi, est_args)
    }
    if (is.null(latent) && length(c(fixed, random, sr, marginalize)) == 0) {
      latent <- tr$latent
      # print() 不再說明使用者自己指定積分方式的變數（同 latent = 給的）
      input$latent <- latent
    }
  }
  if (is.character(code)) code <- bugs_text_to_code(code)
  # BUGS 碼裡的 cut(x)（WinBUGS／OpenBUGS）：x 的每一處使用都包了 cut() 時，同內嵌語法的 |> cut()（doc3 §4.5）
  if (is.call(code) && bugs_has_cut(code)) {
    if (length(c(fixed, random, sr, marginalize)) > 0) {
      stop("jaba.rtmb: with cut() in BUGS code, choose the integration with `latent =`", call. = FALSE)
    }
    return(jaba_cut(code, data, constants, inits, method, est_args, silent, build = list(latent = latent)))
  }
  if (inherits(code, "jaba_bugs")) {
    spec <- code
    source_info <- spec$source
    data <- utils::modifyList(spec$data, data)
    constants <- utils::modifyList(spec$constants, constants)
    inits <- utils::modifyList(spec$inits, inits)
    # 規格建議的分層只補使用者沒放到別層的變數（例如使用者把 eta 改放 sr）
    placed <- c(fixed, random, sr, marginalize)
    if (length(fixed) == 0) fixed <- setdiff(spec$layers$fixed, placed)
    if (length(random) == 0) random <- setdiff(spec$layers$random, placed)
    if (length(pd_par) == 0) pd_par <- intersect(spec$layers$pd_par, fixed)
    code <- spec$code
  }
  # 簡易介面：沒有指定任何一層時，jaba 自己分（見 frontend.R）
  parsed <- NULL
  ir <- NULL
  auto <- NULL
  if (length(c(fixed, random, sr, marginalize)) == 0) {
    sp <- split_inputs(code, data, constants)
    data <- sp$data
    constants <- sp$constants
    parsed <- parse_model(code, constants, data, inits)
    ir <- parsed$ir
    # 沒寫先驗的未知數：補上預設先驗（priors.R），再解析一次
    undecl <- undeclared_unknowns(code, data, constants)
    priors_added <- NULL
    if (length(undecl) > 0) {
      dp <- default_priors(code, ir, data, undecl)
      code <- append_code(code, dp$lines)
      constants <- c(constants, dp$constants)
      parsed <- parse_model(code, constants, data, inits)
      ir <- parsed$ir
      priors_added <- dp$shown
    }
    if (is.list(latent)) {
      ok <- c("sr", "random", "marginalize")
      # 別名：印出來的方法名稱也可以用（laplace、sum、grid、quadrature）
      alias <- c(laplace = "random", sum = "marginalize", grid = "sr", quadrature = "sr")
      if (!is.null(names(latent)) && "quadrature" %in% names(latent) && any(c("sr", "grid") %in% names(latent))) {
        stop("jaba.rtmb: give `quadrature` (adaptive) or `sr`/`grid` (fixed grid) in `latent`, not both", call. = FALSE)
      }
      want_quad <- !is.null(names(latent)) && "quadrature" %in% names(latent)
      want_grid <- !is.null(names(latent)) && any(c("sr", "grid") %in% names(latent))
      if (!is.null(names(latent))) {
        hit <- names(latent) %in% names(alias)
        names(latent)[hit] <- alias[names(latent)[hit]]
      }
      if (is.null(names(latent)) || !all(names(latent) %in% ok)) {
        stop(paste0("jaba.rtmb: a list `latent` must be named by method: list(quadrature = ..., grid = ..., ",
          "laplace = ..., sum = ...) (or sr = fixed grid, random = Laplace, marginalize = sum)"), call. = FALSE)
      }
      user_all <- unlist(latent, use.names = FALSE)
      auto <- auto_layers(ir, names(data), user_all, bayes, assigned = user_all)
      auto[ok] <- lapply(ok, \(k) union(as.character(latent[[k]]), setdiff(auto[[k]], user_all)))
      # jaba 自己加進求積層的變數（缺失的共變量、部分已知的 θ）：沒有人要固定格點時用適應性求積。
      # 以前只有寫了 quadrature() 才是適應性，否則落到 SR(-7, 7, 0.2) 的固定格點（E78）
      if (!want_quad && !want_grid && length(setdiff(auto$sr, user_all)) > 0) want_quad <- TRUE
      if (!want_quad) {
        auto$sr_adaptive <- NULL
      } else {
        # quadrature() 一律是適應性求積。以前自動分層把 3 維以上的單位交給 Laplace、沒給點數，使用者指定的
        # quadrature() 就落到固定格點：格點展開進磁帶，summary() 在 3 維時耗盡記憶體（2026-12-06）
        idx_sr <- lapply(stats::setNames(auto$sr, auto$sr), \(v) ir_est_elems(ir, v))
        ul <- unit_labels(ir, auto$sr, auto$marginalize, idx_sr)
        auto$sr_adaptive <- default_quad_points(max(tabulate(ul$elem_unit)))
      }
    } else {
      auto <- auto_layers(ir, names(data), as.character(latent), bayes)
    }
    fixed <- auto$fixed
    random <- auto$random
    sr <- auto$sr
    marginalize <- auto$marginalize
    if (length(log_par) == 0) log_par <- auto$log_par
    if (length(pd_par) == 0) pd_par <- auto$pd_par
    if (is.null(sr_adaptive) && is.null(integrate)) sr_adaptive <- auto$sr_adaptive
    auto$priors <- priors_added
    given <- c(names(data), names(constants))
    roles <- prior_roles(ir, fixed)
    scale <- lapply(setNames(fixed, fixed), \(v) if (roles[[v]] %in% c("sd", "prec", "var")) prior_scale(ir, v, data))
    ir <- fill_inits(ir, fixed, mult = product_factors(code, given), roles = roles, scale = scale,
      fix = if (!is.null(dsl_tr)) dsl_tr$fix %||% list() else list(),
      ordered = if (!is.null(dsl_tr)) dsl_tr$ordered %||% list() else list())
    warn_many_fixed(ir, fixed)
  }
  if (length(fixed) == 0) {
    lhs <- lhs_names(code)
    not_given <- setdiff(lhs, c(names(data), names(constants)))
    unused <- setdiff(c(names(data), names(constants)), all.vars(code))
    hint <- if (length(unused) > 0 && length(not_given) > 0) {
      sprintf(paste0(" `data` has %s, which the code does not use, and the code's variables %s are not in `data`: ",
        "a misspelled name?"), paste(unused, collapse = ", "), paste(not_given, collapse = ", "))
    } else if (length(c(random, sr, marginalize)) > 0) {
      paste0(" To choose only how latent variables are integrated, use for example latent = list(laplace = \"u\") ",
        "and leave the other layers to jaba")
    } else {
      ""
    }
    stop("jaba.rtmb: there is nothing to estimate: ", if (is.null(dsl_tr)) "name at least one variable in `fixed`." else
      "the model needs at least one unknown parameter that is not integrated out (no pipe such as |> quadrature()).",
      if (is.null(dsl_tr)) hint, call. = FALSE)
  }
  if (!is.null(sr_adaptive) && !identical(sr_grid, seq(-7, 7, 0.2))) {
    message(sprintf(paste0("jaba.rtmb: `sr_grid` is not used: the sr variables are integrated by adaptive quadrature ",
      "(%d points per dimension). For a fixed grid use latent = list(grid = ...)"), sr_adaptive))
  }
  if (length(inits) > 0 && !is.null(names(inits))) {
    unknown_inits <- setdiff(names(inits), all.vars(code))
    if (length(unknown_inits) > 0) {
      warning(sprintf("jaba.rtmb: `inits` names %s, which %s not in the code; ignored", paste(unknown_inits, collapse = ", "),
        if (length(unknown_inits) == 1) "is" else "are"), call. = FALSE)
    }
  }
  if (is.null(auto)) {
    # 完整介面：迴圈大小放在 data 也可以（簡易介面教的寫法）；fixed 沒給起始值時從先驗補（之前直接報錯）
    if (is.data.frame(data)) data <- as.list(data)
    sizes <- intersect(loop_size_names(code), names(data))
    if (length(sizes) > 0) {
      constants <- utils::modifyList(data[sizes], constants)
      data <- data[setdiff(names(data), sizes)]
    }
    parsed <- parse_model(code, constants, data, inits)
    ir <- parsed$ir
    no_start <- fixed[vapply(fixed, \(v) {
      el <- unlist(lapply(ir_latent_rows(ir, v), \(g) ir_row_elems(ir, g)))
      length(el) > 0 && anyNA(ir$values[[v]][el])
    }, logical(1))]
    if (length(no_start) > 0) {
      given <- c(names(data), names(constants))
      roles <- prior_roles(ir, no_start)
      scale <- lapply(setNames(no_start, no_start), \(v) {
        if (roles[[v]] %in% c("sd", "prec", "var")) prior_scale(ir, v, data)
      })
      ir <- fill_inits(ir, no_start, mult = product_factors(code, given), roles = roles, scale = scale)
      message(sprintf("jaba.rtmb: starting values for %s were taken from the priors (give `inits` to choose them)",
        paste(no_start, collapse = ", ")))
    }
  }
  if (!is.null(sr_adaptive)) {
    if (length(sr) == 0) stop("jaba.rtmb: `sr_adaptive` needs variables in `sr`", call. = FALSE)
    if (!is.null(integrate)) stop("jaba.rtmb: give `sr_adaptive` or `integrate`, not both", call. = FALSE)
    if (length(sr_adaptive) != 1 || sr_adaptive < 1) stop("jaba.rtmb: `sr_adaptive` is the number of points per dimension", call. = FALSE)
  }
  check_fixed_values(ir, dsl_tr$fix)
  ir <- starts_in_range(ir, fixed, names(inits), dsl_tr$fix)
  ordered <- if (!is.null(dsl_tr)) dsl_tr$ordered %||% list() else list()
  check_ordered_start(ir, ordered, fixed)
  parsed$ir <- ir
  br <- jaba_build(code, constants = constants, data = data, inits = inits, fixed = fixed, random = random,
    sr = sr, log_par = log_par, sr_grid = sr_grid, integrate = integrate, map = map, silent = silent,
    marginalize = marginalize, pd_par = pd_par, bayes = bayes, dcat_sum_one = dcat_sum_one,
    sr_adaptive = !is.null(sr_adaptive), parsed = parsed, ordered = ordered, fun_env = fun_env)
  bounds <- default_bounds(br, fixed, log_par, pd_par)
  prior_bounds <- bounds
  n_par <- length(br$obj$par)
  for (b in c("lower", "upper")) {
    val <- get(b)
    if (is.null(val)) next
    # 有名稱：只改那些變數的界（之前名稱被忽略，c(b1 = 0) 變成所有參數的下界都是 0）
    if (!is.null(names(val))) {
      par_vars <- names(br$obj$par)
      unknown <- setdiff(names(val), par_vars)
      if (any(names(val) == "") || length(unknown) > 0) {
        stop(sprintf("jaba.rtmb: every name in `%s` must be an outer parameter (%s); unknown: %s", b,
          paste(unique(par_vars), collapse = ", "), paste(c(unknown, if (any(names(val) == "")) "\"\""),
            collapse = ", ")), call. = FALSE)
      }
      for (nm in names(val)) bounds[[b]][par_vars == nm] <- val[[nm]]
      next
    }
    if (!length(val) %in% c(1, n_par)) {
      stop(sprintf("jaba.rtmb: `%s` has length %d; give one value, %d (one per element of model$obj$par), or a vector named by variable",
        b, length(val), n_par), call. = FALSE)
    }
    bounds[[b]] <- rep_len(val, n_par)
  }
  # 先驗在目標函數裡時，使用者的界限只能縮小先驗的範圍：範圍外的後驗密度是 0
  wider <- bounds$lower < prior_bounds$lower | bounds$upper > prior_bounds$upper
  if (bayes && any(wider)) {
    message(sprintf("jaba.rtmb: `lower`/`upper` for `%s` go beyond the range of its prior; the range of the prior is kept",
      paste(unique(names(br$obj$par)[wider]), collapse = "`, `")))
    bounds$lower <- pmax(bounds$lower, prior_bounds$lower)
    bounds$upper <- pmin(bounds$upper, prior_bounds$upper)
  }
  eff_rules <- if (!is.null(dsl_tr)) (dsl_tr$rules %||% list()) else list()
  for (v in setdiff(sr, names(eff_rules))) eff_rules[[v]] <- list(rule = "quadrature")
  for (v in setdiff(random, names(eff_rules))) eff_rules[[v]] <- list(rule = "laplace")
  for (v in setdiff(marginalize, names(eff_rules))) eff_rules[[v]] <- list(rule = "enumerate")
  gp <- tryCatch(
    jaba.ir::ir_graph_plan(br$ir,
      rules = eff_rules,
      fix = if (!is.null(dsl_tr)) dsl_tr$fix %||% list() else list(),
      ordered = ordered,
      prior = if (bayes) "map" else "ml"),
    error = \(e) NULL
  )
  model <- structure(list(obj = br$obj, ir = br$ir, f = br$f, make_unit_f = br$make_unit_f, code = code, code_text = br$code_text,
    layers = list(fixed = fixed, random = random, sr = sr, marginalize = marginalize, pd_par = pd_par,
      simplex_par = br$simplex_par,
      log_par = log_par),
    bayes = bayes, input = input, sr_adaptive = sr_adaptive, auto = auto,
    lower = bounds$lower, upper = bounds$upper, idx = br$idx, source = source_info,
    graph_plan = gp, ordered = ordered, fix = dsl_tr$fix,
    anvl_cache = new.env(parent = emptyenv()),
    timing = c(parse = br$sec_parse, generate = br$sec_gen, tape = br$sec_tape),
    size = c(nodes = br$n_nodes, vectorized = br$n_vec, row_loops = br$n_row)),
    class = "jaba_model")
  if (is.null(method)) return(model)
  run_method(model, method, est_args)
}

# jaba(method = ) 的名稱：map（外層的後驗眾數）、ml、bayes（= elgm）、mcmc（= MH）、stan（= NUTS）、vi / variational（變分近似）
match_method <- function(method) {
  ok <- c("bayes", "map", "ml", "elgm", "mcmc", "mh", "stan", "vi", "variational")
  if (!is.character(method) || length(method) != 1 || !method %in% ok) {
    stop("jaba.rtmb: `method` must be one of \"bayes\", \"map\", \"ml\", \"mcmc\", \"stan\", \"variational\" or \"vi\"", call. = FALSE)
  }
  c(ml = "ml", map = "map", bayes = "bayes", elgm = "bayes", mcmc = "mcmc", mh = "mcmc", stan = "stan", vi = "vi", variational = "vi")[[method]]
}

run_method <- function(model, method, args) {
  # jaba_vi() 自己也有 method 引數（"gh"／"draws"），經 jaba() 呼叫時改叫 vi_method
  if (method == "vi" && !is.null(args$vi_method)) {
    args$method <- args$vi_method
    args$vi_method <- NULL
  }
  fn <- switch(method,
    ml = jaba_ml,
    map = jaba_ml,
    bayes = jaba_elgm,
    mcmc = function(model, ...) jaba_mcmc(model, method = "mh", ...),
    stan = function(model, ...) jaba_mcmc(model, method = "stan", ...),
    vi = jaba_vi)
  do.call(fn, c(list(model), args))
}

# 外層參數的界限：由先驗的支撐推（log_par 與 pd_par 已經是無限制尺度）
# 外層參數 v 的每個自由元素對應到 v 的第幾個隨機節點（nimble 順序）。有 map 時
# 同一個因子水準共用一個參數，取該水準的第一個位置；被 map 成 NA 的元素不在 obj$par 裡
free_positions <- function(obj, v) {
  n_free <- sum(names(obj$par) == v)
  f <- eng_map(obj)[[v]]
  if (is.null(f)) return(seq_len(n_free))
  code <- as.integer(f)
  lev <- sort(unique(code[!is.na(code)]))
  vapply(lev, \(l) which(code == l)[1], integer(1))
}

default_bounds <- function(br, fixed, log_par, pd_par) {
  nm <- names(br$obj$par)
  lower <- rep(-Inf, length(nm))
  upper <- rep(Inf, length(nm))
  ir <- br$ir
  for (v in setdiff(fixed, pd_par)) {
    kind <- ir$layer$transform[[v]]$kind
    if (!v %in% nm || identical(kind, "simplex")) next
    sel <- which(nm == v)
    pos <- free_positions(br$obj, v)
    el <- br$idx[[v]]
    if (length(pos) != length(sel) || max(pos) > length(el)) next
    # 每個元素的支撐：分配本身、dunif 的 min／max、T(L, U)。以前只認得寫成數字的 T() 界：lower = -.2
    # （語法樹是 -(.2)）與 lower = 資料向量都被忽略，log 與 logit 尺度的參數整個跳過
    sp <- elem_support(ir, v, el[pos])
    lo <- sp$lower
    hi <- sp$upper
    # 往裡面收一點，密度在界限上仍是有限的
    at <- abs(ifelse(is.finite(lo), lo, ifelse(is.finite(hi), hi, 0)))
    pad <- 1e-8 * ifelse(is.finite(lo) & is.finite(hi), pmin(1, hi - lo), pmax(1, at))
    if (kind %in% c("log", "logit")) {
      # 分配本身的範圍由轉換保證；截斷的界換到估計的尺度
      to <- if (kind == "logit") stats::qlogis else log
      top <- if (kind == "logit") 1 else Inf
      s <- which(lo > 0)
      lower[sel[s]] <- to((lo + pad)[s])
      s <- which(hi < top)
      upper[sel[s]] <- to((hi - pad)[s])
      next
    }
    lower[sel] <- lo + pad
    upper[sel] <- hi - pad
  }
  list(lower = lower, upper = upper)
}

#' Maximum likelihood for the outer layer
#'
#' Two rounds of `nlminb()` (relative tolerance 1e-10, then 1e-14), within the
#' model's bounds. No Hessian is computed.
#'
#' @param model A model from [jaba()], or a model from [jaba_model()] (then it
#'   is built by `jaba(model, data, ...)` first, so `jaba_ml(spec, data)` is
#'   one step).
#' @param data,... Data and other [jaba()] arguments when `model` comes from
#'   [jaba_model()].
#' @param start Optional start vector for `model$obj$par`.
#' @param control Extra `nlminb()` control settings.
#' @param check_grid Check the range of a `grid()` by rebuilding the model
#'   with each grid widened by half its range on both sides and comparing the
#'   objective at the estimate (warns if it changes by more than 0.01). `NULL`
#'   (default) does this when the model took less than 10 s to build and the
#'   prior puts more than 1e-10 of its mass outside the grid (or the prior is not
#'   `dnorm`); otherwise only the prior mass outside the grid is checked (warns
#'   above 1e-4). Whatever `check_grid` is, the log-likelihood of a model that took
#'   less than 10 s to build is compared with a much finer grid (one or two latent
#'   variables per unit), and a warning gives the size of the error.
#' @param weights Optional unit (cluster) weights, such as level-2 sampling
#'   weights: one non-negative number per unit, the smallest group of latent
#'   variables that the data connect (with one random effect per school, the
#'   schools, in the order of the latent elements; [jaba_casewise()]`$units`
#'   lists them). Each unit's marginal log-likelihood is multiplied by its
#'   weight (pseudo-maximum likelihood). The integrals use adaptive
#'   Gauss–Hermite quadrature per unit (`quadrature(points = )` per dimension, 7 by
#'   default) whose centers are updated in rounds, and the standard errors are
#'   the sandwich `H^{-1} (sum_b w_b^2 s_b s_b') H^{-1}` (`vcov()`; the
#'   model-based `H^{-1}` is in `$cov_model`). Data that belong to no unit enter
#'   with weight 1. Level-1 weights (inside the integral) are written in the
#'   model with the zeros trick.
#' @param n_starts Number of starting points. The first is `start` (or the
#'   model's starting values); the others perturb it at random (a fixed seed,
#'   so the result is reproducible). The fit with the smallest -logLik is
#'   returned, with all runs in `$starts`. The default starting values of a
#'   mixture give every class the same parameters, often a saddle point where
#'   the optimizer stops at the one-class solution, or at one where some of the
#'   classes coincide. When that happens and you
#'   gave neither `start` nor `inits`, four perturbed starts are tried
#'   (with a message) as if `n_starts = 5`. Starting values you give are used as they
#'   are, with a warning when classes stay identical. A larger `n_starts`
#'   is still advisable: mixtures often have several local maxima.
#' @details Adaptive quadrature records every grid point in the tape. When
#'   that would not fit in memory and the model has no Laplace layer, a
#'   memory-saving tape (one model evaluation recorded once and called at every
#'   point) is used instead; `options(jaba.rtmb.quad_tape = "expand")` or
#'   `"atomic"` chooses it yourself (default `"auto"`).
#'
#'   With adaptive quadrature and a Laplace layer, `control` also takes two
#'   settings of jaba's own (they are not passed to `nlminb()`):
#'   `laplace_engine` is `"auto"` (default), `"tmb"` or `"louis"`, and
#'   `louis_max_block` (default 12). `"louis"` integrates the Laplace layer
#'   with a structured Laplace approximation: the Hessian of the Laplace
#'   variables, after the quadrature variables are integrated out, comes from
#'   Louis' (1982) identity applied to the quadrature mixture, and the gradient
#'   from the adjoint method (Margossian et al., 2020), using per-row first,
#'   second and third derivatives on blocks of at most `louis_max_block`
#'   elements. It gives the same objective and gradient as TMB to rounding,
#'   without TMB's Hessian tape, which grows with the square of the number of
#'   Laplace elements when every quadrature unit reaches all of them (item
#'   parameters as random effects, for example). It needs every data row to
#'   read one block of the Laplace variables, outer parameters inside those
#'   rows to belong to one block, and no `map` on the Laplace variables.
#'   `"auto"` uses it when the Laplace layer has at least 20 elements, is
#'   dense after the quadrature variables are integrated out, and meets these
#'   conditions; otherwise TMB. `jaba_mcmc(method = "stan")` always uses TMB.
#'
#'   `backend` chooses what computes the core of `"louis"` (the per-row
#'   derivatives, the Louis Hessian and the adjoint gradient): `"rtmb"`
#'   (default) or `"anvl"`, which compiles it with XLA through the anvl
#'   package. anvl is optional: install it with [jaba_install_anvl()].
#'   `"anvl"` implies `laplace_engine = "louis"`. It covers models with one
#'   quadrature variable, identity transforms, outer parameters outside the
#'   Laplace blocks, and the densities normal, `bernoulli(logit = )`,
#'   `partial_credit()` and the categorical logit; other models stop with a
#'   message. Each number of quadrature points is compiled once per model
#'   (a few seconds to a minute), so it pays off for large models.
#' @return An object of class `jaba_fit`, a list with, among others: `par`
#'   (estimates on the estimation scale; `coef()` labels them), `nll`
#'   (-logLik at the estimate), `convergence` (0 when `nlminb()` reported
#'   convergence, or when it did not but the estimate is within 0.001 joint
#'   standard errors of the optimum by the Newton decrement
#'   \eqn{\sqrt{g^\top H^{-1} g}}{sqrt(g' H^-1 g)}, after up to three Newton
#'   steps; then `opt$newton_decrement` and `opt$message_nlminb` record it;
#'   with a Laplace or asymmetric Laplace likelihood, which has kinks, a
#'   quasi-Newton method for nonsmooth functions (Lewis & Overton, 2013) takes
#'   over from `nlminb()`, and 0 means that no nearby point is lower)
#'   and `opt$message`, `max_grad` (largest absolute gradient,
#'   parameters at a bound left out), `n_nan_eval` (non-finite evaluations
#'   that the optimizer stepped back from), and for adaptive quadrature
#'   `adaptive_path` (log-likelihood per round), `rounds_settled`,
#'   `quad_check` (the -logLik with other numbers of points, and `shift_se`:
#'   how many joint standard errors the estimate would move with them; above
#'   0.1 a one-dimensional fit is redone with twice the points),
#'   `quad_tape` and `laplace_engine` (`"louis"` or `"tmb"`, see below);
#'   for weights `cov` (sandwich) and `cov_model`; with `n_starts` the table
#'   `starts`.
#' @references
#' Lewis, A. S., & Overton, M. L. (2013). Nonsmooth optimization via
#' quasi-Newton methods. *Mathematical Programming*, 141, 135-163.
#' \doi{10.1007/s10107-012-0514-2}
#'
#' Louis, T. A. (1982). Finding the observed information matrix when using the
#' EM algorithm. *Journal of the Royal Statistical Society: Series B*, 44,
#' 226--233. \doi{10.1111/j.2517-6161.1982.tb01203.x}
#'
#' Margossian, C. C., Vehtari, A., Simpson, D., & Agrawal, R. (2020).
#' Hamiltonian Monte Carlo using an adjoint-differentiated Laplace
#' approximation: Bayesian inference for latent Gaussian models and beyond.
#' arXiv:2004.12550.
#' @examples
#' # A random-intercept model: 20 groups of 6 observations
#' set.seed(1)
#' g <- rep(1:20, each = 6)
#' d <- list(y = 1 + rnorm(20)[g] + rnorm(120), g = g, G = 20)
#' m <- jaba_model({
#'   mu ~ normal(0, 10)
#'   tau ~ half_normal(2)
#'   sigma ~ half_normal(2)
#'   u ~ normal(0, tau, dim = G) |> laplace()
#'   y ~ normal(mu + u[g], sigma, observed = TRUE)
#' })
#' fit <- jaba_ml(m, d)
#' summary(fit)
#' logLik(fit)
#' @export
jaba_ml <- function(model, data = NULL, ..., start = NULL, control = list(), check_grid = NULL, weights = NULL,
                    n_starts = 1) {
  model <- as_ml(model_or_build(model, data, list(...), "jaba_ml"), "jaba_ml")
  if (!is.null(start)) {
    n_par <- length(model$obj$par)
    if (!is.numeric(start) || length(start) != n_par) {
      stop(sprintf("jaba_ml: `start` must have %d numbers, one per element of model$obj$par", n_par), call. = FALSE)
    }
    start <- stats::setNames(as.numeric(start), names(model$obj$par))
  }
  if (!is.numeric(n_starts) || length(n_starts) != 1 || n_starts < 1) {
    stop("jaba_ml: `n_starts` must be one number, 1 or more", call. = FALSE)
  }
  # 適應性求積的每一輪也呼叫這裡（skip_grid_check）：順序只在最後的結果檢查
  done <- function(fit) {
    if (!isTRUE(model$skip_grid_check)) check_ordered_fit(fit, "jaba_ml")
    check_laplace_integral(fit)
    fit
  }
  if (n_starts > 1) return(done(multi_start_ml(model, start, control, check_grid, weights, n_starts)))
  fit <- ml_one(model, start, control, check_grid, weights)
  # 預設起始值讓每一類的參數都一樣，那是鞍點：使用者沒有自己給起始值時，換幾個打散的起點再估。
  # 自己給的起始值照用，只警告
  own_start <- !is.null(start) || is.null(model$input) || length(model$input$inits) > 0
  same <- if (own_start) NULL else identical_classes(fit)
  if (!own_start && (same$all || length(same$groups) > 0)) {
    message("jaba_ml: the default starting values give every class the same parameters and the fit stopped at a ",
      if (same$all) "one-class solution" else "solution where some classes coincide", "; trying 4 random starting points (set `n_starts` or `inits` to choose them)")
    fit <- multi_start_ml(model, start, control, check_grid, weights, n_starts = 5, first = fit)
    return(done(fit))
  }
  warn_identical_classes(fit)
  done(fit)
}

# 多個起始值：第一個是 start（或模式的起始值），其餘隨機擾動；回傳 -logLik 最小的。
# first：第一個起始值已經估好的結果（有的話不重估）
multi_start_ml <- function(model, start, control, check_grid, weights, n_starts, seed = 1, first = NULL) {
  local_seed(seed)
  base <- if (is.null(start)) model$obj$par else start
  lower <- model$lower
  upper <- model$upper
  jitter_start <- function() {
    x <- base + stats::rnorm(length(base), 0, 0.5 * pmax(1, abs(base)))
    both <- is.finite(lower) & is.finite(upper)
    x[both] <- lower[both] + (upper[both] - lower[both]) * stats::runif(sum(both), 0.1, 0.9)
    lo <- is.finite(lower) & !both
    x[lo] <- pmax(x[lo], lower[lo] + 0.1 * pmax(1, abs(lower[lo])))
    up <- is.finite(upper) & !both
    x[up] <- pmin(x[up], upper[up] - 0.1 * pmax(1, abs(upper[up])))
    stats::setNames(sort_ordered(model, x), names(base))
  }
  starts <- c(list(base), lapply(seq_len(n_starts - 1), \(k) jitter_start()))
  one <- \(st) {
    tryCatch(suppressWarnings(ml_one(model, st, control, check_grid = FALSE, weights)), error = function(e) NULL)
  }
  fits <- if (is.null(first)) lapply(starts, one) else c(list(first), lapply(starts[-1], one))
  nll <- vapply(fits, \(f) if (is.null(f)) NA_real_ else f$nll, numeric(1))
  if (all(is.na(nll))) stop("jaba_ml: every start failed", call. = FALSE)
  best <- which.min(nll)
  # 最好的那個重新估一次（保留它的警告與格點檢查）
  fit <- ml_one(model, starts[[best]], control, check_grid, weights)
  conv <- vapply(fits, \(f) if (is.null(f)) NA_integer_ else as.integer(f$convergence), integer(1))
  fit$starts <- data.frame(start = seq_along(starts), nll = nll, convergence = conv)
  n_best <- sum(abs(nll - min(nll, na.rm = TRUE)) < 1e-4, na.rm = TRUE)
  what <- if (isTRUE(model$bayes)) "-log posterior" else "-logLik"
  message(sprintf("jaba_ml: the smallest %s %.4f was reached from %d of %d starts%s", what, min(nll, na.rm = TRUE),
    n_best, n_starts, if (sum(is.na(nll)) > 0) sprintf(" (%d failed)", sum(is.na(nll))) else ""))
  if (n_best == 1 && n_starts > 2) {
    warning("jaba_ml: only one start reached the smallest ", what, "; try more `n_starts`", call. = FALSE)
  }
  warn_identical_classes(fit)
  fit
}

# 外層的 nlminb：相對容忍度 1e-10，再用 1e-14 精修一次（refine = FALSE 時只做第一次）。
# nlminb 試到參數空間外的點（例如共變矩陣不正定）時會警告 NA/NaN function evaluation，再自己退回來。
# 這不代表結果有問題（PoliticalDemocracy SEM 照樣和 lavaan 一致到 1e-8），所以不轉給使用者，
# 只記次數（n_nan_eval）；結果可不可靠看最後的收斂碼與梯度。jaba_ml() 與加權估計共用
outer_nlminb <- function(par, fn, gr, lower, upper, control = list(), refine = TRUE, caller = "jaba_ml") {
  # jaba 自己的選項（laplace_engine 等，見 R/louis.R）不傳給 nlminb
  ctrl <- utils::modifyList(list(eval.max = 2000, iter.max = 1000, rel.tol = 1e-10), strip_jaba_control(control))
  n_nan_eval <- 0
  quiet_nan <- function(expr) {
    withCallingHandlers(expr, warning = function(w) {
      if (grepl("NA/NaN function evaluation", conditionMessage(w))) {
        n_nan_eval <<- n_nan_eval + 1
        invokeRestart("muffleWarning")
      }
    })
  }
  opt <- tryCatch(quiet_nan(stats::nlminb(par, fn, gr, lower = lower, upper = upper, control = ctrl)),
    error = function(e) e)
  # 回退順序（E34）：第一輪出錯，或沒收斂而且一路踩到很多 NaN 時，從起點重跑一次，再談下面的尺度化重跑。
  # nlminb 遇到目標函數 NaN 會自己退回、縮小步長，但梯度 NaN（目標函數有限，例如內層求解失敗）時直接報錯。
  # 重跑時把梯度不是有限值的點當成目標函數 NaN，nlminb 就會退回。梯度存起來，同一點不再算一次。
  # （doc1 §7.4 與 doc2 原本建議 step.max = 0.1，把它當成 NR 第 9.7 節 lnsrch 的 stpmax。但 stpmax 每一步都限，
  # nlminb（PORT，信賴域法）的 step.max 實測只壓住開頭，信賴半徑之後照常放大，同樣報錯。
  # 對信賴域法，NaN 當成「這一步太大」讓它縮半徑，才是對應的做法）
  first_bad <- inherits(opt, "error") || (opt$convergence != 0 && n_nan_eval >= 5)
  if (first_bad) {
    last_x <- NULL
    last_g <- NULL
    fn_guard <- function(x) {
      g <- tryCatch(as.numeric(gr(x)), error = function(e) NaN)
      last_x <<- x
      last_g <<- g
      if (!all(is.finite(g))) return(NaN)
      fn(x)
    }
    gr_guard <- function(x) if (identical(x, last_x)) last_g else gr(x)
    opt_s <- tryCatch(quiet_nan(stats::nlminb(par, fn_guard, gr_guard, lower = lower, upper = upper,
      control = ctrl)), error = function(e) e)
    if (inherits(opt, "error")) {
      if (inherits(opt_s, "error")) stop(nan_message(caller, opt), call. = FALSE)
      opt <- opt_s
    } else if (!inherits(opt_s, "error") && is.finite(opt_s$objective) && opt_s$objective <= opt$objective) {
      opt <- opt_s
    }
  }
  # 第一輪的訊息：精修（rel.tol 1e-14）停在 false convergence 是常態（已到數值極限），不能拿來判斷尺度問題
  msg_first <- opt$message %||% ""
  refine_code <- NA_integer_
  if (refine) {
    ctrl$rel.tol <- 1e-14
    # 第二輪只是精修：失敗時保留第一輪的結果
    opt2 <- tryCatch(quiet_nan(stats::nlminb(opt$par, fn, gr, lower = lower, upper = upper, control = ctrl)),
      error = function(e) list(objective = NA_real_, convergence = NA_integer_))
    # 收斂碼報第一輪的（第二輪在 1e-14 常回 1，代表已到數值極限），第二輪的另存
    refine_code <- opt2$convergence
    if (is.finite(opt2$objective) && opt2$objective <= opt$objective) {
      # 第一輪沒收斂（例如到 iter.max）而第二輪收斂時報 0，否則照第一輪
      opt2$convergence <- if (opt$convergence != 0 && refine_code == 0) 0L else opt$convergence
      opt <- opt2
    }
  }
  # 參數的尺度差很多時（例如 y 以萬為單位，sigma 約 1e4），nlminb 常停在 singular / false convergence，
  # 梯度的絕對值又小到看起來像收斂。用 Hessian 對角線（梯度的差分）給 nlminb 的 scale，從停下的地方再跑一次。
  # 只看第一輪：看精修那一輪的話幾乎每個模式都會觸發，差分要 2p 次梯度（IMPS MGRM 161 個參數多 8 秒，結果不變）
  # 參數本身很大（以千計以上）時，nlminb 也會在還沒到眾數的地方回報收斂，所以一樣重跑
  if ((grepl("singular|false", msg_first) || any(abs(opt$par) > 1e3)) && length(par) <= 200) {
    hd <- vapply(seq_along(opt$par), \(j) {
      h <- 1e-5 * max(1, abs(opt$par[j]))
      xp <- opt$par
      xm <- opt$par
      xp[j] <- xp[j] + h
      xm[j] <- xm[j] - h
      (gr(xp)[j] - gr(xm)[j]) / (xp[j] - xm[j])
    }, numeric(1))
    sc <- sqrt(abs(hd))
    if (all(is.finite(sc)) && all(sc > 0)) {
      ctrl$rel.tol <- 1e-12
      opt3 <- tryCatch(quiet_nan(stats::nlminb(opt$par, fn, gr, scale = sc, lower = lower, upper = upper,
        control = ctrl)), error = function(e) list(objective = NA_real_))
      if (is.finite(opt3$objective) && opt3$objective <= opt$objective) {
        # 重跑只有在 nlminb 自己回報收斂時才算數；其他訊息（迭代上限等）保留原本的收斂碼
        ok3 <- grepl("relative convergence|X-convergence|absolute function convergence", opt3$message %||% "")
        opt3$convergence <- if (ok3) 0L else opt$convergence
        opt <- opt3
      }
    }
  }
  stop_if_tape_open(caller)
  opt$n_nan_eval <- n_nan_eval
  opt$nan_guard <- first_bad
  opt$refine_convergence <- refine_code
  opt
}

# 混合模式裡參數重合的類別。類別 k、l 的參數相同時，每個單位的後驗比 p_ik / p_il 都等於類別比例的比。
# 回傳 list(all, groups)：all 是全部重合（一類的解），groups 是重合的各組類別編號。
# 有些模式本來就分不出某些類別（例如 DINA 的 Q 矩陣分不開兩種組型），和估計值無關：把參數打散後
# 仍然重合的不算
same_class_groups <- function(pc, tol = 1e-4) {
  # 每一欄除以自己的平均：重合的兩欄變成相同。後驗幾乎全是 0 的類別不比
  ok <- which(colMeans(pc) > 1e-8)
  r <- sweep(pc[, ok, drop = FALSE], 2, colMeans(pc)[ok], "/")
  group <- integer(ncol(pc))
  for (k in seq_along(ok)) {
    if (group[ok[k]] > 0) next
    d <- apply(abs(r - r[, k]), 2, max)
    group[ok[d < tol * max(1, max(r[, k]))]] <- ok[k]
  }
  unname(Filter(\(g) length(g) > 1, split(seq_along(group), ifelse(group == 0, -seq_along(group), group))))
}

identical_classes <- function(fit) {
  none <- list(all = FALSE, groups = list())
  if (length(fit$model$layers$marginalize) == 0) return(none)
  usable <- \(pc) is.matrix(pc) && nrow(pc) > 1 && ncol(pc) > 1 && all(is.finite(pc))
  pc <- tryCatch(post_class(fit), error = function(e) NULL)
  if (!usable(pc)) return(none)
  spread <- max(apply(pc, 2, \(col) diff(range(col))))
  if (spread < 1e-4) return(list(all = TRUE, groups = list(seq_len(ncol(pc)))))
  groups <- same_class_groups(pc)
  if (length(groups) == 0) return(none)
  local_seed(1)
  other <- fit
  other$par <- fit$par + stats::rnorm(length(fit$par), 0, 0.05 * pmax(1, abs(fit$par)))
  other$par <- pmin(pmax(other$par, fit$model$lower), fit$model$upper)
  pc2 <- tryCatch(post_class(other), error = function(e) NULL)
  # post_class() 會移動 obj 最後一次求值的點，移回來
  fit$model$obj$fn(fit$par)
  by_design <- if (usable(pc2)) same_class_groups(pc2) else groups
  pairs <- \(g) unlist(lapply(g, \(v) utils::combn(v, 2, paste, collapse = "-")))
  keep <- vapply(groups, \(g) !all(pairs(list(g)) %in% pairs(by_design)), logical(1))
  list(all = FALSE, groups = groups[keep])
}

warn_identical_classes <- function(fit) {
  same <- identical_classes(fit)
  if (same$all) {
    warning(paste0("jaba_ml: every unit has the same posterior class probabilities, so the classes are not ",
      "separated: this is the one-class solution, often a saddle point reached from starting values that give every ",
      "class the same parameters. Give `inits` that differ between classes, or use n_starts = 20"), call. = FALSE)
  } else if (length(same$groups) > 0) {
    warning(sprintf(paste0("jaba_ml: classes %s have the same parameters, so this is a solution with fewer classes. ",
      "It is often a saddle point or a poor local maximum: use n_starts = 20, or give `inits` that differ between ",
      "classes. If it stays, the data support fewer classes"),
      paste(vapply(same$groups, paste, "", collapse = " and "), collapse = "; ")), call. = FALSE)
  }
  invisible()
}

# 一次估計（jaba_ml 的本體）
ml_one <- function(model, start, control, check_grid, weights) {
  anvl_check_model(model, control)
  if (!is.null(weights)) return(weighted_ml(model, weights, start = start, control = control))
  if (identical(model$source$type, "blavaan") && length(model$source$rho_tab) > 0 && is.null(start)) {
    return(blavaan_two_stage(model, control = control))
  }
  if (!is.null(model$sr_adaptive)) return(adaptive_ml(model, start = start, control = control))
  if (identical(control$backend, "anvl") && length(model$layers$random) > 0L && length(model$layers$sr) == 0L) {
    model$obj <- anvl_schur_obj(model, device = control$device %||% "cpu")
  }
  obj <- model$obj
  par0 <- if (is.null(start)) obj$par else start
  check_start_objective(model, par0, "jaba_ml")
  t0 <- proc.time()[["elapsed"]]
  opt <- outer_nlminb(par0, obj$fn, obj$gr, model$lower, model$upper, control)
  kink <- has_kink(model)
  if (kink) opt <- nonsmooth_refine(opt, par0, obj$fn, obj$gr, model$lower, model$upper)
  refine_code <- opt$refine_convergence
  n_nan_eval <- opt$n_nan_eval
  sec <- proc.time()[["elapsed"]] - t0
  if (!is.finite(opt$objective)) {
    stop("jaba_ml: the objective is not finite at the end of the optimization (-logLik ", opt$objective,
      "); try other `inits`", call. = FALSE)
  }
  # nlminb 沒回報收斂：用 Newton 減量再判斷（見 converge.R）。離眾數 < 1e-3 個 SE 就接受，
  # 否則試幾步 Newton。只在這種情形做（要算 Hessian），正常收斂的配適不變
  if (opt$convergence != 0 && !kink) {
    free <- !at_bound(opt$par, model$lower, model$upper, tol = 1e-4)
    nc <- newton_check(obj, opt$par, opt$objective, free)
    opt$par <- nc$par
    opt$objective <- nc$objective
    opt$newton_decrement <- nc$nu
    opt$newton_steps <- nc$newton_steps
    if (nc$accepted) {
      opt$message_nlminb <- opt$message
      opt$convergence <- 0L
    } else if (has_bend(model)) {
      # max()、abs() 的折角：Newton 也走不動時，改用不需要可微的 BFGS 走完
      opt <- nonsmooth_refine(opt, par0, obj$fn, obj$gr, model$lower, model$upper)
    }
  }
  # 格點檢查要讀 BUGS 的先驗並重建模式：jaba_rtmb() 的模式沒有這些，跳過
  has_sr <- length(model$layers$sr) > 0 && is.null(model$input$integrate) && !isTRUE(model$skip_grid_check) &&
    !is.null(model$ir)
  # 先只看先驗在格點外的機率（不警告），再決定要不要加寬重算
  res_sr <- if (has_sr) check_sr_resolution(model, opt$par) else NULL
  outside <- if (has_sr) res_sr$max_outside else 0
  if (is.null(check_grid)) {
    # 後驗在格點外的機率 ≤ 先驗在格點外的機率 / p(y_i)：先驗的部分小於 1e-10 時不必重算
    # （預設 ±7 的格點配標準常態先驗是 2.6e-12）；非 dnorm 的先驗算不出來，照樣重算
    risky <- is.na(outside) || outside > 1e-10
    check_grid <- has_sr && risky && sum(model$timing) < 10
  }
  check_grid <- isTRUE(check_grid) && has_sr
  if (has_sr) report_sr_resolution(res_sr, check_range = !check_grid)
  # 格距對後驗 SD（E7）：要多錄一次 Laplace 磁帶，所以和範圍檢查一樣只在建模快的模式上做
  if (has_sr && sum(model$timing) < 10) {
    sp <- tryCatch(check_sr_spacing(model, opt$par), error = function(e) NULL)
    if (length(sp$msgs) > 0) {
      warning(paste0("jaba_ml: the grid is coarse relative to the posterior SD of ", paste(sp$msgs, collapse = ", "),
        ". The error of an evenly spaced grid sum does not shrink with more data, it adds up over units. Use a finer ",
        "grid, |> grid(nodes = ), or adaptive quadrature, |> quadrature()"), call. = FALSE)
    }
  }
  outside <- if (check_grid) check_sr_range(model, opt$par) else NA
  if (has_sr && sum(model$timing) < 10) {
    check_grid_integral(model, opt$par, opt$objective, if (isTRUE(abs(outside) > 0.01)) outside else 0)
  }
  new_fit(model, opt, sec, extra = list(refine_convergence = refine_code, n_nan_eval = n_nan_eval))
}

# sr 格點範圍夠不夠：把每個 sr 變數的格點兩端各加寬一半範圍（±7 → ±14），在同一個估計值重算目標函數。
# 範圍外的先驗或後驗質量都會反映在差值上（例如全對、全錯的人很多時，後驗被推到格點邊緣）。
# 代價是多建一次模式；預設只在建模少於 10 秒時做（jaba_ml 的 check_grid）
check_sr_range <- function(model, par, widen = 0.5, tol = 0.01) {
  sr_grid <- model$input$sr_grid
  widen_one <- function(g) {
    g <- sort(g)
    step <- min(diff(g))
    n_add <- ceiling(widen * (max(g) - min(g)) / step)
    c(min(g) - step * rev(seq_len(n_add)), g, max(g) + step * seq_len(n_add))
  }
  wide <- if (is.list(sr_grid)) lapply(sr_grid, widen_one) else widen_one(sr_grid)
  args <- model$input
  args$sr_grid <- wide
  args$bayes <- isTRUE(model$bayes)
  # quote = TRUE：BUGS 程式碼是語法樹，不能被 do.call 當成 R 程式求值
  md_wide <- tryCatch(suppressWarnings(do.call(jaba_build_code, args, quote = TRUE)), error = function(e) e)
  if (inherits(md_wide, "error")) {
    # 例如加寬後的格點超出先驗的支撐（dgamma 等）：說明沒做，不中斷估計
    message("jaba_ml: the grid range check was skipped (", conditionMessage(md_wide), ")")
    return(invisible(NA_real_))
  }
  nll <- as.numeric(model$obj$fn(par))
  nll_wide <- as.numeric(md_wide$obj$fn(par))
  invisible(model$obj$fn(par))
  diff <- nll - nll_wide
  if (is.finite(diff) && abs(diff) > tol) {
    rng <- function(g) sprintf("[%g, %g]", min(g), max(g))
    old_rng <- if (is.list(sr_grid)) paste(vapply(sr_grid, rng, ""), collapse = ", ") else rng(sr_grid)
    new_rng <- if (is.list(wide)) paste(vapply(wide, rng, ""), collapse = ", ") else rng(wide)
    warning(sprintf(paste0("jaba_ml: the grid range is too narrow: at the estimate, -logLik changes by %.3g ",
      "when the grid is widened from %s to %s. Mass outside the grid (prior or posterior, e.g. many all-correct ",
      "or all-wrong response patterns) is dropped. Give a wider grid, |> grid(nodes = ), use |> quadrature(), or write ",
      "the effect non-centered (z ~ normal(0, 1) |> grid() and u <- mu + sigma * z)."), diff, old_rng, new_rng), call. = FALSE)
  }
  invisible(diff)
}

# nlminb 遇到 NaN 時的說明：TMB 在記憶體配置失敗時回傳 NaN，不會報記憶體不足
nan_message <- function(caller, e) {
  msg <- conditionMessage(e)
  if (!grepl("NA/NaN", msg)) return(paste0(caller, ": ", msg))
  peak <- peak_mb()
  peak_txt <- if (is.na(peak)) "" else sprintf(" Peak memory of this R process so far: %.1f GB (a failed allocation is not counted).", peak / 1024)
  big <- !is.na(peak) && peak > 4096
  cause_par <- paste0(" The parameters left the support of a prior or a density, or a probability became 0",
    " (for example ordered cut points that cross); try other `inits` (closer to the data scale) or tighter",
    " `lower`/`upper`.")
  cause_mem <- paste0(" Memory may have run out (ulimit or the system limit); TMB then returns NaN instead of an",
    " error. Use fewer points, quadrature(points = ) or grid(nodes = ), or more memory.")
  paste0(caller, ": ", msg, ". The objective or its gradient became NaN.", peak_txt,
    if (big) paste0(cause_mem, " Or:", cause_par) else cause_par)
}

# 離散資料的 -logLik 不會是負的：是負的就是積分壞了
warn_negative_nll <- function(model, nll) {
  if (!isTRUE(model$bayes) && is.finite(nll) && nll < -1e-6 && all_discrete_data(model)) {
    warning(sprintf(paste0("jaba_ml: -logLik is %.4g, but with discrete data it cannot be negative: the ",
      "integral over the latent variables failed at the estimate (for example a grid that is too coarse, or a ",
      "correlation that ran to 1). Do not use this fit; give other `inits`, bounds, or more points (quadrature(points = ), grid(nodes = ))."),
      nll), call. = FALSE)
  }
  invisible()
}

new_fit <- function(model, opt, sec, extra = list(), gr = model$obj$gr) {
  grad <- as.numeric(gr(opt$par))
  # 停在界限上的參數，梯度本來就不是 0（例如 LCA 的機率是 0 或 1）：不算進 max_grad
  free <- !at_bound(opt$par, model$lower, model$upper, tol = 1e-4)
  max_grad <- if (any(free)) max(abs(grad[free])) else 0
  warn_negative_nll(model, opt$objective)
  structure(c(list(model = model, opt = opt, par = opt$par, nll = opt$objective, convergence = opt$convergence,
    max_grad = max_grad, sec_fit = sec), extra), class = "jaba_fit")
}

# 資料全是離散分配（機率 ≤ 1，所以 -logLik ≥ 0）
all_discrete_data <- function(model) {
  ir <- model$ir
  if (is.null(ir)) return(FALSE)
  rows <- which(ir$row_obs)
  if (length(rows) == 0) return(FALSE)
  dists <- unique(ir_row_dist(ir, rows))
  all(dists %in% c("dbern", "dbin", "dpois", "dcat", "dnegbin", "dmulti", "dgeom", "dzipois"))
}

# 密度本身在起始值是有限的，壞的是 Laplace 的那一步（眾數在折角上，或曲率是 0）：換起始值沒有用
stop_if_no_laplace <- function(model, par, caller) {
  latent <- c(model$layers$random, model$layers$sr)
  if (is.null(model$f) || length(model$layers$random) == 0) return(invisible())
  joint <- tryCatch(as.numeric(model$f(eng_par_list(model$obj, par))), error = function(e) NA_real_)
  if (!isTRUE(is.finite(joint))) return(invisible())
  v <- paste(latent, collapse = "`, `")
  stop(sprintf(paste0("%s: the density is finite at the starting values, but its Laplace approximation is not. laplace() ",
    "needs one smooth peak for `%s`; a bend or two peaks, as with abs(), sqrt(x^2) or x^2 of `%s`, have none. Write ",
    "|> quadrature() for `%s`"), caller, v, v, v), call. = FALSE)
}

# 起始值的目標函數不是有限值：先說清楚是哪些起始值，而不是讓 nlminb 第一步就停在 NaN
check_start_objective <- function(model, par, caller, stop_on_fail = TRUE) {
  obj <- model$obj
  val <- tryCatch(as.numeric(obj$fn(par)), error = function(e) NaN)
  # 內層（Laplace）從上一次的隨機效果值開始找眾數；那裡不好時會回 NaN。歸零再試一次
  if (!is.finite(val) && eng_reset_inner(obj)) {
    val <- tryCatch(as.numeric(obj$fn(par)), error = function(e) NaN)
  }
  if (!is.finite(val)) stop_if_tape_open(caller)
  if (is.finite(val) || !stop_on_fail) return(invisible(val))
  stop_if_no_laplace(model, par, caller)
  stop_if_fixed_edge(model, caller, val)
  labs <- outer_labels(model)
  shown <- paste(sprintf("%s = %.3g", labs, par)[seq_len(min(12, length(par)))], collapse = ", ")
  stop(sprintf(paste0("%s: the objective is %s at the starting values (%s%s). Give `inits` closer to the data ",
    "scale for the parameters above (for example a standard deviation near sd(y), ordered cut points, and ",
    "small slopes for covariates with large values)."), caller, format(val), shown,
    if (length(par) > 12) ", ..." else ""), call. = FALSE)
}

#' Values of the fixed-layer variables at the estimate, in nimble's shapes
#'
#' `pd_par` variables are rebuilt from their log-Cholesky parameters,
#' `ddirch` probability vectors from their log ratios, and `log_par`
#' variables are exponentiated.
#'
#' @param fit A `jaba_fit`.
#' @return A named list of arrays.
#' @export
jaba_values <- function(fit) fit_values(fit)

# jaba_values() 的本體。internal = TRUE 也回傳 jaba 自己加的輔助變數（jaba_c1_cut、jaba_gap_cut 等）：
# IR 的順向抽樣要從它們算出 cut 這類決定性變數
fit_values <- function(fit, internal = FALSE) {
  if (!inherits(fit, "jaba_fit")) {
    stop("jaba_values: needs a jaba_fit from jaba_ml(); for jaba_elgm()/jaba_mcmc() results use $summary or coef()",
      call. = FALSE)
  }
  if (is.null(fit$model$ir)) stop("jaba_values: needs a model built from jaba_model() code; use coef()", call. = FALSE)
  model <- fit$model
  ir <- model$ir
  # 自由參數換回模式裡的值：和目標函數同一組變換（transform.R）。
  # 用 parList()：有 map 時 fit$par 少了固定住的元素，parList() 把它們補回來
  tv <- transform_values(ir, fit_full_par(fit))
  out <- tv$values[model$layers$fixed]
  # 有確定性宣告的元素（例如 lam[1, 2] <- 0，其餘元素估計），以及只由估計參數算出的確定性變數
  # （例如預設切點 cut[k] = c1 + 間距的累加）：把估計值代入，在 IR 上算這些列（和它們上游的決定性列）
  det_rows <- unlist(lapply(names(out), \(v) {
    r <- ir_var_rows(ir, v)
    r[!ir$row_stoch[r]]
  }))
  derived <- derived_vars(ir, model)
  det_rows <- c(det_rows, ir_var_rows(ir, derived))
  if (length(det_rows) > 0) {
    up <- ir_ancestors(ir, det_rows)
    values <- utils::modifyList(ir$values, out)
    values <- ir_calculate(ir, c(up[!ir$row_stoch[up]], det_rows), values)
    keep <- c(names(out), derived)
    out[keep] <- values[keep]
  }
  # jaba 自己加的輔助變數（jaba_c1_cut 等）不列出
  if (internal) return(out)
  out[!startsWith(names(out), "jaba_")]
}

# 全部節點都是確定性、而且隨機的上游只有 fixed 變數的變數（最多 1000 個元素）
derived_vars <- function(ir, model) {
  fixed <- model$layers$fixed
  cand <- setdiff(names(ir$vars), c(fixed, unlist(model$layers[c("random", "sr", "marginalize")])))
  cand <- cand[!startsWith(cand, "jaba_")]
  target_of <- vapply(ir$decls, `[[`, character(1), "target")
  ok <- vapply(cand, \(v) {
    rows <- ir_var_rows(ir, v)
    if (length(rows) == 0 || length(rows) > 1000 || any(ir$row_stoch[rows])) return(FALSE)
    up <- ir_ancestors(ir, rows)
    up <- up[ir$row_stoch[up]]
    length(up) > 0 && all(target_of[ir$row_decl[up]] %in% fixed)
  }, logical(1))
  cand[ok]
}

# 外層參數的對數先驗在 par 的值。先驗只含外層參數，和潛在變數的值無關：把潛在變數固定在同一組值，
# 有先驗與沒有先驗的聯合密度相減就是先驗。不經過 Laplace：後驗有兩個峰時（theta^2），中間的曲率是負的，
# Laplace 的值不是有限值，但先驗照樣算得出來
outer_log_prior <- function(model, par, caller) {
  if (is.null(model$input)) {
    stop(caller, ": this model was not built from jaba_model() code, so its priors cannot be separated from the ",
      "likelihood; fit it without priors", call. = FALSE)
  }
  latent <- c(model$layers$random, model$layers$sr)
  joint <- lapply(c(FALSE, TRUE), \(bayes) {
    m <- suppressWarnings(suppressMessages(do.call(jaba_build_code, c(model$input, list(bayes = bayes)), quote = TRUE)))
    if (!identical(names(m$obj$par), names(model$obj$par))) {
      stop(caller, ": the model without the priors has other parameters, so its likelihood is not comparable",
        call. = FALSE)
    }
    function(u) {
      p <- eng_par_list(m$obj, as.numeric(par))
      for (v in latent) p[[v]][] <- u
      o <- RTMB::MakeADFun(m$f, p, map = eng_map(m$obj), silent = TRUE)
      as.numeric(o$fn(o$par))
    }
  })
  # 潛在變數放在 0；那裡的密度不是有限值時（gamma、beta 的潛在變數）換一個點
  for (u in c(0, 0.5, 1)) {
    out <- tryCatch(joint[[1]](u) - joint[[2]](u), error = function(e) NA_real_)
    if (is.finite(out)) return(out)
  }
  stop(caller, ": the priors are not finite at the estimate", call. = FALSE)
}

#' Log-likelihood, AIC and BIC
#'
#' The marginal log-likelihood at the estimates, with the latent variables
#' integrated out as in the fit. `AIC()` and `BIC()` use it, the number of
#' outer parameters and the number of units ([nobs()]).
#'
#' With priors the value is the log-likelihood at the posterior mode, without
#' the priors of the outer parameters. For `jaba(method = "map")` that is the
#' estimate itself. For a `jaba_bayes` result ([jaba_elgm()], [jaba_mcmc()])
#' the mode is found first, by a fit started at the posterior means, so
#' `"bayes"` and `"map"` give the same AIC. The mode does not maximize the
#' likelihood, so AIC and BIC are a little larger than after
#' `method = "ml"`, and with strong priors the number of parameters
#' overstates how flexible the model is. Every outer parameter counts, also
#' hyperparameters that reach the data only through others: write a hierarchy
#' of effects with `|> laplace()`, so that the effects are integrated out and
#' only the hyperparameters count. The two agree when both find the same mode;
#' a mixture model has several. The model is built again to
#' separate the priors, which takes about as long as `jaba()`.
#'
#' A [jaba_vi()] fit has a lower bound (`fit$elbo`), not a log-likelihood.
#' A `cut()` posterior and a result with discrete parameters (`gibbs = `) have
#' no single likelihood, and stop.
#'
#' @param object A `jaba_fit` or `jaba_bayes`.
#' @param ... Not used.
#' @return An object of class `logLik` with attributes `df` and `nobs`.
#' @examples
#' set.seed(1)
#' g <- rep(1:20, each = 5)
#' d <- list(y = 1 + rnorm(20)[g] + rnorm(100), g = g, G = 20)
#' m <- jaba_model({
#'   mu ~ normal(0, 2)
#'   tau ~ half_normal(1)
#'   sigma ~ half_normal(1)
#'   u ~ normal(0, tau, dim = G) |> laplace()
#'   y ~ normal(mu + u[g], sigma, observed = TRUE)
#' })
#' fit <- jaba(m, d, method = "map")
#' logLik(fit)
#' AIC(fit)
#' BIC(fit)
#' @name jaba-logLik
#' @export
logLik.jaba_fit <- function(object, ...) {
  if (inherits(object, "jaba_vi")) {
    stop("logLik: a jaba_vi() fit maximizes the ELBO, a lower bound on the log-likelihood (fit$elbo); ",
      "use jaba_ml() for logLik, AIC and likelihood-ratio tests", call. = FALSE)
  }
  if (!is.null(object$weights)) {
    warning("logLik: a weighted fit gives a pseudo-log-likelihood; do not use it for likelihood-ratio tests or AIC",
      call. = FALSE)
  }
  n_obs <- tryCatch(nobs(object), error = function(e) NA_integer_)
  val <- -object$nll
  if (isTRUE(object$model$bayes)) val <- val - outer_log_prior(object$model, object$par, "logLik")
  structure(val, df = length(object$par), nobs = n_obs, class = "logLik")
}

#' @rdname jaba-logLik
#' @export
logLik.jaba_bayes <- function(object, ...) {
  stop_no_single_lik(object, "logLik")
  model <- object$model
  if (is.null(model$input)) {
    stop("logLik: this model was not built from jaba_model() code, so its priors cannot be separated from the ",
      "likelihood", call. = FALSE)
  }
  # 後驗摘要裡的模型可能把求積格點固定住了：照原本的設定重建，再從後驗平均出發找眾數
  fit <- suppressMessages({
    m <- do.call(jaba_build_code, c(model$input, list(bayes = TRUE)), quote = TRUE)
    jaba_ml(m, start = as.numeric(object$summary$mean))
  })
  if (fit$convergence != 0) {
    warning("logLik: the search for the posterior mode did not converge (code ", fit$convergence, ")", call. = FALSE)
  }
  logLik(fit)
}

#' @export
nobs.jaba_bayes <- function(object, ...) {
  stop_no_single_lik(object, "nobs")
  nobs.jaba_fit(object)
}

# 沒有單一概似的貝氏結果：cut() 的後驗分兩階段，離散參數（gibbs =）的每個值各有一個模型
stop_no_single_lik <- function(object, caller) {
  if (inherits(object, "jaba_cut_bayes")) {
    stop(caller, ": a cut() posterior has no single likelihood; compare the models of each stage", call. = FALSE)
  }
  if (length(object$models) > 0) {
    stop(caller, ": with discrete parameters (`gibbs = `) every value has its own likelihood, and AIC and BIC do not ",
      "hold for a discrete parameter; fix it as data and compare the fits, or compare its posterior probabilities",
      call. = FALSE)
  }
  invisible()
}

#' Estimates of the outer parameters
#'
#' For a `jaba_fit`, the estimates on the scale of `model$obj$par`, labelled
#' with that scale (`log(a)` for `log_par`, `chol(S)` for `pd_par`); use
#' `jaba_values()` for the original scale. For a `jaba_bayes`, the posterior means of the
#' summary table.
#'
#' @param object A `jaba_fit` or `jaba_bayes`.
#' @param ... Unused.
#' @name coef.jaba
#' @export
coef.jaba_fit <- function(object, ...) {
  if (identical(object$model$source$type, "blavaan")) return(blavaan_estimates(object))
  stats::setNames(as.numeric(object$par), outer_labels(object$model))
}

#' @rdname coef.jaba
#' @export
coef.jaba_bayes <- function(object, ...) {
  stats::setNames(object$summary$mean, object$summary$par)
}

#' Standard errors for an ML fit
#'
#' Inverts the outer Hessian at the estimate (exact AD without a Laplace
#' layer, numerical differences of the AD gradient with one) and returns the estimates with
#' their standard errors on the scale of `model$obj$par`. For `log_par`
#' variables the original-scale estimate `exp(est)` and its delta-method
#' standard error `exp(est) * se` are added. With `bayes = TRUE` the curvature
#' is that of the log posterior, not of the likelihood.
#'
#' When the Hessian is singular or nearly so (covariance condition number
#' above 1e7), usually because an estimate sits at a boundary (a probability of
#' 0 or 1 in a latent class model, separation in a logistic model, a vanishing
#' discrimination), the parameters that load on the near-null directions get
#' `NA` standard errors, the others are computed with those held fixed, and a
#' warning names them.
#'
#' With a Laplace or asymmetric Laplace likelihood (`double_exponential()`,
#' `asymmetric_laplace()`) all standard errors are `NA`, with a warning: the
#' likelihood has a kink at every observation, and the Hessian misses it.
#'
#' @param object A `jaba_fit`.
#' @param scale `"estimation"` (default): one row per outer parameter on the
#'   estimation scale. `"original"`: one row per estimated element as written
#'   in the model (`a[1]`, `Om[1, 2]`, `pi[1]`, and deterministic
#'   variables computed from the estimates, such as `sigma <- 1 / sqrt(tau)`),
#'   with delta-method SEs, z, p and Wald intervals ([jaba_delta()]).
#'   Positive parameters (`log_par`) get intervals computed on the log scale
#'   and no test against 0, which is on the edge of their range; covariance
#'   matrices list their lower triangle.
#' @param level Confidence level of the intervals for `scale = "original"`.
#' @param ... Unused.
#' @return A data frame. With `scale = "estimation"`: columns `par`, `est`,
#'   `se` (on the estimation scale, so `log_par` variables are labelled
#'   `log(v)`) and `par_orig`, `est_orig`, `se_orig` (on the original scale,
#'   labelled `v`; `NA` for `pd_par` elements). The covariance matrix of the
#'   estimates (estimation scale) is attached as `attr(, "cov")`;
#'   [stats::vcov()] returns the same matrix. Rows and columns of parameters
#'   without a standard error are `NA`. With up to 30 parameters, `-logLik`
#'   is also evaluated 2 SEs either side of each estimate (the others moved
#'   along with it by their regression on it); `attr(, "wald_ratio")` is the
#'   rise divided by the quadratic value 2, and a warning names parameters
#'   with a ratio below 0.7 (or a non-finite `-logLik` there), for which Wald
#'   intervals are too narrow. Ratios above 1 are not flagged: the other
#'   parameters move along a straight line rather than being re-optimized,
#'   so the rise is an upper bound on the profile likelihood's. With `scale = "original"`: columns `par`, `est`, `se`, `z`, `p`,
#'   `lower`, `upper`.
#' @export
summary.jaba_fit <- function(object, scale = c("estimation", "original"), level = 0.95, ...) {
  scale <- match.arg(scale)
  if (scale == "original") return(original_table(object, level))
  model <- object$model
  est <- as.numeric(object$par)
  fc <- fit_cov(object)
  se <- fc$se
  at_bound <- fc$at_bound
  boundary <- fc$boundary
  ridge <- fc$ridge
  if (fc$bad_hessian) {
    warning(paste0("summary.jaba_fit: the Hessian has NaN or Inf entries, so no standard errors are given. ",
      "The objective is not finite near the estimate; check the fit (-logLik, convergence) and the starting values."),
      call. = FALSE)
  }
  nm <- names(model$obj$par)
  is_log <- nm %in% model$layers$log_par
  no_orig <- nm %in% c(model$layers$pd_par, model$layers$simplex_par)
  est_orig <- ifelse(is_log, exp(est), ifelse(no_orig, NA_real_, est))
  se_orig <- ifelse(is_log, exp(est) * se, ifelse(no_orig, NA_real_, se))
  labels <- outer_labels(model)
  labels_orig <- ifelse(is_log, sub("^log\\((.*)\\)$", "\\1", labels), labels)
  out <- data.frame(par = labels, est = est, se = unname(se), par_orig = labels_orig, est_orig = est_orig,
    se_orig = unname(se_orig), row.names = NULL)
  if (length(c(at_bound, fc$edge)) > 0) {
    warning(paste0("summary.jaba_fit: ", paste(bound_notes(object, at_bound, fc$edge), collapse = "; "),
      ". The SE is NA there and the other SEs treat it as fixed. (A test of the edge value needs a boundary-aware ",
      "reference such as a chi-bar-square mixture.)"), call. = FALSE)
  }
  if (length(fc$collinear) > 0) {
    ev_c <- tryCatch(min(base::eigen(stats::cov2cor(fc$cov[fc$collinear, fc$collinear, drop = FALSE]),
      symmetric = TRUE, only.values = TRUE)$values), error = function(e) NA_real_)
    warning(sprintf(paste0("summary.jaba_fit: the estimates of %s are almost perfectly correlated (smallest ",
      "eigenvalue of their correlation matrix %.2g). The model is identified and the SEs are valid, but large; ",
      "centering covariates usually removes this."), paste(labels[fc$collinear], collapse = ", "), ev_c),
      call. = FALSE)
  }
  if (length(ridge) > 0) {
    warning(sprintf(paste0("summary.jaba_fit: %s are not identified by the data, or nearly so (their estimates are ",
      "almost perfectly correlated, so the likelihood is flat along a ridge); their SEs are NA. Check that the model ",
      "is identified (for example, fix the latent variance to 1 when loadings are free), fix one of them to a ",
      "constant, or use priors with jaba_elgm()."),
      paste(labels[ridge], collapse = ", ")), call. = FALSE)
  }
  if (isTRUE(fc$kink)) {
    warning(paste0("summary.jaba_fit: no standard errors: the likelihood is piecewise linear in the location (Laplace ",
      "or asymmetric Laplace), so its Hessian does not measure the information in the data. Refit on resampled rows ",
      "(bootstrap), or use quantreg::summary.rq() for a linear quantile regression."), call. = FALSE)
  }
  if (length(fc$on_bend) > 0) {
    warning(sprintf(paste0("summary.jaba_fit: no standard errors for %s: the estimate is on a bend of max(), min() or abs(), ",
      "where the log-likelihood has no curvature to measure. Use jaba_mcmc() for intervals."),
      paste(labels[fc$on_bend], collapse = ", ")), call. = FALSE)
  }
  if (length(boundary) > 0) {
    warning(sprintf(paste0("summary.jaba_fit: the Hessian is singular in the direction of %s (estimates at or near a ",
      "boundary, e.g. a probability of 0 or 1, a variance of 0, or not identified, e.g. an intercept and a full set ",
      "of group effects); their SEs are NA and the other SEs treat them as fixed. Fix one of the confounded ",
      "parameters to a constant (give it in `data`), or use priors with jaba_elgm()."), paste(labels[boundary], collapse = ", ")),
      call. = FALSE)
  }
  if (length(c(at_bound, fc$edge, ridge, boundary)) == 0 && !fc$bad_hessian && !fc$pd_hess) {
    warning("summary.jaba_fit: the Hessian is not positive definite; standard errors are unreliable", call. = FALSE)
  }
  # Wald 可信度（E35，見 wald_check.R）：沿各參數 ±2 SE，目標函數的上升和二次近似的 2 差很多時提醒。
  # 2p 次目標函數求值，只在 30 個參數以內做
  wc <- tryCatch(wald_check(object, fc$cov), error = function(e) NULL)
  if (!is.null(wc)) {
    attr(out, "wald_ratio") <- wc$ratio
    if (length(wc$flagged) > 0) {
      warning(sprintf(paste0("summary.jaba_fit: 2 SEs from the estimate, -logLik rises much less than the ",
        "quadratic approximation says for %s (see attr(, \"wald_ratio\"): the rise divided by 2 is below 0.7, or ",
        "-logLik is not finite there), so their Wald intervals are too narrow. A likelihood-ratio (profile) ",
        "interval, or a reparameterization such as log_par, is more reliable"), paste(wc$flagged, collapse = ", ")),
        call. = FALSE)
    }
  }
  attr(out, "cov") <- fc$cov
  out
}

# 外層參數的共變異矩陣與 SE（summary() 與 vcov() 共用）。
# 停在界限上、邊界方向（boundary）或山脊（ridge）上的參數，列與欄是 NA，其餘參數把它們當成固定。
# 加權配適（jaba_ml(weights = )）已經存了三明治共變異，直接用
fit_cov <- function(object) {
  model <- object$model
  n_par <- length(object$par)
  labels <- outer_labels(model)
  none <- integer()
  if (!is.null(object$cov)) {
    cov <- object$cov
    dimnames(cov) <- list(labels, labels)
    at_b <- which(at_bound(object$par, model$lower, model$upper))
    return(list(cov = cov, se = suppressWarnings(sqrt(diag(cov))), at_bound = at_b, edge = none, boundary = none,
      ridge = none, collinear = none, bad_hessian = FALSE, pd_hess = TRUE))
  }
  if (has_data_kink(model)) {
    return(list(cov = matrix(NA_real_, n_par, n_par, dimnames = list(labels, labels)), se = rep(NA_real_, n_par),
      at_bound = none, edge = none, boundary = none, ridge = none, collinear = none, bad_hessian = FALSE,
      pd_hess = TRUE, kink = TRUE))
  }
  # 停在 lower/upper 上的估計（例如變異數的 MLE 是 0）：一般的 SE 不適用，數值微分也會跨出界限
  at_b <- which(at_bound(object$par, model$lower, model$upper))
  boundary <- none
  ridge <- none
  collinear <- none
  h <- NULL
  sdr <- NULL
  # Hessian 先算：log_edge() 只探測曲率小的參數（見那裡）
  if (length(at_b) == 0) h <- fit_outer_hessian(object)
  # 對數尺度的參數沒有有限界限：SD 的 MLE 是 0 時停在 log(SD) = -5 左右，梯度是 0，at_bound() 抓不到
  edge <- setdiff(log_edge(model, object$par, h = h), at_b)
  if (length(edge) > 0) h <- NULL
  at_b <- sort(c(at_b, edge))
  if (length(at_b) == 0 && all(is.finite(h))) sdr <- cov_from_hessian(h)
  cov <- if (is.null(sdr)) matrix(NA_real_, n_par, n_par) else sdr$cov.fixed
  se <- suppressWarnings(sqrt(diag(cov)))
  bad_hessian <- !is.null(h) && !all(is.finite(h))
  if (!bad_hessian && (length(at_b) > 0 || !all(is.finite(se)) || ill_conditioned(cov) || flat_scaled(h))) {
    # 邊界解（例如 LCA 某類別某題的機率是 0 或 1，logit 跑到 ±30）讓 Hessian 幾乎奇異，
    # 反矩陣整個壞掉，連其他參數的 SE 也變 NaN。找出近零特徵向量上權重大的參數，
    # 把它們當成固定在估計值，其餘參數用剩下的 Hessian 算 SE（Mplus 對邊界解的做法）
    fb <- boundary_se(model$obj, object$par, fixed_idx = at_b, h_full = h)
    se <- fb$se
    cov <- fb$cov
    boundary <- fb$boundary
    ridge <- fb$ridge
    collinear <- fb$collinear
  }
  # 估計值剛好在 max()、abs() 的折角上（max(b1, b2) 而 b1 = b2）：梯度不是 0，Hessian 看不到折角
  on_bend <- none
  if (!is.null(h) && all(is.finite(h)) && has_bend(model)) {
    g <- abs(as.numeric(model$obj$gr(object$par)))
    on_bend <- setdiff(which(g > 0.05 * sqrt(pmax(diag(h), 0))), at_b)
    se[on_bend] <- NA_real_
    cov[on_bend, ] <- NA_real_
    cov[, on_bend] <- NA_real_
  }
  dimnames(cov) <- list(labels, labels)
  list(cov = cov, se = se, on_bend = on_bend, at_bound = setdiff(at_b, edge), edge = edge, boundary = boundary, ridge = ridge,
    collinear = collinear, bad_hessian = bad_hessian, pd_hess = isTRUE(sdr$pdHess))
}

# 對數尺度的參數（log_par）跑到邊界：SD 或變異數的 MLE 是 0、精準度的 MLE 是無限大等。
# 往兩端各走 15（約 3e6 倍）而 -logLik 幾乎不變（下降，或上升不到 0.01）：估計值實際上在邊界上
# （隨機截距模式、組平均數已減掉：停在 log(tau) = -5.28，SE 3.69，之前沒有警告）
# h（外層 Hessian，可為 NULL）：只探測對角曲率 h_kk < 1 的參數。理由：探測只動 x_k、其他固定，所以看的是
# 條件曲率 h_kk。在 x_k 方向單峰時，若某一邊 15 單位外的上升 < tol，這一邊在 [0, 15] 上處處上升 < tol；
# 二次近似在 t = 0.15 仍準時，0.5 h_kk t^2 < tol = 0.01 給 h_kk < 0.89。所以 h_kk ≥ 1 的參數不可能是平的邊，
# 不必各走兩次目標函數（2PL 12 題、300 人：24 次 Laplace 目標函數 15 秒，每次 vcov() 都重算）。
# h 不可用（NULL、非有限）時照舊全部探測
log_edge <- function(model, par, step = 15, tol = 0.01, h = NULL) {
  if (isTRUE(model$bayes)) return(integer())
  idx <- which(names(model$obj$par) %in% model$layers$log_par)
  if (!is.null(h) && all(is.finite(h))) idx <- idx[diag(h)[idx] < 1]
  if (length(idx) == 0) return(integer())
  # 適應性求積的格點固定在估計值的尺度上，SD 變成 1e-9 時格點對不上，目標函數爆掉：改用 Laplace 的目標函數
  obj <- if (!is.null(model$laplace_obj)) model$laplace_obj else model$obj
  f0 <- tryCatch(as.numeric(obj$fn(par)), error = function(e) NA_real_)
  if (!is.finite(f0)) return(integer())
  flat <- vapply(idx, \(k) {
    rise <- vapply(c(-step, step), \(sg) {
      x <- par
      x[k] <- x[k] + sg
      f <- tryCatch(suppressWarnings(as.numeric(obj$fn(x))), error = function(e) Inf)
      if (is.finite(f)) f - f0 else Inf
    }, numeric(1))
    min(rise) < tol
  }, logical(1))
  invisible(obj$fn(par))
  idx[flat]
}

# 外層共變異 = Hessian 的反矩陣，和 sdreport(hessian.fixed = h)$cov.fixed 相同。
# 不呼叫 sdreport：它另外重錄帶子並算隨機效果的部分，summary 用不到（TPPCM 2400 人實測占 5 秒）
cov_from_hessian <- function(h) {
  if (any(!is.finite(h))) return(list(cov.fixed = matrix(NaN, nrow(h), ncol(h)), pdHess = FALSE))
  h <- real_matrix(h)
  ev <- tryCatch(base::eigen(h, symmetric = TRUE, only.values = TRUE)$values, error = function(e) NaN)
  cov <- tryCatch(solve(h), error = function(e) matrix(NaN, nrow(h), ncol(h)))
  list(cov.fixed = cov, pdHess = all(is.finite(ev)) && min(ev) > 0)
}

# 估計值停在有限的 lower/upper 上
at_bound <- function(par, lower, upper, tol = 1e-6) {
  lo <- is.finite(lower) & (par - lower) <= tol * pmax(1, abs(lower))
  hi <- is.finite(upper) & (upper - par) <= tol * pmax(1, abs(upper))
  lo | hi
}

# 兩種病態：
# (1) 條件數極大（> 1e7）：分離時 SE 不一定是 NaN，常是有限但巨大（例如 2e4）
# (2) 縮放成相關矩陣後最小特徵值 < 1e-3：估計值幾乎完全相關，概似沿一條山脊是平的
#     （只有 1 題時的 b 與 σ：1.5e-5；共線但可識別的迴歸 r = 0.9988：1.3e-3；大尺度共變量：0.98）。
#     門檻原本是 1e-4。斜率與潛在變項的 SD 都自由的 2PL（尺度不可識別，N = 300、J = 5）落在 1.0e-4 到 1.3e-4，
#     剛好漏掉：收斂碼 0、SE 有限、沒有警告。可識別的 2PL 是 0.09 到 0.2，所以門檻放寬到 1e-3。
#     進了這一關之後，是山脊（SE 給 NA）還是只是共線（SE 照給、提醒），由沿著那個方向實際走一步決定
ill_conditioned <- function(cov, tol = 1e-7, tol_ridge = 1e-3) {
  if (!all(is.finite(cov))) return(TRUE)
  ev <- base::eigen(cov, symmetric = TRUE, only.values = TRUE)$values
  if (min(ev) <= tol * max(ev)) return(TRUE)
  if (any(diag(cov) <= 0)) return(TRUE)
  ev_cor <- base::eigen(stats::cov2cor(cov), symmetric = TRUE, only.values = TRUE)$values
  min(ev_cor) < tol_ridge
}

# 把 Hessian 縮放成對角線是 1 之後，最小特徵值低於 tol_ridge：有一個方向幾乎是平的。
# boundary_se() 用的就是這個量。共變異矩陣的相關矩陣（ill_conditioned() 看的）有時還在門檻之上，
# 所以這裡直接看 Hessian，兩邊用同一把尺
flat_scaled <- function(h, tol_ridge = 1e-3) {
  if (is.null(h) || !all(is.finite(h)) || nrow(h) < 2L) return(FALSE)
  d <- diag(h)
  if (any(d <= 0)) return(FALSE)
  ev <- base::eigen(h / sqrt(outer(d, d)), symmetric = TRUE, only.values = TRUE)$values
  min(ev) < tol_ridge
}

# 邊界解的 SE：數值 Hessian（對梯度做差分）→ 特徵分解 → 近零方向上權重大的參數視為固定
# fixed_idx：停在 lower/upper 上的參數，不對它們微分（避免跨出界限），直接視為固定
# 先看未縮放的近零特徵值（boundary：參數跑向無限遠），再看縮放後的近零特徵值（ridge：幾乎共線）
boundary_se <- function(obj, par, fixed_idx = integer(), tol = 1e-7, tol_ridge = 1e-3, h_full = NULL) {
  n_par <- length(par)
  free <- setdiff(seq_len(n_par), fixed_idx)
  se <- rep(NA_real_, n_par)
  cov <- matrix(NA_real_, n_par, n_par)
  if (length(free) == 0) return(list(se = se, cov = cov, boundary = integer(), ridge = integer(), collinear = integer()))
  # 停在界限上的參數不微分（避免跨出界限）；h_full 是 summary 已經算好的完整 Hessian
  h <- if (!is.null(h_full)) h_full[free, free, drop = FALSE] else outer_hessian(obj, par, free)
  if (any(!is.finite(h))) return(list(se = se, cov = cov, boundary = integer(), ridge = integer(), collinear = integer()))
  flag_dirs <- function(mat, cut, keep_dir = function(vec, val) TRUE) {
    eg <- base::eigen(mat, symmetric = TRUE)
    small <- which(eg$values < cut)
    small <- small[vapply(small, \(k) keep_dir(eg$vectors[, k], eg$values[k]), logical(1))]
    if (length(small) == 0) return(integer())
    load <- rowSums(eg$vectors[, small, drop = FALSE]^2)
    out <- which(load > 0.1)
    if (length(out) == 0) out <- order(load, decreasing = TRUE)[seq_along(small)]
    out
  }
  # 未縮放的特徵值比不是尺度不變的：共變量的 SD 是 1e4 時，正常參數的曲率也只有最大值的 1e-8 倍。
  # 所以每個近零方向再沿著它實際走一步，看概似是不是照二次式上升
  runaway <- function(vec, val) {
    runaway_direction(obj, par, free, vec, val, h)
  }
  boundary <- flag_dirs(h, tol * max(abs(base::eigen(h, symmetric = TRUE, only.values = TRUE)$values)), runaway)
  invisible(obj$fn(par))
  ridge <- integer()
  collinear <- integer()
  rest <- setdiff(seq_along(free), boundary)
  if (length(rest) > 1) {
    h_rest <- h[rest, rest, drop = FALSE]
    d <- diag(h_rest)
    if (all(d > 0)) {
      scaled <- h_rest / sqrt(outer(d, d))
      # 縮放後的特徵值小，可能是概似真的平（不可識別），也可能只是共變量高度相關（未中心化的二次項，
      # r = 0.9987：特徵值 2.3e-5，和不可識別的 1.5e-5 分不開）。沿著那個方向走兩個聯合 SD，
      # -logLik 照二次式上升就是可識別的：SE 照常給，只提醒
      flat_dir <- function(vec, val) {
        dir <- numeric(length(free))
        dir[rest] <- vec / sqrt(d)
        ridge_is_flat(obj, par, free, dir, h)
      }
      ridge <- rest[flag_dirs(scaled, tol_ridge, flat_dir)]
      collinear <- setdiff(rest[flag_dirs(scaled, tol_ridge)], ridge)
    }
  }
  keep <- setdiff(seq_along(free), c(boundary, ridge))
  if (length(keep) > 0) {
    cov_keep <- tryCatch(solve(h[keep, keep, drop = FALSE]), error = function(e) NULL)
    if (!is.null(cov_keep)) {
      se[free[keep]] <- suppressWarnings(sqrt(diag(cov_keep)))
      cov[free[keep], free[keep]] <- cov_keep
    }
  }
  list(se = se, cov = cov, boundary = free[boundary], ridge = free[ridge], collinear = free[collinear])
}

# 沿方向 dir（free 參數的座標）走到二次式預測 -logLik 上升 2 的地方；實際上升不到四分之一就算平的。
# 每個參數最多移動 max(1, |x|) 的一半：不可識別時曲率只是數值雜訊，步長會大到離開彎曲的山脊。
# 移動這麼多預測的上升仍不到 0.1，就是實際上不可識別
ridge_is_flat <- function(obj, par, free, dir, h, rise = 2, min_ratio = 0.25) {
  dir <- dir / sqrt(sum(dir^2))
  val <- as.numeric(crossprod(dir, h %*% dir))
  if (!is.finite(val) || val <= 0) return(TRUE)
  step <- sqrt(2 * rise / val)
  cap <- min(0.5 * pmax(1, abs(par[free])) / pmax(abs(dir), 1e-300))
  step <- min(step, cap)
  expected <- 0.5 * val * step^2
  if (expected < 0.1) return(TRUE)
  rise <- expected
  f0 <- as.numeric(obj$fn(par))
  rise_at <- function(sg) {
    x <- par
    x[free] <- x[free] + sg * step * dir
    f <- tryCatch(suppressWarnings(as.numeric(obj$fn(x))), error = function(e) Inf)
    if (!is.finite(f)) return(Inf)
    f - f0
  }
  rises <- c(rise_at(1), rise_at(-1))
  invisible(obj$fn(par))
  min(rises) < min_ratio * rise
}

# 數值 Hessian（對梯度做中心差分），每個參數的步長跟著它自己的尺度走。
# numDeriv 對 |x| < 1.8e-5 的參數用絕對步長 1e-4，optimHess（sdreport 對有 random 的模式用它）
# 用絕對步長 1e-3；參數的 SE 遠小於這些步長時，梯度在一步之內就彎了，曲率被低估。
# 實測：GLMM 的 x 乘 1e5，beta1 = 1.45e-5，numDeriv 的 SE 少 6%，sdreport 的 SE 多 6 倍。
# 做法：從 1e-3 * max(|x|, 1) 開始，步長每次除以 10，直到相鄰兩次的曲率差不到 1%，用較小的那個步長。
# 曲率對步長不一定單調（同一例在 100、10、1 個 SE 的步長上先升後降），所以看的是「穩定了沒」。
# 一直不穩定（例如跑向無限遠、曲率幾乎是 0）就用起始步長，免得縮進梯度的數值雜訊裡。
# 起始步長已經不到條件 SE（1 / sqrt(曲率)）的 1/10 時不再縮小：中心差分的截斷誤差相對於曲率約是
# (步長 / 曲率變化的尺度)² / 6（NR 第 5.7 節）；概似接近常態時曲率在一個 SE 之內變化不大，所以誤差不到 0.2%。
# 步長遠大於 SE 時差分低估曲率、高估 SE，但高估後的 SE 通常仍比步長小很多（E44 的 GLMM：高估 6 倍），照樣會縮小。
# 這樣多數參數只要 2 次梯度，不是 4 次（有 Laplace 層時每次梯度都是一次內層最佳化：TPPCM 題目參數
# Laplace、34 個外層參數時一個 Hessian 要幾分鐘）
scaled_hessian <- function(gr, x, start = 1e-3, max_shrink = 8, rel_tol = 0.01, se_frac = 0.1) {
  n <- length(x)
  # 一個步長的中心差分：整條梯度差（Hessian 的第 k 欄）與第 k 個元素的曲率。
  # 選定步長後直接用存下的那一欄，不再多算兩次梯度（有 Laplace 時每次梯度都是一次內層最佳化）
  diff_col <- function(k, step_k) {
    e <- replace(numeric(n), k, step_k)
    xp <- x + e
    xm <- x - e
    # 分母用實際走的距離（E44）
    col <- (as.numeric(gr(xp)) - as.numeric(gr(xm))) / (xp[k] - xm[k])
    list(col = col, curv = abs(col[k]))
  }
  h <- matrix(0, n, n)
  for (k in seq_len(n)) {
    s <- start * max(abs(x[k]), 1)
    first <- diff_col(k, s)
    if (is.finite(first$curv) && first$curv > 0 && s <= se_frac / sqrt(first$curv)) {
      h[, k] <- first$col
      next
    }
    # 第一步就跨出定義域（例如 SD 是 5e-5 而步長 1e-3）：先縮小到有限為止
    tries <- 0
    while (!is.finite(first$curv) && tries < max_shrink) {
      s <- s / 10
      first <- diff_col(k, s)
      tries <- tries + 1
    }
    prev <- first
    chosen <- first
    for (i in seq_len(max_shrink)) {
      nxt <- diff_col(k, s / 10)
      if (!is.finite(prev$curv) || !is.finite(nxt$curv)) break
      s <- s / 10
      if (abs(nxt$curv - prev$curv) <= rel_tol * max(nxt$curv, prev$curv)) {
        chosen <- nxt
        break
      }
      prev <- nxt
    }
    h[, k] <- chosen$col
  }
  h <- real_matrix(h)
  (h + t(h)) / 2
}

# AD 的精確外層 Hessian；做不到時回傳 NULL。
# 沒有 random，或 random 全部用 sr 積分時（TMB 把 SR 錄成一般的帶子），obj$he() 可用。
# 有 Laplace 時 TMB 不提供（Laplace 近似的 Hessian 要用到聯合目標的三、四階導數），會報錯
# sr 單位 3 維以上時不用：TMB 對 SR 積分錄的梯度磁帶（obj$he() 要先建它）隨格點爆增。2026-12-06 實測
# （每人 d 個相關 theta 的二元因素模式）：d = 2 時梯度磁帶是目標函數磁帶的 2.2 倍；d = 3 時 3 人就是 54 倍
# （1,560 萬個運算），30 人在 16 GB 上限下 bad_alloc，200 人時程序被系統終止。改用梯度的差分（scaled_hessian()）
# 有 Laplace 層（obj$jaba_laplace）時也不呼叫：一定失敗，而且失敗前會先做一大段工作、留下
# 「restarting interrupted promise evaluation」的警告（TPPCM 題目參數 Laplace、500 人 10 題：SE 49–55 秒）
ad_hessian <- function(obj, par) {
  # 很密的固定格點（peaks.R）也不呼叫：二階導數的磁帶隨點數成長（4800 筆 × 2404 點超過 3.5 GB）
  if (isTRUE(obj$jaba_sr_dim >= 3) || isTRUE(obj$jaba_laplace) || isTRUE(obj$jaba_grid_evals > 1e6)) return(NULL)
  h <- tryCatch(obj$he(par), error = function(e) NULL)
  if (is.null(h) || !all(is.finite(h))) return(NULL)
  h <- real_matrix(h)
  if (!all(is.finite(h))) return(NULL)
  (h + t(h)) / 2
}

# 配適結果的外層 Hessian（全部參數）。求積點數的檢查（adaptive_ml()）已經在估計值、用同一個目標函數算過
# 全部參數的 Hessian 時直接重用（fit$outer_hess）：有 Laplace 層時每次梯度都是一次內層最佳化，
# 差分的 Hessian 很貴（TPPCM 題目參數 Laplace、500 人 10 題、34 個外層參數：一次約 40 秒，壓縮的 Hessian
# 磁帶上約 10 分鐘）
fit_outer_hessian <- function(object) {
  oh <- object$outer_hess
  n_par <- length(object$par)
  reuse <- !is.null(oh) && identical(oh$par, object$par) && identical(oh$obj_env, object$model$obj$env) &&
    length(oh$free) == n_par
  if (reuse) return(oh$h)
  outer_hessian(object$model$obj, object$par)
}

# 外層參數的 Hessian（只取 free 這些參數）：能用 AD 就用 AD，否則對 AD 梯度做 scaled_hessian。
# summary()、boundary_se() 與 AGHQ（outer_ff）都經過這裡或 ad_hessian()
outer_hessian <- function(obj, par, free = seq_along(par)) {
  h <- ad_hessian(obj, par)
  if (!is.null(h)) return(h[free, free, drop = FALSE])
  gr_free <- function(x) {
    full <- par
    full[free] <- x
    as.numeric(obj$gr(full))[free]
  }
  h <- scaled_hessian(gr_free, par[free])
  invisible(obj$fn(par))
  h
}

# 沿近零特徵方向 vec（曲率 val）往兩邊各走一步，判斷是不是「跑向無限遠」：
# - 只沿構成這個方向的分量走（載荷平方 > 0.01），其他分量歸零後重算曲率。極小特徵值的特徵向量
#   在一般參數上有 1e-6 量級的數值雜訊，乘上很大的步長，光是這些雜訊就會讓概似兩邊都上升
#   （LCA 壓力測試第 1 組：lp = -30、SE 1.8e6 因此被漏掉）；
# - 步長取二次近似預期上升 2 的距離（2 / sqrt(val)），但任何一個參數最多移動 10 個條件 SD；
# - 二次式的方向兩邊都會上升到預期的一定比例：不算邊界（只是尺度差很大）；
# - 跑向無限遠的方向有一邊是平的（概似趨近漸近線）：算邊界；
# - 曲率 ≤ 0，或步長被限制得太短、預期上升 < 0.1 而判斷不了：照舊算邊界
# 步長和比例都以概似單位與條件 SD 表示，所以和參數的尺度無關
runaway_direction <- function(obj, par, free, vec, val, h, rise = 2, max_sd = 10, min_ratio = 0.25) {
  vec <- vec * (vec^2 > 0.01)
  vec <- vec / sqrt(sum(vec^2))
  val <- as.numeric(crossprod(vec, h %*% vec))
  if (!is.finite(val) || val <= 0) return(TRUE)
  step <- rise / sqrt(val)
  sd_move <- abs(vec) * sqrt(pmax(diag(h), 0))
  if (max(sd_move) > 0) step <- min(step, max_sd / max(sd_move))
  expected <- 0.5 * val * step^2
  if (expected < 0.1) return(TRUE)
  f0 <- as.numeric(obj$fn(par))
  rise_at <- function(sign) {
    x <- par
    x[free] <- x[free] + sign * step * vec
    f <- tryCatch(as.numeric(obj$fn(x)), error = function(e) Inf)
    if (!is.finite(f)) return(Inf)
    f - f0
  }
  rises <- c(rise_at(1), rise_at(-1))
  min(rises) < min_ratio * expected
}

# sr 格點相對於估計出的先驗 SD 太粗：中點求和失準，可能造出假的極值
# （GLMM 的 σ 真值為 0、u 直接放 sr、格點 0.2：jaba_ml 停在 σ = 0.113，收斂碼 0，梯度 1e-5）
# 只檢查 dnorm 先驗；SD 用估計值代入 IR 算
# 回傳先驗在格點外的最大機率（非 dnorm 先驗時是 NA）與兩類警告訊息；警告由 report_sr_resolution() 發出
check_sr_resolution <- function(model, par, n_probe = 50, tol_outside = 1e-4) {
  sr <- model$layers$sr
  if (length(sr) == 0 || !is.null(model$input$integrate) || isTRUE(model$skip_grid_check)) return(NULL)
  ir <- model$ir
  vals <- jaba_values(structure(list(model = model, par = par), class = "jaba_fit"))
  values <- utils::modifyList(ir$values, vals)
  # 只抽查一部分 sr 節點，所以只重算它們上游的決定性列（大型模式全部重算很慢：
  # TPPCM 2400 人用 nimble 的 calculate 實測占 jaba_ml 時間的 98%）
  probe <- lapply(setNames(sr, sr), \(v) {
    rows <- ir_var_rows(ir, v)
    rows[round(seq(1, length(rows), length.out = min(n_probe, length(rows))))]
  })
  up <- ir_ancestors(ir, unique(unlist(probe)))
  values <- ir_calculate(ir, up[!ir$row_stoch[up]], values)
  sr_grid <- model$input$sr_grid
  msgs <- character()
  msgs_range <- character()
  max_outside <- 0
  for (v in sr) {
    grid <- sr_grid_of(model$input$sr_grid, v)
    if (is.null(grid) || length(grid) < 2) next
    step <- min(diff(sort(grid)))
    rows <- probe[[v]]
    is_norm <- ir_row_dist(ir, rows) %in% "dnorm"
    # 不是 dnorm 的先驗：範圍外的機率算不出來
    if (!all(is_norm)) max_outside <- NA_real_
    rows <- unique(rows[is_norm])
    if (length(rows) == 0) next
    sds <- vapply(rows, \(g) ir_row_param(ir, g, "sd", values), numeric(1))
    means <- vapply(rows, \(g) ir_row_param(ir, g, "mean", values), numeric(1))
    # 先驗平均依賴其他潛在變數（例如 AR(1) 的 rho * v[t - 1]）：在這裡是 NA，算不出來
    if (!all(is.finite(c(sds, means)))) {
      max_outside <- NA_real_
      next
    }
    if (min(sds) < step) {
      msgs <- c(msgs, sprintf("`%s` (prior SD at the estimate %.3g, grid step %.3g)", v, min(sds), step))
    }
    # 先驗在格點範圍外的機率：SR 只在 [min(grid), max(grid)] 上加總，範圍外的部分直接丟掉
    outside <- stats::pnorm(min(grid), means, sds) + stats::pnorm(max(grid), means, sds, lower.tail = FALSE)
    max_outside <- max(max_outside, outside)
    if (max(outside) > tol_outside) {
      worst <- which.max(outside)
      msgs_range <- c(msgs_range, sprintf("`%s` (prior mean %.3g and SD %.3g at the estimate put %.2g of the mass outside [%g, %g])",
        v, means[worst], sds[worst], outside[worst], min(grid), max(grid)))
    }
  }
  list(max_outside = max_outside, msgs = msgs, msgs_range = msgs_range)
}

report_sr_resolution <- function(res, check_range = TRUE) {
  if (is.null(res)) return(invisible(NULL))
  if (length(res$msgs) > 0) {
    warning(paste0("jaba_ml: the grid is coarse relative to the prior SD of ", paste(res$msgs, collapse = ", "),
      ". The grid sum is then inaccurate and can create a spurious optimum. Write the effect non-centered ",
      "(z ~ normal(0, 1) |> grid() and u <- sigma * z), use a finer grid, |> grid(nodes = ), or |> quadrature()."), call. = FALSE)
  }
  if (check_range && length(res$msgs_range) > 0) {
    warning(paste0("jaba_ml: the grid range is too narrow for ", paste(res$msgs_range, collapse = ", "),
      ". The grid sum drops that mass, which biases the likelihood and pulls the SD estimate down. Write the effect ",
      "non-centered (z ~ normal(0, 1) |> grid() and u <- mu + sigma * z), give a wider grid, |> grid(nodes = ), or use ",
      "|> quadrature()."), call. = FALSE)
  }
  invisible(NULL)
}

#' Posterior class probabilities of a marginalized index node
#'
#' Evaluated at the estimate of a `jaba_fit`, or at the mode used by a
#' `jaba_bayes` (a plug-in value, not averaged over the outer posterior).
#'
#' @param fit A `jaba_fit` or `jaba_bayes` whose model used `enumerate()`.
#' @return An N x K matrix. For K binary attributes (`alpha[i, k] ~ dbern()`)
#'   it is N x 2^K, with columns in `expand.grid(rep(list(0:1), K))` order
#'   (the first attribute changes fastest). With several `enumerate()`
#'   variables the columns are all the combinations of their classes, named
#'   like `z1=1,z2=2`, and the first variable changes fastest.
#' @export
post_class <- function(fit) {
  if (!inherits(fit, c("jaba_fit", "jaba_bayes"))) {
    stop(sprintf("post_class: needs a fit from jaba_ml(), jaba_elgm() or jaba_mcmc(), not a %s", class(fit)[1]),
      call. = FALSE)
  }
  if (length(fit$model$layers$marginalize) == 0) stop("post_class: the model has no marginalized node")
  par <- if (inherits(fit, "jaba_bayes")) fit[["mode"]] else fit$par
  if (is.null(par)) stop("post_class: no mode stored in this object (jaba_stan results are not supported)")
  obj <- fit$model$obj
  obj$fn(par)
  pc <- obj$report(eng_last_par(obj))$post_class
  if (anyNA(pc) && length(fit$model$layers$sr) > 0) {
    stop("post_class: the classes depend on a quadrature() variable (", paste(fit$model$layers$sr, collapse = ", "),
      "); their posterior needs a sum over the grid, which is not implemented yet", call. = FALSE)
  }
  if (length(fit$model$layers$marginalize) > 1) colnames(pc) <- joint_class_names(fit$model$ir$layer$mz_list)
  pc
}

#' Generated RTMB objective
#'
#' @param model A `jaba_model` or `jaba_fit`.
#' @return The code lines, invisibly; they are printed.
#' @export
jaba_code <- function(model) {
  if (inherits(model, "jaba_fit")) model <- model$model
  cat(model$code_text, sep = "\n")
  invisible(model$code_text)
}

#' @export
print.jaba_model <- function(x, ...) {
  cat("jaba model (", x$source$type, " source; objective: ",
    if (isTRUE(x$bayes)) "-log posterior" else "-log likelihood", ")\n", sep = "")
  describe_layers(x)
  if (!is.na(x$size[["nodes"]])) {
    cat(sprintf("  nodes %d; vectorized lines %d; row loops %d\n", x$size[["nodes"]], x$size[["vectorized"]],
      x$size[["row_loops"]]))
  }
  cat(sprintf("  seconds: parse %.2f, generate %.2f, tape %.2f\n", x$timing[["parse"]], x$timing[["generate"]],
    x$timing[["tape"]]))
  cat(sprintf("  outer parameters %d\n", length(x$obj$par)))
  cat("  not fitted yet: pass it to jaba_ml(), jaba_elgm() or jaba_mcmc()\n")
  invisible(x)
}

#' @export
print.jaba_fit <- function(x, ...) {
  label <- if (isTRUE(x$model$bayes)) "jaba posterior mode (MAP): -log post" else
    if (!is.null(x$weights)) "jaba weighted ML fit: -log pseudo-likelihood" else "jaba ML fit: -logLik"
  cat(sprintf("%s %.6f, convergence %d, max |gradient| %.2g, %.2f s\n", label, x$nll, x$convergence,
    x$max_grad, x$sec_fit))
  describe_layers(x$model)
  if (identical(x$laplace_engine, "louis")) {
    li <- x$model$obj$jaba_louis
    cat(sprintf(paste0("  Laplace layer: structured (Louis Hessian, adjoint gradient), %d blocks of up to %d ",
      "elements; control = list(laplace_engine = \"tmb\") uses TMB\n"), li$n_block, li$block_size))
  }
  if (!is.null(x$opt$kink_iterations) && x$convergence == 0) {
    cat("  note: the likelihood has kinks (Laplace or asymmetric Laplace), so the gradient is not 0 at the optimum;\n",
      "  no nearby point has a lower objective\n", sep = "")
  } else if (is.finite(x$max_grad) && x$max_grad > 1e-3) {
    cat("  note: the gradient is not near 0, so this may not be the maximum. Common causes: a probability\n",
      "  estimated at 0 or 1, or a parameter running off to infinity. Check summary() and jaba_values().\n", sep = "")
  }
  if (!is.null(x$opt$message_nlminb)) {
    cat(sprintf(paste0("  note: nlminb stopped with \"%s\", but the estimate is %.2g joint SEs from the optimum ",
      "(Newton decrement%s), so it is accepted\n"), x$opt$message_nlminb, x$opt$newton_decrement,
      if (isTRUE(x$opt$newton_steps > 0)) sprintf(", after %d Newton steps", x$opt$newton_steps) else ""))
  }
  if (x$convergence != 0) {
    msg <- x$opt$message
    if (!is.null(msg) && grepl("limit", msg)) {
      cat(sprintf("  note: the optimizer stopped: %s; give control = list(iter.max = , eval.max = ) larger values\n",
        msg))
    } else {
      cat(sprintf("  note: the optimizer did not report convergence%s; try other `inits`\n",
        if (is.null(msg)) "" else paste0(" (", msg, ")")))
    }
  }
  if (!isTRUE(x$model$bayes)) {
    ab <- which(at_bound(x$par, x$model$lower, x$model$upper))
    if (length(ab) > 0) {
      cat(paste0("  note: ", bound_notes(x, ab, integer()), "\n"), sep = "")
      cat("  (under ML the range of a prior is a constraint on the estimate; widen the prior or give `lower`/`upper`\n",
        "  if it is not meant as one)\n", sep = "")
    }
  }
  cat("  summary() for estimates, standard errors and the identification checks (bounds, ridges)\n")
  invisible(x)
}

# 停在界限上的參數：哪一端、值、界限從哪個先驗來
bound_notes <- function(fit, at_b, edge) {
  model <- fit$model
  labels <- outer_labels(model)
  nm <- names(model$obj$par)
  par <- as.numeric(fit$par)
  ir <- model$ir
  prior_text <- function(k) {
    if (is.null(ir)) return("")
    node <- sub("^(log|logit)\\((.*)\\)$", "\\2", labels[k])
    txt <- tryCatch({
      pe <- ir_parse_elem(ir, node)
      g <- ir$def[[pe$var]][pe$elem]
      cd <- ir$decls[[ir$row_decl[g]]]$code
      rhs <- cd[[3]]
      # 標準化加上的內部引數（lower_、upper_）不顯示
      if (is.call(rhs) && !is.null(names(rhs))) {
        keep <- !(names(rhs) %in% c("lower_", "upper_") | startsWith(names(rhs) %||% character(), "."))
        rhs <- rhs[keep]
      }
      cd[[3]] <- rhs
      paste(deparse(cd), collapse = " ")
    }, error = function(e) "")
    if (nzchar(txt)) sprintf(" (prior `%s`)", gsub("\\s+", " ", txt)) else ""
  }
  out <- vapply(at_b, \(k) {
    lo_side <- is.finite(model$lower[k]) && abs(par[k] - model$lower[k]) <= abs(model$upper[k] - par[k])
    side <- if (lo_side) "lower" else "upper"
    bound <- if (lo_side) model$lower[k] else model$upper[k]
    sprintf("%s = %s is at its %s bound %s%s", labels[k], format(signif(par[k], 4)), side,
      format(signif(bound, 4)), prior_text(k))
  }, character(1))
  edge_txt <- vapply(edge, \(k) {
    sprintf(paste0("%s = %s is at the edge of its range: moving it by 15 either way changes -logLik by less than ",
      "0.01 (for a standard deviation or variance: an estimate of 0)"), labels[k], format(signif(par[k], 4)))
  }, character(1))
  c(out, edge_txt)
}

# BUGS/JAGS 模式文字（或檔案路徑）→ { ... } 語法樹
# - 去掉 # 註解與外層的 model；
# - JAGS 的截斷 x ~ ddist(...) T(a, b)（WinBUGS 的 I(a, b) 同義）改成 x ~ T(ddist(...), a, b)
bugs_text_to_code <- function(text) {
  if (length(text) == 1 && !grepl("[{\n]", text) && file.exists(text)) text <- readLines(text, warn = FALSE)
  lines <- unlist(strsplit(paste(text, collapse = "\n"), "\n", fixed = TRUE))
  lines <- sub("#.*$", "", lines)
  txt <- paste(lines, collapse = "\n")
  txt <- sub("^\\s*model\\s*(?=\\{)", "", txt, perl = TRUE)
  # 分配呼叫允許巢狀括號（例如 dnorm(0, 1 / pow(s, 2))）
  pat <- "(d[A-Za-z_.0-9]*(\\((?:[^()]++|(?2))*\\)))\\s*[TI]\\(([^,()]*),([^()]*)\\)"
  txt <- gsub(pat, "T(\\1, \\3, \\4)", txt, perl = TRUE)
  parsed <- tryCatch(parse(text = txt), error = function(e) {
    stop("jaba.rtmb: could not parse the BUGS model text: ", conditionMessage(e), call. = FALSE)
  })
  if (length(parsed) != 1 || !is.call(parsed[[1]]) || !identical(parsed[[1]][[1]], as.name("{"))) {
    stop("jaba.rtmb: the BUGS model text must be one block `model { ... }`", call. = FALSE)
  }
  parsed[[1]]
}

# Hessian 變成複數矩陣時（kp08、d07 的 summary 實測：base::eigen 改用複數的 zheev 而失敗；
# 來源未查明，可能是 RTMB 的 AD 值以複數編碼外洩）。虛部全為 0 時取實部，否則當作算不出來
real_matrix <- function(h) {
  d <- dim(h)
  if (is.complex(h)) {
    # 虛部不是 0：不是數值，是錄帶中的編碼，不能當 Hessian 用
    if (any(Im(h) != 0)) return(matrix(NaN, d[1], d[2]))
    h <- Re(h)
  }
  matrix(as.numeric(h), d[1], d[2])
}
