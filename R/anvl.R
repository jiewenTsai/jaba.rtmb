# 選配的 anvl 後端（control = list(backend = "anvl")）：結構化 Laplace 層（R/louis.R）的核心改由 anvl
# （R → XLA 的 JIT，github.com/r-xla/anvl）計算。anvl 不在 Imports，jaba 載入時不載入它；
# 使用者要用時先跑 jaba_install_anvl()。預設仍是 RTMB。
#
# 只換核心：J 與它對 ψ 的梯度、節點的後驗權重 π（eval_x）、Louis Hessian（hess_xl）、外層梯度（gr，含三階項）。
# 內層 Newton、阻尼、停滯判斷、predict_psi、換中心（set_centre、moment_centre）都留在 R/louis.R。
# o（區塊的先驗、外層參數的先驗）的 Hessian 仍由 RTMB 的小磁帶給（predict_psi 要 J_xψ 的外層列）。
#
# 轉譯：讀 model$make_unit_f() 的 `.llu <- .llu + as.vector(.U %*% DENS)` 各行，DENS 裡每個下標都換成固定位置：
#   log_a[cbind(i, j)] -> .psi_get(3L)   （Laplace 變數，被微分的列函數的引數）
#   theta[person[r]]   -> .node_get(2L)  （θ 的節點值 [n_t, n]，隨中心改變）
#   mu_b[j]            -> .phi_get(1L)   （外層變數的取值）
# 索引只用到資料，準備時在 R 裡算一次。位置一律由 idx 反查：陣列元素 idx[j] 是 pars 的第 j 個元素，
# 和 louis_obj() 的 unpack()、u_mat 的列、ψ 的位置相同。
# anvl 缺的規則（2026-12-07）：dot_general、max、lu 沒有前向規則，所以逐列的部分（前向微分）只用逐元素運算
# 與加總，類別的 log-sum-exp 減平均（和 jaba 的 lse_cols 相同），log det 用 Cholesky。
# 原型與核對：lab-log E72（A1），E74（接進套件）。

.anvl_known_densities <- c(
  "dnorm", "dbern_logit", "dbin_logit", "dbern_cloglog", "dbern_3pl",
  "dpois", "dpois_log", "dnegbin", "dnegbin_log",
  "dzipois", "dzipois_logit", "dzinb",
  "dordlogit_cols", "dtppcm_cols", "dpcm_cols", "dcatlogit_cols",
  "dgamma", "dinvgamma", "dbeta", "dlnorm", "dexp",
  "dlogis", "dt", "dunif", "dpc_sd", "dpc_prec", "dflat", "dhalfflat",
  "dmnorm", "ddirch"
)

.anvl_known_transforms <- c("identity", "log", "logit", "simplex", "pd")

# 支援範圍：錯誤訊息列出
anvl_coverage <- paste0(
  "control = list(backend = \"anvl\") covers the structured Laplace layer (laplace_engine = \"louis\") ",
  "and bipartite Schur-complement pure Laplace models (e.g. crossed random effects) ",
  "of jaba_ml() and of the frozen grid in jaba_elgm()/jaba_mcmc(), for models with: at most one quadrature (`sr`) ",
  "variable, no `marginalize`, all jaba.ir transforms (identity/log/logit/simplex/pd), outer parameters outside the Laplace blocks, ",
  "and 30 densities including normal, bernoulli(logit/cloglog/3pl), binomial(logit), poisson(log), negbin(log), ",
  "zipois(logit), zinb, ordered_logit (GRM), partial_credit (dpcm_cols, dtppcm_cols), categorical_logit (dcatlogit_cols), ",
  "gamma, invgamma, beta, lognormal, exponential, logistic, student_t, uniform, pc_sd, pc_prec, flat, half_flat, dmnorm and ddirch. ",
  "control$laplace_is works too (that part is computed by RTMB). Not covered: options(jaba.rtmb.louis_shared)")

anvl_stop <- function(why) {
  stop("jaba.rtmb: backend = \"anvl\" cannot be used here: ", why, ".\n", anvl_coverage, call. = FALSE)
}

#' Install the optional anvl backend
#'
#' jaba computes the structured Laplace layer with RTMB by default.
#' `control = list(backend = "anvl")` in [jaba_ml()] computes its core
#' (the Louis Hessian and the adjoint gradient) with anvl, which compiles it
#' with XLA. anvl is not needed otherwise and is never loaded with jaba.
#' This function installs pjrt, stablehlo and anvl from GitHub (r-xla) and
#' downloads the PJRT CPU plugin.
#'
#' pjrt is built from source. It needs a C++20 compiler and the protobuf
#' library with its headers and `protoc` (on Debian or Ubuntu the packages
#' `libprotobuf-dev` and `protobuf-compiler`). The PJRT plugin is downloaded
#' to `tools::R_user_dir("pjrt", "cache")`.
#'
#' @param lib Library to install into.
#' @param ref Git branches (or tags) of `pjrt`, `stablehlo` and `anvl`.
#' @param plugin Download the PJRT CPU plugin as well.
#' @return The installed versions, invisibly.
#' @examples
#' \dontrun{
#' jaba_install_anvl()
#' fit <- jaba_ml(model, control = list(backend = "anvl"))
#' }
#' @export
jaba_install_anvl <- function(lib = .libPaths()[1], ref = c(pjrt = "develop", stablehlo = "develop", anvl = "main"),
                              plugin = TRUE) {
  pkgs <- c("pjrt", "stablehlo", "anvl")
  ref <- ref[pkgs]
  if (anyNA(ref)) stop("jaba_install_anvl: `ref` needs entries for pjrt, stablehlo and anvl", call. = FALSE)
  if (!nzchar(Sys.which("protoc"))) {
    warning("jaba_install_anvl: `protoc` was not found; pjrt needs the protobuf library and compiler ",
      "(Debian/Ubuntu: libprotobuf-dev protobuf-compiler)", call. = FALSE)
  }
  tmp <- tempfile("jaba_anvl_")
  dir.create(tmp)
  on.exit(unlink(tmp, recursive = TRUE), add = TRUE)
  src <- character()
  for (p in pkgs) {
    url <- sprintf("https://codeload.github.com/r-xla/%s/tar.gz/refs/heads/%s", p, ref[[p]])
    tgz <- file.path(tmp, paste0(p, ".tar.gz"))
    utils::download.file(url, tgz, mode = "wb", quiet = TRUE)
    out <- file.path(tmp, p)
    utils::untar(tgz, exdir = out)
    src[[p]] <- list.dirs(out, recursive = FALSE)[1]
  }
  # CRAN 上的相依套件先裝（三個 r-xla 套件互相依賴，最後依序從原始碼裝）
  deps <- unique(unlist(lapply(src, \(d) {
    dcf <- read.dcf(file.path(d, "DESCRIPTION"), fields = c("Depends", "Imports", "LinkingTo"))
    x <- unlist(strsplit(paste(dcf[!is.na(dcf)], collapse = ","), ","))
    trimws(sub("\\(.*", "", x))
  })))
  base_pkgs <- rownames(utils::installed.packages(priority = "base"))
  deps <- setdiff(deps[nzchar(deps)], c("R", pkgs, base_pkgs))
  missing <- deps[!vapply(deps, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing) > 0) utils::install.packages(missing, lib = lib)
  for (p in pkgs) utils::install.packages(src[[p]], lib = lib, repos = NULL, type = "source")
  if (plugin) getExportedValue("pjrt", "install_pjrt")()
  ver <- vapply(pkgs, \(p) as.character(utils::packageVersion(p, lib.loc = lib)), character(1))
  invisible(ver)
}

# anvl 能不能用：套件裝了、PJRT 外掛下載了
anvl_available <- function() {
  if (!requireNamespace("anvl", quietly = TRUE)) return(list(ok = FALSE, why = "the package anvl is not installed"))
  if (!isTRUE(getExportedValue("pjrt", "plugins_downloaded")("cpu"))) {
    return(list(ok = FALSE, why = "the PJRT CPU plugin has not been downloaded"))
  }
  list(ok = TRUE, why = "")
}

anvl_require <- function() {
  av <- anvl_available()
  if (!av$ok) stop("jaba.rtmb: control = list(backend = \"anvl\") needs anvl: ", av$why, ". Run jaba_install_anvl() ",
    "once (see ?jaba_install_anvl), or use the default backend = \"rtmb\"", call. = FALSE)
  invisible(TRUE)
}

# control$backend 用在支援範圍以外的地方時停下（jaba_ml() 與 freeze_adaptive() 的入口）
anvl_check_model <- function(model, control) {
  if (!identical(control$backend, "anvl")) return(invisible(FALSE))
  # adaptive_ml() 每一輪交給 jaba_ml() 的模式已經帶著 louis 物件（sr_adaptive 拿掉了）
  if (is_louis(model$obj)) return(invisible(TRUE))
  if (identical(control$laplace_engine, "tmb")) anvl_stop("laplace_engine = \"tmb\" was asked for")
  if (!is.null(model$sr_adaptive) && length(model$layers$random) > 0L) {
    anvl_require()
    return(invisible(TRUE))
  }
  # 純 Laplace 模式（無 sr、無 marginalize）：由二部圖 Schur 補數 anvl 引擎處理
  if (is.null(model$sr_adaptive) && length(model$layers$sr) == 0L &&
      length(model$layers$marginalize) == 0L && length(model$layers$random) > 0L) {
    anvl_require()
    return(invisible(TRUE))
  }
  anvl_stop("the model has no supported Laplace layer (needs `laplace()` + `quadrature()`, or pure bipartite `laplace()`)")
}

.anvl_device <- new.env(parent = emptyenv())
.anvl_device$cur <- "cpu"

anvl_cur_device <- function() .anvl_device$cur %||% "cpu"

with_anvl_device <- function(device, expr) {
  dev <- if (is.null(device)) "cpu" else match.arg(device, c("cpu", "cuda"))
  if (identical(dev, "cuda") && !nzchar(Sys.getenv("XLA_PYTHON_CLIENT_PREALLOCATE"))) {
    Sys.setenv(XLA_PYTHON_CLIENT_PREALLOCATE = "false")
  }
  old <- .anvl_device$cur
  .anvl_device$cur <- dev
  on.exit(.anvl_device$cur <- old, add = TRUE)
  force(expr)
}

anvl_f64 <- function(x) anvl::nv_array(x, dtype = "f64", device = anvl_cur_device())
anvl_i32 <- function(x) anvl::nv_array(as.integer(x), dtype = "i32", device = anvl_cur_device())
anvl_s64 <- function(x) anvl::nv_scalar(x, dtype = "f64", device = anvl_cur_device())
anvl_dt <- function(expr) anvl::with_default_dtypes(c(float = "f64"), expr)

# 共用值空間變換（identity / log / logit / simplex / pd），對齊 jaba.ir/R/transform.R
.anvl_apply_tr <- function(th, spec, dm = NULL) {
  kind <- spec$kind %||% "identity"
  switch(kind,
    identity = th,
    log = exp(th),
    logit = 1 / (1 + exp(-th)),
    simplex = {
      blocks <- spec$info$blocks
      n_tot <- if (!is.null(dm)) prod(dm) else sum(vapply(blocks, length, integer(1)))
      out <- anvl::nv_fill(0, n_tot)
      off <- 0L
      for (pos in blocks) {
        n_th <- length(pos) - 1L
        sub_th <- anvl::nv_subset(th, anvl_i32(off + seq_len(n_th)))
        e <- anvl::nv_concatenate(exp(sub_th), anvl_f64(1))
        s <- e / anvl::nv_sum(e)
        out <- anvl::nv_subset_assign(out, anvl_i32(pos), value = s)
        off <- off + n_th
      }
      if (!is.null(dm) && length(dm) > 1L) anvl::nv_reshape(out, dm) else out
    },
    pd = {
      blocks <- spec$info$blocks
      n_tot <- if (!is.null(dm)) prod(dm) else sum(vapply(blocks, \(bi) length(bi$pos), integer(1)))
      out <- anvl::nv_fill(0, n_tot)
      off <- 0L
      for (bi in blocks) {
        n_th <- length(bi$lt)
        lt <- anvl::nv_subset(th, anvl_i32(off + seq_len(n_th)))
        dg_i32 <- anvl_i32(bi$dg)
        lt_val <- anvl::nv_subset_assign(lt, dg_i32, value = exp(anvl::nv_subset(lt, dg_i32)))
        low_flat <- anvl::nv_subset_assign(anvl::nv_fill(0, bi$p * bi$p), anvl_i32(bi$lt), value = lt_val)
        low <- anvl::nv_reshape(low_flat, c(bi$p, bi$p))
        mat <- anvl::nv_matmul(low, anvl::nv_transpose(low))
        out <- anvl::nv_subset_assign(out, anvl_i32(bi$pos), value = anvl::nv_reshape(mat, bi$p * bi$p))
        off <- off + n_th
      }
      if (!is.null(dm) && length(dm) > 1L) anvl::nv_reshape(out, dm) else out
    }
  )
}

.anvl_tr_jac <- function(th, spec) {
  kind <- spec$kind %||% "identity"
  switch(kind,
    identity = NULL,
    log = anvl::nv_sum(th),
    logit = {
      zm <- anvl::nv_ifelse(th > 0, -th, th)
      anvl::nv_sum(zm - 2 * log1p(exp(zm)))
    },
    simplex = {
      blocks <- spec$info$blocks
      terms <- vector("list", length(blocks))
      off <- 0L
      for (i in seq_along(blocks)) {
        n_th <- length(blocks[[i]]) - 1L
        sub_th <- anvl::nv_subset(th, anvl_i32(off + seq_len(n_th)))
        e <- anvl::nv_concatenate(exp(sub_th), anvl_f64(1))
        s <- e / anvl::nv_sum(e)
        terms[[i]] <- anvl::nv_sum(log(s))
        off <- off + n_th
      }
      Reduce(`+`, terms)
    },
    pd = {
      blocks <- spec$info$blocks
      terms <- vector("list", length(blocks))
      off <- 0L
      for (i in seq_along(blocks)) {
        bi <- blocks[[i]]
        n_th <- length(bi$lt)
        lt <- anvl::nv_subset(th, anvl_i32(off + seq_len(n_th)))
        log_diag <- anvl::nv_subset(lt, anvl_i32(bi$dg))
        w <- anvl_f64(bi$p - seq_len(bi$p) + 2)
        terms[[i]] <- anvl_s64(bi$p * log(2)) + anvl::nv_sum(w * log_diag)
        off <- off + n_th
      }
      Reduce(`+`, terms)
    }
  )
}

.anvl_eval_fixed <- function(ph, prep) {
  lapply(stats::setNames(prep$fixed, prep$fixed), \(nm) {
    .anvl_apply_tr(ph[[nm]], prep$fixed_tr_info[[nm]], prep$fixed_dim[[nm]])
  })
}

.anvl_jac_ph <- function(ph, prep) {
  if (!prep$bayes) return(anvl_s64(0))
  terms <- lapply(prep$fixed, \(nm) .anvl_tr_jac(ph[[nm]], prep$fixed_tr_info[[nm]]))
  terms <- Filter(Negate(is.null), terms)
  if (length(terms) == 0L) anvl_s64(0) else Reduce(`+`, terms)
}

# ---- 轉譯（純 R）：model 與 louis_plan() 的結果 → 每一行的密度式、取值位置 ----
anvl_prepare <- function(model, plan) {
  lay <- model$layers
  ir <- model$ir
  if (length(lay$sr) != 1) anvl_stop(sprintf("the model has %d quadrature variables (one is covered)", length(lay$sr)))
  if (length(lay$marginalize) > 0) anvl_stop("the model marginalizes a discrete variable")
  tr <- ir$layer$transform
  kinds <- vapply(tr, \(x) x$kind, character(1))
  bad_tr <- !kinds %in% .anvl_known_transforms
  if (any(bad_tr)) {
    anvl_stop(paste0("the transforms ", paste(unique(kinds[bad_tr]), collapse = ", "), " are used (",
      paste(names(kinds)[bad_tr], collapse = ", "), ")"))
  }
  ul <- sr_unit_info(model)$ul
  n_unit <- ul$n_unit
  fu <- model$make_unit_f(ul$unit_gid, n_unit)
  ue <- environment(fu)
  stmts <- as.list(body(fu))[-1]
  is_llu <- vapply(stmts, \(s) is.call(s) && identical(s[[1]], as.name("<-")) &&
    identical(s[[2]], as.name(".llu")) && is.call(s[[3]]) && length(s[[3]]) == 3, logical(1))
  other_txt <- vapply(stmts[!is_llu], \(s) paste(deparse(s, width.cutoff = 500), collapse = " "), character(1))
  skip <- grepl(paste0("^(\\.ll|\\.jac|\\.llu) <- (0|numeric)|RTMB::AD\\(\\.init|^\\.tr <- \\.tr_|<- \\.tr\\$x$|",
    "\\.jac \\+ \\.tr\\$jac|^\\.llu\\[.*\\] <- \\.llu\\[.*\\] \\+ \\.jac$|\\.put_random|^\\.llu$|RTMB::OBS\\("), other_txt)
  if (any(!skip)) anvl_stop(paste0("the generated code has statements the translator does not read: ",
    paste(other_txt[!skip], collapse = "; ")))
  rnd <- plan$rnd
  sr <- lay$sr
  fixed <- setdiff(plan$nm_other, rnd)
  idx <- model$idx
  dims_of <- function(v) {
    val <- ir$values[[v]]
    if (is.null(dim(val))) length(val) else dim(val)
  }
  # 陣列元素 → pars 位置（idx 反查）
  pars_pos <- function(v) {
    p <- rep(NA_integer_, prod(dims_of(v)))
    p[idx[[v]]] <- seq_along(idx[[v]])
    p
  }
  psi_off <- stats::setNames(cumsum(c(0, plan$len[rnd]))[seq_along(rnd)], rnd)
  pos_of <- lapply(stats::setNames(rnd, rnd), \(v) psi_off[[v]] + pars_pos(v))
  sr_row <- pars_pos(sr)
  fixed_pos <- lapply(stats::setNames(fixed, fixed), pars_pos)
  sites <- list(psi = list(), node = list(), phi = list())
  lin_index <- function(args, dm) {
    if (length(args) == 2) {
      i <- as.integer(eval(args[[1]], ue))
      j <- as.integer(eval(args[[2]], ue))
      n <- max(length(i), length(j))
      return((rep_len(j, n) - 1L) * dm[1] + rep_len(i, n))
    }
    if (length(args) != 1) anvl_stop("a subscript with more than two indices is used")
    ix <- eval(args[[1]], ue)
    if (is.matrix(ix)) {
      if (ncol(ix) != 2) anvl_stop("a matrix subscript with more than two columns is used")
      return((as.integer(ix[, 2]) - 1L) * dm[1] + as.integer(ix[, 1]))
    }
    as.integer(ix)
  }
  lines <- list()
  rewrite <- function(e, li) {
    if (!is.call(e)) return(e)
    if (identical(e[[1]], as.name("[")) && is.name(e[[2]])) {
      nm <- as.character(e[[2]])
      args <- as.list(e)[-(1:2)]
      if (nm %in% rnd) {
        pos <- pos_of[[nm]][lin_index(args, dims_of(nm))]
        if (anyNA(pos)) anvl_stop(paste0("a row reads an element of ", nm, " that is data, not a Laplace element"))
        sites$psi[[length(sites$psi) + 1L]] <<- list(var = nm, pos = pos, line = li)
        return(call(".psi_get", length(sites$psi)))
      }
      if (nm == sr) {
        # θ 有一部分是資料時（缺值自動成為求積變數），讀到資料元素的列用常數（那些列不屬於任何單位）
        lin <- lin_index(args, dims_of(sr))
        rows <- sr_row[lin]
        const <- ifelse(is.na(rows), as.numeric(ir$values[[sr]])[lin], 0)
        if (anyNA(const)) anvl_stop(paste0("a row reads an element of ", sr, " that has no value"))
        sites$node[[length(sites$node) + 1L]] <<- list(rows = rows, const = const, line = li)
        return(call(".node_get", length(sites$node)))
      }
      if (nm %in% fixed) {
        pos <- fixed_pos[[nm]][lin_index(args, dims_of(nm))]
        if (anyNA(pos)) anvl_stop(paste0("a row reads an element of ", nm, " that is data"))
        sites$phi[[length(sites$phi) + 1L]] <<- list(var = nm, pos = pos)
        return(call(".phi_get", length(sites$phi)))
      }
      return(e)
    }
    for (q in seq_along(e)[-1]) {
      if (!is.null(e[[q]])) e[[q]] <- rewrite(e[[q]], li)
    }
    e
  }
  known_d <- paste0(".d_", .anvl_known_densities)
  for (s in stmts[is_llu]) {
    agg <- s[[3]][[3]]
    mm <- agg[[2]]
    if (!identical(agg[[1]], as.name("as.vector")) || !is.call(mm) || !identical(mm[[1]], as.name("%*%"))) {
      anvl_stop("a unit line of the generated code has an unexpected form")
    }
    u_mat <- get(as.character(mm[[2]]), envir = ue)
    unit <- u_mat@i + 1L
    li <- length(lines) + 1L
    lines[[li]] <- list(dens = NULL, unit = unit, glob = all(unit == n_unit + 1L), n = length(unit))
    lines[[li]]$dens <- rewrite(mm[[3]], li)
    nms <- all.names(lines[[li]]$dens)
    if (any(startsWith(nms, ".lm_"))) anvl_stop("a truncated distribution is used")
    d_used <- unique(grep("^\\.d_", nms, value = TRUE))
    if (any(!d_used %in% known_d)) {
      anvl_stop(paste0("the densities ", paste(sub("^\\.d_", "", setdiff(d_used, known_d)), collapse = ", "),
        " are used"))
    }
    bare <- intersect(nms, c(rnd, sr))
    if (length(bare) > 0) anvl_stop(paste0(bare[1], " is used without a subscript"))
    bare_fixed <- intersect(nms, fixed)
    for (v in bare_fixed) {
      if (length(idx[[v]]) != prod(dims_of(v))) anvl_stop(paste0(v, " (partly data) is used without a subscript"))
    }
  }
  if (length(lines) == 0) anvl_stop("the generated code has no unit lines")
  # 每一行的 ψ 取值要逐列對齊（每列一個值）
  for (e in seq_along(sites$psi)) {
    l <- lines[[sites$psi[[e]]$line]]
    if (length(sites$psi[[e]]$pos) == 1) sites$psi[[e]]$pos <- rep(sites$psi[[e]]$pos, l$n)
    if (length(sites$psi[[e]]$pos) != l$n) anvl_stop(paste0("a subscript of ", sites$psi[[e]]$var, " is not one value per row"))
  }
  for (e in seq_along(sites$node)) {
    l <- lines[[sites$node[[e]]$line]]
    if (l$glob) anvl_stop(paste0(sr, " enters a term outside the quadrature units"))
    if (length(sites$node[[e]]$rows) == 1) {
      sites$node[[e]]$rows <- rep(sites$node[[e]]$rows, l$n)
      sites$node[[e]]$const <- rep(sites$node[[e]]$const, l$n)
    }
    if (length(sites$node[[e]]$rows) != l$n) anvl_stop(paste0("a subscript of ", sr, " is not one value per row"))
  }
  if (length(sites$psi) == 0) anvl_stop("no row reads a Laplace variable")
  ent_line <- vapply(sites$psi, \(x) x$line, integer(1))
  slot <- stats::ave(seq_along(ent_line), ent_line, FUN = seq_along)
  fixed_tr_info <- lapply(stats::setNames(fixed, fixed), \(v) tr[[v]] %||% list(kind = "identity"))
  fixed_tr <- stats::setNames(vapply(fixed, \(v) fixed_tr_info[[v]]$kind, character(1)), fixed)
  fixed_dim <- lapply(stats::setNames(fixed, fixed), dims_of)
  fixed_val_len <- stats::setNames(vapply(fixed, \(v) {
    if (fixed_tr[[v]] %in% c("simplex", "pd")) as.integer(prod(fixed_dim[[v]])) else as.integer(plan$len[[v]])
  }, integer(1)), fixed)
  list(ue = ue, lines = lines, sites = sites, ent_line = ent_line, slot = slot, n_unit = n_unit, k = plan$k,
    fixed = fixed, fixed_len = plan$len[fixed], fixed_val_len = fixed_val_len,
    fixed_tr = fixed_tr, fixed_tr_info = fixed_tr_info, fixed_dim = fixed_dim, bayes = isTRUE(model$bayes))
}

# ---- 密度（anvl 或 R 的值；unit 行的列是 [n_t, n]，glob 行是 [n]） ----
anvl_make_env <- function(prep, st) {
  env <- new.env(parent = prep$ue)
  f64 <- anvl_f64
  rw <- function(v) {
    if (is.numeric(v) || is.logical(v)) {
      v <- as.numeric(v)
      if (length(v) == 1) return(v)
      if (st$mode == "unit") return(f64(matrix(rep(v, each = st$n_t), st$n_t)))
      return(f64(v))
    }
    dm <- dim(v)
    if (length(dm) == 0) return(v)
    if (st$mode == "unit" && length(dm) == 1) {
      return(anvl::nv_broadcast_to(anvl::nv_reshape(v, c(1L, dm)), c(st$n_t, dm)))
    }
    v
  }
  st$rw <- rw
  onehot <- function(x, k_max) {
    x <- as.integer(x)
    lapply(seq_len(k_max), \(cat_k) rw(as.numeric(x == cat_k)))
  }
  # log P(x) = z_x − log Σ exp(z)，log-sum-exp 減平均（max 沒有前向規則）
  logit_pick <- function(x, z) {
    z <- lapply(z, rw)
    oh <- onehot(x, length(z))
    s <- Reduce(`+`, z) / length(z)
    lse <- s + log(Reduce(`+`, lapply(z, \(v) exp(v - s))))
    Reduce(`+`, Map(`*`, oh, z)) - lse
  }
  pcm_core <- function(x, eta, discs, cuts) {
    eta <- rw(eta)
    z <- list(eta * 0)
    for (k in seq_along(cuts)) z[[k + 1]] <- z[[k]] + rw(discs[[k]]) * (eta - rw(cuts[[k]]))
    logit_pick(x, z)
  }
  # 溢位安全 softplus(z) = max(z, 0) + log1p(exp(-|z|))，雙重遮罩避免 XLA 出現 0 * Inf = NaN
  softplus <- function(z) {
    pos <- z > 0
    zm <- anvl::nv_ifelse(pos, -z, z)
    anvl::nv_ifelse(pos, z, z * 0) + log1p(exp(zm))
  }
  # 溢位安全 log(exp(a) + exp(b))（不用 max，保留前向微分規則）
  lse2 <- function(a, b) {
    hi <- anvl::nv_ifelse(a > b, a, b)
    lo <- anvl::nv_ifelse(a > b, b, a)
    hi + log1p(exp(lo - hi))
  }
  dist <- list(
    dnorm = function(x, mean, sd) {
      x <- rw(x)
      mean <- rw(mean)
      sd <- rw(sd)
      -0.5 * ((x - mean) / sd)^2 - log(sd) - 0.5 * log(2 * pi)
    },
    dbern_logit = function(x, size = 1, eta) {
      eta <- rw(eta)
      rw(x) * eta - softplus(eta)
    },
    dbin_logit = function(x, size, eta) {
      eta <- rw(eta)
      xr <- rw(x)
      sr <- rw(size)
      lc <- if (is.numeric(x) && is.numeric(size)) rw(lchoose(size, x)) else {
        lgamma(sr + 1) - lgamma(xr + 1) - lgamma(sr - xr + 1)
      }
      lc + xr * eta - sr * softplus(eta)
    },
    dbern_cloglog = function(x, eta) {
      eta <- rw(eta)
      ee <- exp(eta)
      # log(1 - exp(-ee)) = log(-expm1(-ee))；用 log1p(-exp(-ee) + 1e-300) 防數值下溢
      log_p <- log(1 - exp(-ee) + 1e-300)
      rw(x) * log_p - (1 - rw(x)) * ee
    },
    dbern_3pl = function(x, eta, g) {
      eta <- rw(eta)
      xr <- rw(x)
      gv <- rw(g)
      log_g <- log(gv + 1e-300)
      log_1mg <- log(1 - gv + 1e-300)
      log_p1 <- lse2(log_g, log_1mg - softplus(-eta))
      log_p0 <- log_1mg - softplus(eta)
      xr * log_p1 + (1 - xr) * log_p0
    },
    dnegbin = function(x, prob, size) {
      xr <- rw(x)
      pr <- rw(prob)
      sz <- rw(size)
      lg1 <- if (is.numeric(x)) rw(lgamma(x + 1)) else lgamma(xr + 1)
      lgamma(xr + sz) - lgamma(sz) - lg1 + sz * log(pr + 1e-300) + xr * log(1 - pr + 1e-300)
    },
    dnegbin_log = function(x, log_mu, size) {
      xr <- rw(x)
      lm <- rw(log_mu)
      sz <- rw(size)
      log_s <- log(sz)
      lg1 <- if (is.numeric(x)) rw(lgamma(x + 1)) else lgamma(xr + 1)
      lgamma(xr + sz) - lgamma(sz) - lg1 + sz * log_s + xr * lm - (xr + sz) * lse2(log_s, lm)
    },
    dzipois = function(x, lambda, zi) {
      xr <- rw(x)
      zero <- if (is.numeric(x)) rw(as.numeric(x == 0)) else anvl::nv_ifelse(xr == 0, xr * 0 + 1, xr * 0)
      lg1 <- if (is.numeric(x)) rw(lgamma(x + 1)) else lgamma(xr + 1)
      lam <- rw(lambda)
      zv <- rw(zi)
      log_pois <- xr * log(lam + 1e-300) - lam - lg1
      zero * lse2(log(zv + 1e-300), log(1 - zv + 1e-300) - lam) + (1 - zero) * (log(1 - zv + 1e-300) + log_pois)
    },
    dzipois_logit = function(x, log_lambda, logit_zi) {
      xr <- rw(x)
      zero <- if (is.numeric(x)) rw(as.numeric(x == 0)) else anvl::nv_ifelse(xr == 0, xr * 0 + 1, xr * 0)
      lg1 <- if (is.numeric(x)) rw(lgamma(x + 1)) else lgamma(xr + 1)
      ll <- rw(log_lambda)
      lz <- rw(logit_zi)
      log_zi <- -softplus(-lz)
      log_1mzi <- -softplus(lz)
      log_pois <- xr * ll - exp(ll) - lg1
      zero * lse2(log_zi, log_1mzi - exp(ll)) + (1 - zero) * (log_1mzi + log_pois)
    },
    dzinb = function(x, prob, size, zi) {
      xr <- rw(x)
      zero <- if (is.numeric(x)) rw(as.numeric(x == 0)) else anvl::nv_ifelse(xr == 0, xr * 0 + 1, xr * 0)
      lg1 <- if (is.numeric(x)) rw(lgamma(x + 1)) else lgamma(xr + 1)
      pr <- rw(prob)
      sz <- rw(size)
      zv <- rw(zi)
      log_nb <- lgamma(xr + sz) - lgamma(sz) - lg1 + sz * log(pr + 1e-300) + xr * log(1 - pr + 1e-300)
      log_nb0 <- sz * log(pr + 1e-300)
      zero * lse2(log(zv + 1e-300), log(1 - zv + 1e-300) + log_nb0) + (1 - zero) * (log(1 - zv + 1e-300) + log_nb)
    },
    dpois = function(x, lambda) {
      xr <- rw(x)
      lam <- rw(lambda)
      lg1 <- if (is.numeric(x)) rw(lgamma(x + 1)) else lgamma(xr + 1)
      xr * log(lam + 1e-300) - lam - lg1
    },
    dpois_log = function(x, log_lambda) {
      xr <- rw(x)
      ll <- rw(log_lambda)
      lg1 <- if (is.numeric(x)) rw(lgamma(x + 1)) else lgamma(xr + 1)
      xr * ll - exp(ll) - lg1
    },
    dordlogit_cols = function(x, eta, ...) {
      cuts <- list(...)
      eta <- rw(eta)
      K <- length(cuts) + 1L
      # P(y <= k) = ilogit(cut_k - eta); P(y = k) = F_k - F_{k-1}
      Fs <- lapply(cuts, \(c_k) 1 / (1 + exp(-(rw(c_k) - eta))))
      probs <- vector("list", K)
      probs[[1L]] <- Fs[[1L]]
      if (K > 2L) {
        for (k in 2:(K - 1L)) probs[[k]] <- Fs[[k]] - Fs[[k - 1L]]
      }
      probs[[K]] <- 1 - Fs[[K - 1L]]
      lp <- lapply(probs, \(p) log(0.5 * (p + sqrt(p * p + 1e-30))))
      xv <- as.integer(x)
      res <- NULL
      for (k in seq_len(K)) {
        mk <- rw(as.numeric(xv == k))
        term <- mk * lp[[k]]
        res <- if (is.null(res)) term else res + term
      }
      res
    },
    dtppcm_cols = function(x, eta, ...) {
      a <- list(...)
      h <- length(a) / 2
      pcm_core(x, eta, a[h + seq_len(h)], a[seq_len(h)])
    },
    dpcm_cols = function(x, eta, disc, ...) {
      cuts <- list(...)
      pcm_core(x, eta, rep(list(disc), length(cuts)), cuts)
    },
    dcatlogit_cols = function(x, ...) logit_pick(x, list(...)),
    dgamma = function(x, shape, scale) {
      if (!is.numeric(shape)) anvl_stop("dgamma() shape must be constant for backend = \"anvl\"")
      x <- rw(x)
      scale <- rw(scale)
      (shape - 1) * log(x) - x / scale - shape * log(scale) - lgamma(shape)
    },
    dinvgamma = function(x, shape, rate) {
      if (!is.numeric(shape)) anvl_stop("dinvgamma() shape must be constant for backend = \"anvl\"")
      x <- rw(x)
      scale <- 1 / rw(rate)
      shape * log(scale) - lgamma(shape) - (shape + 1) * log(x) - scale / x
    },
    dbeta = function(x, shape1, shape2) {
      if (!is.numeric(shape1) || !is.numeric(shape2)) {
        anvl_stop("dbeta() shape parameters must be constant for backend = \"anvl\"")
      }
      x <- rw(x)
      (shape1 - 1) * log(x) + (shape2 - 1) * log1p(-x) - lbeta(shape1, shape2)
    },
    dlnorm = function(x, meanlog, sdlog) {
      x <- rw(x)
      meanlog <- rw(meanlog)
      sdlog <- rw(sdlog)
      lx <- log(x)
      -0.5 * ((lx - meanlog) / sdlog)^2 - lx - log(sdlog) - 0.5 * log(2 * pi)
    },
    dexp = function(x, rate) {
      x <- rw(x)
      rate <- rw(rate)
      log(rate) - rate * x
    },
    dlogis = function(x, location, scale) {
      u <- (rw(x) - rw(location)) / rw(scale)
      -u - log(rw(scale)) - 2 * softplus(-u)
    },
    dt = function(x, df, mu, sigma) {
      if (!is.numeric(df)) anvl_stop("dt() df must be constant for backend = \"anvl\"")
      u <- (rw(x) - rw(mu)) / rw(sigma)
      lgamma((df + 1) / 2) - lgamma(df / 2) - 0.5 * log(df * pi) - log(rw(sigma)) -
        ((df + 1) / 2) * log1p(u * u / df)
    },
    dunif = function(x, min, max) {
      0 * rw(x) - log(rw(max) - rw(min))
    },
    dpc_sd = function(x, u, alpha) {
      x <- rw(x)
      lam <- -log(rw(alpha)) / rw(u)
      log(lam) - lam * x
    },
    dpc_prec = function(x, u, alpha) {
      x <- rw(x)
      lam <- -log(rw(alpha)) / rw(u)
      log(lam / 2) - 1.5 * log(x) - lam / sqrt(x)
    },
    dflat = function(x) 0 * rw(x),
    dhalfflat = function(x) 0 * rw(x),
    dmnorm = function(x, mean, cov) {
      x <- if (is.numeric(x)) f64(x) else x
      mean <- if (is.numeric(mean)) f64(mean) else mean
      cov <- if (is.numeric(cov)) f64(cov) else cov
      p <- dim(cov)[1L]
      dx <- anvl::nv_reshape(x - mean, c(p, 1L))
      L <- anvl::nv_chol(cov, lower = TRUE)
      log_det <- 2 * anvl::nv_sum(log(anvl::nv_extract_diag(L)))
      quad <- anvl::nv_sum(dx * anvl::nv_solve(cov, dx))
      -0.5 * (p * log(2 * pi) + log_det + quad)
    },
    ddirch = function(x, alpha) {
      x <- if (is.numeric(x)) f64(x) else x
      alpha <- if (is.numeric(alpha)) f64(alpha) else alpha
      lgamma(anvl::nv_sum(alpha)) - anvl::nv_sum(lgamma(alpha)) + anvl::nv_sum((alpha - 1) * log(x))
    }
  )
  for (nm in names(dist)) assign(paste0(".d_", nm), dist[[nm]], envir = env)
  assign("ilogit", function(x) 1 / (1 + exp(-x)), envir = env)
  assign("expit", function(x) 1 / (1 + exp(-x)), envir = env)
  assign("pow", function(a, b) a^b, envir = env)
  assign(".psi_get", function(id) st$G[[id]], envir = env)
  assign(".node_get", function(id) st$nodes[[id]], envir = env)
  assign(".phi_get", function(id) {
    s <- prep$sites$phi[[id]]
    vlen <- if (!is.null(prep$fixed_val_len)) prep$fixed_val_len[[s$var]] else prep$fixed_len[[s$var]]
    anvl::nv_subset(anvl::nv_reshape(st$ph[[s$var]], vlen), anvl_i32(s$pos))
  }, envir = env)
  env
}

# ---- louis 的核心：三個 jit 函數（每個 n_t 各編譯一次） ----
# cs（中心）：nodes 每個節點取值位置的 [n_t, n] 節點值，base_tn [n_t, n_unit] 是 log 權重減標準節點的 log 密度，
# log_det_u [n_unit]
# unit 行裡不屬於任何單位的列（例如 θ 當資料給的人）放在第 n_unit + 1 個「單位」：它的權重在第 1 個節點是 1、
# 其他是 0，所以只加一次、不進 log-sum-exp，B 拿到它的逐列 Hessian，C 的項是 0（減掉平均後為 0）
anvl_core <- function(prep, n_t) {
  f64 <- anvl_f64
  jit <- anvl::jit
  i32 <- anvl_i32
  st <- new.env()
  env <- anvl_make_env(prep, st)
  data_f64 <- lapply(prep$sites$data, anvl_f64)
  assign(".data_get", function(id) data_f64[[id]], envir = env)
  lines <- prep$lines
  sites <- prep$sites
  n_unit <- prep$n_unit
  k <- prep$k
  unit_lines <- which(!vapply(lines, \(l) l$glob, logical(1)))
  glob_lines <- which(vapply(lines, \(l) l$glob, logical(1)))
  n_ent <- length(sites$psi)
  n_pass <- max(prep$slot)
  n_u1 <- n_unit + 1L
  e1 <- c(1, numeric(n_t - 1))
  tn_idx <- lapply(lines, \(l) if (l$glob) NULL else as.vector(outer(seq_len(n_t), l$unit, \(t, u) t + (u - 1L) * n_t)))
  # B 與 D 的散布位置只和資料有關，先算好
  b_idx <- list()
  for (li in seq_along(lines)) {
    ent <- which(prep$ent_line == li)
    for (c1 in seq_along(ent)) {
      for (c2 in seq_along(ent)) {
        b_idx[[length(b_idx) + 1L]] <- (sites$psi[[ent[c1]]]$pos - 1L) * k + sites$psi[[ent[c2]]]$pos
      }
    }
  }
  b_idx <- unlist(b_idx)
  d_ent <- which(!vapply(sites$psi, \(s) lines[[s$line]]$glob, logical(1)))
  d_idx <- unlist(lapply(d_ent, \(e) {
    unit <- lines[[sites$psi[[e]]$line]]$unit
    pos <- sites$psi[[e]]$pos
    as.vector(outer(seq_len(n_t), seq_along(unit), \(t, r) unit[r] + (t - 1L) * n_u1 + (pos[r] - 1L) * n_u1 * n_t))
  }))

  eval_lines <- function(G, ph, cs) {
    ph_val <- .anvl_eval_fixed(ph, prep)
    st$G <- G
    st$ph <- ph_val
    st$nodes <- cs$nodes
    st$n_t <- n_t
    for (nm in prep$fixed) assign(nm, ph_val[[nm]], envir = env)
    lapply(seq_along(lines), \(li) {
      st$mode <- if (lines[[li]]$glob) "glob" else "unit"
      st$rw(eval(lines[[li]]$dens, env))
    })
  }
  gather_all <- function(psi) {
    lapply(seq_len(n_ent), \(e) {
      s <- sites$psi[[e]]
      v <- anvl::nv_subset(psi, i32(s$pos))
      if (lines[[s$line]]$glob) v else anvl::nv_broadcast_to(anvl::nv_reshape(v, c(1L, length(s$pos))), c(n_t, length(s$pos)))
    })
  }
  # 列 → 單位：gather／scatter-add（稠密 0/1 矩陣乘法慢 2.2 倍，E72）
  # 回傳 a [n_t, n_unit] 與不屬於單位的列在第 1 個節點的和
  in_units <- i32(seq_len(n_t * n_unit))
  ll_tn <- function(dens) {
    if (length(unit_lines) == 0) return(list(a = anvl::nv_fill(0, c(n_t, n_unit)), out = anvl_s64(0)))
    vals <- do.call(anvl::nv_concatenate, lapply(unit_lines, \(li) anvl::nv_reshape(dens[[li]], n_t * lines[[li]]$n)))
    acc <- anvl::nv_subset_assign(anvl::nv_fill(0, n_t * n_u1), i32(unlist(tn_idx[unit_lines])), value = vals,
      update_fn = "add")
    list(a = anvl::nv_reshape(anvl::nv_subset(acc, in_units), c(n_t, n_unit)),
      out = anvl::nv_sum(anvl::nv_subset(acc, i32(n_t * n_unit + 1L))))
  }
  glob_sum <- function(dens, out) {
    if (length(glob_lines) == 0) return(out)
    out + Reduce(`+`, lapply(glob_lines, \(li) anvl::nv_sum(dens[[li]])))
  }
  total <- function(G, ph, cs) Reduce(`+`, lapply(eval_lines(G, ph, cs), anvl::nv_sum))
  bt <- function(x) anvl::nv_broadcast_to(x, c(n_t, n_unit))
  lse_t <- function(a_tn) {
    m <- anvl::nv_max(a_tn, axes = 1L, drop = FALSE)
    anvl::nv_reshape(m, n_unit) + log(anvl::nv_sum(exp(a_tn - bt(m)), axes = 1L))
  }
  pi_tn_of <- function(a_tn) {
    m <- anvl::nv_max(a_tn, axes = 1L, drop = FALSE)
    w_tn <- exp(a_tn - bt(m))
    w_tn / bt(anvl::nv_sum(w_tn, axes = 1L, drop = FALSE))
  }
  jac_ph <- function(ph) .anvl_jac_ph(ph, prep)
  obj_j <- function(psi, ph, cs) {
    dens <- eval_lines(gather_all(psi), ph, cs)
    ll <- ll_tn(dens)
    -anvl::nv_sum(cs$log_det_u + lse_t(ll$a + cs$base_tn)) - glob_sum(dens, ll$out) - jac_ph(ph)
  }
  g_psi <- function(psi, ph, cs) anvl::gradient(obj_j, wrt = "psi")(psi, ph, cs)$psi
  # Louis Hessian：−B − C。B 是 π 加權的逐列 Hessian（前向微分逐列梯度，每個區塊內座標一次），
  # C 是 √π 加權、減掉單位內平均的逐列梯度的交叉乘積
  h_louis <- function(psi, ph, cs) {
    G <- gather_all(psi)
    dens <- eval_lines(G, ph, cs)
    pi_tn <- pi_tn_of(ll_tn(dens)$a + cs$base_tn)
    pi_flat <- anvl::nv_concatenate(anvl::nv_reshape(pi_tn, n_t * n_unit), f64(e1))
    grad_g <- function(G) anvl::gradient(total, wrt = "G")(G, ph, cs)$G
    d_rows <- grad_g(G)
    pf <- anvl::pushforward(grad_g)(G)
    s_cols <- lapply(seq_len(n_pass), \(cc) {
      pf(lapply(seq_len(n_ent), \(e) anvl::nv_fill(if (prep$slot[e] == cc) 1 else 0, dim(G[[e]]))))
    })
    b_vals <- list()
    for (li in seq_along(lines)) {
      ent <- which(prep$ent_line == li)
      if (length(ent) == 0) next
      pi_rows <- if (!lines[[li]]$glob) anvl::nv_reshape(anvl::nv_subset(pi_flat, i32(tn_idx[[li]])), c(n_t, lines[[li]]$n))
      for (c1 in seq_along(ent)) {
        for (c2 in seq_along(ent)) {
          s <- s_cols[[c2]][[ent[c1]]]
          b_vals[[length(b_vals) + 1L]] <- if (lines[[li]]$glob) s else anvl::nv_sum(pi_rows * s, axes = 1L)
        }
      }
    }
    b_mat <- anvl::nv_reshape(anvl::nv_subset_assign(anvl::nv_fill(0, k * k), i32(b_idx),
      value = do.call(anvl::nv_concatenate, b_vals), update_fn = "add"), c(k, k))
    d_vals <- lapply(d_ent, \(e) anvl::nv_reshape(d_rows[[e]], n_t * lines[[sites$psi[[e]]$line]]$n))
    d_full <- anvl::nv_reshape(anvl::nv_subset_assign(anvl::nv_fill(0, n_u1 * n_t * k), i32(d_idx),
      value = do.call(anvl::nv_concatenate, d_vals), update_fn = "add"), c(n_u1, n_t, k))
    pi_pt <- anvl::nv_transpose(anvl::nv_reshape(pi_flat, c(n_t, n_u1)))
    pi3 <- anvl::nv_broadcast_to(anvl::nv_reshape(pi_pt, c(n_u1, n_t, 1L)), c(n_u1, n_t, k))
    g_bar <- anvl::nv_sum(pi3 * d_full, axes = 2L, drop = FALSE)
    d_mat <- anvl::nv_reshape(d_full - anvl::nv_broadcast_to(g_bar, c(n_u1, n_t, k)), c(n_u1 * n_t, k))
    w_vec <- anvl::nv_broadcast_to(anvl::nv_reshape(pi_pt, c(n_u1 * n_t, 1L)), c(n_u1 * n_t, k))
    hh <- -b_mat - anvl::nv_crossprod(d_mat * w_vec, d_mat)
    (hh + anvl::nv_transpose(hh)) / 2
  }
  log_det_chol <- function(hh) 2 * anvl::nv_sum(log(anvl::nv_extract_diag(anvl::nv_chol(hh, lower = TRUE))))
  obj_l <- function(psi, ph, cs) obj_j(psi, ph, cs) + 0.5 * log_det_chol(h_louis(psi, ph, cs))
  # 外層梯度（adjoint，Margossian et al. 2020）：dF/dφ = ∂L/∂φ − (∇_φ g_ψ)ᵀ v，v = H⁻¹ ∂L/∂ψ，L = J + ½ log det H
  fn_gr <- jit(function(psi, ph, cs) {
    hh <- h_louis(psi, ph, cs)
    gl <- anvl::gradient(obj_l, wrt = c("psi", "ph"))(psi, ph, cs)
    v <- anvl::nv_reshape(anvl::nv_solve(hh, anvl::nv_reshape(gl$psi, c(k, 1L))), k)
    cross_fun <- function(ph, psi, v, cs) anvl::nv_sum(g_psi(psi, ph, cs) * v)
    cr <- anvl::gradient(cross_fun, wrt = "ph")(ph, psi, v, cs)$ph
    flat <- function(g) do.call(anvl::nv_concatenate, lapply(prep$fixed, \(nm) anvl::nv_reshape(g[[nm]], prep$fixed_len[[nm]])))
    list(gr = flat(gl$ph) - flat(cr))
  })
  jg <- jit(function(psi, ph, cs) {
    vg <- anvl::value_and_gradient(obj_j, wrt = "psi")(psi, ph, cs)
    dens <- eval_lines(gather_all(psi), ph, cs)
    list(j = vg$value, g = vg$grad$psi, pi = pi_tn_of(ll_tn(dens)$a + cs$base_tn))
  })
  h <- jit(function(psi, ph, cs) list(h = h_louis(psi, ph, cs)))
  list(jg = jg, h = h, fn_gr = fn_gr)
}

# 同一個模式、同一個 n_t 的核心只編譯一次：快取放在 model$anvl_cache（環境，模式的複本共用），
# 以 session 的記號確認不是從存檔讀回來的（編譯好的程式不能跨 session）
anvl_session <- new.env(parent = emptyenv())
anvl_session_token <- function() {
  if (is.null(anvl_session$token)) anvl_session$token <- paste(Sys.getpid(), format(Sys.time(), "%H%M%OS6"), stats::runif(1))
  anvl_session$token
}

anvl_cache_env <- function(model) {
  ce <- model$anvl_cache
  if (!is.environment(ce)) ce <- new.env(parent = emptyenv())
  if (!identical(ce$token, anvl_session_token())) {
    rm(list = ls(ce, all.names = TRUE), envir = ce)
    ce$token <- anvl_session_token()
    ce$log <- list()
  }
  ce
}

# louis_obj() 的 anvl 版核心。回傳 eval_x、hess_xl、gr 用的函數；centre() 每次呼叫時讀目前的中心
anvl_louis <- function(model, plan, n_t, centre, x_slices, psi_x, n_x, device = "cpu") {
  anvl_require()
  dev <- match.arg(device, c("cpu", "cuda"))
  ce <- anvl_cache_env(model)
  if (is.null(ce$prep)) ce$prep <- anvl_prepare(model, plan)
  prep <- ce$prep
  if (prep$k != length(psi_x)) anvl_stop("the Laplace layer does not match the translated program")
  key <- if (dev == "cpu") paste0("nt", n_t) else paste0("nt", n_t, "_", dev)
  if (is.null(ce[[key]])) ce[[key]] <- with_anvl_device(dev, anvl_dt(anvl_core(prep, n_t)))
  core <- ce[[key]]
  n_unit <- prep$n_unit
  # 第一次呼叫（編譯）的時間記在 ce$log
  run <- function(nm, ...) {
    first <- is.null(ce$log[[paste(key, nm)]])
    t0 <- proc.time()[["elapsed"]]
    r <- with_anvl_device(dev, anvl_dt(core[[nm]](...)))
    if (first) {
      invisible(lapply(r, anvl::as_array))
      ce$log[[paste(key, nm)]] <- proc.time()[["elapsed"]] - t0
    }
    r
  }
  cc <- new.env(parent = emptyenv())
  cs_of <- function() {
    cen <- centre()
    if (!identical(cc$u_ref, cen$u_mat) || !identical(cc$lc_ref, cen$lc0) || !identical(cc$ld_ref, cen$log_det_u)) {
      cc$u_ref <- cen$u_mat
      cc$lc_ref <- cen$lc0
      cc$ld_ref <- cen$log_det_u
      cc$cs <- anvl_dt(list(
        nodes = lapply(prep$sites$node, \(s) {
          v <- matrix(rep(s$const, each = n_t), n_t)
          ok <- !is.na(s$rows)
          v[, ok] <- t(cen$u_mat[s$rows[ok], , drop = FALSE])
          anvl_f64(v)
        }),
        base_tn = anvl_f64(t(cen$lc0)),
        log_det_u = anvl_f64(rep(cen$log_det_u / n_unit, n_unit))
      ))
    }
    cc$cs
  }
  ph_of <- function(x) {
    lapply(x_slices, \(i) if (length(i) == 1) anvl_s64(x[i]) else anvl_f64(x[i]))
  }
  eval_x <- function(x, need_s = TRUE) {
    r <- run("jg", anvl_f64(x[psi_x]), ph_of(x), cs_of())
    g <- numeric(n_x)
    g[psi_x] <- anvl::as_array(r$g)
    list(x = x, j = as.numeric(anvl::as_array(r$j)), g = g, pi_m = t(anvl::as_array(r$pi)), s_tp = NULL)
  }
  hess_psi <- function(x) anvl::as_array(run("h", anvl_f64(x[psi_x]), ph_of(x), cs_of())$h)
  # 外層梯度：x 的外層元素（x_slices 的順序）上的值
  grad_x <- function(x) {
    gv <- anvl::as_array(run("fn_gr", anvl_f64(x[psi_x]), ph_of(x), cs_of())$gr)
    g_x <- numeric(n_x)
    g_x[unlist(x_slices, use.names = FALSE)] <- gv
    g_x
  }
  list(eval_x = eval_x, hess_psi = hess_psi, grad_x = grad_x, cache = ce)
}

# ==============================================================================
# 純 Laplace 二部圖 Schur 補數 anvl 引擎（支援 CCREM 等 laplace() + laplace() 模式）
# ==============================================================================
anvl_schur_prepare <- function(model) {
  lay <- model$layers
  ir <- model$ir
  if (length(lay$sr) > 0L) anvl_stop("pure Laplace anvl engine does not take quadrature variables")
  if (length(lay$marginalize) > 0L) anvl_stop("the model marginalizes a discrete variable")
  rnd <- lay$random
  if (!length(rnd) %in% c(1L, 2L)) {
    anvl_stop(sprintf("pure Laplace anvl engine expects 1 or 2 random-effect variables (got %d)", length(rnd)))
  }
  tr <- ir$layer$transform
  kinds <- vapply(tr, \(x) x$kind, character(1))
  bad_tr <- !kinds %in% .anvl_known_transforms
  if (any(bad_tr)) {
    anvl_stop(paste0("the transforms ", paste(unique(kinds[bad_tr]), collapse = ", "), " are used"))
  }

  idx <- model$idx
  dims_of <- function(v) {
    val <- ir$values[[v]]
    if (is.null(dim(val))) length(val) else dim(val)
  }
  pars_pos <- function(v) {
    p <- rep(NA_integer_, prod(dims_of(v)))
    p[idx[[v]]] <- seq_along(idx[[v]])
    p
  }

  # 單區塊純 Laplace（length(rnd) == 1）：u1 對角消去、I = 0；雙區塊：較大維度當 u1、較小當 u2（Schur 補數）
  len_rnd <- vapply(rnd, \(v) length(idx[[v]]), integer(1))
  ord <- order(len_rnd, decreasing = TRUE)
  u1_name <- rnd[ord[1L]]
  P <- len_rnd[ord[1L]]
  pos_u1 <- pars_pos(u1_name)
  if (length(rnd) == 2L) {
    u2_name <- rnd[ord[2L]]
    I <- len_rnd[ord[2L]]
    pos_u2 <- pars_pos(u2_name)
  } else {
    u2_name <- NULL
    I <- 0L
    pos_u2 <- NULL
  }

  par_names <- names(model$obj$par)
  fixed <- unique(par_names)
  fixed_len <- stats::setNames(vapply(fixed, \(v) sum(par_names == v), integer(1)), fixed)
  fixed_pos <- lapply(stats::setNames(fixed, fixed), pars_pos)
  fixed_tr_info <- lapply(stats::setNames(fixed, fixed), \(v) tr[[v]] %||% list(kind = "identity"))
  fixed_tr <- stats::setNames(vapply(fixed, \(v) fixed_tr_info[[v]]$kind, character(1)), fixed)
  fixed_dim <- lapply(stats::setNames(fixed, fixed), dims_of)
  fixed_val_len <- stats::setNames(vapply(fixed, \(v) {
    if (fixed_tr[[v]] %in% c("simplex", "pd")) as.integer(prod(fixed_dim[[v]])) else as.integer(fixed_len[[v]])
  }, integer(1)), fixed)

  fe <- environment(model$f)
  stmts <- as.list(body(model$f))[-1L]
  is_ll <- vapply(stmts, \(s) is.call(s) && identical(s[[1]], as.name("<-")) &&
    identical(s[[2]], as.name(".ll")) && is.call(s[[3]]) && length(s[[3]]) == 3L &&
    identical(s[[3]][[1]], as.name("+")), logical(1))
  other_txt <- vapply(stmts[!is_ll], \(s) paste(deparse(s, width.cutoff = 500), collapse = " "), character(1))
  skip <- grepl(paste0("^(\\.ll|\\.jac) <- (0|numeric)|RTMB::AD\\(\\.init|^\\.tr <- \\.tr_|<- \\.tr\\$x$|",
    "\\.jac \\+ \\.tr\\$jac|\\.put_random|RTMB::OBS\\(|^-\\.ll|-\\.ll - \\.jac"), other_txt)
  if (any(!skip)) {
    anvl_stop(paste0("the generated code has statements the Schur translator does not read: ",
      paste(other_txt[!skip], collapse = "; ")))
  }

  lin_index <- function(args, dm) {
    if (length(args) == 2L) {
      i <- as.integer(eval(args[[1L]], fe))
      j <- as.integer(eval(args[[2L]], fe))
      n <- max(length(i), length(j))
      return((rep_len(j, n) - 1L) * dm[1L] + rep_len(i, n))
    }
    if (length(args) != 1L) anvl_stop("a subscript with more than two indices is used")
    ix <- eval(args[[1L]], fe)
    if (is.matrix(ix)) {
      if (ncol(ix) != 2L) anvl_stop("a matrix subscript with more than two columns is used")
      return((as.integer(ix[, 2L]) - 1L) * dm[1L] + as.integer(ix[, 1L]))
    }
    as.integer(ix)
  }

  sites <- list(psi = list(), phi = list(), data = list())
  lines <- list()
  cat_dens <- c(".d_dtppcm_cols", ".d_dpcm_cols", ".d_dcatlogit_cols", ".d_dordlogit_cols")
  rewrite <- function(e, li, keep_raw = FALSE) {
    if (!is.call(e)) return(e)
    if (identical(e[[1L]], as.name("[")) && is.name(e[[2L]])) {
      nm <- as.character(e[[2L]])
      args <- as.list(e)[-(1:2)]
      if (nm == u1_name || (!is.null(u2_name) && nm == u2_name)) {
        grp <- if (nm == u1_name) 1L else 2L
        pos <- (if (grp == 1L) pos_u1 else pos_u2)[lin_index(args, dims_of(nm))]
        if (anyNA(pos)) anvl_stop(paste0("a row reads an element of ", nm, " that is data"))
        sites$psi[[length(sites$psi) + 1L]] <<- list(var = nm, grp = grp, pos = pos, line = li)
        return(call(".psi_get", length(sites$psi)))
      }
      if (nm %in% fixed) {
        pos <- fixed_pos[[nm]][lin_index(args, dims_of(nm))]
        if (anyNA(pos)) anvl_stop(paste0("a row reads an element of ", nm, " that is data"))
        sites$phi[[length(sites$phi) + 1L]] <<- list(var = nm, pos = pos)
        return(call(".phi_get", length(sites$phi)))
      }
      if (!keep_raw && exists(nm, envir = fe)) {
        val <- tryCatch(eval(e, fe), error = function(err) NULL)
        if ((is.numeric(val) || is.logical(val)) && length(val) > 1L) {
          sites$data[[length(sites$data) + 1L]] <<- as.numeric(val)
          return(call(".data_get", length(sites$data)))
        }
      }
      return(e)
    }
    is_cat <- is.name(e[[1L]]) && as.character(e[[1L]]) %in% cat_dens
    nms_e <- names(e)
    for (q in seq_along(e)[-1L]) {
      if (!is.null(e[[q]])) {
        kr <- is_cat && (identical(nms_e[q], "x") || (is.null(nms_e) && q == 2L))
        e[[q]] <- rewrite(e[[q]], li, keep_raw = kr)
      }
    }
    e
  }

  known_d <- paste0(".d_", .anvl_known_densities)
  for (s in stmts[is_ll]) {
    rhs <- s[[3L]][[3L]]
    dens_expr <- if (is.call(rhs) && identical(rhs[[1L]], as.name("sum"))) rhs[[2L]] else rhs
    li <- length(lines) + 1L
    lines[[li]] <- list(dens = NULL, glob = TRUE, n = NA_integer_)
    lines[[li]]$dens <- rewrite(dens_expr, li)
    nms <- all.names(lines[[li]]$dens)
    if (any(startsWith(nms, ".lm_"))) anvl_stop("a truncated distribution is used")
    d_used <- unique(grep("^\\.d_", nms, value = TRUE))
    if (any(!d_used %in% known_d)) {
      anvl_stop(paste0("the densities ", paste(sub("^\\.d_", "", setdiff(d_used, known_d)), collapse = ", "), " are used"))
    }
    bare <- intersect(nms, c(u1_name, u2_name))
    if (length(bare) > 0L) anvl_stop(paste0(bare[1L], " is used without a subscript"))
  }

  # 驗證每一行內 u1 最多出現一次（確保 H11 嚴格對角）
  ent_line <- vapply(sites$psi, \(x) x$line, integer(1))
  for (li in seq_along(lines)) {
    ent <- which(ent_line == li)
    if (length(ent) == 0L) next
    lens <- vapply(ent, \(e) length(sites$psi[[e]]$pos), integer(1))
    n_r <- max(lens)
    lines[[li]]$n <- n_r
    for (e in ent) {
      if (length(sites$psi[[e]]$pos) == 1L) sites$psi[[e]]$pos <- rep(sites$psi[[e]]$pos, n_r)
      if (length(sites$psi[[e]]$pos) != n_r) anvl_stop("subscript length mismatch in Schur line")
    }
    u1_ent <- ent[vapply(ent, \(e) sites$psi[[e]]$grp == 1L, logical(1))]
    if (length(u1_ent) > 1L) {
      anvl_stop(paste0("multiple entries of ", u1_name, " appear in the same row (H11 is not diagonal)"))
    }
  }

  slot <- stats::ave(seq_along(ent_line), ent_line, FUN = seq_along)
  list(ue = fe, lines = lines, sites = sites, ent_line = ent_line, slot = slot,
    u1_name = u1_name, u2_name = u2_name, P = P, I = I,
    fixed = fixed, fixed_len = fixed_len, fixed_val_len = fixed_val_len,
    fixed_tr = fixed_tr, fixed_tr_info = fixed_tr_info, fixed_dim = fixed_dim,
    par_names = par_names, bayes = isTRUE(model$bayes))
}

anvl_schur_core <- function(prep) {
  jit <- anvl::jit
  i32 <- anvl_i32
  st <- new.env()
  env <- anvl_make_env(prep, st)
  data_f64 <- lapply(prep$sites$data, anvl_f64)
  assign(".data_get", function(id) data_f64[[id]], envir = env)
  lines <- prep$lines
  sites <- prep$sites
  P <- prep$P
  I <- prep$I
  n_ent <- length(sites$psi)
  n_pass <- max(prep$slot)

  # 預先計算 H11 (P), H12 (P*I), H22 (I*I) 的散佈位置
  h11_idx <- list(); h12_idx <- list(); h22_idx <- list()
  pair_meta <- list()
  for (li in seq_along(lines)) {
    ent <- which(prep$ent_line == li)
    if (length(ent) == 0L) next
    for (c1 in seq_along(ent)) {
      e1 <- ent[c1]; g1 <- sites$psi[[e1]]$grp; p1 <- sites$psi[[e1]]$pos
      for (c2 in seq_along(ent)) {
        e2 <- ent[c2]; g2 <- sites$psi[[e2]]$grp; p2 <- sites$psi[[e2]]$pos
        if (g1 == 1L && g2 == 1L) {
          h11_idx[[length(h11_idx) + 1L]] <- p1
          pair_meta[[length(pair_meta) + 1L]] <- list(kind = 1L, c1 = c1, e2 = e2)
        } else if (g1 == 1L && g2 == 2L) {
          h12_idx[[length(h12_idx) + 1L]] <- p1 + (p2 - 1L) * P
          pair_meta[[length(pair_meta) + 1L]] <- list(kind = 12L, c1 = c1, e2 = e2)
        } else if (g1 == 2L && g2 == 2L) {
          h22_idx[[length(h22_idx) + 1L]] <- p2 + (p1 - 1L) * I
          pair_meta[[length(pair_meta) + 1L]] <- list(kind = 2L, c1 = c1, e2 = e2)
        }
      }
    }
  }
  h11_idx_i32 <- if (length(h11_idx) > 0L) i32(unlist(h11_idx)) else NULL
  h12_idx_i32 <- if (length(h12_idx) > 0L) i32(unlist(h12_idx)) else NULL
  h22_idx_i32 <- if (length(h22_idx) > 0L) i32(unlist(h22_idx)) else NULL
  eye_I <- if (I > 0L) anvl_f64(diag(I)) else NULL

  eval_lines <- function(G, ph) {
    ph_val <- .anvl_eval_fixed(ph, prep)
    st$G <- G
    st$ph <- ph_val
    st$mode <- "glob"
    for (nm in prep$fixed) assign(nm, ph_val[[nm]], envir = env)
    lapply(seq_along(lines), \(li) st$rw(eval(lines[[li]]$dens, env)))
  }

  gather_all <- function(u1, u2) {
    lapply(seq_len(n_ent), \(e) {
      s <- sites$psi[[e]]
      src <- if (s$grp == 1L) u1 else u2
      anvl::nv_subset(src, i32(s$pos))
    })
  }

  jac_ph <- function(ph) .anvl_jac_ph(ph, prep)

  total_G <- function(G, ph) Reduce(`+`, lapply(eval_lines(G, ph), anvl::nv_sum))
  obj_f <- function(u1, u2, ph) -total_G(gather_all(u1, u2), ph) - jac_ph(ph)

  if (I == 0L) {
    gather_1 <- function(u1) {
      lapply(seq_len(n_ent), \(e) anvl::nv_subset(u1, i32(sites$psi[[e]]$pos)))
    }
    obj_f1 <- function(u1, ph) -total_G(gather_1(u1), ph) - jac_ph(ph)
    hess_1 <- function(u1, ph) {
      G <- gather_1(u1)
      grad_g <- function(G) anvl::gradient(total_G, wrt = "G")(G, ph)$G
      pf <- anvl::pushforward(grad_g)(G)
      s_cols <- lapply(seq_len(n_pass), \(cc) {
        pf(lapply(seq_len(n_ent), \(e) anvl::nv_fill(if (prep$slot[e] == cc) 1 else 0, dim(G[[e]]))))
      })
      v11 <- lapply(pair_meta, \(pm) -s_cols[[pm$c1]][[pm$e2]])
      anvl::nv_subset_assign(anvl::nv_fill(0, P), h11_idx_i32,
        value = do.call(anvl::nv_concatenate, v11), update_fn = "add")
    }
    obj_l1 <- function(u1, ph) obj_f1(u1, ph) + 0.5 * anvl::nv_sum(log(hess_1(u1, ph)))
    fg_fn <- jit(function(u1, ph) {
      vg <- anvl::value_and_gradient(obj_f1, wrt = "u1")(u1, ph)
      list(f = vg$value, g1 = vg$grad$u1)
    })
    newton_fn <- jit(function(u1, ph, damp) {
      vg <- anvl::value_and_gradient(obj_f1, wrt = "u1")(u1, ph)
      h11_d <- hess_1(u1, ph) + damp
      list(f = vg$value, g1 = vg$grad$u1, d1 = vg$grad$u1 / h11_d, ld = anvl::nv_sum(log(h11_d)))
    })
    # 融合 4 步純 Newton 進單一 XLA 編譯圖，消掉 R ↔ PJRT 往返搬運
    newton4_fn <- jit(function(u1, ph) {
      for (k_s in seq_len(4L)) {
        vg <- anvl::value_and_gradient(obj_f1, wrt = "u1")(u1, ph)
        h11 <- hess_1(u1, ph)
        u1 <- u1 - vg$grad$u1 / h11
      }
      vg <- anvl::value_and_gradient(obj_f1, wrt = "u1")(u1, ph)
      h11 <- hess_1(u1, ph)
      list(u1 = u1, f = vg$value, g_max = anvl::nv_max(abs(vg$grad$u1)), ld = anvl::nv_sum(log(h11)))
    })
    gr_fn <- jit(function(u1, ph) {
      h11 <- hess_1(u1, ph)
      gl <- anvl::gradient(obj_l1, wrt = c("u1", "ph"))(u1, ph)
      v1 <- gl$u1 / h11
      cross_fun <- function(ph, u1, v1) anvl::nv_sum(anvl::gradient(obj_f1, wrt = "u1")(u1, ph)$u1 * v1)
      cr <- anvl::gradient(cross_fun, wrt = "ph")(ph, u1, v1)$ph
      flat <- function(g) do.call(anvl::nv_concatenate, lapply(prep$fixed, \(nm) anvl::nv_reshape(g[[nm]], prep$fixed_len[[nm]])))
      list(gr = flat(gl$ph) - flat(cr))
    })
    return(list(fg = fg_fn, newton = newton_fn, newton4 = newton4_fn, gr = gr_fn))
  }

  # 僅需 n_pass (= 2) 次 pushforward 即可建立精確的 (h11, H12, H22)
  hess_parts <- function(u1, u2, ph) {
    G <- gather_all(u1, u2)
    grad_g <- function(G) anvl::gradient(total_G, wrt = "G")(G, ph)$G
    pf <- anvl::pushforward(grad_g)(G)
    s_cols <- lapply(seq_len(n_pass), \(cc) {
      pf(lapply(seq_len(n_ent), \(e) anvl::nv_fill(if (prep$slot[e] == cc) 1 else 0, dim(G[[e]]))))
    })
    v11 <- list(); v12 <- list(); v22 <- list()
    for (pm in pair_meta) {
      s <- -s_cols[[pm$c1]][[pm$e2]]
      if (pm$kind == 1L) v11[[length(v11) + 1L]] <- s
      else if (pm$kind == 12L) v12[[length(v12) + 1L]] <- s
      else v22[[length(v22) + 1L]] <- s
    }
    h11 <- if (length(v11) > 0L) {
      anvl::nv_subset_assign(anvl::nv_fill(0, P), h11_idx_i32,
        value = do.call(anvl::nv_concatenate, v11), update_fn = "add")
    } else anvl::nv_fill(0, P)
    H12 <- if (length(v12) > 0L) {
      anvl::nv_reshape(anvl::nv_subset_assign(anvl::nv_fill(0, P * I), h12_idx_i32,
        value = do.call(anvl::nv_concatenate, v12), update_fn = "add"), c(P, I))
    } else anvl::nv_fill(0, c(P, I))
    H22 <- if (length(v22) > 0L) {
      h2 <- anvl::nv_reshape(anvl::nv_subset_assign(anvl::nv_fill(0, I * I), h22_idx_i32,
        value = do.call(anvl::nv_concatenate, v22), update_fn = "add"), c(I, I))
      (h2 + anvl::nv_transpose(h2)) / 2
    } else anvl::nv_fill(0, c(I, I))
    list(h11 = h11, H12 = H12, H22 = H22)
  }

  schur_S <- function(h11, H12, H22) {
    inv_h11 <- 1 / h11
    scaled <- H12 * anvl::nv_broadcast_to(anvl::nv_reshape(inv_h11, c(P, 1L)), c(P, I))
    S <- H22 - anvl::nv_crossprod(H12, scaled)
    (S + anvl::nv_transpose(S)) / 2
  }

  log_det_schur <- function(h11, S) {
    L_S <- anvl::nv_chol(S, lower = TRUE)
    anvl::nv_sum(log(h11)) + 2 * anvl::nv_sum(log(anvl::nv_extract_diag(L_S)))
  }

  schur_solve <- function(h11, H12, S, r1, r2) {
    r1_scaled <- r1 / h11
    rhs2 <- r2 - anvl::nv_reshape(anvl::nv_crossprod(H12, anvl::nv_reshape(r1_scaled, c(P, 1L))), I)
    v2 <- anvl::nv_reshape(anvl::nv_solve(S, anvl::nv_reshape(rhs2, c(I, 1L))), I)
    h12_v2 <- anvl::nv_reshape(anvl::nv_matmul(H12, anvl::nv_reshape(v2, c(I, 1L))), P)
    v1 <- (r1 - h12_v2) / h11
    list(v1 = v1, v2 = v2)
  }

  obj_l <- function(u1, u2, ph) {
    hp <- hess_parts(u1, u2, ph)
    S <- schur_S(hp$h11, hp$H12, hp$H22)
    obj_f(u1, u2, ph) + 0.5 * log_det_schur(hp$h11, S)
  }

  fg_fn <- jit(function(u1, u2, ph) {
    vg <- anvl::value_and_gradient(obj_f, wrt = c("u1", "u2"))(u1, u2, ph)
    list(f = vg$value, g1 = vg$grad$u1, g2 = vg$grad$u2)
  })

  newton_fn <- jit(function(u1, u2, ph, damp) {
    vg <- anvl::value_and_gradient(obj_f, wrt = c("u1", "u2"))(u1, u2, ph)
    hp <- hess_parts(u1, u2, ph)
    h11_d <- hp$h11 + damp
    H22_d <- hp$H22 + damp * eye_I
    S <- schur_S(h11_d, hp$H12, H22_d)
    sol <- schur_solve(h11_d, hp$H12, S, vg$grad$u1, vg$grad$u2)
    ld <- log_det_schur(h11_d, S)
    list(f = vg$value, g1 = vg$grad$u1, g2 = vg$grad$u2, d1 = sol$v1, d2 = sol$v2, ld = ld)
  })

  # 融合 4 步純 Schur Newton 進單一 XLA 編譯圖，消掉 R ↔ PJRT 往返搬運
  newton4_fn <- jit(function(u1, u2, ph) {
    for (k_s in seq_len(4L)) {
      vg <- anvl::value_and_gradient(obj_f, wrt = c("u1", "u2"))(u1, u2, ph)
      hp <- hess_parts(u1, u2, ph)
      S <- schur_S(hp$h11, hp$H12, hp$H22)
      sol <- schur_solve(hp$h11, hp$H12, S, vg$grad$u1, vg$grad$u2)
      u1 <- u1 - sol$v1
      u2 <- u2 - sol$v2
    }
    vg <- anvl::value_and_gradient(obj_f, wrt = c("u1", "u2"))(u1, u2, ph)
    hp <- hess_parts(u1, u2, ph)
    S <- schur_S(hp$h11, hp$H12, hp$H22)
    ld <- log_det_schur(hp$h11, S)
    g1m <- anvl::nv_max(abs(vg$grad$u1))
    g2m <- anvl::nv_max(abs(vg$grad$u2))
    g_max <- anvl::nv_ifelse(g1m > g2m, g1m, g2m)
    list(u1 = u1, u2 = u2, f = vg$value, g_max = g_max, ld = ld)
  })

  gr_fn <- jit(function(u1, u2, ph) {
    hp <- hess_parts(u1, u2, ph)
    S <- schur_S(hp$h11, hp$H12, hp$H22)
    gl <- anvl::gradient(obj_l, wrt = c("u1", "u2", "ph"))(u1, u2, ph)
    sol <- schur_solve(hp$h11, hp$H12, S, gl$u1, gl$u2)
    cross_fun <- function(ph, u1, u2, v1, v2) {
      g <- anvl::gradient(obj_f, wrt = c("u1", "u2"))(u1, u2, ph)
      anvl::nv_sum(g$u1 * v1) + anvl::nv_sum(g$u2 * v2)
    }
    cr <- anvl::gradient(cross_fun, wrt = "ph")(ph, u1, u2, sol$v1, sol$v2)$ph
    flat <- function(g) do.call(anvl::nv_concatenate, lapply(prep$fixed, \(nm) anvl::nv_reshape(g[[nm]], prep$fixed_len[[nm]])))
    list(gr = flat(gl$ph) - flat(cr))
  })

  list(fg = fg_fn, newton = newton_fn, newton4 = newton4_fn, gr = gr_fn)
}

anvl_schur_obj <- function(model, device = "cpu") {
  anvl_require()
  dev <- match.arg(device, c("cpu", "cuda"))
  ce <- anvl_cache_env(model)
  if (is.null(ce$schur_prep)) ce$schur_prep <- anvl_schur_prepare(model)
  prep <- ce$schur_prep
  skey <- paste0("schur_core_", dev)
  if (is.null(ce[[skey]])) ce[[skey]] <- with_anvl_device(dev, anvl_dt(anvl_schur_core(prep)))
  core <- ce[[skey]]
  P <- prep$P
  I <- prep$I
  K_tot <- P + I
  par0 <- model$obj$par
  par_names <- prep$par_names
  fixed <- prep$fixed
  const_log2pi <- 0.5 * K_tot * log(2 * pi)

  ph_of <- function(p) {
    with_anvl_device(dev, lapply(stats::setNames(fixed, fixed), \(nm) {
      v <- unname(p[par_names == nm])
      if (length(v) == 1L) anvl_s64(v) else anvl_f64(v)
    }))
  }

  memo <- new.env(parent = emptyenv())
  memo$u1 <- numeric(P)
  memo$u2 <- numeric(I)
  memo$key <- NULL
  memo$f <- NA_real_
  memo$ld <- NA_real_
  memo$ok <- FALSE

  inner <- function(p) {
    key <- as.numeric(p)
    if (!is.null(memo$key) && identical(memo$key, key)) return(memo)
    ph <- ph_of(key)
    u1 <- memo$u1
    u2 <- memo$u2
    run_fg <- function(a1, a2) with_anvl_device(dev, if (I == 0L) core$fg(anvl_f64(a1), ph) else core$fg(anvl_f64(a1), anvl_f64(a2), ph))
    run_nw <- function(a1, a2, d) with_anvl_device(dev, if (I == 0L) core$newton(anvl_f64(a1), ph, anvl_s64(d)) else core$newton(anvl_f64(a1), anvl_f64(a2), ph, anvl_s64(d)))
    run_nw4 <- function(a1, a2) with_anvl_device(dev, if (I == 0L) core$newton4(anvl_f64(a1), ph) else core$newton4(anvl_f64(a1), anvl_f64(a2), ph))

    # 快速通道：先跑融合 4 步 XLA Newton（最多 2 輪 = 8 步，1–2 次呼叫即可收斂，免逐次 R↔PJRT 搬運）
    ok <- FALSE
    f_fin <- NA_real_
    ld_fin <- NA_real_
    if (!is.null(core$newton4)) {
      u1_f <- u1
      u2_f <- u2
      for (blk in seq_len(2L)) {
        rf <- tryCatch(anvl_dt(run_nw4(u1_f, u2_f)), error = function(e) NULL)
        if (is.null(rf)) break
        gm <- as.numeric(anvl::as_array(rf$g_max))
        fv <- as.numeric(anvl::as_array(rf$f))
        ldv <- as.numeric(anvl::as_array(rf$ld))
        if (!is.finite(gm) || !is.finite(fv) || !is.finite(ldv)) break
        u1_f <- as.numeric(anvl::as_array(rf$u1))
        if (I > 0L) u2_f <- as.numeric(anvl::as_array(rf$u2))
        if (gm < 1e-9) {
          u1 <- u1_f; u2 <- u2_f
          f_fin <- fv; ld_fin <- ldv; ok <- TRUE
          break
        }
        if (gm < 1e-1) {
          u1 <- u1_f; u2 <- u2_f
        } else {
          break
        }
      }
    }
    if (ok) {
      memo$u1 <- u1; memo$u2 <- u2
      memo$key <- key; memo$f <- f_fin; memo$ld <- ld_fin; memo$ok <- TRUE
      return(memo)
    }

    # 僅當暖啟動非零且失穩（非有限值）時才重試原點，避免每次外層求值多跑一次 fg
    has_warm <- any(u1 != 0) || (I > 0L && any(u2 != 0))
    if (has_warm) {
      rc <- anvl_dt(run_fg(u1, u2))
      fc <- as.numeric(anvl::as_array(rc$f))
      if (!is.finite(fc)) {
        u1 <- numeric(P)
        u2 <- numeric(I)
      }
    }

    damp <- 0
    for (it in seq_len(60L)) {
      res <- NULL
      d_try <- damp
      for (att in seq_len(10L)) {
        r_try <- tryCatch(anvl_dt(run_nw(u1, u2, d_try)), error = function(e) NULL)
        if (!is.null(r_try)) {
          ld_t <- as.numeric(anvl::as_array(r_try$ld))
          d1_t <- as.numeric(anvl::as_array(r_try$d1))
          d2_t <- if (I > 0L) as.numeric(anvl::as_array(r_try$d2)) else numeric(0)
          if (is.finite(ld_t) && all(is.finite(d1_t)) && all(is.finite(d2_t))) {
            res <- list(f = as.numeric(anvl::as_array(r_try$f)),
              g1 = as.numeric(anvl::as_array(r_try$g1)),
              g2 = if (I > 0L) as.numeric(anvl::as_array(r_try$g2)) else numeric(0),
              d1 = d1_t, d2 = d2_t, ld = ld_t, damp = d_try)
            break
          }
        }
        d_try <- if (d_try == 0) 1e-6 else d_try * 100
      }
      if (is.null(res)) break
      g_max <- if (I > 0L) max(max(abs(res$g1)), max(abs(res$g2))) else max(abs(res$g1))
      if (is.finite(g_max) && g_max < 1e-9 && res$damp == 0) {
        ok <- TRUE
        f_fin <- res$f
        ld_fin <- res$ld
        break
      }
      slope <- sum(res$g1 * res$d1) + if (I > 0L) sum(res$g2 * res$d2) else 0
      if (!is.finite(slope) || slope <= 0) {
        damp <- if (res$damp == 0) 1e-4 else res$damp * 100
        next
      }
      a <- 1.0
      acc <- FALSE
      for (ls in seq_len(16L)) {
        u1_n <- u1 - a * res$d1
        u2_n <- if (I > 0L) u2 - a * res$d2 else numeric(0)
        rn <- anvl_dt(run_fg(u1_n, u2_n))
        fn_v <- as.numeric(anvl::as_array(rn$f))
        if (is.finite(fn_v) && fn_v <= res$f - 1e-4 * a * slope + 1e-12 * abs(res$f)) {
          u1 <- u1_n
          u2 <- u2_n
          acc <- TRUE
          break
        }
        a <- a * 0.5
      }
      if (!acc) {
        damp <- if (res$damp == 0) 1e-4 else res$damp * 100
        if (damp > 1e8) break
        next
      }
      damp <- if (res$damp > 0) res$damp / 100 else 0
      if (damp < 1e-8) damp <- 0
      step_max <- if (I > 0L) max(max(abs(a * res$d1)), max(abs(a * res$d2))) else max(abs(a * res$d1))
      if (step_max < 1e-10 && g_max < 1e-6) {
        r_fin <- anvl_dt(run_nw(u1, u2, 0))
        f_fin <- as.numeric(anvl::as_array(r_fin$f))
        ld_fin <- as.numeric(anvl::as_array(r_fin$ld))
        ok <- is.finite(f_fin) && is.finite(ld_fin)
        break
      }
    }
    if (ok) {
      memo$u1 <- u1
      memo$u2 <- u2
    }
    memo$key <- key
    memo$f <- f_fin
    memo$ld <- ld_fin
    memo$ok <- ok
    memo
  }

  env <- new.env(parent = emptyenv())
  env$map <- eng_map(model$obj)
  env$random <- integer(0)
  env$last.par <- par0
  env$parList <- function(x = par0, par = NULL) {
    st <- inner(x)
    pl <- model$obj$env$parList(x)
    if (isTRUE(st$ok)) {
      pl[[prep$u1_name]][model$idx[[prep$u1_name]]] <- st$u1
      if (I > 0L) pl[[prep$u2_name]][model$idx[[prep$u2_name]]] <- st$u2
    }
    pl
  }

  fn <- function(p = par0) {
    env$last.par <- stats::setNames(as.numeric(p), names(par0))
    st <- inner(p)
    if (!isTRUE(st$ok)) return(NaN)
    st$f + 0.5 * st$ld - const_log2pi
  }

  gr <- function(p = par0) {
    env$last.par <- stats::setNames(as.numeric(p), names(par0))
    st <- inner(p)
    if (!isTRUE(st$ok)) return(matrix(NaN, 1L, length(p)))
    gr_r <- with_anvl_device(dev, if (I == 0L) {
      anvl_dt(core$gr(anvl_f64(st$u1), ph_of(as.numeric(p))))
    } else {
      anvl_dt(core$gr(anvl_f64(st$u1), anvl_f64(st$u2), ph_of(as.numeric(p))))
    })
    gv <- as.numeric(anvl::as_array(gr_r$gr))
    matrix(gv, 1L)
  }

  list(par = par0, fn = fn, gr = gr, env = env, jaba_laplace = TRUE, jaba_anvl_schur = TRUE)
}
