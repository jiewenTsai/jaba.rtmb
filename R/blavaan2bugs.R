# blavaan → BUGS：用 blavaan 的 JAGS 匯出（target = "jags"），程式碼本身不改，只做 jaba 剖析需要的轉接

#' Translate a blavaan model into BUGS code for jaba
#'
#' Calls blavaan with `target = "jags", mcmcfile = TRUE, do.fit = FALSE`, reads
#' the JAGS model and data blavaan writes, and adapts them for jaba's BUGS reader:
#'
#' 1. `model { ... }` becomes a `{ ... }` expression;
#' 2. data arrays that contain `NA` (JAGS "partially observed" arrays such as
#'    `lambda`, `theta`, `psi`, `nu`, `alpha`) become deterministic assignments
#'    of their non-`NA` entries;
#' 3. non-scalar names get explicit index ranges (`iden` becomes
#'    `iden[1:3, 1:3]`).
#'
#' The JAGS statements themselves are not edited. Layers: `parvec` (and `ibpsi`
#' when blavaan uses a Wishart prior for the factor precision) are outer
#' parameters; the latent variables `eta` are integrated out by Laplace, which
#' is exact for continuous indicators.
#'
#' Only continuous indicators are possible: blavaan supports ordinal variables
#' only for its Stan targets.
#'
#' @param model lavaan model syntax.
#' @param data A data frame.
#' @param fun blavaan fitting function: `"bsem"`, `"bcfa"` or `"bgrowth"`.
#' @param ... Further arguments for the blavaan function (for example `group`).
#' @return An object of class `jaba_bugs`, accepted by `jaba()`.
#' @noRd
blavaan2bugs <- function(model, data, fun = c("bsem", "bcfa", "bgrowth"), ...) {
  if (!requireNamespace("blavaan", quietly = TRUE)) stop("blavaan2bugs: install the blavaan package")
  # 沒有 runjags 時 blavaan 不報錯，改用 rstan，就不會寫出 JAGS 檔
  if (!requireNamespace("runjags", quietly = TRUE)) {
    stop("blavaan2bugs: install the runjags package; without it blavaan does not write JAGS code", call. = FALSE)
  }
  fun <- match.arg(fun)
  out_dir <- tempfile("jaba_blav_")
  dir.create(out_dir)
  old <- setwd(out_dir)
  on.exit(setwd(old), add = TRUE)
  # bcfa()/bsem() 內部用 eval(mc, parent.frame()) 找 blavaan()，所以在以 blavaan 命名空間為父的環境裡呼叫
  blav_call <- as.call(c(list(as.name(fun)), list(model, data = data, target = "jags", mcmcfile = TRUE,
    do.fit = FALSE), list(...)))
  invisible(eval(blav_call, envir = new.env(parent = asNamespace("blavaan"))))
  env <- new.env()
  load(file.path(out_dir, "lavExport", "semjags.rda"), envir = env)
  jt <- env$jagtrans
  conv <- jags_to_bugs(jt$model, jt$data)
  inits <- jt$inits[[1]]
  n_lv <- latent_count(jt$model)
  random <- character()
  if (n_lv > 0) {
    inits$eta <- matrix(0, conv$constants$N, n_lv)
    random <- "eta"
  }
  pd_par <- intersect("ibpsi", names(inits))
  structure(list(code = conv$code, code_text = conv$code_text, data = conv$data, constants = conv$constants,
    inits = inits, layers = list(fixed = c("parvec", pd_par), random = random, pd_par = pd_par),
    source = list(type = "blavaan", jags = jt$model, partable = jt$pxpartable, rho_tab = rho_table(jt$model),
      model = model)),
    class = "jaba_bugs")
}

#' @export
print.jaba_bugs <- function(x, ...) {
  cat("BUGS code translated from", x$source$type, "\n")
  cat("  fixed:", paste(x$layers$fixed, collapse = ", "), "; random:", paste(x$layers$random, collapse = ", "),
    "; pd_par:", paste(x$layers$pd_par, collapse = ", "), "\n")
  cat("  residual-covariance correlations (phantom rho):", NROW(x$source$rho_tab), "\n")
  cat("  use cat(x$code_text) to read the code\n")
  invisible(x)
}

# JAGS 文字與資料 → { ... } 語法樹、data、constants
jags_to_bugs <- function(model_txt, dat) {
  txt <- sub("^\\s*model\\s*\\{", "{", model_txt)
  partial <- names(dat)[vapply(dat, \(x) is.array(x) && anyNA(x), logical(1))]
  extra <- unlist(lapply(partial, \(nm) {
    a <- dat[[nm]]
    w <- which(!is.na(a), arr.ind = TRUE)
    if (length(w) == 0) return(character(0))
    w <- matrix(w, ncol = length(dim(a)))
    vapply(seq_len(nrow(w)), \(r) {
      sprintf("  %s[%s] <- %.17g", nm, paste(w[r, ], collapse = ", "), a[w[r, , drop = FALSE]])
    }, character(1))
  }))
  for (nm in setdiff(names(dat), partial)) {
    dm <- dim(dat[[nm]])
    if (is.null(dm) && length(dat[[nm]]) > 1) dm <- length(dat[[nm]])
    if (is.null(dm)) next
    rng <- paste(sprintf("1:%d", dm), collapse = ", ")
    pat <- sprintf("\\b%s\\b(?!\\s*\\[)", gsub(".", "\\.", nm, fixed = TRUE))
    txt <- gsub(pat, sprintf("%s[%s]", nm, rng), txt, perl = TRUE)
  }
  close_at <- max(gregexpr("\\}", txt)[[1]])
  txt <- paste0(substr(txt, 1, close_at - 1), "  # fixed values (were NA-containing data arrays)\n",
    paste(extra, collapse = "\n"), "\n}\n")
  code <- parse(text = txt)[[1]]
  lhs_pat <- "[A-Za-z_.][A-Za-z0-9_.]*(?=(\\[[^]]*\\])?\\s*~)"
  lhs_stoch <- unique(regmatches(txt, gregexpr(lhs_pat, txt, perl = TRUE))[[1]])
  keep <- setdiff(names(dat), partial)
  is_data <- keep %in% lhs_stoch
  list(code = code, code_text = txt, data = dat[keep[is_data]], constants = dat[keep[!is_data]])
}

latent_count <- function(model_txt) {
  hits <- regmatches(model_txt, gregexpr("eta\\[i,\\s*(\\d+)\\]", model_txt))[[1]]
  if (length(hits) == 0) return(0L)
  max(as.integer(sub("eta\\[i,\\s*(\\d+)\\]", "\\1", hits)))
}

# 殘差共變的幻影相關：rho[r, c, 1] <- -1 + 2*parvec[k]
rho_table <- function(model_txt) {
  lines <- strsplit(model_txt, "\n")[[1]]
  pat <- "^\\s*rho\\[(\\d+),(\\d+),(\\d+)\\]\\s*<-\\s*-1 \\+ 2\\*parvec\\[(\\d+)\\]"
  hit <- grep(pat, lines, value = TRUE, perl = TRUE)
  if (length(hit) == 0) return(NULL)
  tab <- do.call(rbind, lapply(hit, \(ln) as.integer(regmatches(ln, regexec(pat, ln, perl = TRUE))[[1]][2:5])))
  colnames(tab) <- c("row", "col", "group", "k")
  tab
}

# 兩階段 ML：blavaan 的 ρ 寫法 sign(ρ)·sqrt(|ρ|θ) 在 ρ = 0 不可微，預設起點正好是 ρ = 0
#   第一階段 ρ 固定 1e−4，估其他參數；第二階段用 Laplace 眾數算觀察變數殘差，殘差相關 × shrink 當 ρ 起點
blavaan_two_stage <- function(model, shrink = 0.8, control = list()) {
  rho_tab <- model$source$rho_tab
  input <- model$input
  data_all <- merged_input(input, "data")
  lay <- model$layers
  t0 <- proc.time()[["elapsed"]]
  pos <- model$idx$parvec
  inits1 <- merged_input(input, "inits")
  inits1$parvec[rho_tab[, "k"]] <- 0.5 + 0.5e-4
  free_pos <- seq_along(pos)
  free_pos[match(rho_tab[, "k"], pos)] <- NA
  keep <- rep(TRUE, length(model$obj$par))
  keep[names(model$obj$par) == "parvec"] <- !is.na(free_pos)
  # 從使用者原本的輸入重建，只改起始值、map 與上下界（其他選項如 sr、log_par 都保留）
  args1 <- utils::modifyList(input, list(inits = inits1, bayes = isTRUE(model$bayes), lower = model$lower[keep],
    upper = model$upper[keep]))
  args1$map <- c(input$map[setdiff(names(input$map), "parvec")], list(parvec = factor(free_pos)))
  m1 <- do.call(jaba_build_code, args1, quote = TRUE)
  fit1 <- jaba_ml(m1, start = m1$obj$par, control = control)
  ir1 <- m1$ir
  vals <- jaba_values(fit1)
  values <- utils::modifyList(ir1$values, vals)
  if (length(lay$random) > 0) {
    rv <- lay$random[1]
    values[[rv]][m1$idx[[rv]]] <- m1$obj$env$parList(fit1$par, m1$obj$env$last.par.best)[[rv]]
  }
  values <- ir_calculate(ir1, which(!ir1$row_stoch), values)
  obs <- names(data_all)
  y_mat <- sapply(obs, \(v) data_all[[v]])
  resid <- y_mat - values$mu[, seq_along(obs)]
  rho0 <- apply(rho_tab, 1, \(rw) suppressWarnings(stats::cor(resid[, rw[["row"]]], resid[, rw[["col"]]],
    use = "pairwise.complete.obs")))
  rho0[is.na(rho0)] <- 0.05
  inits2 <- merged_input(input, "inits")
  for (v in names(vals)) inits2[[v]] <- vals[[v]]
  inits2$parvec[rho_tab[, "k"]] <- (shrink * rho0 + 1) / 2
  if (length(lay$random) > 0) inits2[[lay$random[1]]] <- values[[lay$random[1]]]
  m2 <- do.call(jaba_build_code, utils::modifyList(input, list(inits = inits2, bayes = isTRUE(model$bayes),
    lower = model$lower, upper = model$upper)), quote = TRUE)
  m2$source <- model$source
  fit2 <- jaba_ml(m2, start = m2$obj$par, control = control)
  fit2$sec_fit <- proc.time()[["elapsed"]] - t0
  fit2$stage1 <- list(nll = fit1$nll, rho_start = shrink * rho0)
  fit2
}

#' Estimates of a blavaan-translated model in lavaan's parameter names
#'
#' Variances are returned as variances (not precisions); residual covariances
#' are rebuilt from blavaan's phantom correlations,
#' `rho * sqrt(theta_rr * theta_cc)`.
#'
#' @param fit A `jaba_fit` from a `blavaan2bugs()` model, or a `jaba_bayes`
#'   (then evaluated at its posterior mode unless `par` is given).
#' @param par Optional outer parameter vector on the scale of
#'   `model$obj$par` (for example one row of `jaba_draws()`), used instead of
#'   the estimate.
#' @return A data frame with `lhs`, `op`, `rhs`, `group`, `free`, `est`.
#' @noRd
blavaan_estimates <- function(fit, par = NULL) {
  if (!is.null(par) || !inherits(fit, "jaba_fit")) {
    if (is.null(par)) par <- fit[["mode"]]
    if (is.null(par)) stop("blavaan_estimates: give `par` (this result stores no mode)")
    par <- stats::setNames(as.numeric(par), names(fit$model$obj$par))
    fit <- structure(list(model = fit$model, par = par), class = "jaba_fit")
  }
  model <- fit$model
  ir <- model$ir
  values <- ir_calculate(ir, param_rows(model), utils::modifyList(ir$values, jaba_values(fit)))
  pt <- model$source$partable
  # 只留 lavaan 使用者層的列：去掉幻影變數與 *star 矩陣（殘差共變拆出幻影後剩下的部分），
  # 同一參數重複出現時保留 lavaan 的 theta/psi 那一列
  pt <- pt[pt$op %in% c("=~", "~", "~~", "~1") & !is.na(pt$mat) & pt$mat != "", ]
  pt <- pt[!grepl("star$", pt$mat) & !grepl("^\\.phant", pt$lhs) & !grepl("^\\.phant", pt$rhs), ]
  pt <- pt[!duplicated(pt[, c("lhs", "op", "rhs", "group")], fromLast = TRUE), ]
  node_val <- function(mat, r, cc, g) {
    if (!mat %in% names(ir$vars)) return(NA_real_)
    a <- values[[mat]]
    if (length(dim(a)) == 3) return(a[r, cc, g])
    if (length(dim(a)) == 2) return(a[r, cc])
    a[r]
  }
  est <- vapply(seq_len(nrow(pt)), \(i) {
    r <- pt$row[i]
    cc <- pt$col[i]
    g <- pt$group[i]
    mat <- pt$mat[i]
    off_diag <- pt$op[i] == "~~" && pt$lhs[i] != pt$rhs[i]
    if (off_diag && mat == "theta") {
      rho <- node_val("rho", r, cc, g)
      if (is.na(rho)) rho <- node_val("rho", cc, r, g)
      return(rho * sqrt(node_val("theta", r, r, g) * node_val("theta", cc, cc, g)))
    }
    v <- node_val(mat, r, cc, g)
    if (is.na(v) && off_diag && mat == "psi") {
      rho <- node_val("lvrho", r, cc, g)
      if (is.na(rho)) rho <- node_val("lvrho", cc, r, g)
      v <- rho * sqrt(node_val("psi", r, r, g) * node_val("psi", cc, cc, g))
    }
    v
  }, numeric(1))
  data.frame(lhs = pt$lhs, op = pt$op, rhs = pt$rhs, group = pt$group, free = pt$free, est = est)
}

# 只算 lavaan 參數矩陣（lambda、theta、psi、rho …）與它們上游的決定性列；結果快取在模型環境
param_rows <- function(model) {
  env <- environment(model$f)
  if (!is.null(env$.param_rows)) return(env$.param_rows)
  ir <- model$ir
  mats <- c("lambda", "theta", "psi", "rho", "lvrho", "nu", "alpha", "beta", "thetastar", "psistar", "lambdastar")
  targets <- ir_var_rows(ir, intersect(mats, names(ir$vars)))
  targets <- targets[!ir$row_stoch[targets]]
  upstream <- ir_ancestors(ir, targets)
  rows <- unique(c(upstream[!ir$row_stoch[upstream]], targets))
  assign(".param_rows", rows, envir = env)
  rows
}

#' Posterior summaries of a blavaan-translated model in lavaan's names
#'
#' Each draw of the outer parameters (from `jaba_draws()`) is mapped to
#' lavaan's parameters with `blavaan_estimates()`; the result gives posterior
#' means, SDs and 95% intervals comparable with `blavaan::parameterEstimates()`
#' of an MCMC fit.
#'
#' @param x A `jaba_bayes` from a `blavaan2bugs()` model.
#' @param n Number of draws used.
#' @param ... Passed to `jaba_draws()`.
#' @return A data frame with `lhs`, `op`, `rhs`, `group`, `free`, `mean`,
#'   `sd`, `q025`, `q975`.
#' @noRd
blavaan_posterior <- function(x, n = 1000, ...) {
  draws <- jaba_draws(x, n = n, ...)
  draws <- draws[seq_len(min(n, nrow(draws))), , drop = FALSE]
  info <- blavaan_estimates(x, par = x$model$obj$par)
  est <- vapply(seq_len(nrow(draws)), \(r) blavaan_estimates(x, par = draws[r, ])$est, numeric(nrow(info)))
  data.frame(info[, c("lhs", "op", "rhs", "group", "free")], mean = rowMeans(est), sd = apply(est, 1, stats::sd),
    q025 = apply(est, 1, stats::quantile, 0.025), q975 = apply(est, 1, stats::quantile, 0.975))
}

# 使用者輸入的 data 或 inits，併上 jaba_bugs 規格裡的（jaba() 內部做同樣的合併）
merged_input <- function(input, what) {
  x <- input[[what]]
  if (inherits(input$code, "jaba_bugs")) x <- utils::modifyList(input$code[[what]], x)
  x
}
