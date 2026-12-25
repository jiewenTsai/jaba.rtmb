# 標準的 S3 方法：nobs、anova、貝氏結果的 summary 與 vcov、simulate，以及還沒有實作的 fitted、residuals

#' Number of independent units
#'
#' The number of independent units of the likelihood: the smallest groups of
#' latent variables that the data connect (persons in an IRT model, clusters
#' in a random-intercept model; [jaba_casewise()]`$units` lists them), counting
#' only units with data. Observed rows that depend on no latent variable count
#' one each, so without latent variables it is the number of observed data
#' nodes (a model with two outcomes per person has two nodes per person).
#'
#' When a shared effect connects all data into one unit (random items, crossed
#' effects), each latent variable is taken alone and the largest number of
#' units is used: persons, in an IRT model with random items and more persons
#' than items. When that is 1 too (a ridge prior on regression weights), it is
#' the number of observed data nodes. `BIC()` uses this number; give `n` to
#' [jaba_fit_indices()] to use another one.
#'
#' @param object A `jaba_fit`.
#' @param ... Unused.
#' @return An integer.
#' @export
nobs.jaba_fit <- function(object, ...) {
  model <- object$model
  if (is.null(model$ir)) stop("nobs: needs a model built from jaba_model() code", call. = FALSE)
  ir <- model$ir
  lay <- model$layers
  # 設限用的 dinterval 列只是 y 的另一種寫法，不是另一筆資料：y 是 NA 的那些列才算
  dint <- vapply(ir$decls, \(d) identical(d$dist, "dinterval"), logical(1))
  data_row <- ir$row_obs
  if (any(dint)) {
    rows_d <- which(ir$row_obs & dint[ir$row_decl])
    has_y <- vapply(rows_d, \(g) any(ir$row_obs[ir_stoch_parents(ir, g)]), logical(1))
    data_row[rows_d[has_y]] <- FALSE
  }
  n_rows <- sum(data_row)
  latent <- c(lay$random, lay$sr)
  if (length(c(latent, lay$marginalize)) == 0) return(as.integer(n_rows))
  count <- function(latent, marginalize) {
    gid <- unit_labels(ir, latent, marginalize, model$idx)$unit_gid[data_row]
    c(units = length(unique(gid[!is.na(gid)])), alone = sum(is.na(gid)))
  }
  n <- count(latent, lay$marginalize)
  if (sum(n) > 1 || n_rows <= 1) return(as.integer(sum(n)))
  one <- c(lapply(latent, \(v) count(v, character())), lapply(lay$marginalize, \(v) count(character(), v)))
  best <- max(vapply(one, `[[`, numeric(1), "units"))
  as.integer(if (best > 1) best else n_rows)
}

#' Likelihood-ratio tests of nested fits
#'
#' Compares nested `jaba_ml()` fits of the same data, ordered by the number of
#' parameters: -2 log-likelihood difference, its degrees of freedom and the
#' chi-square p-value, with AIC and BIC.
#'
#' The p-value assumes the restriction is in the interior of the parameter
#' space. Testing a variance or standard deviation against 0 puts it on the
#' edge, where the reference is a chi-bar-square mixture (for one variance,
#' halve the p-value). The fits must integrate the latent variables in the
#' same way: -logLik from Laplace, adaptive quadrature and a fixed grid
#' differ by the integration error.
#'
#' The integration error is not neutral between the fits. With too few
#' quadrature points the log-likelihoods are biased low by amounts that
#' differ between the fits, and the test can then accept a spurious extra
#' factor (Schilling & Bock, 2005, Tables 5-8). Before comparing adaptive-quadrature fits, check that
#' `fit$quad_check` reports a shift well below 0.1 SEs for each fit (it is
#' computed by default), or refit both with more points (`quadrature(points = )`) and
#' confirm the log-likelihoods do not change.
#'
#' @param object A `jaba_fit`.
#' @param ... Further `jaba_fit` objects.
#' @return A data frame with class `anova`.
#' @export
anova.jaba_fit <- function(object, ...) {
  fits <- c(list(object), list(...))
  if (length(fits) < 2) stop("anova: give two or more nested jaba_ml() fits", call. = FALSE)
  for (f in fits) {
    if (!inherits(f, "jaba_fit")) stop("anova: every argument must be a jaba_ml() fit", call. = FALSE)
    if (isTRUE(f$model$bayes)) {
      stop("anova: a fit with priors does not maximize the likelihood, so the test does not apply; compare AIC() or ",
        "BIC(), or fit with method = \"ml\"", call. = FALSE)
    }
    if (!is.null(f$weights)) stop("anova: weighted fits give a pseudo-likelihood; the test does not apply", call. = FALSE)
    if (inherits(f, "jaba_vi")) stop("anova: a jaba_vi() fit has an ELBO, not a log-likelihood", call. = FALSE)
  }
  how <- vapply(fits, integration_label, character(1))
  if (length(unique(how)) > 1) {
    warning("anova: the fits integrate the latent variables differently (", paste(unique(how), collapse = "; "),
      "), so their -logLik also differ by the integration error", call. = FALSE)
  }
  n_par <- vapply(fits, \(f) length(f$par), numeric(1))
  ord <- order(n_par)
  fits <- fits[ord]
  n_par <- n_par[ord]
  ll <- vapply(fits, \(f) -f$nll, numeric(1))
  n_obs <- vapply(fits, \(f) tryCatch(nobs(f), error = function(e) NA_integer_), integer(1))
  chisq <- c(NA, 2 * diff(ll))
  df <- c(NA, diff(n_par))
  p <- ifelse(!is.na(df) & df > 0, stats::pchisq(pmax(chisq, 0), df, lower.tail = FALSE), NA_real_)
  calls <- as.character(sys.call())[-1]
  out <- data.frame(npar = n_par, logLik = ll, AIC = -2 * ll + 2 * n_par, BIC = -2 * ll + log(n_obs) * n_par,
    Chisq = chisq, Df = df, `Pr(>Chisq)` = p, check.names = FALSE,
    row.names = if (length(calls) == length(fits)) calls[ord] else paste0("fit", ord))
  structure(out, heading = "Likelihood-ratio tests (jaba_ml fits)\n", class = c("anova", "data.frame"))
}

# 積分方式的簡短描述（anova 用來比較）
integration_label <- function(fit) {
  model <- fit$model
  lay <- model$layers
  if (inherits(fit, "jaba_vi")) return("variational")
  parts <- c(
    if (length(lay$sr) > 0) {
      if (!is.null(model$sr_adaptive)) sprintf("quadrature %d pts", model$sr_adaptive) else
        if (isTRUE(model$sr_laplace)) "Laplace" else "grid"
    },
    if (length(lay$random) > 0) "Laplace",
    if (length(lay$marginalize) > 0) "sum")
  if (length(parts) == 0) "none" else paste(parts, collapse = " + ")
}

#' Summary of a Bayesian result
#'
#' @param object A `jaba_bayes` from [jaba_elgm()] or [jaba_mcmc()].
#' @param scale `"estimation"` (default): the summary on the estimation scale
#'   (`log(v)` for positive parameters). `"original"`: the same table with the
#'   rows of positive parameters on their own scale (posterior means and SDs
#'   of `v`, not `exp()` of those of `log(v)`).
#' @param ... Unused.
#' @return A data frame.
#' @export
summary.jaba_bayes <- function(object, scale = c("estimation", "original"), ...) {
  scale <- match.arg(scale)
  out <- object$summary
  orig <- object$summary_orig
  if (scale == "estimation" || is.null(orig)) return(out)
  # log(v) 的列換成 v 的列，其餘不變
  key <- sub("^log\\((.*)\\)$", "\\1", out$par)
  hit <- match(key, orig$par)
  rows <- lapply(seq_len(nrow(out)), \(i) {
    if (is.na(hit[i])) return(out[i, , drop = FALSE])
    r <- out[i, , drop = FALSE]
    shared <- intersect(names(orig), names(r))
    r[shared] <- orig[hit[i], shared]
    r[setdiff(names(r), shared)] <- NA
    r
  })
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}

#' Posterior covariance of the outer parameters
#'
#' On the estimation scale: from the quadrature for `jaba_elgm(k > 1)`, from
#' the draws otherwise.
#'
#' @param object A `jaba_bayes`.
#' @param ... Unused.
#' @return A square matrix labelled like the summary.
#' @export
vcov.jaba_bayes <- function(object, ...) {
  labels <- outer_labels(object$model)
  d <- length(labels)
  if (is.null(object$draws) && !is.null(object$quad) && isTRUE(object$k > 1)) {
    m1 <- jaba_moment(object, identity)
    m2 <- matrix(jaba_moment(object, \(p) as.vector(tcrossprod(p))), d, d)
    v <- m2 - tcrossprod(m1)
  } else {
    v <- stats::cov(jaba_draws(object))
  }
  dimnames(v) <- list(labels, labels)
  v
}

#' Simulate data from a fitted model
#'
#' Draws new data sets from the model at the estimate. Outer parameters stay
#' at the estimate (the posterior mode for Bayesian fits); every latent
#' variable is drawn again from its distribution for every data set:
#' Laplace and grid-integrated effects, and discrete latent variables
#' that are summed out (`enumerate()`, e.g. latent classes).
#'
#' Two engines draw the same thing:
#' * `"rtmb"`: RTMB's `obj$simulate()`. The observed variables are marked
#'   with `RTMB::OBS()` in the generated objective, so
#'   `RTMB::checkConsistency(fit$model$obj)` also works (a check of the
#'   Laplace approximation). It does not draw summed-out discrete latent
#'   variables or truncated variables correctly, so these models use `"ir"`;
#'   it also cannot draw `dcat` data or multivariate normal data grouped by
#'   rows.
#' * `"ir"`: jaba's own forward sampling over the model's declarations in
#'   computation order. It covers those models too.
#' * `"auto"` (default) uses `"rtmb"` and falls back to `"ir"` when RTMB
#'   cannot simulate the model.
#'
#' `loglik()` outcomes, flat priors on latent variables and registered
#' densities without a sampler cannot be simulated (an error).
#'
#' @param object A `jaba_fit`.
#' @param nsim Number of data sets.
#' @param seed Optional seed; the random number state is restored afterwards.
#' @param random Also return the drawn latent variables.
#' @param engine `"auto"`, `"rtmb"` or `"ir"` (see Details).
#' @param ... Unused.
#' @return A list of `nsim` data sets. Each is a named list of the observed
#'   variables in the shape of the data (and of the latent variables with
#'   `random = TRUE`). The attribute `engine` says which engine drew them.
#' @export
simulate.jaba_fit <- function(object, nsim = 1, seed = NULL, random = FALSE, engine = c("auto", "rtmb", "ir"), ...) {
  engine <- match.arg(engine)
  model <- object$model
  local_seed(seed)
  layers <- model$layers
  latent_vars <- c(layers$random, layers$sr, layers$marginalize)
  ir <- model$ir
  obs_vars <- if (is.null(ir)) character() else {
    unique(unlist(lapply(ir$decls, \(d) if (d$kind == "lik") d$target)))
  }
  keep <- c(obs_vars, if (random) latent_vars)
  blocker <- if (is.null(ir)) NULL else rtmb_sim_blocker(model)
  if (engine == "auto") {
    engine <- if (!is.null(blocker)) "ir" else "rtmb"
    if (engine == "rtmb") {
      first <- tryCatch(simulate_rtmb(object, 1, obs_vars), error = \(e) NULL)
      if (is.null(first)) {
        engine <- "ir"
      } else {
        # 試抽的那一組不浪費：當第一組
        rest <- if (nsim > 1) simulate_rtmb(object, nsim - 1, obs_vars) else list()
        sims <- c(first, rest)
        return(structure(lapply(sims, simulate_keep, keep = keep, dims = ir_dims(ir)), engine = "rtmb"))
      }
    }
  }
  sims <- if (engine == "rtmb") {
    if (!is.null(blocker)) {
      stop(sprintf("simulate(): RTMB cannot draw %s; use engine = \"ir\"", blocker), call. = FALSE)
    }
    tryCatch(simulate_rtmb(object, nsim, obs_vars), error = \(e) {
      stop("simulate(): RTMB cannot simulate this model (", conditionMessage(e), "); use engine = \"ir\"",
        call. = FALSE)
    })
  } else {
    ir_simulate(object, nsim)
  }
  structure(lapply(sims, simulate_keep, keep = keep, dims = ir_dims(ir)), engine = engine)
}

ir_dims <- function(ir) if (is.null(ir)) list() else lapply(ir$vars, \(v) v$dims)

# 一組模擬：留下要的變數，照資料的形狀
simulate_keep <- function(sim, keep, dims) {
  keep <- intersect(keep, names(sim))
  lapply(stats::setNames(keep, keep), \(v) {
    x <- sim[[v]]
    d <- dims[[v]]
    if (!is.null(d) && length(d) > 1 && prod(d) == length(x)) dim(x) <- d else if (!is.null(d)) x <- as.vector(x)
    x
  })
}

# RTMB 的 obj$simulate()：外層參數在估計值，隨機效果從先驗重抽。
# 密度沒有寫進 simref 時（例如註冊的自訂密度只讀 x 的值），RTMB 不報錯，只是結果裡沒有那個變數；
# 這當作沒有抽（錯誤，auto 會改用 IR）。觀測變數每一組都和資料相同時，再多抽最多 10 組，
# 還是都相同也當作沒有抽；小的離散資料（一個二項計數）單抽一組常和資料相同，不能只看一組
simulate_rtmb <- function(object, nsim, obs_vars = character()) {
  model <- object$model
  # 適應性求積的估計結果：$obj 是求積的目標函數（沒有隨機效果層），錄帶時的 Laplace 版留在 $laplace_obj
  obj <- model$laplace_obj %||% model$obj
  obj$fn(object$par)
  on.exit(obj$fn(object$par))
  # last.par 是剛剛 fn(object$par) 的完整向量（隨機效果在內層眾數）；last.par.best 只在 fn 變好時更新，
  # 同一個 obj 估計過以後它會停在估計值，不是 object$par
  full <- eng_last_par(obj)
  sims <- lapply(seq_len(nsim), \(r) obj$simulate(full))
  data_vals <- model$ir$values
  same_as_data <- function(sim, v) {
    obs <- model$ir$observed[[v]]
    identical(as.numeric(sim[[v]])[obs], as.numeric(data_vals[[v]])[obs])
  }
  missing <- setdiff(obs_vars, names(sims[[1]]))
  if (length(missing) > 0) stop(sprintf("RTMB did not draw `%s`", missing[1]), call. = FALSE)
  for (v in obs_vars) {
    if (!all(vapply(sims, same_as_data, logical(1), v = v))) next
    probes <- 0
    repeat {
      if (!same_as_data(obj$simulate(full), v)) break
      probes <- probes + 1
      if (probes >= 10) stop(sprintf("RTMB did not draw `%s`", v), call. = FALSE)
    }
  }
  sims
}
