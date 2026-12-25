# 平滑曲線：基底與畫圖在 jaba.ir，這裡只把眾數與聯合共變異數交過去

#' Smooth curves in jaba.rtmb
#'
#' [smooth_basis()] and [smooth_curve()] come from jaba.ir, where the help page
#' shows how to write a smooth curve (a P-spline) in the model. Mark the
#' weights with `|> laplace()` and fit with `jaba(model, data, method = "map")`
#' or `"ml"`. The curve then has a band that contains the uncertainty of the
#' weights, of the slope and of the SD of the curve.
#'
#' The estimate of `curve_sd` is the mode on the log scale, so it is larger
#' than the mode that `cond_ecm()` of jaba and jaba.torch give. The curves
#' agree closely.
#'
#' @param fit A `jaba_fit`.
#' @param basis Output of [smooth_basis()].
#' @param slope,w Names of the slope and of the weights in the model.
#' @param at Values of the covariate. By default 101 values over the range.
#' @param level Level of the band.
#' @param ... Not used.
#' @return A data frame, see [jaba.ir::smooth_curve()].
#' @name smooth_curve_rtmb
#' @export
smooth_curve.jaba_fit <- function(fit, basis, slope = "slope", w = "w", at = NULL, level = 0.95, ...) {
  obj <- fit$model$obj
  part <- eng_with_state(obj, {
    eng_set_best(obj, fit$par)
    par <- obj$env$last.par.best
    i <- which(names(par) %in% c(slope, w))
    # 內外層一起的共變異數，只解需要的欄
    V <- if (length(obj$env$random) > 0) {
      # 模型同時有求積與 Laplace 時，RTMB 不算各個隨機效果的 SE 並警告。這裡只用聯合精確度，不受影響
      J <- withCallingHandlers(RTMB::sdreport(obj, getJointPrecision = TRUE)$jointPrecision, warning = \(m) {
        if (grepl("inner and outer integration", conditionMessage(m), fixed = TRUE)) invokeRestart("muffleWarning")
      })
      E <- matrix(0, length(par), length(i))
      E[cbind(i, seq_along(i))] <- 1
      as.matrix(solve(J, E))[i, , drop = FALSE]
    } else {
      unname(as.matrix(stats::vcov(fit)))[i, i, drop = FALSE]
    }
    list(par = par[i], V = V)
  })
  now <- jaba_values(fit)
  for (v in intersect(unique(names(part$par)), names(now))) {
    if (max(abs(as.numeric(now[[v]]) - part$par[names(part$par) == v])) > 1e-6 * (1 + max(abs(now[[v]])))) {
      stop(sprintf("smooth_curve: `%s` is not on its own scale in the fit. Give it a normal prior without bounds", v), call. = FALSE)
    }
  }
  names_of <- unlist(lapply(unique(names(part$par)), \(v) {
    n <- sum(names(part$par) == v)
    if (n == 1) v else sprintf("%s[%d]", v, seq_len(n))
  }))
  smooth_curve(list(estimate = stats::setNames(unname(part$par), names_of), vcov = part$V), basis, slope = slope, w = w, at = at, level = level)
}

#' @importFrom jaba.ir jaba_model
#' @export
jaba.ir::jaba_model

#' @importFrom jaba.ir smooth_basis
#' @export
jaba.ir::smooth_basis

#' @importFrom jaba.ir smooth_curve
#' @export
jaba.ir::smooth_curve
