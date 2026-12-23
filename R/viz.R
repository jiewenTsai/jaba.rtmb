# Thin graph visualization wrappers for jaba (RTMB) delegating to jaba.ir

#' Export or plot a jaba model's dependency or inference-plan graph
#'
#' Delegates to [jaba.ir::ir_mermaid()], [jaba.ir::ir_dot()], and
#' [jaba.ir::ir_plot()].
#'
#' @param x A `jaba_model`, `jaba_fit`, `jaba_ir`, or `jaba_ir_graph_plan`.
#' @param view One of `"plan"`, `"dag"`, or `"moral"`.
#' @param ... Additional arguments passed to `jaba.ir::ir_mermaid()`, `ir_dot()`, or `ir_plot()`.
#' @export
jaba_mermaid <- function(x, view = c("plan", "dag", "moral"), ...) {
  jaba.ir::ir_mermaid(x, view = match.arg(view), ...)
}

#' @rdname jaba_mermaid
#' @export
jaba_dot <- function(x, view = c("plan", "dag", "moral"), ...) {
  jaba.ir::ir_dot(x, view = match.arg(view), ...)
}

#' @rdname jaba_mermaid
#' @export
jaba_plot_graph <- function(x, view = c("plan", "dag", "moral"), ...) {
  jaba.ir::ir_plot(x, view = match.arg(view), ...)
}

#' @export
plot.jaba_model <- function(x, view = "plan", ...) {
  jaba.ir::ir_plot(x, view = view, ...)
}
