# 逐列對照（oracle）：在 IR 上逐列算對數密度加總，和產生的 RTMB 目標函數比
# （同 JuliaBUGS 的 test/source_gen.jl：圖上的直譯器 vs 產生的程式）。
# 產生程式時的改寫（向量化、連結尺度、dcat／序位的向量版、多變量常態分組、生成量剪除、參數轉換）
# 都不經過這裡；兩邊一致就表示這些改寫沒有改變模式。密度函數本身兩邊共用（vec_dist），不在比較範圍。
# 比的是聯合密度：所有參數（含 random、sr）都當外層，重新錄一份不積分的帶子。只給測試與 bench 用

# 不支援的情形（回傳原因；NULL 表示可以比）
oracle_skip_reason <- function(model) {
  ir <- model$ir
  if (is.null(ir)) return("no IR (RTMB front end)")
  if (length(model$layers$marginalize) > 0) return("marginalize")
  dists <- vapply(ir$decls, `[[`, character(1), "dist")
  if (any(dists %in% "dinterval", na.rm = TRUE)) return("dinterval")
  if (any(vapply(ir$decls, \(d) isTRUE(d$truncated), logical(1)))) return("T()")
  if (length(eng_map(model$obj)) > 0) return("map")
  if (isTRUE(model$input$dcat_sum_one)) return("dcat_sum_one")
  NULL
}

# 目標函數含的隨機列（ir_layer() 決定的 row_in_obj）：觀測列與估計的元素所在的列，限於估計參數的下游；
# ML 時不含 fixed 的先驗
oracle_rows <- function(model) {
  ir <- model$ir
  which(ir$row_stoch & ir$layer$row_in_obj)
}

# 參數向量（所有參數，依 MakeADFun 的順序與名稱）→ IR 上的值，以及轉換的 log Jacobian
# fixed 的變換和產生的程式呼叫同一組函數（transform.R），所以這裡比不到變換本身；
# 變換另由 test-l1-transform.R 對數值 Jacobian 檢查
oracle_values <- function(model, p) {
  ir <- model$ir
  out <- transform_values(ir, p)
  for (v in c(model$layers$random, model$layers$sr)) {
    out$values[[v]][model$idx[[v]]] <- unname(p[names(p) == v])
  }
  out
}

# 一組隨機列在 values 下的對數密度總和（逐列直譯；決定性的上游先在 IR 上算好）
oracle_logdens <- function(ir, rows, values) {
  up <- ir_ancestors(ir, rows)
  values <- ir_calculate(ir, up[!ir$row_stoch[up]], values)
  fun_env <- value_fun_env(ir)
  env <- list2env(c(ir$inputs[setdiff(names(ir$inputs), names(values))], values), parent = fun_env)
  dists <- utils::modifyList(vec_dist, .jaba_reg$dist %||% list())
  elems_of <- list()
  total <- 0
  for (g in rows) {
    k <- ir$row_decl[g]
    d <- ir$decls[[k]]
    v <- d$target
    if (is.null(elems_of[[v]])) {
      def <- ir$def[[v]]
      elems_of[[v]] <- split(seq_along(def), factor(def, levels = sort(unique(def[!is.na(def)]))))
    }
    index <- as.list(as.data.frame(d$grid[g - ir$gid0[k], , drop = FALSE]))
    args <- lapply(ir_dist_args(d), \(e) eval(e, index, env))
    x <- values[[v]][elems_of[[v]][[as.character(g)]]]
    if (d$dist %in% c("dwish", "dinvwish")) x <- matrix(x, round(sqrt(length(x))))
    total <- total + sum(do.call(dists[[d$dist]], c(list(x), args)))
  }
  total
}

# 聯合目標函數（所有參數都在外層，不積分）
oracle_joint_obj <- function(model) {
  pars <- eng_parameters(model$obj)
  RTMB::MakeADFun(model$f, pars, silent = TRUE)
}

#' Row-by-row oracle for the generated objective
#'
#' Evaluates the joint negative log density at `p` twice: through the generated RTMB code (all parameters
#' outer, no integration) and row by row on the IR. `p` defaults to the joint start and a moved point.
#' @return A data frame with one row per point (`gen`, `oracle`, `diff`), or a one-row frame with `skip`.
#' @noRd
ir_oracle_check <- function(model, max_rows = 50000) {
  reason <- oracle_skip_reason(model)
  rows <- if (is.null(reason)) oracle_rows(model)
  if (is.null(reason) && length(rows) > max_rows) reason <- sprintf("%d rows > max_rows", length(rows))
  if (!is.null(reason)) return(data.frame(point = NA, gen = NA, oracle = NA, diff = NA, skip = reason))
  joint <- oracle_joint_obj(model)
  p0 <- joint$par
  points <- list(start = p0, moved = 1.01 * p0 + 0.01)
  out <- lapply(names(points), \(nm) {
    p <- points[[nm]]
    gen <- as.numeric(joint$fn(p))
    ov <- oracle_values(model, p)
    ll <- oracle_logdens(model$ir, rows, ov$values)
    orc <- -ll - if (isTRUE(model$bayes)) ov$jac else 0
    # 直譯在機率尺度算密度（例如 dbern(ilogit(eta))），eta 很大時機率變成 0 或 1、log 密度是 −Inf；
    # 產生的程式用 logit 尺度（dbern_logit），仍是有限值。這一點不比
    skip <- if (!is.finite(orc) && is.finite(gen)) "oracle not finite (probability scale saturates)" else NA_character_
    data.frame(point = nm, gen = gen, oracle = orc, diff = gen - orc, skip = skip)
  })
  do.call(rbind, out)
}
