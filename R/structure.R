# model_structure()：IR 與引擎之間的契約（doc2 §2），第一階段（doc2 §6 階段 5）。
# 只做 params（角色、所在的層）、levels／units（每層的單位數、每單位的潛在維度與資料筆數、上下層關係）、
# identification（潛在變數先驗的位置與尺度是不是固定）與 asymptotics。tree 的完整巢狀樹、GRC 分解（predictors）、
# B 矩陣、線性高斯偵測留到第二階段。
# 全部由 IR（列、邊、row_obs）與 model$layers 推出，不另外解析 DSL（doc2 §2.3）。
#
# 層的定義（Skrondal & Rabe-Hesketh 2004 §4.2 的 GLLAMM 層級）：潛在變數只被資料用到的是第 1 層；
# 先驗讀到第 l 層潛在變數的（例如 theta ~ normal(u[school], .) 裡的 u）是第 l + 1 層。
# 同一層、單位劃分相同的變數併成一組（例如每人的 z1、z2 是一組二維的單位）

#' Structure of a jaba model (internal)
#'
#' @param model A `jaba_model` (or a fit; its `$model` is used).
#' @return A list of class `jaba_structure`: `params`, `levels`, `units`,
#'   `identification`, `asymptotics`.
#' @noRd
model_structure <- function(model) {
  if (!inherits(model, "jaba_model") && !is.null(model$model)) model <- model$model
  ir <- model$ir
  lay <- model$layers
  params <- structure_params(model)
  latent <- c(lay$sr, lay$random, lay$marginalize)
  groups <- structure_groups(model, latent)
  levels <- structure_levels(model, groups)
  list_units <- lapply(groups, \(g) g$units)
  names(list_units) <- vapply(groups, \(g) paste(g$vars, collapse = ","), character(1))
  out <- list(params = params, levels = levels, units = list_units,
    identification = structure_identification(model, latent),
    asymptotics = structure_asymptotics(model, levels))
  class(out) <- "jaba_structure"
  out
}

# 每個變數一列：角色（psi 外層參數、theta 潛在、obs 觀測、det 決定性、gen 生成量）、層、元素數、轉換、
# 有多少筆觀測資料在它下游（n_support）
structure_params <- function(model) {
  ir <- model$ir
  lay <- model$layers
  role_row <- ir_row_role(ir)
  vars <- names(ir$vars)
  rows <- lapply(vars, \(v) ir_var_rows(ir, v))
  layer <- ifelse(vars %in% lay$sr, "sr", ifelse(vars %in% lay$random, "laplace",
    ifelse(vars %in% lay$marginalize, "marginalize", ifelse(vars %in% lay$fixed, "outer", NA_character_))))
  role <- vapply(seq_along(vars), \(j) {
    r <- role_row[rows[[j]]]
    if (length(r) == 0) return("data")
    if (!is.na(layer[j])) return(if (layer[j] == "outer") "psi" else "theta")
    if (all(r == "obs")) "obs" else if (any(r == "det")) "det" else if (all(r == "gen")) "gen" else r[1]
  }, character(1))
  transform <- ifelse(vars %in% lay$log_par, "log", ifelse(vars %in% lay$pd_par, "pd",
    ifelse(vars %in% lay$simplex_par, "simplex", ifelse(vars %in% lay$ordered_par, "ordered", "none"))))
  n_support <- vapply(seq_along(vars), \(j) {
    if (!role[j] %in% c("psi", "theta")) return(NA_real_)
    sum(ir$row_obs[ir_dependents(ir, rows[[j]], self = FALSE, through_stoch = TRUE)])
  }, numeric(1))
  n_elem <- vapply(vars, \(v) if (!is.null(model$idx[[v]])) length(model$idx[[v]]) else length(ir_var_rows(ir, v)),
    numeric(1))
  data.frame(name = vars, role = role, layer = layer, n_elem = n_elem, transform = transform,
    n_support = n_support, row.names = NULL)
}

# 單位劃分：sr、random 的元素與 marginalize 的列（unit_labels() 把兩者分開收）
structure_units <- function(model, vars) {
  mg <- model$layers$marginalize
  unit_labels(model$ir, setdiff(vars, mg), intersect(vars, mg), model$idx)
}

# 積分方式：sr（求積）、laplace、marginalize（列舉加總）
structure_layer <- function(model, vars) {
  lay <- model$layers
  if (all(vars %in% lay$sr)) "sr" else if (all(vars %in% lay$random)) "laplace" else
    if (all(vars %in% lay$marginalize)) "marginalize" else "mixed"
}

# 潛在變數分組：同一種積分、同一層、單位劃分相同的併成一組（合併後單位數不變）；
# 每組記單位、每單位的維度（節點數）與資料筆數
structure_groups <- function(model, latent) {
  ir <- model$ir
  if (length(latent) == 0) return(list())
  grp <- as.list(latent)
  merged <- TRUE
  while (merged && length(grp) > 1) {
    merged <- FALSE
    for (a in seq_len(length(grp) - 1)) {
      for (b in (a + 1):length(grp)) {
        both <- c(grp[[a]], grp[[b]])
        n_ab <- structure_units(model, both)$n_unit
        n_a <- structure_units(model, grp[[a]])$n_unit
        n_b <- structure_units(model, grp[[b]])$n_unit
        # 同一層的同一組單位（每人兩個因素）：合併後單位數和各自相同，積分方式也相同
        same_layer <- structure_layer(model, both) != "mixed"
        if (same_layer && n_ab == n_a && n_ab == n_b && structure_level_of(model, grp[[a]], latent) ==
          structure_level_of(model, grp[[b]], latent)) {
          grp[[a]] <- both
          grp[[b]] <- NULL
          merged <- TRUE
          break
        }
      }
      if (merged) break
    }
  }
  lapply(grp, \(vs) {
    ul <- structure_units(model, vs)
    # 每單位的資料筆數：單位內各節點的下游觀測列的聯集
    unit_rows <- split(ul$node_gid, ul$unit_of_node)
    n_obs <- vapply(seq_len(ul$n_unit), \(u) {
      g <- unit_rows[[as.character(u)]]
      g <- g[!is.na(g)]
      if (length(g) == 0) return(0)
      sum(ir$row_obs[ir_dependents(ir, g, through_stoch = TRUE)])
    }, numeric(1))
    list(vars = vs, ul = ul, layer = structure_layer(model, vs), level = structure_level_of(model, vs, latent),
      units = data.frame(unit = seq_len(ul$n_unit), dim = tabulate(ul$unit_of_node, ul$n_unit), n_obs = n_obs))
  })
}

# 層級：只被資料用到的潛在變數是 1；先驗被第 l 層潛在變數讀到的是 l + 1（經過決定性列也算）
structure_level_of <- function(model, vars, latent, depth = 0) {
  if (depth > length(latent)) stop("jaba: model_structure(): latent variables depend on each other in a cycle")
  ir <- model$ir
  rows <- ir_var_rows(ir, vars)
  down <- ir_dependents(ir, rows, self = FALSE, stoch_only = TRUE)
  below <- setdiff(intersect(latent, unique(names(ir$vars)[structure_row_var(ir, down)])), vars)
  if (length(below) == 0) return(1L)
  1L + max(vapply(below, \(v) structure_level_of(model, v, latent, depth + 1), integer(1)))
}

# 列所屬的變數（ir$vars 的序號）
structure_row_var <- function(ir, rows) {
  tgt <- vapply(ir$decls, \(d) d$target, character(1))
  match(tgt[ir$row_decl[rows]], names(ir$vars))
}

# 每組一列：層級、積分方式、單位數、每單位維度、每單位資料筆數，以及和上一層的關係（nested：每個下層單位
# 只連到一個上層單位；crossed：有下層單位連到好幾個，或兩組在同一層卻共用資料，例如人 × 題目）
structure_levels <- function(model, groups) {
  if (length(groups) == 0) {
    return(data.frame(level = integer(), vars = character(), integration = character(), n_units = integer(),
      dim = integer(), n_obs_min = numeric(), n_obs_median = numeric(), parent = character(), relation = character()))
  }
  ir <- model$ir
  rows <- lapply(groups, \(g) {
    lv <- g$level
    up <- Filter(\(h) h$level == lv + 1, groups)
    same <- Filter(\(h) h$level == lv && !identical(h$vars, g$vars), groups)
    parent <- NA_character_
    relation <- "top"
    if (length(up) > 0) {
      h <- up[[1]]
      parent <- paste(h$vars, collapse = ",")
      # 合併上下兩組再劃一次單位：每個下層單位的節點（依名稱對到合併後的單位）只落在一個合併單位，
      # 而且合併後的單位數等於上層單位數，就是巢套
      comb <- structure_units(model, c(h$vars, g$vars))
      comb_of <- comb$unit_of_node[match(g$ul$unit_nodes, comb$unit_nodes)]
      tops <- vapply(split(comb_of, g$ul$unit_of_node), \(x) length(unique(x)), integer(1))
      relation <- if (comb$n_unit == h$ul$n_unit && all(tops == 1)) "nested" else "crossed"
    }
    if (length(same) > 0) relation <- if (relation == "top") "crossed" else relation
    data.frame(level = g$level, vars = paste(g$vars, collapse = ","), integration = g$layer,
      n_units = g$ul$n_unit, dim = max(g$units$dim), n_obs_min = min(g$units$n_obs),
      n_obs_median = stats::median(g$units$n_obs), parent = parent, relation = relation)
  })
  out <- do.call(rbind, rows)
  out[order(out$level, out$vars), , drop = FALSE]
}

# 識別：每個潛在變數先驗的位置（mean、mu）與尺度（sd、tau、var、cov、prec）參數是不是常數。
# 尺度固定是「以變異數錨定」；不固定時要有某個固定的載荷（第二階段由 GRC 分解判斷），這裡標 "free"
structure_identification <- function(model, latent) {
  ir <- model$ir
  rows <- lapply(latent, \(v) {
    k <- which(vapply(ir$decls, \(d) identical(d$target, v), logical(1)))
    if (length(k) == 0) return(NULL)
    rhs <- ir$decls[[k[1]]]$rhs
    args <- as.list(rhs)[-1]
    nm <- names(args) %||% rep("", length(args))
    is_scale <- nm %in% c("sd", "tau", "var", "cov", "prec", "sigma", "R", "scale")
    is_loc <- nm %in% c("mean", "mu")
    # fixed：常數；latent：由上一層的潛在變數決定（例如 u[school]）；free：讀到外層參數
    kind <- function(sel) {
      if (!any(sel)) return(NA_character_)
      v_read <- unique(unlist(lapply(args[sel], all.vars)))
      if (length(intersect(v_read, model$layers$fixed)) > 0) "free" else
        if (length(intersect(v_read, latent)) > 0) "latent" else "fixed"
    }
    loc <- kind(is_loc)
    sc <- kind(is_scale)
    data.frame(name = v, dist = as.character(rhs[[1]]), location = loc, scale = sc)
  })
  do.call(rbind, rows) %||% data.frame(name = character(), dist = character(), location = character(),
    scale = character())
}

# 漸近量：外層維度 d；最低一層 sr 的單位數 m 與每單位資料筆數；適應性求積 q 點的速率級
# r(q) = ⌊(q + 2) / 3⌋（Bilodeau et al. 2026：q = 1 是 Laplace，q = 2、3 同一級），
# 以及 m / n_min^(r + 1)（Bilodeau et al. 2026, Corollary 2：σ 與截距的額外誤差，以 SE 為單位約 √ratio）
# 和較保守的 m / n_min^r（同一系理裡單位內變動的係數 β；題目參數比較像 β）。常數未知，所以不據此判定，
# 只在 ratio_beta > 0.1 時提醒看 jaba_ml() 的點數檢查（$quad_check，q 對 2q），也就是該文 §3.3 建議的
# 「加大 q 直到推論不變」。0.1 是經驗值，不是文獻值（job tmp q4/lit_gap_e5.md §2.4）
structure_asymptotics <- function(model, levels) {
  d <- length(model$obj$par)
  sr_lv <- levels[levels$integration == "sr", , drop = FALSE]
  q <- if (isTRUE(is.numeric(model$sr_adaptive))) model$sr_adaptive else NA_real_
  if (nrow(sr_lv) == 0) {
    return(list(d = d, m = NA_real_, n_min = NA_real_, n_median = NA_real_, q = q, rate = NA_real_, ratio = NA_real_,
      ratio_beta = NA_real_))
  }
  low <- sr_lv[which.min(sr_lv$level), ]
  rate <- if (is.na(q)) NA_real_ else floor((q + 2) / 3)
  no_ratio <- is.na(q) || low$n_obs_min <= 0
  ratio <- if (no_ratio) NA_real_ else low$n_units / low$n_obs_min^(rate + 1)
  ratio_beta <- if (no_ratio) NA_real_ else low$n_units / low$n_obs_min^rate
  list(d = d, m = low$n_units, n_min = low$n_obs_min, n_median = low$n_obs_median, q = q, rate = rate, ratio = ratio,
    ratio_beta = ratio_beta)
}

#' @export
print.jaba_structure <- function(x, ...) {
  cat("jaba model structure\n  parameters and latent variables:\n")
  p <- x$params[x$params$role %in% c("psi", "theta"), c("name", "role", "layer", "n_elem", "transform", "n_support")]
  print(p, row.names = FALSE)
  if (nrow(x$levels) > 0) {
    cat("  levels:\n")
    print(x$levels, row.names = FALSE)
  }
  if (nrow(x$identification) > 0) {
    cat("  latent priors (location / scale fixed or free):\n")
    print(x$identification, row.names = FALSE)
  }
  a <- x$asymptotics
  cat(sprintf("  outer dimension d = %d", a$d))
  if (!is.na(a$m)) {
    cat(sprintf("; lowest sr level: %d units, %s to %s observations each", a$m, format(a$n_min), format(a$n_median)))
    if (!is.na(a$ratio)) {
      cat(sprintf("; q = %d (rate class r = %d), m / n_min^(r+1) = %.3g, m / n_min^r = %.3g", a$q, a$rate, a$ratio,
        a$ratio_beta))
    }
  }
  cat("\n")
  if (isTRUE(a$ratio_beta > 0.1)) {
    cat(paste0("  many units for the observations per unit: the quadrature error may be of the order of the sampling ",
      "error (Bilodeau, Stringer and Tang, 2026, Corollary 2; 0.1 is a rule of thumb, the constant is unknown). ",
      "jaba_ml() compares q with 2q points ($quad_check); refit with more points if the estimate moves.\n"))
  }
  invisible(x)
}
