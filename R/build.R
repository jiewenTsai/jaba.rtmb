# 引擎主體：BUGS 程式碼 → 中介表示（bugs_ir()）→ 向量化 RTMB 目標函數 → MakeADFun
# 使用者介面在 jaba.R（jaba()）；這裡是內部函數
jaba_build <- function(code, constants, data, inits, fixed, random = character(), sr = character(),
                     log_par = character(), bayes = FALSE, sr_grid = seq(-7, 7, 0.2), integrate = NULL,
                     map = list(), silent = TRUE, marginalize = character(), pd_par = character(),
                     dcat_sum_one = FALSE, sr_adaptive = FALSE, parsed = NULL, ordered = list(), fun_env = NULL) {
  # pd_par：fixed 裡的正定矩陣參數（例如 ibpsi[1:3, 1:3, 1] ~ dwish(...)），用 log-Cholesky 估計：
  #   每個 p × p 節點 p(p + 1)/2 個參數，M = L L'，L 下三角、對角在 log 尺度
  # sr_grid：一個格點向量（所有 sr 變數共用），或以變數名稱命名的格點清單
  # integrate：直接給 MakeADFun 的 integrate 清單（例如 TMB::SR(1:K, discrete = TRUE)），會覆蓋 sr_grid
  # parsed：parse_model() 的結果（jaba() 已經剖析，並從先驗補了起始值）。模式描述只讀其中的中介表示
  if (is.null(parsed)) parsed <- parse_model(code, constants, data, inits)
  ir <- parsed$ir
  sec_parse <- parsed$sec
  t_gen <- proc.time()[["elapsed"]]
  # 層次（哪些元素估計、哪些列進目標函數、邊際化區塊）由 ir_layer() 在 IR 上決定，這裡只讀 ir$layer
  ir <- tryCatch(ir_layer(ir, data, fixed = fixed, random = random, sr = sr, marginalize = marginalize, log_par = log_par,
    pd_par = pd_par, bayes = bayes), error = \(e) {
      stop(if (is.null(fun_env)) conditionMessage(e) else pipe_words(conditionMessage(e)), call. = FALSE)
    })
  check_ranges(ir, fixed)
  lay <- ir$layer
  decls <- ir$decls
  n_decl <- length(decls)
  vars_est <- c(fixed, random, sr)
  idx <- lay$idx
  calc <- lay$calc

  # 宣告之間的邊（列層級的邊對應到宣告；同一宣告內的邊是自我遞迴）
  e_from <- ir$row_decl[ir$edges$from]
  e_to <- ir$row_decl[ir$edges$to]
  self_ref <- unique(e_from[e_from == e_to])
  cross <- e_from != e_to & !duplicated(e_from * (n_decl + 1) + e_to)
  comps <- scc_topo(n_decl, e_from[cross], e_to[cross])

  # 使用者用 jaba_register() 加的分配與函數覆蓋內建的
  vec_dist <- utils::modifyList(vec_dist, .jaba_reg$dist)
  vec_fun <- utils::modifyList(vec_fun, .jaba_reg$fun)
  cenv <- new.env(parent = environment(jaba_build))
  # 套件內要明確設定 AD 版的 [<-，否則把 AD 值寫進一般陣列時會掉回數值（RTMB 套件內使用的規定）
  assign("[<-", RTMB::ADoverload("[<-"), envir = cenv)
  assign("diag<-", RTMB::ADoverload("diag<-"), envir = cenv)
  for (nm in names(vec_fun)) assign(nm, vec_fun[[nm]], envir = cenv)
  # 也記在 IR 上：predict()、simulate() 與逐列對照要用（value_fun_env()）
  ir$own_funs <- own_functions(decls, fun_env)
  list2env(ir$own_funs, envir = cenv)
  for (nm in names(vec_dist)) assign(paste0(".d_", nm), vec_dist[[nm]], envir = cenv)
  # 截斷與設限的 log(F(U) - F(L))（truncation.R）
  for (nm in names(log_mass_table)) assign(paste0(".lm_", nm), log_mass_fun(log_mass_table[[nm]]), envir = cenv)
  # log-sum-exp（softmax 改存 log 尺度時用，見 link_vars）
  assign(".lse", function(v) Reduce(RTMB::logspace_add, lapply(seq_along(v), \(i) v[i])), envir = cenv)
  # 逐項的 log-sum-exp（向量化版，見 expand_ranges）：每個引數是一個向量，逐元素相加
  assign(".lse_n", function(...) Reduce(RTMB::logspace_add, list(...)), envir = cenv)
  for (nm in names(constants)) assign(nm, constants[[nm]], envir = cenv)
  for (nm in names(data)) assign(nm, ir$values[[nm]] %||% data[[nm]], envir = cenv)

  # 邊際化的離散索引節點（設定與合法性檢查在 ir_layer()）
  mz <- join_classes(ir, lay$mz_list)
  # jaba.ir 會為離散類別的馬可夫鏈（z[i, 1] ~ dcat()、z[i, t] ~ dcat(A[z[i, t - 1], ])）做邊際化計畫，
  # 但 RTMB 引擎只會逐單位加總類別，不會做前向演算法：明確拒絕，不讓它在後面撞上兩個宣告（2026-12-21）
  if (isTRUE(mz$is_markov)) {
    stop("marginalize: ", mz$z, " is a Markov chain of classes; jaba's RTMB engine does not marginalize Markov chains",
      call. = FALSE)
  }
  in_block <- function(kk) !is.null(mz) && kk %in% mz$block_decl
  keep_row <- lay$keep_row
  need_det <- lay$need_det
  # 一個宣告要用的列（ir_layer() 的 row_in_obj）
  decl_gids <- function(kk) {
    g <- ir_decl_rows(ir, kk)
    g[lay$row_in_obj[g]]
  }

  lv <- link_vars(decls, exclude = c(vars_est, names(data)))
  # 只由資料與加總的類別算出的變數：保持一般數值，模式裡才能比較它們（ifelse(eta == 1, ...)）
  plain <- plain_vars(ir, vars_est, if (!is.null(mz)) mz$z)
  plain <- c(setdiff(plain, names(lv)), link_name(intersect(names(lv), plain), lv))
  line_text <- function(st, sub) paste(deparse(set_plain(vectorize_expr(st, sub), plain), width.cutoff = 500), collapse = " ")

  # 每個宣告的一行程式（向量版與逐列版）
  # acc："ll" 加進 .ll；"grp_vec" 用稀疏矩陣 g_name 按組加進 .lzk；"grp_row" 加進 .lzk[.g]
  stmt_row <- function(d, acc = "ll", g_name = NULL, dcat_dens = NULL) {
    value <- normalize_logistic(d$rhs)
    if (acc %in% c("grp_vec", "grp_row")) value <- subst_marg(value, mz)
    target <- d$lhs
    if (d$type == "determ" && all.vars(target)[1] %in% names(lv)) {
      # X <- ilogit(E) 改存 X__logit <- E；X <- exp(E) 改存 X__log <- E（見 link_vars）
      return(call("<-", rename_link_target(target, lv), link_value(value, lv)))
    }
    value <- subst_link(value, lv)
    if (length(all.vars(target)) > 1) target <- subst_link(target, lv)
    if (d$type == "determ") return(call("<-", target, value))
    dist <- d$dist
    if (dist == "dcat" && dcat_sum_one) dist <- "dcat_sum_one"
    if (!dist %in% names(vec_dist)) stop("distribution not supported: ", dist, " (add it with jaba_register(dist = list(", dist, " = function(x, ...) ...)))")
    args <- as.list(value)[-1]
    # T(L, U) 的 log(F(U) - F(L))；由資料算出的界限換成數值（.num_<變數>）
    trunc_term <- NULL
    if (isTRUE(d$truncated)) {
      lo <- bound_numeric(ir, args$lower_, decl_index_names(d))
      hi <- bound_numeric(ir, args$upper_, decl_index_names(d))
      list2env(c(lo$values, hi$values), envir = cenv)
      trunc_term <- log_mass_call(dist, args, lo$expr, hi$expr, d, "T()")
    }
    drop <- names(args) %in% c("lower_", "upper_") | startsWith(names(args) %||% character(), ".")
    args <- args[!drop]
    # dunif 的密度是 -log(max - min)，不檢查 x 是否在範圍內（不可微）。資料的範圍含待估參數時
    # （y ~ dunif(0, b)），最大化會把範圍縮到 0：直接拒絕
    if (dist == "dunif" && all.vars(target)[1] %in% names(data)) {
      bound_vars <- setdiff(unlist(lapply(list(args$min, args$max), all.vars)), c(names(constants), decl_index_names(d)))
      if (length(bound_vars) > 0) {
        stop("jaba.rtmb: data with dunif() bounds that depend on unknowns (", paste(bound_vars, collapse = ", "),
          ") is not supported: the likelihood is not differentiable at the largest observation. ",
          deparse(d$code)[1], call. = FALSE)
      }
    }
    # dbern(ilogit(eta))：ilogit 在 eta > 37 時等於 1，y = 0 的 log(1 - p) 變成 -Inf，
    # sr 的格點加總再把它變成 NaN（交叉 2PL 在 a 約 7 時實測）。改在 logit 尺度上算
    # probit（phi）與 cloglog（icloglog）同理：在線性預測值的尺度上算 log p 與 log(1 - p)
    kind <- prob_link_kind(args$prob)
    if (dist %in% c("dbern", "dbin") && !is.na(kind)) {
      eta <- args$prob[[2]]
      dist <- paste0(dist, "_", kind)
      args$prob <- NULL
      args$eta <- eta
    }
    # dpois(exp(eta))：exp 在 eta < -745 時是 0，y > 0 的 log(lambda) 變成 -Inf。改在 log 尺度上算
    lambda <- args$lambda
    if (dist == "dpois" && is.call(lambda) && identical(lambda[[1]], as.name("exp")) && length(lambda) == 2) {
      dist <- "dpois_log"
      args$lambda <- NULL
      args$log_lambda <- lambda[[2]]
    }
    dcall <- as.call(c(list(as.name(paste0(".d_", dist)), x = target), args))
    if (!is.null(dcat_dens)) dcall <- simplify_log_exp(subst_link(dcat_dens, lv))
    dcall <- simplify_log_exp(dcall)
    # T(L, U)：密度除以 F(U) - F(L)
    if (!is.null(trunc_term)) dcall <- call("-", dcall, trunc_term)
    if (acc == "grp_vec") {
      grp_sum <- call("as.vector", call("%*%", as.name(g_name), dcall))
      return(call("<-", as.name(".lzk"), call("+", as.name(".lzk"), grp_sum)))
    }
    if (acc == "grp_row") {
      return(call("<-", quote(.lzk[.g]), call("+", quote(.lzk[.g]), call("sum", dcall))))
    }
    # 逐單位（jaba_casewise()）：每列的密度依所屬單位加進 .llu
    if (acc == "unit_vec") {
      unit_sum <- call("as.vector", call("%*%", as.name(g_name), dcall))
      return(call("<-", as.name(".llu"), call("+", as.name(".llu"), unit_sum)))
    }
    if (acc == "unit_row") {
      return(call("<-", quote(.llu[.u]), call("+", quote(.llu[.u]), call("sum", dcall))))
    }
    call("<-", as.name(".ll"), call("+", as.name(".ll"), call("sum", dcall)))
  }
  # 類別變數 mz 的先驗：lines 先算，term 是第 .kz 類（好幾個變數時是 .kz1、.kz2…）的 log 先驗，長度是單位數。
  # sfx 是名稱的字尾，joint 是整個組合（先驗可能讀到別的類別變數，那時 inner = TRUE，要在迴圈裡算）
  class_prior_lines <- function(mz, sfx, joint, target) {
    dz <- decls[[mz$z_decl]]
    at <- paste0(".kz", sfx)
    others <- !is.null(joint$parts)
    sub <- list()
    z_rows <- mz$z_gid - ir$gid0[mz$z_decl]
    for (ix in decl_index_names(dz)) {
      cname <- sprintf(".iz%s_%s", sfx, ix)
      assign(cname, as.integer(dz$grid[z_rows, index_col(dz, ix)]), envir = target)
      sub[[ix]] <- as.name(cname)
    }
    arg_z <- as.list(dz$rhs)[[if (identical(dz$dist, "dcatlogit")) "z" else "prob"]]
    # 讀到別的類別，直接讀或經過區塊裡的決定性變數
    inner <- others && any(all.vars(arg_z) %in% c(joint$z, vapply(joint$block_decl, \(k) all.vars(decls[[k]]$lhs)[1], "")))
    if (others) arg_z <- subst_marg(arg_z, joint)
    arg_z <- subst_link(arg_z, lv)
    to_line <- \(e) paste(deparse(vectorize_expr(e, sub), width.cutoff = 500), collapse = " ")
    if (isTRUE(mz$multi)) {
      # 每個屬性節點的 log p(z_ik = 狀態值)，按單位加總成每個聯合狀態的 log 先驗。
      # 機率寫成 ilogit/phi/icloglog(E) 時在 E 的尺度上算（見 dbern_logit 等）
      kind <- prob_link_kind(arg_z)
      dist_z <- if (is.na(kind)) ".d_dbern" else paste0(".d_dbern_", kind)
      if (!is.na(kind)) arg_z <- arg_z[[2]]
      arg_name <- if (is.na(kind)) "prob" else "eta"
      assign(paste0(".zA", sfx), mz$state_tab, envir = target)
      assign(paste0(".zAn", sfx), mz$state_tab[, mz$attr_of, drop = FALSE], envir = target)
      assign(paste0(".Gz", sfx), Matrix::sparseMatrix(i = mz$label[mz$z_gid], j = seq_along(mz$z_gid), x = 1,
        dims = c(mz$n_grp, length(mz$z_gid))), envir = target)
      lines <- c(
        sprintf(".zarg%s <- %s + numeric(%dL)", sfx, to_line(expand_ranges(arg_z, target)), length(mz$z_gid)),
        sprintf(".lpz%s <- lapply(seq_len(%dL), function(.kz) as.vector(.Gz%s %%*%% %s(x = .zAn%s[.kz, ], size = 1, %s = .zarg%s)))",
          sfx, mz$n_class, sfx, dist_z, sfx, arg_name, sfx))
      return(list(lines = lines, term = sprintf(".lpz%s[[%s]]", sfx, at), inner = inner))
    }
    pz <- sprintf(".pz%s <- lapply(seq_len(%dL), function(.kz) %s + numeric(%dL))", sfx, mz$n_class,
      to_line(subst_range(arg_z)), mz$n_grp)
    if (identical(dz$dist, "dcatlogit")) {
      # 類別的 logit：log p(z = k) = z_k - log sum_h exp(z_h)
      return(list(lines = c(pz, sprintf(".pz%s_lse <- Reduce(RTMB::logspace_add, .pz%s)", sfx, sfx)),
        term = sprintf(".pz%s[[%s]] - .pz%s_lse", sfx, at, sfx), inner = inner))
    }
    list(lines = c(pz, sprintf(".pz%s_tot <- Reduce(`+`, .pz%s)", sfx, sfx)),
      term = sprintf("log(.pz%s[[%s]]) - log(.pz%s_tot)", sfx, at, sfx), inner = inner)
  }
  # 程式行。unit_gid（每個圖節點所屬的單位，NA 是不屬於任何單位）給了時是逐單位模式：
  # 密度加進長度 n_unit + 1 的 .llu（最後一格放不屬於任何單位的項），給 jaba_casewise() 用
  gen_lines <- function(unit_gid = NULL, n_unit = 0, target = cenv) {
    unit_mode <- !is.null(unit_gid)
    if (unit_mode) unit_gid[is.na(unit_gid)] <- n_unit + 1
    unit_matrix <- function(g) Matrix::sparseMatrix(i = unit_gid[g], j = seq_along(g), x = 1,
      dims = c(n_unit + 1, length(g)))
    lines <- character(0)
    block_lines <- character(0)
    n_vec <- 0
    n_row <- 0
    for (ci in seq_along(comps)) {
      comp <- comps[[ci]]
      if (!is.null(mz) && any(mz$z_decl %in% comp)) {
        if (length(comp) > 1) stop("marginalize: ", paste(mz$z, collapse = ", "), " is inside a cycle of declarations")
        next
      }
      blk <- any(vapply(comp, in_block, logical(1)))
      single <- length(comp) == 1 && !(comp %in% self_ref)
      k <- comp[1]
      d <- decls[[k]]
      # 設限的 dinterval 宣告另外處理（censor_lines()）
      if (single && identical(d$dist, "dinterval")) next
      gids <- decl_gids(k)
      # 單位編號 0 的觀測列不算（louis 用共用格點時，相同的列只留一個代表，見 louis_dedup()）。
      # 只有向量化的宣告能去掉列
      dropped <- FALSE
      if (unit_mode && !blk && d$type == "stoch" && length(gids) > 0) {
        keep <- unit_gid[gids] != 0
        dropped <- !all(keep)
        gids <- gids[keep]
        if (length(gids) == 0) next
      }
      if (single && length(gids) == 0) next
      acc <- if (blk) "grp_vec" else if (unit_mode) "unit_vec" else "ll"
      g_name <- sprintf(if (!blk && unit_mode) ".U%d" else ".G%d", k)
      idx_names <- decl_index_names(d)
      value <- normalize_logistic(d$rhs)
      if (blk) value <- subst_marg(value, mz)
      is_dcat <- identical(d$dist, "dcat")
      dcat_dens <- NULL
      if (single && is_dcat && all(ir$row_obs[gids])) dcat_dens <- dcat_vec_dens(d, value, target, dcat_sum_one)
      # dordlogit 也走同一條路（整行換成向量化的密度呼叫）
      is_ord <- d$dist %in% names(vec_cols_args)
      if (single && is_ord && all(ir$row_obs[gids])) dcat_dens <- ordlogit_vec_dens(d, value, target)
      st <- expand_ranges(stmt_row(d, acc, g_name, dcat_dens), target)
      value_parts <- if (!is.null(dcat_dens)) {
        if (is_ord) as.list(dcat_dens)[-1] else list(dcat_dens)
      } else if (d$type == "stoch") as.list(value)[-1] else list(value)
      value_parts <- lapply(value_parts, expand_ranges, env = target)
      parts_vec <- all(vapply(value_parts, expr_vectorizable, logical(1))) &&
        expr_vectorizable(d$lhs)
      vec_ok <- single && (!is_dcat || !is.null(dcat_dens)) && parts_vec
      if (dropped && !vec_ok) stop("rows can be left out only in vectorized declarations", call. = FALSE)
      # 自我遞迴的決定性宣告（例如沿類別累加的 eta[p, i, k] <- eta[p, i, k - 1] + ...）：
      # 依相依深度分層，同一層的列互不相依，一層一行向量化。層數多（例如長時間序列）時仍逐列
      lev_plan <- NULL
      if (!vec_ok && !blk && length(comp) == 1 && comp %in% self_ref && d$type == "determ" && parts_vec &&
          length(gids) > 1) {
        lev_plan <- ir_row_levels(ir, gids)
        if (max(lev_plan) > 100) lev_plan <- NULL
      }
      if (!is.null(lev_plan)) {
        n_vec <- n_vec + 1
        rows_all <- gids - ir$gid0[k]
        line <- character(0)
        for (lev in sort(unique(lev_plan))) {
          sub <- list()
          um <- d$grid[rows_all[lev_plan == lev], , drop = FALSE]
          for (ix in idx_names) {
            cname <- sprintf(".i%d_%s_L%d", k, ix, lev)
            assign(cname, as.integer(um[, index_col(d, ix)]), envir = target)
            sub[[ix]] <- as.name(cname)
          }
          line <- c(line, line_text(st, sub))
        }
      } else if (vec_ok) {
        n_vec <- n_vec + 1
        sub <- list()
        rows <- gids - ir$gid0[k]
        if (length(idx_names) > 0) {
          um <- d$grid[rows, , drop = FALSE]
          for (ix in idx_names) {
            cname <- sprintf(".i%d_%s", k, ix)
            assign(cname, as.integer(um[, index_col(d, ix)]), envir = target)
            sub[[ix]] <- as.name(cname)
          }
        }
        if (blk && d$type == "stoch") {
          # 第 r 個節點屬於第 label 組：n_grp × n_rows 的 0/1 稀疏矩陣
          grp_mat <- Matrix::sparseMatrix(i = mz$label[gids], j = seq_along(gids), x = 1,
            dims = c(mz$n_grp, length(gids)))
          assign(g_name, grp_mat, envir = target)
        }
        if (!blk && unit_mode && d$type == "stoch") assign(g_name, unit_matrix(gids), envir = target)
        line <- line_text(st, sub)
      } else if (!is.null(mvn <- if (single && d$type == "stoch") mvn_group_plan(d, value, gids - ir$gid0[k], target))) {
        # 多變量常態分組：參數式子相同的列一次算
        n_vec <- n_vec + 1
        ukeys <- unique(mvn$keys)
        line <- character(0)
        for (gi in seq_along(ukeys)) {
          members <- which(mvn$keys == ukeys[gi])
          pl <- mvn$plan[members]
          xi <- do.call(rbind, lapply(pl, \(pp) as.matrix(expand.grid(pp$x_idx))))
          xi_name <- sprintf(".xi%d_%d", k, gi)
          assign(xi_name, if (ncol(xi) == 1) xi[, 1] else xi, envir = target)
          x_mat <- sprintf("matrix(%s[%s], ncol = %dL, byrow = TRUE)", deparse(mvn$var), xi_name, mvn$dim_x)
          arg_txt <- vapply(pl[[1]]$args, \(a) paste(deparse(a, width.cutoff = 500), collapse = " "), character(1))
          dens <- sprintf(".d_dmnorm_rows(x = %s, %s)", x_mat,
            paste(names(arg_txt), arg_txt, sep = " = ", collapse = ", "))
          if (blk) {
            gname_g <- sprintf(".G%d_%d", k, gi)
            assign(gname_g, Matrix::sparseMatrix(i = mz$label[gids[members]], j = seq_along(members), x = 1,
              dims = c(mz$n_grp, length(members))), envir = target)
            line <- c(line, sprintf(".lzk <- .lzk + as.vector(%s %%*%% %s)", gname_g, dens))
          } else if (unit_mode) {
            uname_g <- sprintf(".U%d_%d", k, gi)
            assign(uname_g, unit_matrix(gids[members]), envir = target)
            line <- c(line, sprintf(".llu <- .llu + as.vector(%s %%*%% %s)", uname_g, dens))
          } else {
            line <- c(line, sprintf(".ll <- .ll + sum(%s)", dens))
          }
        }
      } else {
        # 逐列：把分量內所有宣告的列依拓撲順序排好
        n_row <- n_row + 1
        tab <- do.call(rbind, lapply(comp, \(kk) {
          g <- decl_gids(kk)
          if (length(g) == 0) return(NULL)
          data.frame(gid = g, decl = kk, row = g - ir$gid0[kk])
        }))
        if (is.null(tab)) next
        tab <- tab[ir_topo_order(ir, tab$gid), ]
        if (blk) tab$grp <- mz$label[tab$gid]
        if (unit_mode) tab$unit <- unit_gid[tab$gid]
        tname <- sprintf(".rows%d", ci)
        assign(tname, tab, envir = target)
        branch <- vapply(comp, \(kk) {
          dd <- decls[[kk]]
          inames <- decl_index_names(dd)
          set_idx <- vapply(inames, \(ix) sprintf("%s <- .um%d[.r, %dL]", ix, kk, index_col(dd, ix)), character(1))
          if (length(inames) > 0) assign(sprintf(".um%d", kk), dd$grid, envir = target)
          body <- paste(c(set_idx, paste(deparse(set_plain(stmt_row(dd, if (blk) "grp_row" else if (unit_mode) "unit_row" else "ll"), plain),
            width.cutoff = 500), collapse = " ")), collapse = "; ")
          sprintf("if (.k == %dL) { %s }", kk, body)
        }, character(1))
        set_grp <- if (blk) sprintf(" .g <- %s$grp[.q];", tname) else if (unit_mode) sprintf(" .u <- %s$unit[.q];", tname) else ""
        line <- sprintf("for (.q in seq_len(nrow(%s))) { .k <- %s$decl[.q]; .r <- %s$row[.q];%s %s }",
          tname, tname, tname, set_grp, paste(branch, collapse = " else "))
      }
      if (blk) block_lines <- c(block_lines, line) else lines <- c(lines, line)
    }

    # 邊際化：z 的先驗 log p(z_i = k) 當每類的起點，跑區塊，再對 k 做 log-sum-exp
    lines <- c(lines, censor_lines(ir, lv, target, mz, vars_est, unit_gid, n_unit + 1))
    if (!is.null(mz)) {
      if (is.null(mz$parts)) {
        pr <- class_prior_lines(mz, "", mz, target)
        prior_lines <- pr$lines
        start_line <- paste0("  .lzk <- ", pr$term)
      } else {
        # 好幾個類別變數：.kz 走過所有組合，.kz1、.kz2… 是各變數在這個組合的類別。
        # 先驗讀到別的類別（z2 ~ dcat(A[z1, ])）的要在迴圈裡算，排在區塊的決定性變數之後
        assign(".zS", mz$state_tab, envir = target)
        pr <- lapply(seq_along(mz$parts), \(p) class_prior_lines(mz$parts[[p]], as.character(p), mz, target))
        inner <- vapply(pr, `[[`, logical(1), "inner")
        prior_lines <- unlist(lapply(pr[!inner], `[[`, "lines"))
        start_line <- c(sprintf("  .kz%d <- .zS[.kz, %dL]", seq_along(pr), seq_along(pr)),
          paste0("  .lzk <- ", paste(c(vapply(pr[!inner], `[[`, "", "term"), sprintf("numeric(%dL)", mz$n_grp)), collapse = " + ")))
        block_lines <- c(block_lines, unlist(lapply(pr[inner], \(p) c(p$lines, paste(".lzk <- .lzk +", p$term)))))
      }
      mask <- marg_mask(ir, mz, data)
      if (!is.null(mask)) {
        assign(".zmask", mask, envir = target)
        start_line <- c(start_line, "  .lzk <- .lzk + .zmask[, .kz]")
      }
      # 類別的先驗是常數時起點是一般的數字向量，逐列加 AD 值會掉類別：一律換成 AD 向量
      start_line <- c(start_line, "  .lzk <- RTMB::AD(.lzk)")
      marg_lines <- c(
        prior_lines,
        sprintf(".lzs <- vector(\"list\", %dL)", mz$n_class),
        sprintf("for (.kz in seq_len(%dL)) {", mz$n_class),
        start_line,
        paste0("  ", block_lines),
        "  .lzs[[.kz]] <- .lzk",
        "}",
        ".lz <- Reduce(RTMB::logspace_add, .lzs)",
        if (unit_mode) ".llu <- .llu + as.vector(.Uz %*% .lz)" else ".ll <- .ll + sum(.lz)",
        # 每人的類別後驗機率，obj$report()$post_class 取得（N × K）
        "post_class <- do.call(cbind, lapply(.lzs, function(v) exp(v - .lz)))",
        "RTMB::REPORT(post_class)")
      if (unit_mode) {
        z_gid <- (mz$parts[[1]] %||% mz)$z_gid
        z_first <- z_gid[match(seq_len(mz$n_grp), mz$label[z_gid])]
        assign(".Uz", unit_matrix(z_first), envir = target)
      }
      lines <- c(lines, marg_lines)
    }
    list(lines = lines, n_vec = n_vec, n_row = n_row)
  }
  gl <- gen_lines()
  lines <- gl$lines
  n_vec <- gl$n_vec
  n_row <- gl$n_row

  # 參數寫入與 AD 初始化
  model_vars <- setdiff(names(ir$vars), setdiff(names(data), vars_est))
  # 只出現在右邊、沒有宣告的名稱（例如 pi）不是模式變數：不要初始化成 0，讓它從環境取值
  target_vars <- unique(vapply(decls, \(d) all.vars(d$lhs)[1], character(1)))
  model_vars <- intersect(model_vars, union(target_vars, vars_est))
  # 整個變數都是生成量（沒有一列留在目標函數裡）時，連初始化都不必
  used_row <- need_det | keep_row
  model_vars <- Filter(\(v) v %in% vars_est || any(used_row[ir_var_rows(ir, v)]), model_vars)
  init_vals <- lapply(setNames(model_vars, model_vars), \(v) {
    x <- ir$values[[v]]
    x[is.na(x)] <- 0
    x
  })
  # 連結尺度的決定性變數（見 link_vars）：改存 X__logit／X__log，用同樣形狀的陣列
  lv_used <- intersect(names(lv), model_vars)
  for (v in lv_used) {
    init_vals[[link_name(v, lv)]] <- init_vals[[v]] * 0
    init_vals[[v]] <- NULL
  }
  model_vars <- c(setdiff(model_vars, names(lv)), link_name(lv_used, lv))
  assign(".init", init_vals, envir = cenv)
  assign(".idx", idx, envir = cenv)
  head_lines <- vapply(model_vars, \(v) sprintf(if (v %in% plain) "%s <- .init[[\"%s\"]]" else "%s <- RTMB::AD(.init[[\"%s\"]])",
    v, v), character(1))
  # fixed 變數的值空間變換（log、單純形、log-Cholesky）：ir_layer() 決定種類，函數在 transform.R，
  # 這裡只產生呼叫。函數的環境換成 cenv，才用得到 AD 版的 [<-
  tr_plan <- lay$transform
  ir_validate(ir)
  unknown_tr <- setdiff(vapply(tr_plan, `[[`, character(1), "kind"), names(value_tr))
  if (length(unknown_tr) > 0) {
    stop("jaba.rtmb: transform kind not implemented in the RTMB backend: ", paste(unknown_tr, collapse = ", "), call. = FALSE)
  }
  simplex_par <- names(Filter(\(tr) tr$kind == "simplex", tr_plan))
  bad_map <- intersect(simplex_par, names(map))
  if (length(bad_map) > 0) stop("jaba.rtmb: `map` is not supported for the ddirch() parameter `", bad_map[1], "`", call. = FALSE)
  for (kind in names(value_tr)) {
    fb <- value_tr[[kind]]$backward
    environment(fb) <- cenv
    assign(paste0(".tr_", kind), fb, envir = cenv)
  }
  assign(".tri", lapply(tr_plan, `[[`, "info"), envir = cenv)
  # 產生的函數的引數名稱：模式或資料裡也有 pars 時換一個，否則資料被引數蓋掉
  arg <- if ("pars" %in% c(names(ir$vars), names(constants), names(data))) ".pars" else "pars"
  par_lines <- vapply(vars_est, \(v) {
    if (v %in% c(random, sr)) {
      # obj$simulate() 重抽隨機效果時 pars 是 simref（見 put_random()）
      return(sprintf("%s <- .put_random(%s, .idx[[\"%s\"]], %s[[\"%s\"]])", v, v, v, arg, v))
    }
    sprintf(".tr <- .tr_%s(%s[[\"%s\"]], %s, .tri[[\"%s\"]])\n  %s <- .tr$x\n  .jac <- .jac + .tr$jac",
      tr_plan[[v]]$kind, arg, v, v, v, v)
  }, character(1))
  # ordered()：每個區塊要嚴格遞增，否則密度是 0（truncation.R 的 order_log()）
  ordered <- ordered_index(ir, ordered, fixed)
  assign(".ordb", ordered, envir = cenv)
  ord_sum <- paste(sprintf("order_log(%s, .ordb[[\"%s\"]])", names(ordered), names(ordered)), collapse = " + ")
  tail_line <- if (bayes) "-.ll - .jac" else "-.ll"
  if (length(ordered) > 0) tail_line <- sprintf("%s - (%s)", tail_line, ord_sum)
  # 觀測值標成 OBS()：obj$simulate() 依各列的 RTMB 密度重抽它們（隨機效果也從先驗重抽），
  # checkConsistency()、oneStepPredict() 也靠它。估計時 OBS() 原值傳回，目標函數不變。
  # 有缺失值的變數（缺的元素是參數）與 dinterval 的設限代碼不標
  obs_vars <- unique(unlist(lapply(decls, \(d) {
    if (d$kind == "lik" && !identical(d$dist, "dinterval")) d$target
  })))
  obs_vars <- obs_vars[!obs_vars %in% vars_est & vapply(obs_vars, exists, logical(1), envir = cenv, inherits = FALSE)]
  obs_lines <- sprintf("%s <- RTMB::OBS(%s)", obs_vars, obs_vars)
  code_text <- c(sprintf("function(%s) {", arg), "  .ll <- 0", "  .jac <- 0", paste0("  ", obs_lines), paste0("  ", head_lines),
    paste0("  ", par_lines), paste0("  ", lines), paste0("  ", tail_line), "}")
  assign(".put_random", put_random, envir = cenv)
  f <- eval(parse(text = code_text), envir = cenv)
  sec_gen <- proc.time()[["elapsed"]] - t_gen

  par0 <- lapply(setNames(vars_est, vars_est), \(v) {
    if (v %in% fixed) {
      tr <- tr_plan[[v]]
      x <- value_tr[[tr$kind]]$forward(ir$values[[v]], tr$info, v)
      # fix() 在分配範圍的端點（斜率固定為 0）：log、logit 尺度上沒有值
      held <- if (length(map[[v]]) == length(x)) which(is.na(map[[v]]) & !is.finite(x))
      if (length(held) > 0 && tr$kind %in% c("log", "logit")) {
        el <- idx[[v]][held[1]]
        stop_fixed_scale(ir_row_name(ir, ir$def[[v]][el]), as.numeric(ir$values[[v]])[el], v, tr$kind)
      }
      return(x)
    }
    # random 與 sr 沒給 inits 時從 0 開始（內層每次評估都會重新找眾數或加總）
    x <- as.numeric(ir$values[[v]])[idx[[v]]]
    x[is.na(x)] <- 0
    x
  })
  check_start(par0, log_par)
  # sr_adaptive：先用 Laplace 錄帶，jaba_ml() 再換成適應性 Gauss–Hermite（見 adaptive_obj()）
  check_latent_support(ir, sr, random, sr_grid, sr_adaptive)
  if (is.null(integrate) && !sr_adaptive) check_sr_memory(ir, sr, random, sr_grid)
  integ <- NULL
  if (length(sr) > 0 && !sr_adaptive) {
    grids <- lapply(setNames(sr, sr), \(v) sr_grid_of(sr_grid, v))
    integ <- eng_sr_integrate(setNames(lapply(grids, \(g) TMB::SR(g)), sr), lengths(idx[sr]))
  }
  if (!is.null(integrate)) integ <- check_rules(integrate)
  t1 <- proc.time()[["elapsed"]]
  # 錄帶出錯時說明原因（taping_message()）；options(jaba.rtmb.show_code = TRUE) 另外印出產生的程式
  obj <- withCallingHandlers(
    RTMB::MakeADFun(f, par0, random = if (length(c(random, sr)) > 0) c(random, sr) else NULL,
      integrate = integ, map = map, silent = silent),
    error = function(e) {
      if (grepl("the model compares unknowns", conditionMessage(e), fixed = TRUE)) {
        stop(sub(".*(jaba\\.rtmb: the model compares)", "\\1", conditionMessage(e)), call. = FALSE)
      }
      if (grepl("Comparison is generally unsafe", conditionMessage(e), fixed = TRUE)) {
        stop_compares("ifelse() or `>`", jump = FALSE)
      }
      if (isTRUE(getOption("jaba.rtmb.show_code"))) message("jaba.rtmb: generated code:\n", paste(code_text, collapse = "\n"))
      stop(taping_message(conditionMessage(e), decls), call. = FALSE)
    }, warning = function(w) {
      # AD 值是複數：這個警告代表某個函數把未知數變成一般數字，導數不見了
      if (grepl("imaginary parts discarded", conditionMessage(w), fixed = TRUE)) {
        stop(taping_message("a function turns an unknown into a plain number", decls), call. = FALSE)
      }
    })
  sec_tape <- proc.time()[["elapsed"]] - t1
  # sr 單位的最大維度：3 維以上時 ad_hessian() 不呼叫 obj$he()（見那裡的說明）
  if (length(sr) > 0 && !is.null(integ)) obj$jaba_sr_dim <- sr_max_unit_dim(ir, sr, idx)
  # 有 Laplace 層：TMB 不提供 obj$he()（ad_hessian() 不呼叫它）
  obj$jaba_laplace <- length(random) > 0
  # NA 的常數（例如沒建模的共變數）會讓目標函數變 NA：指出是哪個
  if (!is.finite(obj$fn(obj$par))) {
    na_const <- names(constants)[vapply(constants, \(x) is.numeric(x) && anyNA(x), logical(1))]
    na_const <- intersect(na_const, all.vars(code))
    if (length(na_const) > 0) {
      stop("jaba.rtmb: the objective is NA at the start, and constants ", paste(na_const, collapse = ", "),
        " contain NA. A covariate with missing values must be modeled (x[i] ~ dnorm(...)) and passed as data, ",
        "or the rows with missing values removed.", call. = FALSE)
    }
  }
  # 逐單位的對數概似函數（正號，長度 n_unit + 1），由 jaba_casewise() 依單位標記產生。
  # 分組矩陣（.U<k> 等）放在這次呼叫自己的環境（父環境是 cenv）：以前寫進共用的 cenv，
  # 第二次呼叫會蓋掉第一次的矩陣，兩個逐單位函數不能同時用（巢狀求積同時要學校與學生兩種分組）
  make_unit_f <- function(unit_gid, n_unit) {
    uenv <- new.env(parent = cenv)
    gu <- gen_lines(unit_gid, n_unit, target = uenv)
    txt <- c(sprintf("function(%s) {", arg), "  .ll <- 0", "  .jac <- 0", sprintf("  .llu <- numeric(%dL)", n_unit + 1),
      paste0("  ", head_lines), paste0("  ", par_lines), paste0("  ", gu$lines),
      if (bayes) sprintf("  .llu[%dL] <- .llu[%dL] + .jac", n_unit + 1L, n_unit + 1L),
      if (length(ordered) > 0) sprintf("  .llu[%dL] <- .llu[%dL] + %s", n_unit + 1L, n_unit + 1L, ord_sum),
      "  .llu", "}")
    eval(parse(text = txt), envir = uenv)
  }
  list(obj = obj, ir = ir, f = f, make_unit_f = make_unit_f, code_text = code_text, sec_parse = sec_parse, sec_gen = sec_gen,
    sec_tape = sec_tape, n_nodes = sum(calc), n_vec = n_vec, n_row = n_row, idx = idx, simplex_par = simplex_par)
}

# RTMB 錄不起來的模式：說明原因，列出不是基本運算的函數
taping_message <- function(why, decls) {
  if (startsWith(why, "jaba.rtmb:")) return(why)
  known <- c(elementwise_fns, "[", "sum", "prod", "mean", "ifelse", "c", ":", "%*%", "inprod", "~", "<-", "T", names(vec_dist))
  odd <- setdiff(unlist(lapply(decls, \(d) called_funs(d$rhs))), known)
  sprintf(paste0("jaba.rtmb: RTMB cannot record this model (%s). Every function of an unknown needs a version for automatic ",
    "differentiation%s. Compute it from the data before the model, write it with +, -, *, /, ^, exp(), log() and similar ",
    "functions, or use cond_gibbs() of the package jaba"), why,
    if (length(odd) == 0) "" else sprintf("; check %s", paste0("`", odd, "()`", collapse = ", ")))
}

# jaba.ir 的訊息用層的名稱（`sr`、`random`），換成使用者寫的管線
pipe_words <- function(msg) {
  if (!grepl("`(sr|random)`", msg)) return(msg)
  msg <- sub("^marginalize: ", "jaba.rtmb: ", msg)
  msg <- gsub("(in `random`)", "(|> laplace())", msg, fixed = TRUE)
  msg <- gsub("Put it in `sr` instead", "Write |> quadrature() for it instead", msg, fixed = TRUE)
  msg <- gsub("in `random` or `sr`", "under |> laplace() or |> quadrature()", msg, fixed = TRUE)
  gsub("`random`", "laplace()", gsub("`sr`", "quadrature()", msg, fixed = TRUE), fixed = TRUE)
}

# 決定性變數，它的上游沒有未知數：只有資料，或還有加總掉的類別（classes）
plain_vars <- function(ir, vars_est, classes = character()) {
  cand <- setdiff(names(ir$vars), c(vars_est, classes))
  target_of <- vapply(ir$decls, `[[`, character(1), "target")
  # 讀到估計參數的變數（直接或經過別的決定性變數）。沒寫先驗的參數在 IR 裡沒有列，只能看名稱
  dep <- vars_est
  repeat {
    new <- unlist(lapply(ir$decls, \(d) if (d$type == "determ" && any(all.vars(d$code) %in% dep)) d$target))
    if (all(new %in% dep)) break
    dep <- union(dep, new)
  }
  ok <- vapply(setdiff(cand, dep), \(v) {
    rows <- ir_var_rows(ir, v)
    if (length(rows) == 0 || any(ir$row_stoch[rows])) return(FALSE)
    # 只看直接讀到的隨機變數（經過決定性變數），類別自己的先驗不算
    up <- ir_stoch_parents(ir, rows)
    up <- up[!ir$row_obs[up]]
    all(target_of[ir$row_decl[up]] %in% classes)
  }, logical(1))
  names(ok)[ok]
}

# plain 變數的指定改用 base 的 [<-：錄帶時 cenv 的 [<- 會把整個陣列變成 AD 值
set_plain <- function(st, plain) {
  tgt <- st[[2]]
  if (!is.call(tgt) || !identical(tgt[[1]], as.name("[")) || !all.vars(tgt[[2]])[1] %in% plain) return(st)
  call("<-", tgt[[2]], as.call(c(list(quote(base::`[<-`)), as.list(tgt)[-1], list(value = st[[3]]))))
}

# 隨機效果寫進變數：x[i] <- value。obj$simulate() 時 value 是 simref（RTMB 依先驗重抽的參照），
# 不能逐元素寫進 AD 向量：i 正好是整個變數（依序）時直接用它，否則說明不支援
put_random <- function(x, i, value) {
  if (inherits(value, "simref")) {
    if (length(i) == length(x) && all(i == seq_along(x))) return(value)
    stop("jaba.rtmb: simulate() needs every element of a random effect to be random (none fixed by data or inits)",
      call. = FALSE)
  }
  x[i] <- value
  x
}

# 這個 R 行程到目前為止的峰值記憶體（Linux）（MB，/proc 的 VmHWM）
peak_mb <- function() {
  if (!file.exists("/proc/self/status")) return(NA_real_)
  st <- readLines("/proc/self/status")
  kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM", st, value = TRUE)))
  round(kb / 1024)
}


# 剖析 BUGS 程式成中介表示（R/ir.R 的 bugs_ir()）。回傳 list(ir, sec = 剖析秒數)
parse_model <- function(code, constants, data, inits) {
  t0 <- proc.time()[["elapsed"]]
  absent <- setdiff(loop_size_names(code), c(names(data), names(constants)))
  if (length(absent) > 0) {
    stop(sprintf("jaba.rtmb: the loop size %s is not given; add it to `data`, for example %s = nrow(...)",
      paste(absent, collapse = ", "), absent[1]), call. = FALSE)
  }
  ir <- ir_compile(code, c(constants, data), inits)
  note_missing_observed(ir)
  list(ir = ir, sec = proc.time()[["elapsed"]] - t0)
}

# 有宣告的資料變數裡有 NA：那些列不進概似。以前沒有任何訊息，使用者看不出 nobs 變少了。
# 有別的敘述讀到缺的值時（建模的共變數），它們是未知數，和模式一起積掉或估計，不是略過
note_missing_observed <- function(ir) {
  if (is.null(ir$observed) || is.null(ir$def)) return(invisible())
  for (v in names(ir$def)) {
    if (!isTRUE(ir$vars[[v]]$data)) next
    declared <- !is.na(ir$def[[v]])
    n_na <- sum(declared & !ir$observed[[v]])
    if (n_na > 0) {
      na_rows <- unique(ir$def[[v]][declared & !ir$observed[[v]]])
      kids <- unique(ir_row_dist(ir, ir_dependents(ir, na_rows, self = FALSE, stoch_only = TRUE)))
      why <- if (length(kids) == 0) "they are left out of the likelihood" else if (all(kids == "dinterval")) {
        "they enter the likelihood as censored values"
      } else {
        "other statements read them, so they are unknowns of the model"
      }
      message(sprintf("jaba.rtmb: %d of the %d values of `%s` are NA; %s", n_na, sum(declared), v, why))
    }
  }
  invisible()
}

# for 迴圈範圍裡用到的名稱（例如 1:N 的 N）
loop_size_names <- function(code) {
  out <- character()
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    if (identical(e[[1]], as.name("for"))) out <<- c(out, all.vars(e[[3]]))
    for (a in call_args(e)) walk(a)
  }
  walk(code)
  unique(out)
}


# 潛在變數 v 的隨機宣告（定義它沒有觀測到的元素的宣告）
latent_decls <- function(ir, v) unique(ir$row_decl[ir_latent_rows(ir, v)])

# 一個隨機宣告的支撐（所有列共同的範圍）：分配本身（正值分配、dbeta、dunif）與 T(L, U) 的界
# 界限讀到未知數時 lo/hi 是 NA（有界，但不知道在哪），unknown 是那些名稱
decl_support <- function(ir, k) {
  d <- ir$decls[[k]]
  sp <- decl_row_support(ir, k)
  list(dist = d$dist, lo = max(sp$lower), hi = min(sp$upper), truncated = isTRUE(d$truncated), unknown = sp$unknown)
}

# 潛在變數的支撐：
# - 固定格點的 sr：格點要落在支撐內（含 T() 的界），否則格點加總在支撐外也加了密度
#   （T(dnorm(0, 1), 0, ) 的密度式在負值也是正的：實測 -logLik 41.05，正確值 48.92）
# - random（Laplace）與適應性求積：在整條實數線上積分。範圍有限的分配在邊界外還有求積點，
#   積出來是錯的（指數分配實測 -111.01，正確值 -110.56）：拒絕，並告訴使用者怎麼改寫
check_latent_support <- function(ir, sr, random, sr_grid, sr_adaptive) {
  whole_line <- c(random, if (sr_adaptive) sr)
  for (v in whole_line) {
    for (k in latent_decls(ir, v)) {
      sp <- decl_support(ir, k)
      if (identical(c(sp$lo, sp$hi), c(-Inf, Inf))) next
      # Laplace 只看眾數附近：密度在範圍外自己變成 -Inf 或 NaN 的分配（gamma、lognormal、beta），眾數留在範圍裡，
      # 只要起始值（inits）在範圍裡就可以
      cut_off <- sp$truncated || sp$dist %in% c("dunif", "dexp", "dhalfflat", "dpc_sd")
      x0 <- as.numeric(ir$values[[v]])[which(ir$row_decl[ir$def[[v]]] == k)]
      if (v %in% random && !cut_off && isTRUE(all(x0 > sp$lo & x0 < sp$hi))) next
      stop(bounded_latent_message(ir$decls[[k]], sp, v %in% random), call. = FALSE)
    }
  }
  if (sr_adaptive) return(invisible(TRUE))
  for (v in sr) {
    grid <- sr_grid_of(sr_grid, v)
    if (is.null(grid)) next
    for (k in latent_decls(ir, v)) {
      sp <- decl_support(ir, k)
      if (is.na(sp$lo) || is.na(sp$hi)) {
        stop(sprintf(paste0("jaba.rtmb: `%s` has a truncation T() whose bounds are not constants; the grid cannot ",
          "be checked against them. Give the bounds as numbers"), v), call. = FALSE)
      }
      if (min(grid) < sp$lo || max(grid) > sp$hi) {
        stop(sprintf(paste0("jaba.rtmb: the grid [%g, %g] for `%s` goes outside the support [%g, %g] of its ",
          "%s prior%s; give a grid inside the support, |> grid(nodes = )"), min(grid), max(grid), v, sp$lo, sp$hi, sp$dist,
          if (sp$truncated) " with T()" else ""), call. = FALSE)
      }
    }
  }
  invisible(TRUE)
}

# sr 和 random 混用時的記憶體預估
# 只有 sr 時，記憶體隨資料筆數成長，和格點數無關（2PL 實測每筆約 90 bytes）。
# sr 和 random 混用時，內層 Laplace 的 Hessian 要在每個 sr 單位的每個格點上算一次，
# 記憶體約為 sr 單位數 × 格點數 × (n + r²) × 280 bytes，n 是一個 sr 單位的資料筆數，
# r 是它碰到的 random 元素數（實測：交叉 2PL r = J，巢狀 θ 在學校效果下 r = 1；
# P 100–2000、J 10–20、Q 30–120，常數 250–330 bytes）
sr_memory_gb <- function(ir, sr, random, sr_grid, n_probe = 20) {
  if (length(sr) == 0 || length(random) == 0) return(0)
  # random 變數的隨機列各有幾個元素
  rand_size <- integer(ir_n_rows(ir))
  for (v in random) {
    d <- ir$def[[v]]
    if (is.null(d)) next
    cnt <- tabulate(d[!is.na(d)], ir_n_rows(ir))
    rand_size <- rand_size + cnt * ir$row_stoch
  }
  total <- 0
  for (v in sr) {
    grid <- sr_grid_of(sr_grid, v)
    if (is.null(grid)) next
    n_grid <- length(grid) - 1
    rows <- ir_var_rows(ir, v)
    probe <- unique(rows[round(seq(1, length(rows), length.out = min(n_probe, length(rows))))])
    cost <- vapply(probe, \(g) {
      deps <- ir_dependents(ir, g, self = FALSE, stoch_only = TRUE)
      parents <- ir_stoch_parents(ir, c(g, deps))
      r <- sum(rand_size[parents])
      length(deps) + r^2
    }, numeric(1))
    total <- total + length(rows) * n_grid * mean(cost) * 280
  }
  total / 1024^3
}

# 可用記憶體（GB，Linux 的 MemAvailable）；讀不到時回傳 NA
# 預估超過可用記憶體的一半（讀不到時超過 8 GB）就警告；TMB 在記憶體不足時只會回傳 NaN
check_sr_memory <- function(ir, sr, random, sr_grid) {
  need <- sr_memory_gb(ir, sr, random, sr_grid)
  avail <- available_memory_gb()
  limit <- memory_limit_gb(avail)
  if (!is.finite(avail)) avail <- NA_real_
  if (need > limit) {
    avail_txt <- if (is.na(avail)) "" else sprintf("; about %.1f GB is available", avail)
    warning(sprintf(paste0("jaba.rtmb: the Laplace layer sits on top of the grid, which needs about ",
      "%.1f GB%s. If memory runs out, TMB returns NaN and the fit fails. Use a coarser or narrower grid, ",
      "|> grid(nodes = ), or |> laplace() for `%s`."), need, avail_txt, paste(sr, collapse = "`, `")), call. = FALSE)
  }
  invisible(need)
}

# 起始值檢查：缺 inits 的會是 NA；log_par 需要正的起始值
check_start <- function(par0, log_par) {
  for (v in names(par0)) {
    x <- par0[[v]]
    if (any(is.na(x))) {
      stop(sprintf(paste0("jaba.rtmb: `%s` has missing starting values; give them in `inits`%s, or write a prior ",
        "for it in the code (starting values are then taken from the prior)"), v,
        if (v %in% log_par) " (positive, because it is in `log_par`)" else ""), call. = FALSE)
    }
    if (any(!is.finite(x))) {
      stop(sprintf("jaba.rtmb: `%s` has a non-finite starting value%s", v,
        if (v %in% log_par) "; `log_par` variables need positive inits" else ""), call. = FALSE)
    }
  }
  invisible(TRUE)
}

# 設限資料（JAGS／nimble 的 dinterval）：
#   y[i] ~ dnorm(mu[i], sd = s)
#   c[i] ~ dinterval(y[i], cut[i, 1:2])
# y 觀測到的列照常算密度（dinterval 的機率是 1）；y 是 NA 的列換成區間機率
# log(F(上界) - F(下界))，界限由觀測的 c 與 cut 決定（nimble 的定義：c = 0 若 y <= cut[1]，
# c = k 若 cut[k] < y <= cut[k + 1]，c = K 若 y > cut[K]）。左設限、右設限、區間設限分三行向量化
censor_lines <- function(ir, lv, cenv, mz, vars_est, unit_gid = NULL, unit_dim = 0) {
  decls <- ir$decls
  out <- character(0)
  dk <- which(vapply(decls, \(d) identical(d$dist, "dinterval"), logical(1)))
  for (k in dk) {
    d <- decls[[k]]
    args <- as.list(d$rhs)[-1]
    t_expr <- args[[1]]
    c_expr <- args[[2]]
    y_var <- all.vars(t_expr)[1]
    if (!is.call(t_expr) || !identical(t_expr[[1]], as.name("["))) {
      stop("jaba.rtmb: dinterval() needs an indexed variable as its first argument: ", deparse(d$code)[1], call. = FALSE)
    }
    yk <- which(vapply(decls, \(dd) dd$type == "stoch" && identical(all.vars(dd$lhs)[1], y_var), logical(1)))
    if (length(yk) != 1) stop("jaba.rtmb: dinterval(): `", y_var, "` needs exactly one `~` declaration", call. = FALSE)
    if (y_var %in% vars_est) stop("jaba.rtmb: the censored variable `", y_var, "` must be data, not in a layer", call. = FALSE)
    dy <- decls[[yk]]
    y_tgt <- dy$lhs
    y_idx <- as.list(y_tgt)[-(1:2)]
    if (!all(vapply(y_idx, is.name, logical(1))) || length(y_idx) != length(t_expr) - 2) {
      stop("jaba.rtmb: dinterval(): write `", y_var, "` with loop indices only (", deparse(y_tgt), ")", call. = FALSE)
    }
    if (!is.null(mz) && k %in% mz$block_decl) stop("jaba.rtmb: dinterval() inside a marginalized block is not supported")
    # 每列：t 對應的節點是否缺失、觀測的區間與界限
    um <- d$grid
    idx_names <- decl_index_names(d)
    env_vals <- new.env(parent = cenv)
    for (v in setdiff(unlist(lapply(list(t_expr, c_expr, d$lhs), all.vars)), idx_names)) {
      if (!exists(v, envir = cenv, inherits = FALSE)) assign(v, ir$values[[v]] %||% ir$inputs[[v]], envir = env_vals)
    }
    y_dims <- ir$vars[[y_var]]$dims
    rows <- lapply(seq_len(nrow(um)), \(r) {
      for (ix in idx_names) assign(ix, um[r, index_col(d, ix)], envir = env_vals)
      y_sub <- lapply(as.list(t_expr)[-(1:2)], \(e) as.integer(eval(e, env_vals)))
      y_elem <- ir_linear_index(y_sub, y_dims)
      list(na = !ir$observed[[y_var]][y_elem], cval = eval(d$lhs, env_vals), cuts = eval(c_expr, env_vals),
        elem = y_elem)
    })
    na_rows <- which(vapply(rows, `[[`, logical(1), "na"))
    if (length(na_rows) == 0) next
    lo <- vapply(rows[na_rows], \(r) if (r$cval == 0) -Inf else r$cuts[r$cval], numeric(1))
    hi <- vapply(rows[na_rows], \(r) if (r$cval >= length(r$cuts)) Inf else r$cuts[r$cval + 1], numeric(1))
    if (anyNA(c(lo, hi))) stop("jaba.rtmb: dinterval(): the observed `", all.vars(d$lhs)[1], "` must be data without NA where `", y_var, "` is missing", call. = FALSE)
    # y 本身有截斷時：設限的區間和截斷的範圍取交集，再除以範圍內的機率
    y_gid <- ir$def[[y_var]][vapply(rows[na_rows], `[[`, integer(1), "elem")]
    trunc <- isTRUE(dy$truncated)
    if (trunc) {
      sp <- decl_row_support(ir, yk)
      t_lo <- sp$lower[y_gid - ir$gid0[yk]]
      t_hi <- sp$upper[y_gid - ir$gid0[yk]]
      lo <- pmax(lo, t_lo)
      hi <- pmin(hi, t_hi)
      if (any(lo >= hi)) {
        stop(sprintf("jaba.rtmb: `%s` is censored outside the range given by lower = and upper =: %s",
          ir_row_name(ir, y_gid[which(lo >= hi)[1]]), stmt_text(dy)), call. = FALSE)
      }
    }
    # y 的分配與參數，y 的索引換成 dinterval 裡 t 的下標
    yv <- subst_link(normalize_logistic(dy$rhs), lv)
    sub_y <- setNames(as.list(t_expr)[-(1:2)], vapply(y_idx, as.character, character(1)))
    y_args <- lapply(as.list(yv)[-1], \(e) do.call(substitute, list(e, sub_y)))
    sub <- list()
    for (ix in idx_names) {
      cname <- sprintf(".ci%d_%s", k, ix)
      assign(cname, as.integer(um[na_rows, index_col(d, ix)]), envir = cenv)
      sub[[ix]] <- as.name(cname)
    }
    # log(F(上界) - F(下界))：一端是無限大的列就是左設限或右設限
    mass_of <- function(tag, lo, hi) {
      nm <- paste0(".c", tag, c("lo", "hi"), k)
      assign(nm[1], lo, envir = cenv)
      assign(nm[2], hi, envir = cenv)
      log_mass_call(dy$dist, y_args, as.name(nm[1]), as.name(nm[2]), dy, "dinterval()")
    }
    dens <- mass_of("", lo, hi)
    if (trunc) dens <- call("-", dens, mass_of("t", t_lo, t_hi))
    st <- if (is.null(unit_gid)) {
      call("<-", as.name(".ll"), call("+", as.name(".ll"), call("sum", dens)))
    } else {
      u_name <- sprintf(".Uc%d", k)
      assign(u_name, Matrix::sparseMatrix(i = unit_gid[y_gid], j = seq_along(y_gid), x = 1,
        dims = c(unit_dim, length(y_gid))), envir = cenv)
      call("<-", as.name(".llu"), call("+", as.name(".llu"), call("as.vector", call("%*%", as.name(u_name), dens))))
    }
    if (length(idx_names) > 0) st <- vectorize_expr(st, sub)
    out <- c(out, paste(deparse(st, width.cutoff = 500), collapse = " "))
  }
  out
}


# 支撐為正的分配（預設下界、sr 格點的支撐檢查）
positive_dists <- jaba.ir::ir_positive_dists

# sr 變數 v 的格點：一個向量給所有 sr 變數共用，或以變數名稱命名的清單（缺了就說明）
sr_grid_of <- function(sr_grid, v) {
  if (!is.list(sr_grid)) return(check_nodes(sr_grid, v))
  g <- sr_grid[[v]]
  if (is.null(g)) stop("jaba.rtmb: `sr_grid` is a named list without an entry for `", v, "`", call. = FALSE)
  check_nodes(g, v)
}

# 格點是由小到大的位置，不是點數。TMB 取相鄰兩點的中間，只給一個數時沒有點可算，整個 R 會當掉
check_nodes <- function(g, v) {
  if (is.null(g)) return(g)
  x <- if (is.numeric(g)) as.vector(g)
  if (length(x) >= 2 && all(is.finite(x)) && all(diff(x) > 0)) return(g)
  n <- if (length(x) == 1 && is.finite(x) && x >= 2 && x == round(x)) x
  stop(sprintf("jaba.rtmb: the grid for `%s` needs two or more increasing numbers, the positions of the nodes%s. Write |> grid(nodes = seq(-7, 7, %s)), or |> grid() for -7 to 7 by 0.2",
    v, if (is.null(n)) "" else sprintf(", not how many there are (%g)", n),
    if (is.null(n)) "0.2" else sprintf("length.out = %g", n)), call. = FALSE)
}

# 呼叫的引數，去掉空的（例如 T(dnorm(0, 1), 0, ) 留空的上界）；空引數不能當成值傳遞
call_args <- function(e) {
  args <- as.list(e)[-1]
  if (length(args) == 0) return(args)
  args[as.character(args) != ""]
}

# 好幾個 enumerate() 變數一起加總：類別是所有變數的組合（state_tab 的一列，第一個變數變得最快）。
# 每一列資料讀到的各變數要屬於同一個單位；各自的先驗在迴圈裡相加。只有一個變數時原樣回傳
join_classes <- function(ir, mz_list) {
  if (length(mz_list) < 2) return(if (length(mz_list) == 1) mz_list[[1]])
  z <- names(mz_list)
  what <- paste(sprintf("`%s`", z), collapse = " and ")
  advice <- paste("Write one class variable that holds all the combinations, or binary attributes in one matrix:",
    "alpha ~ bernoulli(p, dim = c(N, K)) |> enumerate(). Or draw the classes with cond_gibbs() of the package jaba")
  fail <- \(why) stop("jaba.rtmb: ", what, " are summed over together, but ", why, ". ", advice, call. = FALSE)
  if (any(vapply(mz_list, \(m) isTRUE(m$is_markov), logical(1)))) fail("one of them is a Markov chain of classes")
  n_grp <- vapply(mz_list, `[[`, numeric(1), "n_grp")
  if (length(unique(n_grp)) > 1) fail(sprintf("they have %s units", paste(n_grp, collapse = " and ")))
  n_class <- vapply(mz_list, `[[`, numeric(1), "n_class")
  if (prod(n_class) > 4096) fail(sprintf("they have %.0f combinations of classes (at most 4096)", prod(n_class)))
  label <- mz_list[[1]]$label
  for (m in mz_list[-1]) {
    clash <- which(!is.na(label) & !is.na(m$label) & label != m$label)
    if (length(clash) > 0) fail(sprintf("%s reads two different units", ir_row_name(ir, clash[1])))
    label <- ifelse(is.na(label), m$label, label)
  }
  z_decl <- vapply(mz_list, `[[`, numeric(1), "z_decl")
  block_decl <- setdiff(unique(unlist(lapply(mz_list, `[[`, "block_decl"))), z_decl)
  state_tab <- as.matrix(expand.grid(lapply(n_class, seq_len)))
  dimnames(state_tab) <- NULL
  parts <- unname(Map(\(m, p) c(m, list(sfx = as.character(p))), mz_list, seq_along(mz_list)))
  list(z = z, z_decl = unname(z_decl), n_class = nrow(state_tab), n_grp = n_grp[[1]], label = label,
    block_decl = block_decl, parts = parts, state_tab = state_tab)
}

# 組合的名稱，例如 z=2,alpha=01（二元屬性寫成每個屬性一位數）
joint_class_names <- function(mz_list) {
  lab <- Map(\(m, z) paste0(z, "=", if (isTRUE(m$multi)) apply(m$state_tab, 1, paste, collapse = "") else seq_len(m$n_class)),
    mz_list, names(mz_list))
  do.call(paste, c(unname(as.list(expand.grid(lab, stringsAsFactors = FALSE))), sep = ","))
}

# 部分觀測的邊際化變數：觀測到的單位只保留和觀測值相符的類別（聯合狀態）。
# 回傳 n_grp × n_class 的 0／-1e12 矩陣，加在每一類的 log 項上；沒有觀測值時回傳 NULL。
# 用很大的有限負數而不是 -Inf：兩個 -Inf 做 logspace_add 在帶子上是 NaN
marg_mask <- function(ir, mz, data) {
  if (!is.null(mz$parts)) {
    # 每個變數的遮罩照組合展開後相加
    ms <- lapply(seq_along(mz$parts), \(p) {
      m <- marg_mask(ir, mz$parts[[p]], data)
      if (is.null(m)) NULL else m[, mz$state_tab[, p], drop = FALSE]
    })
    ms <- Filter(Negate(is.null), ms)
    return(if (length(ms) == 0) NULL else Reduce(`+`, ms))
  }
  zv_all <- data[[mz$z]]
  if (is.null(zv_all) || all(is.na(zv_all))) return(NULL)
  zv <- as.vector(zv_all)[match(mz$z_gid, ir$def[[mz$z]])]
  # 觀測值不在可能的類別裡（例如 dcat 的 0）：每一類都被遮掉，目標函數是 5e12 而收斂碼是 0。直接停
  ok_vals <- if (isTRUE(mz$multi)) c(0, 1) else seq_len(mz$n_class)
  bad_obs <- !is.na(zv) & !zv %in% ok_vals
  if (any(bad_obs)) {
    stop(sprintf(paste0("jaba.rtmb: observed values of `%s` must be %s; found %s"), mz$z,
      if (isTRUE(mz$multi)) "0 or 1" else sprintf("class numbers 1 to %d", mz$n_class),
      paste(utils::head(unique(zv[bad_obs]), 5), collapse = ", ")), call. = FALSE)
  }
  mask <- matrix(0, mz$n_grp, mz$n_class)
  grp <- mz$label[mz$z_gid]
  for (j in which(!is.na(zv))) {
    if (isTRUE(mz$multi)) {
      bad <- mz$state_tab[, mz$attr_of[j]] != zv[j]
    } else {
      bad <- seq_len(mz$n_class) != zv[j]
    }
    mask[grp[j], bad] <- -1e12
  }
  mask
}
