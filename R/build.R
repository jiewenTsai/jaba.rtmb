# 引擎主體：BUGS 程式碼 → 中介表示（bugs_ir()）→ 向量化 RTMB 目標函數 → MakeADFun
# 使用者介面在 jaba.R（jaba()）；這裡是內部函數
jaba_build <- function(code, constants, data, inits, fixed, random = character(), sr = character(),
                     log_par = character(), bayes = FALSE, sr_grid = seq(-7, 7, 0.2), integrate = NULL,
                     map = list(), silent = TRUE, marginalize = character(), pd_par = character(),
                     ordered_par = list(), dcat_sum_one = FALSE, sr_adaptive = FALSE, parsed = NULL) {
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
  ir <- ir_layer(ir, data, fixed = fixed, random = random, sr = sr, marginalize = marginalize, log_par = log_par,
    pd_par = pd_par, ordered_par = ordered_par, bayes = bayes)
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
  for (nm in names(vec_dist)) assign(paste0(".d_", nm), vec_dist[[nm]], envir = cenv)
  # log-sum-exp（softmax 改存 log 尺度時用，見 link_vars）
  assign(".lse", function(v) Reduce(RTMB::logspace_add, lapply(seq_along(v), \(i) v[i])), envir = cenv)
  # 逐項的 log-sum-exp（向量化版，見 expand_ranges）：每個引數是一個向量，逐元素相加
  assign(".lse_n", function(...) Reduce(RTMB::logspace_add, list(...)), envir = cenv)
  for (nm in names(constants)) assign(nm, constants[[nm]], envir = cenv)
  for (nm in names(data)) assign(nm, ir$values[[nm]] %||% data[[nm]], envir = cenv)

  # 邊際化的離散索引節點（設定與合法性檢查在 ir_layer()）
  mz <- lay$mz
  in_block <- function(kk) !is.null(mz) && kk %in% mz$block_decl
  keep_row <- lay$keep_row
  need_det <- lay$need_det
  # 一個宣告要用的列（ir_layer() 的 row_in_obj）
  decl_gids <- function(kk) {
    g <- ir_decl_rows(ir, kk)
    g[lay$row_in_obj[g]]
  }

  lv <- link_vars(decls, exclude = c(vars_est, names(data)))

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
    trunc_term <- if (isTRUE(d$truncated)) trunc_log_mass(dist, args, d) else NULL
    drop <- names(args) %in% c("lower_", "upper_") | startsWith(names(args) %||% character(), ".")
    args <- args[!drop]
    # dunif 的密度是 -log(max - min)，不檢查 x 是否在範圍內（不可微）。資料的範圍含待估參數時
    # （y ~ dunif(0, b)），最大化會把範圍縮到 0：直接拒絕
    if (dist == "dunif" && all.vars(target)[1] %in% names(data)) {
      bound_vars <- setdiff(unlist(lapply(list(args$min, args$max), all.vars)), c(names(constants), decl_index_names(d)))
      if (length(bound_vars) > 0) {
        stop("jaba: data with dunif() bounds that depend on unknowns (", paste(bound_vars, collapse = ", "),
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
      if (!is.null(mz) && any(comp %in% mz$z_decl)) {
        if (length(comp) > 1L) stop("marginalize: ", mz$z, " is inside a cycle of declarations")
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
          line <- c(line, paste(deparse(vectorize_expr(st, sub), width.cutoff = 500), collapse = " "))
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
          if (isTRUE(mz$is_markov)) {
            mk_i <- (mz$label[gids] - 1L) * mz$markov$n_time + mz$markov$time_label[gids]
            grp_mat <- Matrix::sparseMatrix(i = mk_i, j = seq_along(gids), x = 1,
              dims = c(mz$markov$n_units * mz$markov$n_time, length(gids)))
          } else {
            grp_mat <- Matrix::sparseMatrix(i = mz$label[gids], j = seq_along(gids), x = 1,
              dims = c(mz$n_grp, length(gids)))
          }
          assign(g_name, grp_mat, envir = target)
        }
        if (!blk && unit_mode && d$type == "stoch") assign(g_name, unit_matrix(gids), envir = target)
        line <- paste(deparse(vectorize_expr(st, sub), width.cutoff = 500), collapse = " ")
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
            if (isTRUE(mz$is_markov)) {
              mk_i_g <- (mz$label[gids[members]] - 1L) * mz$markov$n_time + mz$markov$time_label[gids[members]]
              assign(gname_g, Matrix::sparseMatrix(i = mk_i_g, j = seq_along(members), x = 1,
                dims = c(mz$markov$n_units * mz$markov$n_time, length(members))), envir = target)
            } else {
              assign(gname_g, Matrix::sparseMatrix(i = mz$label[gids[members]], j = seq_along(members), x = 1,
                dims = c(mz$n_grp, length(members))), envir = target)
            }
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
        if (blk) {
          tab$grp <- if (isTRUE(mz$is_markov)) {
            (mz$label[tab$gid] - 1L) * mz$markov$n_time + mz$markov$time_label[tab$gid]
          } else {
            mz$label[tab$gid]
          }
        }
        if (unit_mode) tab$unit <- unit_gid[tab$gid]
        tname <- sprintf(".rows%d", ci)
        assign(tname, tab, envir = target)
        branch <- vapply(comp, \(kk) {
          dd <- decls[[kk]]
          inames <- decl_index_names(dd)
          set_idx <- vapply(inames, \(ix) sprintf("%s <- .um%d[.r, %dL]", ix, kk, index_col(dd, ix)), character(1))
          if (length(inames) > 0) assign(sprintf(".um%d", kk), dd$grid, envir = target)
          body <- paste(c(set_idx, paste(deparse(stmt_row(dd, if (blk) "grp_row" else if (unit_mode) "unit_row" else "ll"), width.cutoff = 500),
            collapse = " ")), collapse = "; ")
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
      if (!is.null(lay$mz_list) && length(lay$mz_list) > 1L) {
        stop("jaba (RTMB): multiple enumerate() variables are supported in jaba.torch; RTMB currently supports a single enumerate() or markov() |> enumerate()",
          call. = FALSE)
      }
      if (isTRUE(mz$is_markov)) {
        mk <- mz$markov
        n_u_mk <- as.integer(mk$n_units)
        n_t_mk <- as.integer(mk$n_time)
        K_mk <- as.integer(mz$n_class)
        init_kd <- unique(ir$row_decl[mk$init_gid])
        trans_kd <- unique(ir$row_decl[mk$trans_gid])
        if (length(init_kd) != 1L || length(trans_kd) != 1L) {
          stop("jaba (RTMB): markov() expects one initial declaration and one transition declaration", call. = FALSE)
        }
        dz0 <- decls[[init_kd]]
        sub0 <- list()
        r0 <- mk$init_gid - ir$gid0[init_kd]
        for (ix in decl_index_names(dz0)) {
          cname <- sprintf(".iz0_%s", ix)
          assign(cname, as.integer(dz0$grid[r0, index_col(dz0, ix)]), envir = target)
          sub0[[ix]] <- as.name(cname)
        }
        p0_k <- subst_range(subst_link(as.list(dz0$rhs)[["prob"]], lv))
        p0_line <- paste(deparse(vectorize_expr(p0_k, sub0), width.cutoff = 500), collapse = " ")

        dzt <- decls[[trans_kd]]
        subt <- list()
        rt <- mk$trans_gid - ir$gid0[trans_kd]
        for (ix in decl_index_names(dzt)) {
          cname <- sprintf(".izt_%s", ix)
          assign(cname, as.integer(dzt$grid[rt, index_col(dzt, ix)]), envir = target)
          subt[[ix]] <- as.name(cname)
        }
        # 在轉移宣告中將 z[...] 換成迴圈變數 .kp（前一期狀態），1:K 換成 .kz（本期狀態）
        subst_mk_prev <- function(e, znm) {
          if (!is.call(e)) return(e)
          if (identical(e[[1]], as.name("[")) && is.name(e[[2]]) && identical(as.character(e[[2]]), znm)) {
            return(as.name(".kp"))
          }
          for (kk in seq_along(e)[-1]) {
            if (!(is.symbol(e[[kk]]) && !nzchar(as.character(e[[kk]])))) e[[kk]] <- subst_mk_prev(e[[kk]], znm)
          }
          e
        }
        pt_k <- subst_range(subst_mk_prev(subst_link(as.list(dzt$rhs)[["prob"]], lv), mz$z))
        pt_line <- paste(deparse(vectorize_expr(pt_k, subt), width.cutoff = 500), collapse = " ")

        pos_tr <- match(mk$trans_gid, mz$z_gid)
        tr_u <- as.integer(mk$unit_of_z[pos_tr])
        tr_t <- as.integer(mk$time_of_z[pos_tr]) - 1L
        tr_ord <- order(tr_t, tr_u)
        assign(".mk_tr_ord", tr_ord, envir = target)
        assign(".mk_u_idx", lapply(seq_len(n_t_mk), \(tt) (seq_len(n_u_mk) - 1L) * n_t_mk + tt), envir = target)
        assign(".mk_tr_sl", lapply(seq_len(n_t_mk - 1L), \(tt) (tt - 1L) * n_u_mk + seq_len(n_u_mk)), envir = target)

        marg_lines <- c(
          sprintf(".mk_p0 <- lapply(seq_len(%dL), function(.kz) %s + numeric(%dL))", K_mk, p0_line, n_u_mk),
          ".mk_p0_s <- Reduce(`+`, .mk_p0)",
          sprintf(".mk_lp0 <- lapply(seq_len(%dL), function(.kz) log(.mk_p0[[.kz]]) - log(.mk_p0_s))", K_mk),
          sprintf(".mk_ltr <- lapply(seq_len(%dL), function(.kp) {", K_mk),
          sprintf("  .pts <- lapply(seq_len(%dL), function(.kz) (%s + numeric(%dL))[.mk_tr_ord])",
            K_mk, pt_line, length(mk$trans_gid)),
          "  .pts_s <- Reduce(`+`, .pts)",
          sprintf("  lapply(seq_len(%dL), function(.kz) log(.pts[[.kz]]) - log(.pts_s))", K_mk),
          "})",
          sprintf(".mk_em <- vector(\"list\", %dL)", K_mk),
          sprintf("for (.kz in seq_len(%dL)) {", K_mk),
          sprintf("  .lzk <- RTMB::AD(numeric(%dL))", n_u_mk * n_t_mk),
          paste0("  ", block_lines),
          "  .mk_em[[.kz]] <- .lzk",
          "}",
          sprintf(".mk_al_all <- vector(\"list\", %dL)", n_t_mk),
          sprintf(".mk_al_all[[1L]] <- lapply(seq_len(%dL), function(.kz) .mk_lp0[[.kz]] + .mk_em[[.kz]][.mk_u_idx[[1L]]])", K_mk),
          sprintf("if (%dL >= 2L) for (.tm in 2L:%dL) {", n_t_mk, n_t_mk),
          "  .sl <- .mk_tr_sl[[.tm - 1L]]",
          "  .ui <- .mk_u_idx[[.tm]]",
          sprintf("  .mk_al_all[[.tm]] <- lapply(seq_len(%dL), function(.kc) {", K_mk),
          sprintf("    .mk_em[[.kc]][.ui] + Reduce(RTMB::logspace_add, lapply(seq_len(%dL), function(.kp) .mk_al_all[[.tm - 1L]][[.kp]] + .mk_ltr[[.kp]][[.kc]][.sl]))", K_mk),
          "  })",
          "}",
          sprintf(".lz <- Reduce(RTMB::logspace_add, .mk_al_all[[%dL]])", n_t_mk),
          if (unit_mode) ".llu <- .llu + as.vector(.Uz %*% .lz)" else ".ll <- .ll + sum(.lz)",
          if (!unit_mode) c(
            sprintf(".mk_be_all <- vector(\"list\", %dL)", n_t_mk),
            sprintf(".mk_be_all[[%dL]] <- lapply(seq_len(%dL), function(.kp) numeric(%dL))", n_t_mk, K_mk, n_u_mk),
            sprintf("if (%dL >= 2L) for (.tm in seq.int(%dL, 1L)) {", n_t_mk, n_t_mk - 1L),
            "  .sl <- .mk_tr_sl[[.tm]]",
            "  .ui_n <- .mk_u_idx[[.tm + 1L]]",
            sprintf("  .mk_be_all[[.tm]] <- lapply(seq_len(%dL), function(.kp) {", K_mk),
            sprintf("    Reduce(RTMB::logspace_add, lapply(seq_len(%dL), function(.kc) .mk_ltr[[.kp]][[.kc]][.sl] + .mk_em[[.kc]][.ui_n] + .mk_be_all[[.tm + 1L]][[.kc]]))", K_mk),
            "  })",
            "}",
            sprintf("post_class <- do.call(c, lapply(seq_len(%dL), function(.kz) do.call(c, lapply(seq_len(%dL), function(.tm) exp(.mk_al_all[[.tm]][[.kz]] + .mk_be_all[[.tm]][[.kz]] - .lz)))))", K_mk, n_t_mk),
            sprintf("dim(post_class) <- c(%dL, %dL, %dL)", n_u_mk, n_t_mk, K_mk),
            "RTMB::REPORT(post_class)"
          )
        )
        if (unit_mode) {
          assign(".Uz", unit_matrix(mk$init_gid), envir = target)
        }
        lines <- c(lines, marg_lines)
      } else {
      dz <- decls[[mz$z_decl]]
      sub <- list()
      z_rows <- mz$z_gid - ir$gid0[mz$z_decl]
      for (ix in decl_index_names(dz)) {
        cname <- sprintf(".iz_%s", ix)
        assign(cname, as.integer(dz$grid[z_rows, index_col(dz, ix)]), envir = target)
        sub[[ix]] <- as.name(cname)
      }
      if (isTRUE(mz$multi)) {
        # 每個屬性節點的 log p(z_ik = 狀態值)，按單位加總成每個聯合狀態的 log 先驗。
        # 機率寫成 ilogit/phi/icloglog(E) 時在 E 的尺度上算（見 dbern_logit 等）
        prob_z <- subst_link(as.list(dz$rhs)[["prob"]], lv)
        kind <- prob_link_kind(prob_z)
        dist_z <- if (is.na(kind)) ".d_dbern" else paste0(".d_dbern_", kind)
        arg_z <- if (is.na(kind)) prob_z else prob_z[[2]]
        arg_line <- paste(deparse(vectorize_expr(expand_ranges(arg_z, target), sub), width.cutoff = 500), collapse = " ")
        arg_name <- if (is.na(kind)) "prob" else "eta"
        assign(".zA", mz$state_tab, envir = target)
        assign(".zAn", mz$state_tab[, mz$attr_of, drop = FALSE], envir = target)
        assign(".Gz", Matrix::sparseMatrix(i = mz$label[mz$z_gid], j = seq_along(mz$z_gid), x = 1,
          dims = c(mz$n_grp, length(mz$z_gid))), envir = target)
        prior_lines <- c(
          sprintf(".zarg <- %s + numeric(%dL)", arg_line, length(mz$z_gid)),
          sprintf(".lpz <- lapply(seq_len(%dL), function(.kz) as.vector(.Gz %%*%% %s(x = .zAn[.kz, ], size = 1, %s = .zarg)))",
            mz$n_class, dist_z, arg_name))
        start_line <- "  .lzk <- .lpz[[.kz]]"
      } else if (identical(dz$dist, "dcatlogit")) {
        # 類別的 logit：log p(z = k) = z_k - log sum_h exp(z_h)
        z_k <- subst_range(subst_link(as.list(dz$rhs)[["z"]], lv))
        z_line <- paste(deparse(vectorize_expr(z_k, sub), width.cutoff = 500), collapse = " ")
        prior_lines <- c(
          sprintf(".pz <- lapply(seq_len(%dL), function(.kz) %s + numeric(%dL))", mz$n_class, z_line, mz$n_grp),
          ".pz_lse <- Reduce(RTMB::logspace_add, .pz)")
        start_line <- "  .lzk <- .pz[[.kz]] - .pz_lse"
      } else {
        prob_k <- subst_range(subst_link(as.list(dz$rhs)[["prob"]], lv))
        prob_line <- paste(deparse(vectorize_expr(prob_k, sub), width.cutoff = 500), collapse = " ")
        prior_lines <- c(
          sprintf(".pz <- lapply(seq_len(%dL), function(.kz) %s + numeric(%dL))", mz$n_class, prob_line, mz$n_grp),
          ".pz_tot <- Reduce(`+`, .pz)")
        start_line <- "  .lzk <- log(.pz[[.kz]]) - log(.pz_tot)"
      }
      mask <- marg_mask(ir, mz, data)
      if (!is.null(mask)) {
        assign(".zmask", mask, envir = target)
        start_line <- c(start_line, "  .lzk <- .lzk + .zmask[, .kz]")
      }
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
        z_first <- mz$z_gid[match(seq_len(mz$n_grp), mz$label[mz$z_gid])]
        assign(".Uz", unit_matrix(z_first), envir = target)
      }
      lines <- c(lines, marg_lines)
      }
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
  head_lines <- vapply(model_vars, \(v) sprintf("%s <- RTMB::AD(.init[[\"%s\"]])", v, v), character(1))
  # fixed 變數的值空間變換（log、單純形、log-Cholesky）：ir_layer() 決定種類，函數在 transform.R，
  # 這裡只產生呼叫。函數的環境換成 cenv，才用得到 AD 版的 [<-
  tr_plan <- lay$transform
  ir_validate(ir)
  unknown_tr <- setdiff(vapply(tr_plan, `[[`, character(1), "kind"), names(value_tr))
  if (length(unknown_tr) > 0) {
    stop("jaba: transform kind not implemented in the RTMB backend: ", paste(unknown_tr, collapse = ", "), call. = FALSE)
  }
  simplex_par <- names(Filter(\(tr) tr$kind == "simplex", tr_plan))
  ordered_par_nms <- names(Filter(\(tr) tr$kind == "ordered", tr_plan))
  bad_map <- intersect(c(simplex_par, ordered_par_nms), names(map))
  if (length(bad_map) > 0) stop("jaba: `map` is not supported for the constrained parameter `", bad_map[1], "`", call. = FALSE)
  for (kind in names(value_tr)) {
    fb <- value_tr[[kind]]$backward
    environment(fb) <- cenv
    assign(paste0(".tr_", kind), fb, envir = cenv)
  }
  assign(".tri", lapply(tr_plan, `[[`, "info"), envir = cenv)
  par_lines <- vapply(vars_est, \(v) {
    if (v %in% c(random, sr)) {
      # obj$simulate() 重抽隨機效果時 pars 是 simref（見 put_random()）
      return(sprintf("%s <- .put_random(%s, .idx[[\"%s\"]], pars[[\"%s\"]])", v, v, v, v))
    }
    sprintf(".tr <- .tr_%s(pars[[\"%s\"]], %s, .tri[[\"%s\"]])\n  %s <- .tr$x\n  .jac <- .jac + .tr$jac",
      tr_plan[[v]]$kind, v, v, v, v)
  }, character(1))
  tail_line <- if (bayes) "-.ll - .jac" else "-.ll"
  # 觀測值標成 OBS()：obj$simulate() 依各列的 RTMB 密度重抽它們（隨機效果也從先驗重抽），
  # checkConsistency()、oneStepPredict() 也靠它。估計時 OBS() 原值傳回，目標函數不變。
  # 有缺失值的變數（缺的元素是參數）與 dinterval 的設限代碼不標
  obs_vars <- unique(unlist(lapply(decls, \(d) {
    if (d$kind == "lik" && !identical(d$dist, "dinterval")) d$target
  })))
  obs_vars <- obs_vars[!obs_vars %in% vars_est & vapply(obs_vars, exists, logical(1), envir = cenv, inherits = FALSE)]
  obs_lines <- sprintf("%s <- RTMB::OBS(%s)", obs_vars, obs_vars)
  code_text <- c("function(pars) {", "  .ll <- 0", "  .jac <- 0", paste0("  ", obs_lines), paste0("  ", head_lines),
    paste0("  ", par_lines), paste0("  ", lines), paste0("  ", tail_line), "}")
  assign(".put_random", put_random, envir = cenv)
  f <- eval(parse(text = code_text), envir = cenv)
  sec_gen <- proc.time()[["elapsed"]] - t_gen

  par0 <- lapply(setNames(vars_est, vars_est), \(v) {
    if (v %in% fixed) {
      tr <- tr_plan[[v]]
      return(value_tr[[tr$kind]]$forward(ir$values[[v]], tr$info, v))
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
  if (!is.null(integrate)) integ <- integrate
  t1 <- proc.time()[["elapsed"]]
  # 錄帶出錯時印出產生的程式，方便找是哪一行
  obj <- withCallingHandlers(
    RTMB::MakeADFun(f, par0, random = if (length(c(random, sr)) > 0) c(random, sr) else NULL,
      integrate = integ, map = map, silent = silent),
    error = function(e) message("jaba: taping failed; generated code:\n", paste(code_text, collapse = "\n")))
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
      stop("jaba: the objective is NA at the start, and constants ", paste(na_const, collapse = ", "),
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
    txt <- c("function(pars) {", "  .ll <- 0", "  .jac <- 0", sprintf("  .llu <- numeric(%dL)", n_unit + 1),
      paste0("  ", head_lines), paste0("  ", par_lines), paste0("  ", gu$lines),
      if (bayes) sprintf("  .llu[%dL] <- .llu[%dL] + .jac", n_unit + 1L, n_unit + 1L),
      "  .llu", "}")
    eval(parse(text = txt), envir = uenv)
  }
  list(obj = obj, ir = ir, f = f, make_unit_f = make_unit_f, code_text = code_text, sec_parse = sec_parse, sec_gen = sec_gen,
    sec_tape = sec_tape, n_nodes = sum(calc), n_vec = n_vec, n_row = n_row, idx = idx,
    simplex_par = simplex_par, ordered_par = ordered_par_nms)
}

# 隨機效果寫進變數：x[i] <- value。obj$simulate() 時 value 是 simref（RTMB 依先驗重抽的參照），
# 不能逐元素寫進 AD 向量：i 正好是整個變數（依序）時直接用它，否則說明不支援
put_random <- function(x, i, value) {
  if (inherits(value, "simref")) {
    if (length(i) == length(x) && all(i == seq_along(x))) return(value)
    stop("jaba: simulate() needs every element of a random effect to be random (none fixed by data or inits)",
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
    stop(sprintf("jaba: the loop size %s is not given; add it to `data`, for example %s = nrow(...)",
      paste(absent, collapse = ", "), absent[1]), call. = FALSE)
  }
  ir <- ir_compile(code, c(constants, data), inits)
  list(ir = ir, sec = proc.time()[["elapsed"]] - t0)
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
# T() 的界不是常數時 lo/hi 是 NA（有界，但不知道在哪）
decl_support <- function(ir, k) {
  d <- ir$decls[[k]]
  dist <- d$dist
  va <- as.list(d$rhs)
  lo <- -Inf
  hi <- Inf
  if (dist %in% positive_dists) lo <- 0
  if (dist == "dbeta") {
    lo <- 0
    hi <- 1
  }
  if (dist == "dunif") {
    # 範圍式子在各列的值（用資料、常數與目前的值）；算不出來是 NA
    env <- list2env(c(ir$inputs, ir$values), parent = list2env(vec_fun, parent = baseenv()))
    at_rows <- function(e) {
      v <- tryCatch(as.numeric(eval(e, as.list(as.data.frame(d$grid)), env)), error = function(err) NA_real_)
      if (length(v) == 0) NA_real_ else v
    }
    lo <- max(at_rows(va$min))
    hi <- min(at_rows(va$max))
  }
  truncated <- isTRUE(d$truncated)
  if (truncated) {
    bound_of <- function(b) {
      if (is.null(b)) return(NULL)
      if (is.numeric(b)) return(as.numeric(b))
      NA_real_
    }
    tl <- bound_of(va$lower_)
    tu <- bound_of(va$upper_)
    if (!is.null(tl)) lo <- if (is.na(tl)) NA_real_ else max(lo, tl)
    if (!is.null(tu)) hi <- if (is.na(tu)) NA_real_ else min(hi, tu)
  }
  list(dist = dist, lo = lo, hi = hi, truncated = truncated)
}

# 潛在變數的支撐：
# - 固定格點的 sr：格點要落在支撐內（含 T() 的界），否則格點加總在支撐外也加了密度
#   （T(dnorm(0, 1), 0, ) 的密度式在負值也是正的：實測 -logLik 41.05，正確值 48.92）
# - random（Laplace）與適應性求積：在整條實數線上積分。T() 截斷與 dunif 的密度式在支撐外不是 0，
#   積出來是錯的：拒絕
check_latent_support <- function(ir, sr, random, sr_grid, sr_adaptive) {
  whole_line <- c(random, if (sr_adaptive) sr)
  for (v in whole_line) {
    for (k in latent_decls(ir, v)) {
      sp <- decl_support(ir, k)
      if (sp$truncated || sp$dist == "dunif") {
        how <- if (v %in% random) "the Laplace approximation" else "adaptive quadrature"
        what <- if (sp$truncated) sprintf("a truncated %s prior, T()", sp$dist) else "a dunif() prior"
        stop(sprintf(paste0("jaba: `%s` has %s; %s integrates over the whole real line, where this density is ",
          "not zero outside its range, so the likelihood would be wrong. Put `%s` in `sr` with a fixed grid ",
          "inside its range (latent = list(sr = \"%s\"), sr_grid = ...), or write it as a transformation of an ",
          "unbounded variable"), v, what, how, v, v), call. = FALSE)
      }
    }
  }
  if (sr_adaptive) return(invisible(TRUE))
  for (v in sr) {
    grid <- sr_grid_of(sr_grid, v)
    if (is.null(grid)) next
    for (k in latent_decls(ir, v)) {
      sp <- decl_support(ir, k)
      if (is.na(sp$lo) || is.na(sp$hi)) {
        stop(sprintf(paste0("jaba: `%s` has a truncation T() whose bounds are not constants; the sr grid cannot ",
          "be checked against them. Give the bounds as numbers"), v), call. = FALSE)
      }
      if (min(grid) < sp$lo || max(grid) > sp$hi) {
        stop(sprintf(paste0("jaba: the sr grid [%g, %g] for `%s` goes outside the support [%g, %g] of its ",
          "%s prior%s; give `sr_grid` inside the support"), min(grid), max(grid), v, sp$lo, sp$hi, sp$dist,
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
    warning(sprintf(paste0("jaba: the Laplace layer (`random`) sits on top of the sr layer, which needs about ",
      "%.1f GB%s. If memory runs out, TMB returns NaN and the fit fails. Use a coarser or narrower `sr_grid`, ",
      "or move `%s` to `random`."), need, avail_txt, paste(sr, collapse = "`, `")), call. = FALSE)
  }
  invisible(need)
}

# 起始值檢查：缺 inits 的會是 NA；log_par 需要正的起始值
check_start <- function(par0, log_par) {
  for (v in names(par0)) {
    x <- par0[[v]]
    if (any(is.na(x))) {
      stop(sprintf(paste0("jaba: `%s` has missing starting values; give them in `inits`%s, or write a prior ",
        "for it in the code (starting values are then taken from the prior)"), v,
        if (v %in% log_par) " (positive, because it is in `log_par`)" else ""), call. = FALSE)
    }
    if (any(!is.finite(x))) {
      stop(sprintf("jaba: `%s` has a non-finite starting value%s", v,
        if (v %in% log_par) "; `log_par` variables need positive inits" else ""), call. = FALSE)
    }
  }
  invisible(TRUE)
}

# 截斷 T(L, U) 的 log(F(U) - F(L))。L、U 可以是常數或式子；F(-Inf) = 0、F(Inf) = 1 直接代入。
# t 分配沒有 AD 版的累積分配函數，只接受以位置參數為界的半邊截斷（半 t 先驗），此時是 log(1/2)
trunc_log_mass <- function(dist, args, d) {
  lo <- args$lower_
  hi <- args$upper_
  is_const <- function(b, val) is.numeric(b) && length(b) == 1 && b == val
  lo_none <- is_const(lo, -Inf) || (is_const(lo, 0) && dist %in% c("dgamma", "dexp", "dweib", "dlnorm", "dbeta"))
  hi_none <- is_const(hi, Inf) || (is_const(hi, 1) && dist == "dbeta")
  if (dist == "dt") {
    if (lo_none && hi_none) return(NULL)
    same_mu <- function(b) identical(b, args$mu)
    if ((same_mu(lo) && hi_none) || (lo_none && same_mu(hi))) return(log(0.5))
    stop("jaba: T() on dt() is supported only as a half-t at its location (e.g. dt(0, 1, 3) T(0, )): ",
      deparse(d$code)[1], call. = FALSE)
  }
  cdf <- function(q) dist_cdf(dist, args, q, d, "T()")
  if (lo_none && hi_none) return(NULL)
  mass <- if (lo_none) cdf(hi) else if (hi_none) call("-", 1, cdf(lo)) else call("-", cdf(hi), cdf(lo))
  call("log", mass)
}

# 累積分配函數 F(q) 的式子（截斷與設限共用）
dist_cdf <- function(dist, args, q, d, what) {
  switch(dist,
    dnorm = call("pnorm", q, args$mean, args$sd),
    dlnorm = call("pnorm", call("log", q), args$meanlog, args$sdlog),
    dlogis = call("plogis", q, args$location, args$scale),
    dgamma = as.call(list(as.name("pgamma"), q, args$shape, scale = args$scale)),
    dexp = call("pexp", q, args$rate),
    dweib = call("pweibull", q, args$shape, args$scale),
    dbeta = call("pbeta", q, args$shape1, args$shape2),
    dshash = call("pnorm", call("sinh", call("-", call("*", args$tau, call("asinh",
      call("/", call("-", q, args$mu), args$sigma))), args$nu))),
    stop("jaba: ", what, " is not supported for ", dist, ": ", deparse(d$code)[1], call. = FALSE))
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
      stop("jaba: dinterval() needs an indexed variable as its first argument: ", deparse(d$code)[1], call. = FALSE)
    }
    yk <- which(vapply(decls, \(dd) dd$type == "stoch" && identical(all.vars(dd$lhs)[1], y_var), logical(1)))
    if (length(yk) != 1) stop("jaba: dinterval(): `", y_var, "` needs exactly one `~` declaration", call. = FALSE)
    if (y_var %in% vars_est) stop("jaba: the censored variable `", y_var, "` must be data, not in a layer", call. = FALSE)
    dy <- decls[[yk]]
    y_tgt <- dy$lhs
    y_idx <- as.list(y_tgt)[-(1:2)]
    if (!all(vapply(y_idx, is.name, logical(1))) || length(y_idx) != length(t_expr) - 2) {
      stop("jaba: dinterval(): write `", y_var, "` with loop indices only (", deparse(y_tgt), ")", call. = FALSE)
    }
    if (!is.null(mz) && k %in% mz$block_decl) stop("jaba: dinterval() inside a marginalized block is not supported")
    # 每列：t 對應的節點是否缺失、觀測的區間與界限
    um <- d$grid
    idx_names <- decl_index_names(d)
    env_vals <- new.env(parent = cenv)
    for (v in setdiff(all.vars(c(t_expr, c_expr, d$lhs)), idx_names)) {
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
    if (anyNA(c(lo, hi))) stop("jaba: dinterval(): the observed `", all.vars(d$lhs)[1], "` must be data without NA where `", y_var, "` is missing", call. = FALSE)
    # y 的分配與參數，y 的索引換成 dinterval 裡 t 的下標
    yv <- subst_link(normalize_logistic(dy$rhs), lv)
    y_dist <- dy$dist
    sub_y <- setNames(as.list(t_expr)[-(1:2)], vapply(y_idx, as.character, character(1)))
    y_args <- lapply(as.list(yv)[-1], \(e) do.call(substitute, list(e, sub_y)))
    group <- ifelse(is.infinite(lo), "left", ifelse(is.infinite(hi), "right", "interval"))
    for (gname in unique(group)) {
      sel <- na_rows[group == gname]
      sub <- list()
      for (ix in idx_names) {
        cname <- sprintf(".ci%d_%s_%s", k, ix, gname)
        assign(cname, as.integer(um[sel, index_col(d, ix)]), envir = cenv)
        sub[[ix]] <- as.name(cname)
      }
      lo_name <- as.name(sprintf(".clo%d_%s", k, gname))
      hi_name <- as.name(sprintf(".chi%d_%s", k, gname))
      assign(as.character(lo_name), lo[group == gname], envir = cenv)
      assign(as.character(hi_name), hi[group == gname], envir = cenv)
      f_hi <- dist_cdf(y_dist, y_args, hi_name, dy, "dinterval()")
      f_lo <- dist_cdf(y_dist, y_args, lo_name, dy, "dinterval()")
      mass <- switch(gname, left = f_hi, right = call("-", 1, f_lo), interval = call("-", f_hi, f_lo))
      st <- call("<-", as.name(".ll"), call("+", as.name(".ll"), call("sum", call("log", mass))))
      if (!is.null(unit_gid)) {
        u_name <- sprintf(".Uc%d_%s", k, gname)
        y_gid <- ir$def[[y_var]][vapply(rows[sel], `[[`, integer(1), "elem")]
        assign(u_name, Matrix::sparseMatrix(i = unit_gid[y_gid], j = seq_along(sel), x = 1,
          dims = c(unit_dim, length(sel))), envir = cenv)
        st <- call("<-", as.name(".llu"), call("+", as.name(".llu"),
          call("as.vector", call("%*%", as.name(u_name), call("log", mass)))))
      }
      if (length(idx_names) > 0) st <- vectorize_expr(st, sub)
      out <- c(out, paste(deparse(st, width.cutoff = 500), collapse = " "))
    }
  }
  out
}


# 支撐為正的分配（預設下界、sr 格點的支撐檢查）
positive_dists <- c("dgamma", "dexp", "dlnorm", "dinvgamma", "dweib", "dchisq", "dpar", "dhalfflat", "dpc_sd", "dpc_prec")

# sr 變數 v 的格點：一個向量給所有 sr 變數共用，或以變數名稱命名的清單（缺了就說明）
sr_grid_of <- function(sr_grid, v) {
  if (!is.list(sr_grid)) return(sr_grid)
  g <- sr_grid[[v]]
  if (is.null(g)) stop("jaba: `sr_grid` is a named list without an entry for `", v, "`", call. = FALSE)
  g
}

# 呼叫的引數，去掉空的（例如 T(dnorm(0, 1), 0, ) 留空的上界）；空引數不能當成值傳遞
call_args <- function(e) {
  args <- as.list(e)[-1]
  if (length(args) == 0) return(args)
  args[as.character(args) != ""]
}

# 部分觀測的邊際化變數：觀測到的單位只保留和觀測值相符的類別（聯合狀態）。
# 回傳 n_grp × n_class 的 0／-1e12 矩陣，加在每一類的 log 項上；沒有觀測值時回傳 NULL。
# 用很大的有限負數而不是 -Inf：兩個 -Inf 做 logspace_add 在帶子上是 NaN
marg_mask <- function(ir, mz, data) {
  zv_all <- data[[mz$z]]
  if (is.null(zv_all) || all(is.na(zv_all))) return(NULL)
  zv <- as.vector(zv_all)[match(mz$z_gid, ir$def[[mz$z]])]
  # 觀測值不在可能的類別裡（例如 dcat 的 0）：每一類都被遮掉，目標函數是 5e12 而收斂碼是 0。直接停
  ok_vals <- if (isTRUE(mz$multi)) c(0, 1) else seq_len(mz$n_class)
  bad_obs <- !is.na(zv) & !zv %in% ok_vals
  if (any(bad_obs)) {
    stop(sprintf(paste0("jaba: observed values of `%s` must be %s; found %s"), mz$z,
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
