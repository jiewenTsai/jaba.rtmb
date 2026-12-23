# 預設先驗：BUGS 碼裡沒有寫 `~` 的未知數，jaba 補上（自己寫的先驗一律優先；只在簡易介面）
# - 標準差（分配的 sd =）：PC prior（Simpson et al. 2017），P(sigma > U) = 0.01
# - 精準度（dnorm 的第二個位置或 tau =）：同一個 PC prior 換算到精準度（INLA 的 pc.prec）
# - 係數、平均：N(0, sd = 10 U)
# - 機率（dbern、dbin 的 prob）：Uniform(0, 1)；類別比例（dcat 的 prob）：Dirichlet(1, ..., 1)
# U：這個參數影響到的資料若是常態（dnorm、dt），取那些資料的 SD；否則 3（logit、log 等連結的線性預測量尺度）
# ML 只用到先驗的範圍（例如標準差是正的），數值要到 jaba_elgm()／jaba_mcmc() 才用到

# 宣告過的變數（`~` 或 `<-` 的左邊）與迴圈索引
declared_names <- function(code) {
  out <- character()
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    head <- e[[1]]
    if (identical(head, as.name("~")) || identical(head, as.name("<-"))) {
      out <<- c(out, all.vars(e[[2]])[1])
      return(invisible())
    }
    if (identical(head, as.name("for"))) out <<- c(out, as.character(e[[2]]))
    for (a in call_args(e)) walk(a)
  }
  walk(code)
  unique(out)
}

# 未知數出現在分配的哪個位置：sd、精準度、變異數、機率、類別比例，或其他（係數）
prior_roles <- function(code, vars) {
  if (is.list(code) && !is.null(code$decls)) return(jaba.ir::ir_prior_roles(code, vars))
  roles <- setNames(rep("coef", length(vars)), vars)
  positional <- list(dnorm = c("mean", "tau"), dlnorm = c("meanlog", "taulog"), dt = c("mu", "tau", "df"),
    dlogis = c("location", "tau"), dbern = "prob", dbin = c("prob", "size"), dcat = "prob",
    dordlogit = c("eta", "cut"),
    dordprobit = c("eta", "cut"), dpcm = c("eta", "cut", "disc"),
    dtppcm = c("eta", "cut", "disc"), dcatlogit = "z", dshash = c("mu", "sigma", "nu", "tau"),
    dald = c("mu", "sigma", "tau"))
  bare <- function(a) {
    if (is.name(a)) return(as.character(a))
    if (is.call(a) && identical(a[[1]], as.name("[")) && is.name(a[[2]])) return(as.character(a[[2]]))
    # 序位分配的 scale：cut[1:K] / s[g[i]]
    if (is.call(a) && identical(a[[1]], as.name("/"))) return(bare(a[[2]]))
    NA_character_
  }
  rank <- c(coef = 0, prob = 1, simplex = 1, cut = 1, var = 2, prec = 2, sd = 3)
  set_role <- function(v, r) {
    if (rank[[r]] > rank[[roles[[v]]]]) roles[[v]] <<- r
  }
  arg_role <- function(dist, nm) {
    if (nm %in% c("sd", "sdlog", "sigma", "scale")) return("sd")
    if (dist %in% c("dshash", "dald") && nm == "tau") return("coef")
    if (nm %in% c("tau", "taulog")) return("prec")
    if (nm == "var") return("var")
    if (dist == "dcat" && nm == "prob") return("simplex")
    if (dist %in% c("dordlogit", "dordprobit", "dpcm", "dtppcm") && nm == "cut") return("cut")
    if (nm == "prob") return("prob")
    "coef"
  }
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    if (identical(e[[1]], as.name("~"))) {
      rhs <- e[[3]]
      if (is.call(rhs) && identical(rhs[[1]], as.name("T"))) rhs <- rhs[[2]]
      if (!is.call(rhs)) return(invisible())
      dist <- as.character(rhs[[1]])
      args <- as.list(rhs)[-1]
      nms <- names(args)
      if (is.null(nms)) nms <- rep("", length(args))
      pos <- positional[[dist]]
      n_pos <- 0
      for (k in seq_along(args)) {
        nm <- nms[k]
        if (nm == "") {
          n_pos <- n_pos + 1
          nm <- if (n_pos <= length(pos)) pos[n_pos] else ""
        }
        v <- bare(args[[k]])
        if (is.na(v) || !v %in% vars) next
        set_role(v, arg_role(dist, nm))
      }
      return(invisible())
    }
    for (a in call_args(e)) walk(a)
  }
  walk(code)
  roles
}

# 參數 v 影響到的資料是常態時，用資料的 SD 當尺度 U，否則 `link`（連結函數的尺度，例如 logit）
# 先驗用 link = 3：P(SD > 1) = 0.01 在 logit 尺度上太強（150 群的 logistic 模式實測，tau 的後驗中位數
# 1.73，ML 1.93，half-normal(0, 5) 1.99）。起始值仍用 1
prior_scale <- function(ir, v, data, link = 1) {
  jaba.ir::ir_prior_scale(ir, v, data, link = link)
}

# 沒有先驗的未知數（不在資料、常數、迴圈裡，也沒有宣告）
# R 的數值常數（pi）沒有加索引時是常數，不是參數（cos(2 * pi * t / 12)）；加了索引（pi[k]）才是變數
undeclared_unknowns <- function(code, data, constants) {
  given <- c(names(data), names(constants), loop_size_names(code))
  out <- setdiff(all.vars(code), c(declared_names(code), given))
  base_const <- vapply(out, \(v) {
    val <- get0(v, envir = baseenv(), inherits = FALSE)
    is.numeric(val) && length(val) == 1
  }, logical(1))
  out[!base_const | out %in% indexed_names(code)]
}

# 在程式裡以 x[...] 出現的名稱
indexed_names <- function(code) {
  out <- character()
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    if (identical(e[[1]], as.name("[")) && is.name(e[[2]])) out <<- c(out, as.character(e[[2]]))
    for (a in call_args(e)) walk(a)
  }
  walk(code)
  unique(out)
}

# 補上的先驗：BUGS 文字（向量用迴圈）、要加的常數、給使用者看的說明
default_priors <- function(code, ir, data, vars) {
  roles <- prior_roles(ir, vars)
  bad <- names(roles)[roles == "var"]
  if (length(bad) > 0) {
    stop(sprintf("jaba.rtmb: %s is a variance (`var =`) without a prior; write its prior, or use `sd =`",
      paste(bad, collapse = ", ")), call. = FALSE)
  }
  lines <- character()
  shown <- character()
  extra <- list()
  for (v in vars) {
    dims <- ir$vars[[v]]$dims
    u <- prior_scale(ir, v, data, link = 3)
    role <- roles[[v]]
    rhs <- switch(role,
      sd = sprintf("dpc_sd(%s, 0.01)", format(u)),
      prec = sprintf("dpc_prec(%s, 0.01)", format(u)),
      prob = "dunif(0, 1)",
      simplex = sprintf("ddirch(jaba_alpha_%s[1:%d])", v, dims[1]),
      cut = "",
      coef = sprintf("dnorm(0, sd = %s)", format(10 * u)))
    note <- switch(role,
      sd = sprintf("PC prior: P(%s > %s) = 0.01", v, format(u)),
      prec = sprintf("PC prior: P(1 / sqrt(%s) > %s) = 0.01", v, format(u)),
      prob = "probability",
      simplex = "class proportions",
      cut = "",
      coef = sprintf("wide normal: 10 x scale %s", format(u)))
    if (role == "cut") {
      # 序位切點：第一個切點寬常態，其後加上正的間距（間距 ~ Exp(1)），所以一定遞增
      ord <- ordered_cut_lines(v, dims, u)
      lines <- c(lines, ord$lines)
      shown <- c(shown, ord$shown)
      next
    }
    if (role == "simplex") {
      extra[[paste0("jaba_alpha_", v)]] <- rep(1, dims[1])
      lines <- c(lines, sprintf("%s[1:%d] ~ %s", v, dims[1], rhs))
      shown <- c(shown, sprintf("%s[1:%d] ~ ddirch(rep(1, %d))   # %s", v, dims[1], dims[1], note))
      next
    }
    if (length(dims) == 1 && dims == 1) {
      lines <- c(lines, sprintf("%s ~ %s", v, rhs))
      shown <- c(shown, sprintf("%s ~ %s   # %s", v, rhs, note))
      next
    }
    idx <- paste0("jaba_i", seq_along(dims))
    loops <- paste(sprintf("for (%s in 1:%d) {", idx, dims), collapse = " ")
    lines <- c(lines, sprintf("%s %s[%s] ~ %s %s", loops, v, paste(idx, collapse = ", "), rhs,
      strrep("}", length(dims))))
    shown <- c(shown, sprintf("%s[%s] ~ %s   # %s", v, paste(sprintf("1:%d", dims), collapse = ", "), rhs, note))
  }
  list(lines = lines, shown = shown, constants = extra)
}

# BUGS 碼的 { ... } 後面接上新的宣告
append_code <- function(code, lines) {
  extra <- parse(text = paste0("{\n", paste(lines, collapse = "\n"), "\n}"))[[1]]
  as.call(c(as.list(code), as.list(extra)[-1]))
}

# 遞增切點的 BUGS 宣告：v[1] ~ N(0, 10 U)，v[k] = v[k - 1] + gap[k - 1]，gap ~ Exp(1)。
# 矩陣（每題一組切點 v[j, 1:K]）時每列各一組
ordered_cut_lines <- function(v, dims, u) {
  c1 <- paste0("jaba_c1_", v)
  gap <- paste0("jaba_gap_", v)
  sd_txt <- format(10 * u)
  if (length(dims) == 1) {
    k <- dims[1]
    lines <- c(sprintf("%s ~ dnorm(0, sd = %s)", c1, sd_txt), sprintf("%s[1] <- %s", v, c1))
    if (k > 1) {
      lines <- c(lines, sprintf("for (jaba_k in 1:%d) { %s[jaba_k] ~ dexp(1)\n %s[jaba_k + 1] <- %s[jaba_k] + %s[jaba_k] }",
        k - 1, gap, v, v, gap))
    }
    shown <- sprintf("%s[1:%d]: %s[1] ~ dnorm(0, sd = %s), then positive gaps ~ dexp(1)   # ordered cut points",
      v, k, v, sd_txt)
    return(list(lines = lines, shown = shown))
  }
  n_row <- dims[1]
  k <- dims[2]
  body <- sprintf("%s[jaba_j] ~ dnorm(0, sd = %s)\n %s[jaba_j, 1] <- %s[jaba_j]", c1, sd_txt, v, c1)
  if (k > 1) {
    body <- paste0(body, sprintf("\n for (jaba_k in 1:%d) { %s[jaba_j, jaba_k] ~ dexp(1)\n %s[jaba_j, jaba_k + 1] <- %s[jaba_j, jaba_k] + %s[jaba_j, jaba_k] }",
      k - 1, gap, v, v, gap))
  }
  lines <- sprintf("for (jaba_j in 1:%d) { %s }", n_row, body)
  shown <- sprintf("%s[1:%d, 1:%d]: per row, %s[j, 1] ~ dnorm(0, sd = %s), then positive gaps ~ dexp(1)   # ordered cut points",
    v, n_row, k, v, sd_txt)
  list(lines = lines, shown = shown)
}
