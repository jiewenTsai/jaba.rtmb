# 模組化估計（cut）：內嵌語法 b ~ normal(...) |> cut() 標記的參數 ψ 只由測量模組決定。
# 設計見讀書筆記 doc3（doc3_modular_design.md）§4。第一期只做兩步 ML（doc3 的 A、B）：
#   第一步：從同一份模式碼切出測量模組（§4.2 的規則），估 ψ̂ 與它的共變異 Σ₁₁；
#   第二步：ψ 移進 data，估其餘參數 β；
#   SE：預設 cut(se = "auto") 依獨立單位數在下列三種中選（cut_se_auto）。兩步修正 V₂ + V₂ H₂₁ Σ₁₁ H₁₂ V₂（"corrected"）、堆疊三明治（"sandwich"，doc3 §3.2）、
#   加上 Mancl–DeRouen 修正的三明治（"md"，doc3 §3.2b），或不修正（"naive"）。
# 為什麼內部一定是兩步：兩步估計解 ∂ℓ₁/∂ψ = 0 與 ∂ℓ/∂β = 0。若有單一目標函數同時給出這兩條，
# 交叉二階導數要對稱，即 ∂²ℓ/∂β∂ψ = 0（兩模組不耦合，cut 與完整模式本來就相同）。
# 修正 SE 的式子：第二步的估計方程 g(β, ψ) = 0 對 ψ 微分得 dβ̂/dψ = −V₂ H₂₁（V₂ = H₂₂⁻¹），
# 再用 delta method；兩步估計的通式見 Murphy & Topel (1985)，SAM 的同一個式子見
# Rosseel & Loh (2024, Psychological Methods)。這裡略去兩步分數的共變異（同一份資料時的交叉項，doc3 §3.2 的 C），
# 和 lavaan::sam(se = "twostep") 相同。

# cut() 的設定：se（method = "ml"）；draws、feedback、seed（method = "bayes"）
cut_args <- c("se", "draws", "feedback", "seed")

# 模式裡有沒有 |> cut()
dsl_has_cut <- function(model) {
  body <- model$expr
  if (!is.call(body) || !identical(body[[1]], as.name("{"))) return(FALSE)
  any(vapply(as.list(body)[-1], \(s) !is.null(cut_split(s)$cut), logical(1)))
}

# 一個敘述 → list(stmt = 拿掉 cut() 的敘述, cut = cut() 的引數（沒有 cut 是 NULL）)
# 支援任意順序組合管線（例如 |> cut() |> fix(...)、|> fix(...) |> cut()、|> tie(...) |> cut()）
cut_split <- function(s) {
  if (!is.call(s) || !identical(s[[1]], as.name("~"))) return(list(stmt = s, cut = NULL))
  rhs <- s[[3]]
  if (!cut_inside(rhs)) return(list(stmt = s, cut = NULL))
  wraps <- list()
  cur <- rhs
  cut_args_found <- NULL
  pipe_verbs <- c("cut", "fix", "tie", "ordered", "censor", names(dsl_methods), "integrate")
  while (is.call(cur) && is.name(cur[[1]]) && as.character(cur[[1]]) %in% pipe_verbs) {
    fn <- as.character(cur[[1]])
    if (fn == "cut") {
      if (!is.null(cut_args_found)) {
        stop(sprintf("jaba_model: `%s` repeats `|> cut()`", deparse1(s[[2]])), call. = FALSE)
      }
      args <- as.list(cur)[-(1:2)]
      nm <- names(args) %||% rep("", length(args))
      if (length(cur) < 2L || any(nm == "") || !all(nm %in% cut_args)) {
        stop(sprintf("jaba_model: write `%s ~ dist(...) |> cut()`; cut() takes %s", deparse1(s[[2]]),
          paste(paste(cut_args, "="), collapse = ", ")), call. = FALSE)
      }
      cut_args_found <- args
    } else {
      wraps <- c(list(cur), wraps)
    }
    cur <- cur[[2]]
  }
  if (is.null(cut_args_found)) {
    stop(sprintf("jaba_model: invalid cut() placement on `%s`", deparse1(s[[2]])), call. = FALSE)
  }
  rebuilt <- cur
  for (w in wraps) {
    w[[2]] <- rebuilt
    rebuilt <- w
  }
  s[[3]] <- rebuilt
  list(stmt = s, cut = cut_args_found)
}

cut_inside <- function(e) {
  if (!is.call(e)) return(FALSE)
  if (identical(e[[1]], as.name("cut"))) return(TRUE)
  any(vapply(as.list(e)[-1], cut_inside, logical(1)))
}

# 敘述右邊的分配呼叫（拿掉 quadrature()、laplace()、fix() 等管線）與包在外面的管線
cut_peel <- function(rhs) {
  wraps <- list()
  while (is.call(rhs) && is.name(rhs[[1]]) && !as.character(rhs[[1]]) %in% names(dsl_dists)) {
    wraps <- c(list(rhs), wraps)
    rhs <- rhs[[2]]
  }
  list(dist = rhs, wraps = wraps)
}

cut_wrap <- function(dist, wraps) {
  for (w in rev(wraps)) {
    w[[2]] <- dist
    dist <- w
  }
  dist
}

# 一個名稱有沒有出現在式子裡
uses_any <- function(e, names) any(all.vars(e) %in% names)

# 式子裡 op（"*" 或 "+"/"-"）的兩邊：一邊含 a 的名稱、另一邊含 b 的名稱時，回傳 b 那一邊的名稱
paired_names <- function(e, ops, a, b) {
  if (!is.call(e)) return(character())
  out <- character()
  if (is.name(e[[1]]) && as.character(e[[1]]) %in% ops && length(e) == 3) {
    l <- all.vars(e[[2]])
    r <- all.vars(e[[3]])
    if (any(l %in% a)) out <- c(out, intersect(r, b))
    if (any(r %in% a)) out <- c(out, intersect(l, b))
  }
  unique(c(out, unlist(lapply(as.list(e)[-1], paired_names, ops = ops, a = a, b = b))))
}

# 常態潛在變項的平均數與尺度，以及換掉它們重建分配的函數。
#   內嵌語法：normal(mu, sigma, ...)；BUGS：dnorm(mean, tau) 或 dnorm(mean, sd = ) / dnorm(mean, var = )
cut_normal_args <- function(d, v, bugs) {
  a <- as.list(d)[-1]
  an <- names(a) %||% rep("", length(a))
  names(a) <- an
  if (!bugs) {
    pos <- which(an == "")
    if (is.null(a$mu) && length(pos) >= 1) names(a)[pos[1]] <- "mu"
    pos <- which(names(a) == "")
    if (is.null(a$sigma) && length(pos) >= 1) names(a)[pos[1]] <- "sigma"
    if (is.null(a$mu) || is.null(a$sigma)) stop(sprintf("jaba_model: write `%s ~ normal(mu, sigma, ...)`", v), call. = FALSE)
    rebuild <- function(mu, s, kind) {
      a$mu <- mu
      a$sigma <- s
      as.call(c(list(as.name("normal")), a))
    }
    return(list(mu = a$mu, scale = a$sigma, kind = "sigma", rebuild = rebuild))
  }
  pos <- which(an == "")
  mu <- a$mean %||% (if (length(pos) >= 1) a[[pos[1]]] else NULL)
  if (is.null(a$mean) && length(pos) >= 1) pos <- pos[-1]
  kind <- intersect(c("sd", "tau", "var"), an)
  if (length(kind) == 0 && length(pos) >= 1) {
    kind <- "tau"
    s <- a[[pos[1]]]
  } else if (length(kind) == 1) {
    s <- a[[kind]]
  } else {
    s <- NULL
  }
  if (is.null(mu) || is.null(s)) stop(sprintf("jaba: write `%s ~ dnorm(mean, tau)` or dnorm(mean, sd = )", v), call. = FALSE)
  rebuild <- function(mu, s, kind) {
    if (kind == "tau") return(call("dnorm", mu, s))
    out <- call("dnorm", mu)
    out[[kind]] <- s
    out
  }
  list(mu = mu, scale = s, kind = kind, rebuild = rebuild)
}

# BUGS 碼裡的 cut()（WinBUGS／OpenBUGS 的函數，doc3 §4.5）：x 的每一處使用都包了 cut(x) 時，等同內嵌語法的
# x ~ dist() |> cut()。敘述攤平成「變數名 → 敘述」（迴圈另外記下），切好模組後再包回原本的迴圈。
# 第一版要求每個變數只由一個敘述定義
bugs_cut_parse <- function(code) {
  entries <- list()
  walk <- function(e, loops) {
    if (is.call(e) && identical(e[[1]], as.name("{"))) {
      for (s in as.list(e)[-1]) walk(s, loops)
      return(invisible())
    }
    if (is.call(e) && identical(e[[1]], as.name("for"))) {
      walk(e[[4]], c(loops, list(list(var = e[[2]], range = e[[3]]))))
      return(invisible())
    }
    if (!is.call(e) || !as.character(e[[1]]) %in% c("~", "<-")) {
      stop("jaba: cut() in BUGS code: cannot read the statement ", deparse1(e), call. = FALSE)
    }
    lhs <- e[[2]]
    if (is.call(lhs) && !identical(lhs[[1]], as.name("["))) lhs <- lhs[[2]]
    nm <- if (is.call(lhs)) as.character(lhs[[2]]) else as.character(lhs)
    entries[[length(entries) + 1]] <<- list(name = nm, stmt = e, loops = loops)
  }
  walk(code, list())
  nms <- vapply(entries, `[[`, character(1), "name")
  dup <- unique(nms[duplicated(nms)])
  # cut(x) 的 x：名稱或 x[...]
  cut_targets <- function(e) {
    if (!is.call(e)) return(character())
    if (identical(e[[1]], as.name("cut"))) {
      a <- e[[2]]
      if (is.call(a) && identical(a[[1]], as.name("["))) a <- a[[2]]
      if (!is.name(a)) stop("jaba: write cut(x) or cut(x[...]) with a variable x: ", deparse1(e), call. = FALSE)
      return(as.character(a))
    }
    unlist(lapply(as.list(e)[-1], cut_targets))
  }
  strip <- function(e) {
    if (!is.call(e)) return(e)
    if (identical(e[[1]], as.name("cut"))) return(strip(e[[2]]))
    for (i in seq_along(e)[-1]) if (!is.null(e[[i]])) e[[i]] <- strip(e[[i]])
    e
  }
  hits <- unlist(lapply(entries, \(en) cut_targets(en$stmt[[3]])))
  psi <- unique(hits)
  # 每一處使用都要包 cut()：右邊出現 x 的次數等於 cut() 裡 x 的次數
  for (v in psi) {
    n_all <- sum(unlist(lapply(entries, \(en) sum(all.names(en$stmt[[3]]) == v))))
    if (n_all != sum(hits == v)) {
      stop(sprintf(paste0("jaba: `%s` is wrapped in cut() at some uses but not at others. jaba cuts a variable at ",
        "all its uses: wrap every use in cut(), or write the model with jaba_model() and `%s ~ dist() |> cut()`"), v, v),
        call. = FALSE)
    }
  }
  if (length(dup) > 0) {
    stop(sprintf(paste0("jaba: cut() in BUGS code needs each variable defined by one statement, but `%s` has several. ",
      "Write the model with jaba_model() (fix() marks fixed elements)"), dup[1]), call. = FALSE)
  }
  stmts <- list()
  meta <- list()
  for (en in entries) {
    rhs <- strip(en$stmt[[3]])
    stmts[[en$name]] <- call(as.character(en$stmt[[1]]), as.name(en$name), rhs)
    meta[[en$name]] <- en
  }
  list(stmts = stmts, meta = meta, psi = psi)
}

# 切好的（攤平）敘述 → BUGS 碼：原本的敘述換上新的右邊，包回原本的迴圈；jaba 加的參數是純量
bugs_cut_emit <- function(stmts, meta) {
  out <- lapply(stmts, \(s) {
    nm <- as.character(s[[2]])
    en <- meta[[nm]]
    if (is.null(en)) return(s)
    e <- en$stmt
    e[[3]] <- s[[3]]
    for (h in rev(en$loops)) e <- call("for", h$var, h$range, call("{", e))
    e
  })
  as.call(c(list(as.name("{")), out))
}

# BUGS 碼裡有沒有呼叫 cut()（有序模式的切點常叫 cut，但那是變數，不是呼叫）
bugs_has_cut <- function(e) {
  if (!is.call(e)) return(FALSE)
  if (identical(e[[1]], as.name("cut"))) return(TRUE)
  any(vapply(as.list(e)[-1], bugs_has_cut, logical(1)))
}

# 模組 → jaba() 的第一個引數
cut_code <- function(m) if (inherits(m, "jaba_cut_bugs")) m$expr else m

# jaba(latent = ) 只留模組裡有的變數
cut_build_args <- function(m, build) {
  nm <- all.vars(m$expr)
  if (!is.null(build$latent)) {
    lat <- build$latent
    if (is.list(lat)) {
      lat <- lapply(lat, \(x) intersect(as.character(x), nm))
      lat <- lat[lengths(lat) > 0]
      if (length(lat) == 0) lat <- NULL
    } else {
      lat <- intersect(as.character(lat), nm)
      if (length(lat) == 0) lat <- NULL
    }
    build$latent <- lat
  }
  if (!is.null(build$inference) && is.list(build$inference)) {
    keep_inf <- intersect(names(build$inference), nm)
    build$inference <- if (length(keep_inf) > 0L) build$inference[keep_inf] else NULL
  }
  build
}

# 從一份模式碼切出兩步需要的三個模式（doc3 §4.2）。model 是內嵌語法（jaba_dsl），
# 或含 cut() 的 BUGS 碼（`{` 呼叫；latent_arg 是 jaba(latent = ) 的值）
cut_modules <- function(model, data, latent_arg = NULL) {
  bugs <- !inherits(model, "jaba_dsl")
  meta <- NULL
  if (bugs) {
    pb <- bugs_cut_parse(model)
    stmts <- pb$stmts
    meta <- pb$meta
    name_of <- names(stmts)
    psi <- pb$psi
    sp <- list()
    is_cut <- logical()
    model <- list(expr = model, env = globalenv())
  } else {
    raw <- as.list(model$expr)[-1]
    sp <- lapply(raw, cut_split)
    stmts <- lapply(sp, `[[`, "stmt")
    is_cut <- vapply(sp, \(x) !is.null(x$cut), logical(1))
    name_of <- vapply(stmts, \(s) {
      if (!is.call(s) || length(s) < 3 || !is.name(s[[2]])) {
        stop("jaba_model: each statement is `x ~ dist(...)` or `x <- expression`: ", deparse1(s), call. = FALSE)
      }
      as.character(s[[2]])
    }, character(1))
    names(stmts) <- name_of
    psi <- name_of[is_cut]
  }
  cut_eval_env <- list2env(
    if (is.list(data) && !is.null(names(data))) data[nzchar(names(data))] else list(),
    parent = if (bugs || !isTRUE(getOption("jaba.ir.strict", TRUE))) model$env else baseenv()
  )
  setting <- function(a, default) {
    vals <- unique(lapply(sp[is_cut], \(x) {
      v <- x$cut[[a]]
      if (is.null(v)) NULL else eval(v, cut_eval_env)
    }))
    vals <- Filter(Negate(is.null), vals)
    if (length(vals) > 1) stop(sprintf("jaba_model: cut(%s =) must be the same for every variable", a), call. = FALSE)
    if (length(vals) == 0) default else vals[[1]]
  }
  se <- setting("se", "auto")
  if (!is.character(se) || length(se) != 1 || !se %in% c("auto", "corrected", "sandwich", "md", "naive")) {
    stop(paste0("jaba_model: cut(se =) is \"auto\" (the default: chosen by the number of independent units), ",
      "\"corrected\" (two-step corrected SE), \"sandwich\" ",
      "(stacked sandwich, also for the same data in both steps), \"md\" (the sandwich with the ",
      "Mancl-DeRouen correction for few units) or \"naive\""), call. = FALSE)
  }
  draws <- setting("draws", 50)
  if (!is.numeric(draws) || length(draws) != 1 || draws < 2) {
    stop("jaba_model: cut(draws =) is the number of stage-1 draws, at least 2", call. = FALSE)
  }
  feedback <- setting("feedback", FALSE)
  if (!is.logical(feedback) || length(feedback) != 1 || is.na(feedback)) {
    stop("jaba_model: cut(feedback =) is TRUE or FALSE", call. = FALSE)
  }
  seed <- setting("seed", 1)
  is_stoch <- vapply(stmts, \(s) identical(s[[1]], as.name("~")), logical(1))
  is_obs <- is_stoch & name_of %in% names(data)
  bad <- psi[psi %in% names(data)]
  if (length(bad) > 0) stop(sprintf("jaba_model: `%s` is in `data`, so cut() does not apply", bad[1]), call. = FALSE)
  rhs_of <- lapply(stmts, \(s) s[[3]])
  peeled <- if (bugs) lapply(rhs_of, \(r) list(dist = r, wraps = list())) else lapply(rhs_of, cut_peel)
  wrap_names <- lapply(peeled, \(p) vapply(p$wraps, \(w) as.character(w[[1]]), character(1)))
  integ <- c("quadrature", "grid", "laplace", "enumerate", "vi", "integrate")
  is_latent_marked <- if (bugs) {
    stats::setNames(name_of %in% unlist(latent_arg), name_of)
  } else {
    vapply(wrap_names, \(w) any(w %in% integ), logical(1))
  }
  # BUGS 碼的 cut(mx) 只是包住使用處：mx 沒有自己的分配時，下面按名稱取值會拿到 NA（內嵌語法的 |> cut()
  # 接在敘述上，ψ 一定有敘述）
  no_decl <- setdiff(psi, name_of[vapply(stmts, \(s) identical(s[[1]], as.name("~")), logical(1))])
  if (length(no_decl) > 0) {
    stop(sprintf(paste0("jaba: `%s` is wrapped in cut() but has no distribution of its own; declare one, for ",
      "example `%s ~ dnorm(0, sd = 10)`, so that it can be estimated in the first step"), no_decl[1], no_decl[1]),
      call. = FALSE)
  }
  if (any(is_latent_marked[psi])) {
    stop(sprintf("jaba_model: `%s` is integrated out, so it cannot be cut; cut() is for parameters such as item parameters",
      psi[is_latent_marked[psi]][1]), call. = FALSE)
  }
  unknown <- name_of[is_stoch & !is_obs]
  # 觀測式（經過決定性式子）有沒有用到 ψ
  tainted <- psi
  repeat {
    hit <- name_of[!is_stoch & vapply(rhs_of, uses_any, logical(1), names = tainted)]
    new <- setdiff(hit, tainted)
    if (length(new) == 0) break
    tainted <- c(tainted, new)
  }
  # ψ 只能出現在觀測式（直接或經過決定性式子）裡，不能在潛在變項或其他參數的分配裡（doc3 §4.2 第 6 條）
  in_prior <- name_of[is_stoch & !is_obs & vapply(rhs_of, uses_any, logical(1), names = tainted)]
  if (length(in_prior) > 0) {
    stop(sprintf(paste0("jaba_model: the cut() parameters are used in the distribution of `%s`; jaba can only cut ",
      "parameters that enter the observed data. Fit the two modules yourself: estimate the measurement model, then ",
      "give the estimates in `data`"), in_prior[1]), call. = FALSE)
  }
  obs1 <- name_of[is_obs & vapply(rhs_of, uses_any, logical(1), names = tainted)]
  if (length(obs1) == 0) stop("jaba_model: no observed variable depends on the cut() parameters", call. = FALSE)
  # 有結構部分的未知數：分配裡用到其他未知數或決定性變數（例如 theta ~ normal(u[school], sw)）。
  # 模組 1 用到它時換成飽和版本 normal(0, sd)，它的上游（u、sw、z 的係數）不進模組 1
  structural <- vapply(unknown, \(v) !v %in% psi && uses_any(peeled[[v]]$dist, setdiff(name_of, v)), logical(1))
  cand <- unknown[structural]
  # 模組 1：從 obs1 往上追（經決定性式子與參數），遇到有結構的潛在變項就停
  keep <- obs1
  repeat {
    open <- setdiff(keep, cand)
    used <- unique(unlist(lapply(rhs_of[open], all.vars)))
    new <- setdiff(intersect(used, name_of), keep)
    if (length(new) == 0) break
    keep <- c(keep, new)
  }
  latent <- keep[keep %in% cand]
  fam <- if (bugs) "dnorm" else "normal"
  bad_family <- latent[vapply(latent, \(v) !identical(peeled[[v]]$dist[[1]], as.name(fam)), logical(1))]
  if (length(bad_family) > 0) {
    stop(sprintf(paste0("jaba_model: cut() needs the latent variable `%s` to be normal() for now (its structural part ",
      "is replaced by normal(0, sd) in the measurement module). Fit the two modules yourself and give the estimates ",
      "in `data`"), bad_family[1]), call. = FALSE)
  }
  taken <- unique(c(all.names(model$expr), names(data)))
  fresh <- function(base) {
    nm <- base
    while (nm %in% taken) nm <- paste0(nm, "_")
    taken <<- c(taken, nm)
    nm
  }
  # 有沒有元素被 fix() 固定（標記變數法定了尺度或位置）
  has_fix <- function(v) "fix" %in% wrap_names[[v]]
  obs_exprs <- c(lapply(obs1, \(v) peeled[[v]]$dist), lapply(keep[!is_stoch[keep]], \(v) rhs_of[[v]]))
  params1 <- setdiff(keep[keep %in% unknown], latent)
  stmts_full <- stmts
  m1 <- list()
  st2 <- list()
  info <- list()
  for (v in latent) {
    # 乘在 θ 上、所有元素都自由的參數（鑑別度、負荷量）：尺度由它們決定，模組 1 的 SD 固定為 1（doc3 §4.2 第 4 條）
    mult <- unique(unlist(lapply(obs_exprs, paired_names, ops = "*", a = v, b = params1)))
    mult_free <- mult[!vapply(mult, has_fix, logical(1))]
    fix_scale <- length(mult_free) > 0
    # 和 θ 相加減、在 ψ 裡、所有元素都自由的參數（難度、截距）：第二步要補位置參數（第 5 條）
    add <- unique(unlist(lapply(obs_exprs, paired_names, ops = c("+", "-"), a = v, b = psi)))
    add_free <- add[!vapply(add, has_fix, logical(1))]
    need_loc <- length(add_free) > 0
    need_scale <- fix_scale && all(mult_free %in% psi)
    la <- cut_normal_args(peeled[[v]]$dist, v, bugs)
    new_stmts <- list()
    if (fix_scale) {
      d1 <- la$rebuild(0, 1, "sd")
    } else {
      sd_name <- fresh(paste0("cut_sd_", v))
      d1 <- la$rebuild(0, as.name(sd_name), "sd")
      new_stmts[[sd_name]] <- call("~", as.name(sd_name), if (bugs) quote(T(dnorm(0, sd = 1), 0, Inf)) else
        quote(half_normal(1)))
    }
    m1 <- c(m1, new_stmts)
    m1[[v]] <- call("~", as.name(v), cut_wrap(d1, peeled[[v]]$wraps))
    # 第二步：位置與尺度
    mu2 <- la$mu
    s2 <- la$scale
    added <- character()
    if (need_loc) {
      loc <- fresh(paste0("cut_loc_", v))
      mu2 <- call("+", as.name(loc), mu2)
      st2[[loc]] <- call("~", as.name(loc), if (bugs) quote(dnorm(0, sd = 5)) else quote(normal(0, 5)))
      added <- c(added, loc)
    }
    if (need_scale && !uses_any(la$scale, c(unknown, name_of[!is_stoch]))) {
      sc <- fresh(paste0("cut_scale_", v))
      sc2 <- call("*", as.name(sc), as.name(sc))
      s2 <- switch(la$kind, tau = call("/", s2, sc2), var = call("*", s2, sc2), call("*", as.name(sc), s2))
      st2[[sc]] <- call("~", as.name(sc), if (bugs) quote(T(dnorm(0, sd = 1), 0, Inf)) else quote(half_normal(1)))
      added <- c(added, sc)
    }
    d2 <- la$rebuild(mu2, s2, la$kind)
    info[[v]] <- list(fix_scale = fix_scale, added = added)
    stmts[[v]] <- call("~", as.name(v), cut_wrap(d2, peeled[[v]]$wraps))
  }
  for (v in setdiff(keep, latent)) m1[[v]] <- stmts[[v]]
  body1 <- as.call(c(list(as.name("{")), unname(m1)))
  # 第二步：ψ 的敘述拿掉（ψ 在 data 裡），其餘照原模式（潛在變項加位置、尺度）
  body2 <- as.call(c(list(as.name("{")), unname(c(st2, stmts[!name_of %in% psi]))))
  # 交叉 Hessian 用的聯合模式：第二步的模式加回 ψ 的敘述
  body_joint <- as.call(c(list(as.name("{")), unname(c(st2, stmts))))
  # 回饋檢查（F）用的完整模式：原模式拿掉 cut()，不加位置、尺度
  body_full <- as.call(c(list(as.name("{")), unname(stmts_full)))
  mk <- function(b) {
    if (bugs) return(structure(list(expr = bugs_cut_emit(as.list(b)[-1], meta)), class = "jaba_cut_bugs"))
    structure(list(expr = b, env = model$env), class = "jaba_dsl")
  }
  list(m1 = mk(body1), m2 = mk(body2), joint = mk(body_joint), full = mk(body_full), psi = psi,
    se = se, draws = draws, feedback = feedback, seed = seed, latent = info,
    added = unlist(lapply(info, `[[`, "added")))
}

# jaba(model_with_cut, data, method = "ml")
jaba_cut <- function(model, data, constants, inits, method, est_args, silent, build = list()) {
  if (is.null(method) || !method %in% c("ml", "bayes")) {
    stop("jaba: a model with cut() is fitted with method = \"ml\" (two-step) or \"bayes\" (cut posterior by ELGM)",
      call. = FALSE)
  }
  all_data <- c(constants, data)
  mods <- cut_modules(model, all_data, build$latent)
  psi <- mods$psi
  # 起始值：使用者給的照用（每一步只取用得到的名稱）；jaba 加的 SD 與尺度從 1、位置從 0 開始
  # （half_normal 先驗的眾數 0 在 SD 的界限上）
  start_of <- function(m) {
    nm <- all.vars(m$expr)
    st <- inits[intersect(names(inits), nm)]
    for (v in grep("^cut_(sd|scale)_", nm, value = TRUE)) st[[v]] <- st[[v]] %||% 1
    for (v in grep("^cut_loc_", nm, value = TRUE)) st[[v]] <- st[[v]] %||% 0
    st
  }
  # 一個模組配適一次：BUGS 碼的 latent = 只留模組裡有的變數；method = NULL（只建模式）時不傳估計設定
  # extra：額外的估計設定（jaba_pbmi() 的 weights）
  run <- function(m, d, inits, method = NULL, extra = list()) {
    ea <- utils::modifyList(est_args, extra)
    do.call(jaba_build_code, c(list(cut_code(m), data = d, constants = constants, inits = inits, silent = silent,
      method = method), cut_build_args(m, build), if (!is.null(method)) ea), quote = TRUE)
  }
  if (method == "bayes") return(cut_bayes(mods, data, start_of, run))
  fit_step <- function(m, d) run(m, d, start_of(m), "ml")
  fit1 <- fit_step(mods$m1, data)
  vals1 <- jaba_values(fit1)
  data2 <- c(data, vals1[psi])
  fit2 <- fit_step(mods$m2, data2)
  cov_naive <- vcov(fit2)
  cov_out <- cov_naive
  auto <- NULL
  if (mods$se == "auto") {
    auto <- cut_se_auto(fit1, fit2)
    mods$se <- auto$se
  }
  cross <- NULL
  cov_corrected <- NULL
  sandwich <- NULL
  if (mods$se != "naive") {
    cr <- cut_corrected_cov(mods, fit1, fit2, data, start_of(mods$joint), run)
    cov_corrected <- cr$cov
    cov_out <- cr$cov
    cross <- cr$cross
  }
  if (mods$se %in% c("sandwich", "md")) {
    sandwich <- cut_sandwich_cov(mods, fit1, fit2, cross)
    cov_out <- sandwich$cov
  }
  if (mods$se == "md") {
    # Mancl–DeRouen 的偏誤修正（doc3 §3.2b）；未修正的三明治留在 sandwich$cov
    sandwich$md <- cut_md_cov(mods, fit1, fit2, cr, sandwich)
    cov_out <- sandwich$md$cov
    # auto：槓桿太大時 MD 修正過頭（V6b），退回兩步修正
    if (!is.null(auto) && !is.null(sandwich$md$leverage) && max(sandwich$md$leverage) > 0.75) {
      auto$se <- "corrected"
      auto$reason <- sprintf("%s; largest unit leverage %.2f is above 0.75, so the corrected SE is used",
        auto$reason, max(sandwich$md$leverage))
      mods$se <- "corrected"
      cov_out <- cov_corrected
    }
  }
  # 修正後的共變異放進 fit$cov：summary()、vcov() 照常讀（同加權配適的三明治共變異）
  if (mods$se != "naive") fit2$cov <- unname(cov_out)
  fit2$modular <- list(method = "two_step", se = mods$se, se_auto = auto, psi = psi, psi_hat = vals1[psi], stage1 = fit1,
    cov_naive = cov_naive, cov_corrected = cov_corrected, sandwich = sandwich, cross_hessian = cross,
    added = mods$added, module1 = mods$m1, module2 = mods$m2,
    refit = list(mods = mods, data = data, run = run, start_of = start_of))
  class(fit2) <- c("jaba_cut", class(fit2))
  fit2
}

# cut(se = "auto")：依獨立單位數選 SE（D15，doc3 §3.2b 與 V3、V6b 的結果）。
#   100 個單位以上：堆疊三明治（同一份資料兩步的交叉項 C 也算進去）；
#   20 到 99：三明治加 Mancl–DeRouen 修正，最大槓桿超過 0.75 時退回兩步修正（在 cut_fit 裡判斷）；
#   不到 20：兩步修正，並建議 jaba_pbmi()（少群集時三明治偏小，MD 修正過頭）。
#   找不到單位（例如沒有潛在變數）時用兩步修正
cut_se_auto <- function(fit1, fit2) {
  um <- tryCatch(cut_unit_map(fit1, fit2), error = function(e) NULL)
  if (is.null(um) || is.null(um$n2) || um$n2 < 1) {
    return(list(se = "corrected", n_unit = NA_integer_,
      reason = "no independent units found, so the two-step corrected SE is used"))
  }
  n <- um$n2
  if (n >= 100) {
    return(list(se = "sandwich", n_unit = n, reason = sprintf("%d independent units (100 or more): stacked sandwich", n)))
  }
  if (n >= 20) {
    return(list(se = "md", n_unit = n,
      reason = sprintf("%d independent units (20 to 99): sandwich with the Mancl-DeRouen correction", n)))
  }
  list(se = "corrected", n_unit = n, reason = sprintf(paste0("%d independent units (fewer than 20): two-step ",
    "corrected SE; jaba_pbmi() gives bootstrap intervals that also cover stage-2 uncertainty"), n))
}

# 第一步替潛在變數加了尺度參數時，提示保留 marker 指標單位的寫法（R/dsl.R 的 jaba_model 說明）
cut_marker_note <- function(added) {
  if (!any(startsWith(added, "cut_scale_"))) return(invisible())
  cat(paste0("  structural parameters on these latent variables are in the units stage 1 set; to keep the units ",
    "of a marker indicator, fix its loading before cut(), e.g. `|> fix(c(1, NA, NA)) |> cut()`, ",
    "and give the latent variable a free SD\n"))
  invisible()
}

#' @export
print.jaba_cut <- function(x, ...) {
  md <- x$modular
  se_txt <- switch(md$se, corrected = "two-step corrected SEs",
    sandwich = "stacked sandwich SEs (stage-1 uncertainty and the same data in both steps)",
    md = "stacked sandwich SEs with the Mancl-DeRouen correction for few units",
    "naive SEs (stage-1 uncertainty ignored)")
  cat(sprintf("jaba cut() fit: %s estimated from the measurement module only, then fixed; %s\n",
    paste(md$psi, collapse = ", "), se_txt))
  if (!is.null(md$se_auto)) cat(sprintf("  se = \"auto\": %s\n", md$se_auto$reason))
  if (length(md$added) > 0) {
    cat(sprintf("  added by jaba for the scale set in stage 1: %s\n", paste(md$added, collapse = ", ")))
    cut_marker_note(md$added)
  }
  if (md$se == "md" && !is.null(md$sandwich$md$leverage)) {
    # 槓桿 h = A⁻¹A_b 的最大特徵值；MD 的修正約 1/(1 - h)。門檻 0.75 是 Fay & Graubard (2001) 修正的上限 b
    # （saws 套件 bound = .75）。V6b：10 校時 h 0.50–0.93，MD 修正過頭（doc3 §3.2b）
    h <- max(md$sandwich$md$leverage)
    if (h > 0.75) {
      cat(sprintf(paste0("  largest unit leverage %.2f (above 0.75): the Mancl-DeRouen correction is about 1 / (1 - h) ",
        "and can be far too large; compare $modular$sandwich$cov and jaba_pbmi()\n"), h))
    }
  }
  if (!is.null(md$sandwich) && md$se == "sandwich") {
    # 群集少時外積估的 B 偏小（多層 Rasch 30 校：三明治 0.066 對修正 0.084，doc3 §6 風險 6）
    sw <- md$sandwich
    cat(sprintf(paste0("  sandwich from %d units for %d parameters in both steps; with few units it tends to be ",
      "too small (compare $modular$cov_corrected, or use jaba_pbmi())\n"), sw$n_unit,
      ncol(sw$scores1) + ncol(sw$scores2)))
  }
  cat("  stage 2 (below): -logLik of the full model with the cut parameters fixed\n")
  NextMethod()
}

# 兩步修正共變異：V₂ + V₂ H₂₁ Σ₁₁ H₁₂ V₂，都在估計尺度（log_par 等）上
cut_corrected_cov <- function(mods, fit1, fit2, data, inits, run) {
  psi <- mods$psi
  joint <- suppressMessages(run(mods$joint, data, inits))
  jn <- names(joint$obj$par)
  n1 <- names(fit1$par)
  n2 <- names(fit2$par)
  par <- numeric(length(jn))
  names(par) <- jn
  # 若 psi 含 |> tie()，自由參數名稱會是 <psi>_free（存在於 fit1$par 而非 fit2$par）
  psi_pars <- unique(c(psi, setdiff(n1, n2)))
  psi_pars <- intersect(psi_pars, unique(jn))
  for (v in unique(jn)) {
    src <- if (v %in% psi_pars) fit1$par[n1 == v] else fit2$par[n2 == v]
    if (length(src) != sum(jn == v)) {
      stop(sprintf("jaba: cut(): `%s` has %d free elements in the joint model but %d in the module fit", v,
        sum(jn == v), length(src)), call. = FALSE)
    }
    par[jn == v] <- src
  }
  # 估計尺度要一致（例如 ψ 裡的 SD 在兩個模式都用 log）
  for (v in psi_pars) {
    if ((v %in% joint$layers$log_par) != (v %in% fit1$model$layers$log_par)) {
      stop(sprintf("jaba: cut(): `%s` is on different estimation scales in the two modules", v), call. = FALSE)
    }
  }
  obj <- if (!is.null(joint$sr_adaptive)) adaptive_obj(joint, par, joint$sr_adaptive) else joint$obj
  h <- outer_hessian(obj, par)
  i_psi <- which(jn %in% psi_pars)
  i_beta <- which(!jn %in% psi_pars)
  # 聯合模式的 β 順序要和第二步一致
  if (!identical(jn[i_beta], n2)) stop("jaba: cut(): the joint model's parameters do not line up with stage 2", call. = FALSE)
  h21 <- h[i_beta, i_psi, drop = FALSE]
  v2 <- vcov(fit2)
  s11 <- vcov(fit1)[n1 %in% psi_pars, n1 %in% psi_pars, drop = FALSE]
  a <- v2 %*% h21
  extra <- a %*% s11 %*% t(a)
  cov <- v2 + extra
  dimnames(cov) <- dimnames(v2)
  list(cov = cov, cross = h21, joint = joint, joint_par = par)
}

# 模組 1 的單位 → 第二步的單位（doc3 §4.4：兩步要在較粗的單位上對齊）。用潛在元素的名稱對應：
# 模組 1 的 theta[3] 在第二步屬於哪個學校。回傳長度 = 模組 1 單位數的整數向量
cut_unit_map <- function(fit1, fit2) {
  units_of <- function(model) {
    lay <- model$layers
    unit_labels(model$ir, c(lay$random, lay$sr), lay$marginalize, model$idx)
  }
  u1 <- units_of(fit1$model)
  u2 <- units_of(fit2$model)
  pos <- match(u1$unit_nodes, u2$unit_nodes)
  if (anyNA(pos)) {
    stop(sprintf("jaba: cut(): the measurement module's latent element %s is not in stage 2",
      u1$unit_nodes[which(is.na(pos))[1]]), call. = FALSE)
  }
  to2 <- u2$unit_of_node[pos]
  map <- tapply(to2, u1$unit_of_node, unique)
  if (any(lengths(map) != 1)) stop("jaba: cut(): a measurement-module unit spans several stage-2 units", call. = FALSE)
  list(map = as.integer(unlist(map)), n1 = u1$n_unit, n2 = u2$n_unit)
}

# 堆疊 M 估計量的三明治共變異（Stefanski & Boos 2002）：兩步估計解
#   Σ_b s₁_b(ψ) = 0（模組 1 的 score，含 jaba 加的 SD 等參數）、Σ_b s₂_b(ψ, β) = 0（第二步）。
#   A = [[A₁₁, 0], [A₂₁, A₂₂]]：A₁₁、A₂₂ 是兩步各自的負對數概似 Hessian，A₂₁ 是聯合模式的交叉區塊
#   （cut_corrected_cov() 的 H₂₁，只在 ψ 的欄非 0）；B = Σ_b (s₁_b, s₂_b)(s₁_b, s₂_b)'，b 是第二步的單位，
#   模組 1 的逐單位 score 先加總到第二步的單位（cut_unit_map()）。V = A⁻¹ B A⁻ᵀ，取 β 的區塊。
# B 的交叉項 Σ s₂ s₁' 就是 doc3 §3.2 的 R_I（同一份資料時不為 0）；它為 0、而且 B = A（資訊等式）時，
# V 的 β 區塊退化成 cut(se = "corrected") 的 V₂ + V₂ H₂₁ Σ₁₁ H₁₂ V₂。
# 用堆疊的形式而不照抄 Pompe et al. 式 11–12，正負號不必另外核對（doc3 §6 風險 2）
cut_sandwich_cov <- function(mods, fit1, fit2, h21) {
  um <- cut_unit_map(fit1, fit2)
  cw1 <- jaba_casewise(fit1)
  cw2 <- jaba_casewise(fit2)
  if (nrow(cw1$scores) != um$n1 || nrow(cw2$scores) != um$n2) {
    stop("jaba: cut(): the unit scores do not line up with the unit labels", call. = FALSE)
  }
  s1 <- rowsum(cw1$scores, um$map, reorder = TRUE)
  s1_full <- matrix(0, um$n2, ncol(s1))
  s1_full[as.integer(rownames(s1)), ] <- s1
  s2 <- cw2$scores
  p1 <- ncol(s1_full)
  p2 <- ncol(s2)
  n1 <- names(fit1$par)
  a11 <- solve(fit_cov(fit1)$cov)
  a22 <- solve(fit_cov(fit2)$cov)
  a21 <- matrix(0, p2, p1)
  psi_pars <- unique(c(mods$psi, paste0(mods$psi, "_free")))
  a21[, n1 %in% psi_pars] <- h21
  cov <- stacked_sandwich(a11, a21, a22, crossprod(cbind(s1_full, s2)))
  dimnames(cov) <- list(names(fit2$par), names(fit2$par))
  list(cov = cov, r_i = crossprod(s2, s1_full), n_unit = um$n2, scores1 = s1_full, scores2 = s2)
}

# Mancl & DeRouen (2001) 偏誤修正的三明治，寫成參數空間的形式（doc3 §3.2）。
# GEE 的 MD 把殘差換成 (I - H_bb)⁻¹ r_b，H_bb = D_b A⁻¹ D_b' V_b⁻¹。用 push-through 恆等式
#   D' V⁻¹ (I - D A⁻¹ D' V⁻¹)⁻¹ = (I - A_b A⁻¹)⁻¹ D' V⁻¹，A_b = D_b' V_b⁻¹ D_b，
# 等於把分數換成 (I - A_b A⁻¹)⁻¹ ψ_b = A (A - A_b)⁻¹ ψ_b，所以
#   V_MD = A⁻¹ B_MD A⁻ᵀ = Σ_b d_b d_b'，d_b = (A - A_b)⁻¹ ψ_b
# 也就是刪掉單位 b 的一步 jackknife 位移的平方和。對一般 M 估計量只要有逐單位的 A_b：這裡是堆疊的
#   A_b = [[A₁₁_b, 0], [A₂₁_b, A₂₂_b]]，A₁₁_b 是模組 1 在單位 b 內的負對數概似 Hessian（模組 1 的單位先加總到
# 第二步的單位），A₂₁_b、A₂₂_b 取自聯合模式（ψ 也當參數的第二步）的逐單位 Hessian
cut_md_cov <- function(mods, fit1, fit2, cr, sandwich) {
  um <- cut_unit_map(fit1, fit2)
  # 模組 1 的單位先加總到第二步的單位再取 Hessian
  sh1 <- unit_score_hessian(fit1$model, fit1$par, group = um$map)
  jn <- names(cr$joint_par)
  psi_pars <- unique(c(mods$psi, paste0(mods$psi, "_free")))
  i_psi <- which(jn %in% psi_pars)
  i_beta <- which(!jn %in% psi_pars)
  # 聯合模式只要第二步參數（β）那幾列：A₂₁_b、A₂₂_b
  sh2 <- unit_score_hessian(cr$joint, cr$joint_par, rows = i_beta)
  if (sh1$n_unit > um$n2 || sh2$n_unit != um$n2) {
    stop("jaba: cut(): the unit Hessians do not line up with the unit labels", call. = FALSE)
  }
  n1 <- names(fit1$par)
  p1 <- length(n1)
  i_psi1 <- which(n1 %in% psi_pars)
  p2 <- length(i_beta)
  a1_unit <- array(0, c(p1, p1, um$n2))
  a1_unit[, , seq_len(sh1$n_unit)] <- sh1$hess
  a11 <- solve(fit_cov(fit1)$cov)
  a22 <- solve(fit_cov(fit2)$cov)
  a21 <- matrix(0, p2, p1)
  a21[, i_psi1] <- cr$cross
  a_all <- rbind(cbind(a11, matrix(0, p1, p2)), cbind(a21, a22))
  psi_mat <- cbind(sandwich$scores1, sandwich$scores2)
  v <- matrix(0, p1 + p2, p1 + p2)
  a_sum <- matrix(0, p1 + p2, p1 + p2)
  lev <- numeric(um$n2)
  for (b in seq_len(um$n2)) {
    a21_b <- matrix(0, p2, p1)
    a21_b[, i_psi1] <- sh2$hess[i_beta, i_psi, b]
    a_b <- rbind(cbind(a1_unit[, , b], matrix(0, p1, p2)), cbind(a21_b, sh2$hess[i_beta, i_beta, b]))
    a_sum <- a_sum + a_b
    # 槓桿：A⁻¹ A_b 的最大特徵值（模）。接近 1 時 A - A_b 近奇異，修正爆大
    lev[b] <- max(Mod(eigen(solve(a_all, a_b), only.values = TRUE)$values))
    d_b <- solve(a_all - a_b, psi_mat[b, ])
    v <- v + tcrossprod(d_b)
  }
  i2 <- p1 + seq_len(p2)
  cov <- v[i2, i2, drop = FALSE]
  dimnames(cov) <- list(names(fit2$par), names(fit2$par))
  # 逐單位 Hessian 的總和應接近 A（差的是不屬於任何單位的部分與求積誤差）
  list(cov = cov, a_rel_diff = max(abs(a_sum - a_all)) / max(abs(a_all)), leverage = lev)
}

# 堆疊三明治 A⁻¹ B A⁻ᵀ 的第二步區塊；A = [[A₁₁, 0], [A₂₁, A₂₂]]。
# B = blockdiag(A₁₁, A₂₂)（資訊等式、R_I = 0）時等於 V₂ + V₂ A₂₁ A₁₁⁻¹ A₂₁' V₂（cut(se = "corrected")）
stacked_sandwich <- function(a11, a21, a22, b) {
  p1 <- nrow(a11)
  p2 <- nrow(a22)
  a <- rbind(cbind(a11, matrix(0, p1, p2)), cbind(a21, a22))
  a_inv <- solve(a)
  v <- a_inv %*% b %*% t(a_inv)
  i2 <- p1 + seq_len(p2)
  v[i2, i2, drop = FALSE]
}

#' Posterior bootstrap for a two-step cut() fit
#'
#' Refits both steps of a `cut()` model `n_boot` times with random unit
#' weights `w_b ~ Exp(1)`, the same weights in both steps (Pompe, Holmes and
#' Latuszynski's PBMI, Algorithm 1). Units are those of stage 2 (schools when
#' students are nested in schools), and each measurement-module unit gets the
#' weight of the stage-2 unit it belongs to. The spread of the refitted stage-2
#' estimates is the uncertainty of the two-step estimator, also when the model
#' is misspecified.
#'
#' Each replicate fits two weighted models, so this takes about `n_boot` times
#' two `jaba_ml(weights = )` fits.
#'
#' @param fit A result of `jaba(model, data, method = "ml")` where the model
#'   has `|> cut()`.
#' @param n_boot Number of bootstrap replicates.
#' @param seed Random seed; the global RNG state is restored on exit.
#' @param level Confidence level of the percentile intervals.
#' @return A list with `summary` (stage-2 parameters on the estimation scale:
#'   estimate, bootstrap SD, percentile interval), the replicates (`draws`),
#'   the weights and the number of failed replicates.
#' @export
jaba_pbmi <- function(fit, n_boot = 200, seed = 1, level = 0.95) {
  if (!inherits(fit, "jaba_cut")) stop("jaba_pbmi: needs a cut() fit from jaba(..., method = \"ml\")", call. = FALSE)
  md <- fit$modular
  rf <- md$refit
  fit1 <- md$stage1
  um <- cut_unit_map(fit1, fit)
  local_seed(seed)
  # 起始值：原本兩步的估計值
  start1 <- utils::modifyList(rf$start_of(rf$mods$m1), jaba_values(fit1))
  start2 <- utils::modifyList(rf$start_of(rf$mods$m2), jaba_values(fit))
  draws <- matrix(NA_real_, n_boot, length(fit$par), dimnames = list(NULL, names(fit$par)))
  weights <- matrix(NA_real_, n_boot, um$n2)
  fails <- character()
  for (b in seq_len(n_boot)) {
    w2 <- stats::rexp(um$n2)
    weights[b, ] <- w2
    w1 <- w2[um$map]
    one <- tryCatch({
      f1 <- suppressMessages(rf$run(rf$mods$m1, rf$data, start1, "ml", list(weights = w1)))
      d2 <- c(rf$data, jaba_values(f1)[md$psi])
      f2 <- suppressMessages(rf$run(rf$mods$m2, d2, start2, "ml", list(weights = w2)))
      f2$par
    }, error = function(e) e)
    if (inherits(one, "error")) {
      fails <- c(fails, conditionMessage(one))
      next
    }
    draws[b, ] <- one
  }
  ok <- stats::complete.cases(draws)
  if (sum(ok) < 2) stop("jaba_pbmi: fewer than 2 replicates succeeded: ", fails[1], call. = FALSE)
  if (any(!ok)) {
    warning(sprintf("jaba_pbmi: %d of %d replicates failed and are dropped; first error: %s", sum(!ok), n_boot,
      fails[1]), call. = FALSE)
  }
  dr <- draws[ok, , drop = FALSE]
  a <- (1 - level) / 2
  qs <- apply(dr, 2, stats::quantile, probs = c(a, 1 - a))
  summary <- data.frame(par = outer_labels(fit$model), est = unname(fit$par), boot_sd = apply(dr, 2, stats::sd),
    lower = qs[1, ], upper = qs[2, ], row.names = NULL)
  list(summary = summary, draws = draws, weights = weights, n_failed = sum(!ok), level = level)
}

# method = "bayes"：cut 後驗 p₁(ψ | Y) p(β | Y, ψ)（Plummer 2015 式 2；doc3 §3.3 的 E）
#   1. 模組 1 用 ELGM，抽 ψ⁽ᵐ⁾ ~ p₁(ψ | Y)，m = 1..M（jaba_draws()：k > 1 用 SIR）；
#   2. 每個 ψ⁽ᵐ⁾ 放進 data，第二步的模式用 ELGM，再從 p(β | Y, ψ⁽ᵐ⁾) 抽樣；
#   3. M 組抽樣等權合併，就是 β 的 cut 邊際（Plummer 2015 式 4 的多重插補）。
# 第 2 步對每個 ψ 都是確定性的求積，不需要巢狀 MCMC。
# feedback = TRUE（doc3 §3.3 的 F，2026-12-06 改）：完整模式（不加 cut）也用 ELGM 估一次，和 cut 後驗並排比較
# 每個 β 的平均數差（以完整模式的 SD 為單位）與 SD 比。原本的設計是用重要性權重
# w_m ∝ p(Y | ψ⁽ᵐ⁾) / p₁(Y | ψ⁽ᵐ⁾) 從 cut 抽樣回收完整後驗（Jacob et al. 2017 §5.3 的同資料版），實測不可用：
#   - 分子用原模式：模組 1 用 θ ~ N(0, 1) 定 ψ 的位置與尺度，原模式用結構部分的慣例，兩者的 ψ 差一個位移或倍數，
#     沒有設錯的多層 Rasch 的 ESS 也只有 16.5／50；
#   - 分子用第二步的模式（含 jaba 加的位置、尺度）：ψ 與位置參數一起時，共同平移的方向只受先驗限制，
#     目標分布在這個方向很散，常態玩具例的 ESS 25.3／40、多層 Rasch 24.5／50。
# 兩種情形的 ESS 都混進了「單位慣例」，不只是回饋。jaba 的 ELGM 本來就能直接算完整後驗，所以改成直接比較 β。
cut_bayes <- function(mods, data, start_of, run) {
  t0 <- proc.time()[["elapsed"]]
  psi <- mods$psi
  n_draw <- as.integer(mods$draws)
  fit_b <- function(m, d, inits) run(m, d, inits, "bayes")
  fit1 <- fit_b(mods$m1, data, start_of(mods$m1))
  u1 <- jaba_draws(fit1, n = n_draw, seed = mods$seed)
  psi_list <- lapply(seq_len(n_draw), \(m) bayes_values(fit1, u1[m, ])[psi])
  psi_mat <- do.call(rbind, lapply(psi_list, flat_values))
  # 每個條件後驗抽多少：合併後約 4000 個，至少 50
  n_within <- max(50L, ceiling(4000 / n_draw))
  warm2 <- start_of(mods$m2)
  stage2 <- vector("list", n_draw)
  pieces <- vector("list", n_draw)
  cond_mean <- vector("list", n_draw)
  fails <- character()
  for (m in seq_len(n_draw)) {
    d_m <- c(data, psi_list[[m]])
    f2 <- tryCatch(suppressMessages(fit_b(mods$m2, d_m, warm2)), error = function(e) e)
    if (inherits(f2, "error")) {
      fails <- c(fails, conditionMessage(f2))
      next
    }
    # 下一個 ψ 從這個眾數開始（相鄰的抽樣眾數很近）
    warm2 <- utils::modifyList(warm2, bayes_values(f2, f2$mode))
    dr <- jaba_draws(f2, n = n_within, seed = mods$seed + m)
    pieces[[m]] <- dr
    cond_mean[[m]] <- colMeans(dr)
    stage2[[m]] <- f2[c("summary", "log_ml", "method", "sec")]
  }
  ok <- !vapply(pieces, is.null, logical(1))
  if (sum(ok) < 2) {
    stop(sprintf("jaba: cut(): stage 2 failed at %d of %d stage-1 draws (%s)", sum(!ok), n_draw, fails[1]),
      call. = FALSE)
  }
  if (any(!ok)) {
    warning(sprintf("jaba: cut(): stage 2 failed at %d of %d stage-1 draws and these are dropped; first error: %s",
      sum(!ok), n_draw, fails[1]), call. = FALSE)
  }
  pooled <- do.call(rbind, pieces[ok])
  # 合併後的變異裡，ψ 的不確定性（條件平均數之間的變異）占多少
  cm <- do.call(rbind, cond_mean[ok])
  share <- apply(cm, 2, stats::var) / apply(pooled, 2, stats::var)
  pooled_summary <- weighted_summary(pooled, rep(1 / nrow(pooled), nrow(pooled)))
  feedback <- NULL
  if (mods$feedback) {
    full <- suppressMessages(fit_b(mods$full, data, start_of(mods$full)))
    feedback <- list(table = cut_compare(pooled_summary, full$summary), full = full)
  }
  out <- list(model = NULL, method = sprintf("cut posterior: stage 1 %s; stage 2 by ELGM at %d stage-1 draws",
      fit1$method, sum(ok)),
    summary = pooled_summary, draws = pooled,
    sec = proc.time()[["elapsed"]] - t0,
    modular = list(method = "cut_elgm", psi = psi, stage1 = fit1, psi_draws = psi_mat, n_draw = sum(ok),
      n_within = n_within, between_share = share, stage2 = stage2[ok], added = mods$added, feedback = feedback,
      module1 = mods$m1, module2 = mods$m2))
  class(out) <- c("jaba_cut_bayes", "jaba_bayes")
  out$summary_orig <- orig_scale_summary(out)
  out
}

# 外層的一個點（obj$par 的尺度）→ 模式裡的值（jaba_values() 的清單）
bayes_values <- function(fit, x) {
  fake <- structure(list(model = fit$model, par = stats::setNames(as.vector(x), names(fit$model$obj$par))),
    class = "jaba_fit")
  jaba_values(fake)
}

# 清單 → 具名向量：b = c(1, 2) → b[1]、b[2]
flat_values <- function(vals) {
  unlist(lapply(names(vals), \(v) {
    x <- as.vector(vals[[v]])
    stats::setNames(x, if (length(x) > 1) sprintf("%s[%d]", v, seq_along(x)) else v)
  }))
}

# 加權抽樣的摘要（欄位同 jaba_elgm() 的 $summary）
weighted_summary <- function(x, w) {
  w <- w / sum(w)
  m <- colSums(w * x)
  s <- sqrt(pmax(colSums(w * x^2) - m^2, 0))
  qs <- apply(x, 2, weighted_quantile, w = w, probs = c(0.025, 0.5, 0.975))
  data.frame(par = colnames(x), mean = unname(m), sd = unname(s), q025 = qs[1, ], q500 = qs[2, ], q975 = qs[3, ],
    row.names = NULL)
}

# cut 後驗與完整模式後驗的比較（兩邊都有的參數）：平均數差以完整模式的 SD 為單位，SD 比 = cut / 完整
cut_compare <- function(cut_sm, full_sm) {
  common <- intersect(cut_sm$par, full_sm$par)
  a <- cut_sm[match(common, cut_sm$par), ]
  b <- full_sm[match(common, full_sm$par), ]
  data.frame(par = common, cut_mean = a$mean, full_mean = b$mean, shift = (a$mean - b$mean) / b$sd,
    cut_sd = a$sd, full_sd = b$sd, sd_ratio = a$sd / b$sd, row.names = NULL)
}

#' @export
print.jaba_cut_bayes <- function(x, digits = 4, ...) {
  md <- x$modular
  cat(sprintf("jaba cut() posterior: %s from the measurement module only (no feedback from the structural part)\n",
    paste(md$psi, collapse = ", ")))
  cat(sprintf("  %d stage-1 draws x %d stage-2 draws each\n", md$n_draw, md$n_within))
  if (length(md$added) > 0) {
    cat(sprintf("  added by jaba for the scale set in stage 1: %s\n", paste(md$added, collapse = ", ")))
    cut_marker_note(md$added)
  }
  NextMethod()
  sh <- md$between_share
  cat(sprintf("  share of each posterior variance due to the stage-1 uncertainty: %s\n",
    paste(sprintf("%s %.2f", names(sh), sh), collapse = ", ")))
  cat("  stage 1: $modular$stage1\n")
  fb <- md$feedback
  if (!is.null(fb)) {
    cat(paste0("  compared with the full model without cut() (ELGM); shift = (cut mean - full mean) / full SD:\n"))
    print(fb$table, digits = digits, row.names = FALSE)
    sc <- grep("^cut_scale_", md$added, value = TRUE)
    if (length(sc) > 0) {
      cat(sprintf(paste0("  note: jaba added %s, so the structural parameters of %s are in the units the measurement ",
        "module set; their full-model values differ by that scale\n"), paste(sc, collapse = ", "),
        paste(sub("^cut_scale_", "", sc), collapse = ", ")))
    }
  }
  invisible(x)
}
