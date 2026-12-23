# 巢狀兩層求積的逐單位對數概似（doc2 E63）：學生 θ（sr 層）巢套在學校 u（random 層）時，
# 一個學校的所有潛在變數放進同一個乘積格點要 q^(1 + 學生數) 點，jaba_casewise() 與 jaba_ml(weights = )
# 以前只能停下（doc3 §6 風險 1）。給定 u 時學生之間條件獨立，所以積分可以由下往上遞迴
# （Skrondal & Rabe-Hesketh 2004 式 6.2；§7.1 明說要利用條件獨立遞迴積分）：
#   ℓ_s = log ∫ p(u_s) Π_{i∈s} [ ∫ p(y_i, θ_i | u_s) dθ_i ] du_s。
# 適應性格點用聯合 Laplace（u 與 θ 都當隨機效果）在外層參數下的眾數與 Hessian H，高層先排的分塊 Cholesky：
#   u 的邊際：精確度 P_h = H_hh − Σ_i H_hi H_ii⁻¹ H_ih，u = û + L_h x，L_h L_h' = P_h⁻¹；
#   θ_i 給定 u 的條件：θ_i = θ̂_i − H_ii⁻¹ H_ih (u − û) + L_i x'，L_i L_i' = H_ii⁻¹
# （高斯的條件分布；即 doc2 E63 的 L_lh = −H_ll⁻¹ H_lh L_hh、L_ll 分塊對角）。每個 u 節點上，
# 每個學生各自做 q^d_i 點的求積，總共只要 q_h^d_h × q^d_i 次模式求值，和學校人數無關。
# 格點在外層參數 par 下固定，所以 ℓ_s 是 par 的確定性函數，score 是它的精確導數。

# 能不能用巢狀求積：有 random 也有 sr，而且每個 sr 子單位只屬於一個學校
nested_structure <- function(model) {
  lay <- model$layers
  if (length(lay$random) == 0 || length(lay$sr) == 0 || length(lay$marginalize) > 0) return(NULL)
  latent <- c(lay$random, lay$sr)
  ul_top <- unit_labels(model$ir, latent, character(), model$idx)
  ul_sub <- unit_labels(model$ir, lay$sr, character(), model$idx)
  k_all <- length(ul_top$elem_unit)
  k_sub <- length(ul_sub$elem_unit)
  k_h <- k_all - k_sub
  if (k_h <= 0 || !identical(ul_top$elem_name[k_h + seq_len(k_sub)], ul_sub$elem_name)) return(NULL)
  # 子單位（學生）→ 學校；子單位裡的元素要在同一個學校
  sub_top <- vapply(seq_len(ul_sub$n_unit), \(i) {
    tops <- unique(ul_top$elem_unit[k_h + which(ul_sub$elem_unit == i)])
    if (length(tops) == 1) tops else NA_integer_
  }, integer(1))
  if (anyNA(sub_top)) return(NULL)
  list(latent = latent, ul_top = ul_top, ul_sub = ul_sub, k_h = k_h, k_sub = k_sub, sub_top = sub_top)
}

# 是否改用巢狀求積：單位的潛在維度大到乘積格點超過 max_points，而模式有巢狀結構
use_nested <- function(model, q, max_points) {
  ns <- nested_structure(model)
  if (is.null(ns)) return(NULL)
  dims <- tabulate(ns$ul_top$elem_unit, ns$ul_top$n_unit)
  if (q^max(dims) <= max_points) return(NULL)
  ns
}

# 巢狀格點：在外層參數 par 下取聯合 Laplace 的眾數與 Hessian，放好每個 (u 節點 t, θ 節點 r) 的潛在值
# lap：已建好的 Laplace 物件（jaba_latent() 在很多外層節點重用）
nested_grid <- function(model, par, q, ns, max_points = 2000, lap = NULL) {
  obj <- model$obj
  latent <- ns$latent
  if (ns$k_h + ns$k_sub != sum(lengths(eng_par_list(obj, par)[latent]))) {
    stop("jaba.rtmb: latent variables with `map` are not supported by nested quadrature", call. = FALSE)
  }
  if (is.null(lap)) lap <- unit_laplace(model, par)
  lap$fn(par)
  last <- eng_last_par(lap)
  nm <- names(last)
  # 眾數與 Hessian 照 latent 的順序（random 在前）排，不依 TMB 參數向量的順序
  pos <- unlist(lapply(latent, \(v) which(nm == v)))
  mode <- as.vector(last[pos])
  perm <- match(pos, eng_random_index(lap))
  hess <- eng_inner_hessian(lap, last)[perm, perm]
  ul_top <- ns$ul_top
  ul_sub <- ns$ul_sub
  n_top <- ul_top$n_unit
  n_sub <- ul_sub$n_unit
  k_h <- ns$k_h
  k_all <- k_h + ns$k_sub
  h_elem <- split(seq_len(k_h), factor(ul_top$elem_unit[seq_len(k_h)], levels = seq_len(n_top)))
  s_elem <- split(k_h + seq_len(ns$k_sub), factor(ul_sub$elem_unit, levels = seq_len(n_sub)))
  subs_of <- split(seq_len(n_sub), factor(ns$sub_top, levels = seq_len(n_top)))
  d_h <- lengths(h_elem)
  d_s <- lengths(s_elem)
  if (q^max(d_h) > max_points || q^max(d_s) > max_points) {
    stop(sprintf(paste0("jaba.rtmb: nested quadrature: a unit has %d upper-level and %d lower-level latent dimensions, ",
      "so a grid would have more than %d points"), max(d_h), max(d_s), max_points), call. = FALSE)
  }
  gh <- gh_rule(q)
  grid_of <- function(d) {
    if (d == 0) return(list(x = matrix(0, 1, 0), lc = 0, ref = 1L))
    x <- as.matrix(expand.grid(rep(list(gh$nodes), d)))
    lw <- rowSums(matrix(log(gh$weights)[as.matrix(expand.grid(rep(list(seq_len(q)), d)))], ncol = d))
    list(x = x, lc = lw - rowSums(stats::dnorm(x, log = TRUE)), ref = which.max(lw))
  }
  n_t <- q^max(d_h)
  n_r <- q^max(d_s)
  # 每個 (t, r) 一欄：所有潛在元素的值。沒用到的節點（維度較低的單位）權重 -Inf、值放在眾數
  u_arr <- array(mode, c(k_all, n_t, n_r))
  lc_top <- matrix(-Inf, n_top, n_t)
  lc_sub <- matrix(-Inf, n_sub, n_r)
  log_det_top <- numeric(n_top)
  log_det_sub <- numeric(n_sub)
  ref_sub <- integer(n_sub)
  n_fallback <- 0
  for (s in seq_len(n_top)) {
    eh <- h_elem[[s]]
    gt <- grid_of(length(eh))
    lc_top[s, seq_len(nrow(gt$x))] <- gt$lc
    subs <- subs_of[[s]]
    # u 的邊際精確度：P_h = H_hh − Σ_i H_hi H_ii⁻¹ H_ih
    p_h <- as.matrix(hess[eh, eh, drop = FALSE])
    cond <- list()
    for (i in subs) {
      ei <- s_elem[[i]]
      h_ii <- as.matrix(hess[ei, ei, drop = FALSE])
      h_ih <- as.matrix(hess[ei, eh, drop = FALSE])
      uc <- unit_chol(h_ii)
      n_fallback <- n_fallback + uc$fallback
      shift <- if (length(eh) > 0) -solve(h_ii, h_ih) else matrix(0, length(ei), 0)
      if (length(eh) > 0) p_h <- p_h - crossprod(h_ih, solve(h_ii, h_ih))
      cond[[as.character(i)]] <- list(l = uc$l, shift = shift)
    }
    lh <- if (length(eh) > 0) {
      uc <- unit_chol(p_h)
      n_fallback <- n_fallback + uc$fallback
      uc$l
    } else {
      matrix(0, 0, 0)
    }
    log_det_top[s] <- if (length(eh) > 0) sum(log(diag(lh))) else 0
    # u 的節點偏移 L_h x_t（d_h × 點數）
    dev_h <- if (length(eh) > 0) lh %*% t(gt$x) else matrix(0, 0, nrow(gt$x))
    for (t in seq_len(nrow(gt$x))) u_arr[eh, t, ] <- mode[eh] + dev_h[, t]
    for (i in subs) {
      ei <- s_elem[[i]]
      gs <- grid_of(length(ei))
      cd <- cond[[as.character(i)]]
      lc_sub[i, seq_len(nrow(gs$x))] <- gs$lc
      ref_sub[i] <- gs$ref
      log_det_sub[i] <- sum(log(diag(cd$l)))
      dev_s <- cd$l %*% t(gs$x)
      for (t in seq_len(nrow(gt$x))) {
        centre <- mode[ei] + if (length(eh) > 0) as.vector(cd$shift %*% dev_h[, t]) else 0
        u_arr[ei, t, seq_len(nrow(gs$x))] <- centre + dev_s
      }
    }
  }
  # 學生不在任何學校（沒有上層元素）的子單位：照上面 length(eh) == 0 的分支處理
  build_pars <- casewise_par_builder(list(model = model, par = par), latent)
  # 每個學校的「非學生」部分（u 的先驗、學校層的資料）＝學校的總和 − 學生的總和，在同一組潛在值上算
  list(ns = ns, n_top = n_top, n_sub = n_sub, n_t = n_t, n_r = n_r, u_arr = u_arr, lc_top = lc_top,
    lc_sub = lc_sub, log_det_top = log_det_top, log_det_sub = log_det_sub, sub_top = ns$sub_top,
    f_top = model$make_unit_f(ul_top$unit_gid, n_top), f_sub = model$make_unit_f(ul_sub$unit_gid, n_sub),
    build_pars = build_pars, n_fallback = n_fallback, q = q)
}

# 逐學校的對數概似（長度 n_top + 1，最後一個是不屬於任何學校的部分）。
#   node(t, r)：學校節點 t、學生節點 r 上的逐學生 log p(y_i, θ_i | u)（長度 n_sub + 1）；
#   top(t)：同一組潛在值（r = 1）上的逐學校總和（長度 n_top + 1）。
# 學校的「非學生」部分（u 的先驗、學校層的資料）＝學校總和 − 學生總和，兩者在同一組潛在值上算，所以是精確的。
# consts：log-sum-exp 的參考常數。NULL 時（數值版）在這裡算出來並回傳；AD 版用同一組常數，避免 exp 溢位
nested_ll <- function(g, node, top, consts = NULL) {
  n_top <- g$n_top
  n_sub <- g$n_sub
  inc_sub <- is.finite(g$lc_sub)
  lc_sub0 <- ifelse(inc_sub, g$lc_sub, 0)
  inc_top <- is.finite(g$lc_top)
  lc_top0 <- ifelse(inc_top, g$lc_top, 0)
  numeric_pass <- is.null(consts)
  if (numeric_pass) consts <- list(c_sub = matrix(0, n_sub, g$n_t), c_top = numeric(n_top))
  sub_idx <- split(seq_len(n_sub), factor(g$sub_top, levels = seq_len(n_top)))
  a_top <- vector("list", g$n_t)
  other <- 0
  for (t in seq_len(g$n_t)) {
    fs <- lapply(seq_len(g$n_r), \(r) node(t, r)[seq_len(n_sub)])
    if (numeric_pass) {
      lv <- matrix(unlist(fs), n_sub)
      a <- ifelse(inc_sub, lc_sub0 + lv, -Inf)
      consts$c_sub[, t] <- apply(a, 1, max)
    }
    acc <- 0
    for (r in seq_len(g$n_r)) acc <- acc + inc_sub[, r] * exp(lc_sub0[, r] + fs[[r]] - consts$c_sub[, t])
    l_sub <- g$log_det_sub + consts$c_sub[, t] + log(acc)
    ft <- top(t)
    rest <- do.call(c, lapply(seq_len(n_top), \(s) {
      ix <- sub_idx[[s]]
      if (length(ix) == 0) return(ft[s])
      ft[s] - sum(fs[[1]][ix]) + sum(l_sub[ix])
    }))
    a_top[[t]] <- rest
    if (t == 1) other <- ft[n_top + 1]
  }
  if (numeric_pass) {
    av <- matrix(unlist(a_top), n_top)
    a <- ifelse(inc_top, lc_top0 + av, -Inf)
    consts$c_top <- apply(a, 1, max)
  }
  acc <- 0
  for (t in seq_len(g$n_t)) acc <- acc + inc_top[, t] * exp(lc_top0[, t] + a_top[[t]] - consts$c_top)
  ll <- g$log_det_top + consts$c_top + log(acc)
  list(ll = c(ll, other), consts = consts)
}

# 巢狀格點上被積函數值的讀取函數：vals 是 nested_raw() 的輸出（每個學校節點一塊：每個學生節點的逐學生值，
# 再接逐學校總和）
nested_readers <- function(g, vals) {
  n_sub <- g$n_sub
  n_top <- g$n_top
  block <- g$n_r * (n_sub + 1) + n_top + 1
  list(node = function(t, r) vals[(t - 1) * block + (r - 1) * (n_sub + 1) + seq_len(n_sub + 1)],
    top = function(t) vals[(t - 1) * block + g$n_r * (n_sub + 1) + seq_len(n_top + 1)])
}

# 被積函數值（外層參數 th、格點上的潛在值 u_arr）
nested_raw <- function(g, th, u_arr = g$u_arr) {
  out <- lapply(seq_len(g$n_t), \(t) {
    fs <- lapply(seq_len(g$n_r), \(r) g$f_sub(g$build_pars(th, u_arr[, t, r])))
    c(do.call(c, fs), g$f_top(g$build_pars(th, u_arr[, t, 1])))
  })
  do.call(c, out)
}

# 巢狀求積下每個潛在元素的後驗平均與二階動差（同 nested_ll() 的遞迴）：
#   學校節點 t 的權重 π_st ∝ c_t exp(a_st)（a_st 同 nested_ll() 的 rest）；
#   給定 t，學生節點 r 的權重 ρ_ir|t ∝ c_r p(y_i, θ_ir | u_t)。
#   E[u] = Σ_t π_t u_t；E[θ_i] = Σ_t π_t Σ_r ρ_r|t θ_irt（二階動差同理，全變異公式）
# node、top 可以是數值或 AD（consts 用數值版 nested_ll() 的參考常數），所以 Kass–Steffey 的 δ 可以由 AD 取得
nested_moments <- function(g, node, top, consts) {
  ns <- g$ns
  n_top <- g$n_top
  n_sub <- g$n_sub
  k_h <- ns$k_h
  k_sub <- ns$k_sub
  sub_of_elem <- ns$ul_sub$elem_unit
  top_of_sub_elem <- g$sub_top[sub_of_elem]
  top_of_top_elem <- ns$ul_top$elem_unit[seq_len(k_h)]
  inc_sub <- is.finite(g$lc_sub)
  lc_sub0 <- ifelse(inc_sub, g$lc_sub, 0)
  inc_top <- is.finite(g$lc_top)
  lc_top0 <- ifelse(inc_top, g$lc_top, 0)
  sub_idx <- split(seq_len(n_sub), factor(g$sub_top, levels = seq_len(n_top)))
  w_sum <- 0
  m1_top <- 0
  m2_top <- 0
  m1_sub <- 0
  m2_sub <- 0
  for (t in seq_len(g$n_t)) {
    fs <- lapply(seq_len(g$n_r), \(r) node(t, r)[seq_len(n_sub)])
    acc <- 0
    s1 <- 0
    s2 <- 0
    for (r in seq_len(g$n_r)) {
      w_r <- inc_sub[, r] * exp(lc_sub0[, r] + fs[[r]] - consts$c_sub[, t])
      acc <- acc + w_r
      u_r <- g$u_arr[k_h + seq_len(k_sub), t, r]
      s1 <- s1 + w_r[sub_of_elem] * u_r
      s2 <- s2 + w_r[sub_of_elem] * u_r^2
    }
    l_sub <- g$log_det_sub + consts$c_sub[, t] + log(acc)
    ft <- top(t)
    rest <- do.call(c, lapply(seq_len(n_top), \(s) {
      ix <- sub_idx[[s]]
      if (length(ix) == 0) return(ft[s])
      ft[s] - sum(fs[[1]][ix]) + sum(l_sub[ix])
    }))
    w_t <- inc_top[, t] * exp(lc_top0[, t] + rest - consts$c_top)
    w_sum <- w_sum + w_t
    if (k_h > 0) {
      u_t <- g$u_arr[seq_len(k_h), t, 1]
      m1_top <- m1_top + w_t[top_of_top_elem] * u_t
      m2_top <- m2_top + w_t[top_of_top_elem] * u_t^2
    }
    m1_sub <- m1_sub + w_t[top_of_sub_elem] * s1 / acc[sub_of_elem]
    m2_sub <- m2_sub + w_t[top_of_sub_elem] * s2 / acc[sub_of_elem]
  }
  den_sub <- w_sum[top_of_sub_elem]
  if (k_h > 0) {
    den_top <- w_sum[top_of_top_elem]
    return(list(m1 = c(m1_top / den_top, m1_sub / den_sub), m2 = c(m2_top / den_top, m2_sub / den_sub)))
  }
  list(m1 = m1_sub / den_sub, m2 = m2_sub / den_sub)
}

# 逐學校對數概似的磁帶（輸入外層參數）。先錄一次只輸出被積函數值的磁帶，在 par 求值、算參考常數，
# 再錄 AD 版的 nested_ll
nested_tape <- function(g, par, vector = TRUE) {
  raw <- RTMB::MakeTape(function(th) nested_raw(g, th), par)
  rd <- nested_readers(g, as.numeric(raw(par)))
  num <- nested_ll(g, rd$node, rd$top)
  num$readers <- rd
  if (!vector) return(list(tape = NULL, ll = num$ll, consts = num$consts, readers = rd))
  tp <- RTMB::MakeTape(function(th) {
    node <- function(t, r) g$f_sub(g$build_pars(th, g$u_arr[, t, r]))
    top <- function(t) g$f_top(g$build_pars(th, g$u_arr[, t, 1]))
    nested_ll(g, node, top, num$consts)$ll
  }, par)
  list(tape = tp, ll = num$ll, consts = num$consts, readers = rd)
}

# 加權的負對數擬概似 -Σ_s w_s ℓ_s − (不屬於任何學校的部分)，純量磁帶（jaba_ml(weights = )）
nested_weighted_tape <- function(g, par, w) {
  nt <- nested_tape(g, par, vector = FALSE)
  n_top <- g$n_top
  RTMB::MakeTape(function(th) {
    node <- function(t, r) g$f_sub(g$build_pars(th, g$u_arr[, t, r]))
    top <- function(t) g$f_top(g$build_pars(th, g$u_arr[, t, 1]))
    ll <- nested_ll(g, node, top, nt$consts)$ll
    -(sum(w * ll[seq_len(n_top)]) + ll[n_top + 1])
  }, par)
}

