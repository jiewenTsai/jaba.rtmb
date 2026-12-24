# MCMC 的 Monte Carlo 誤差：分箱到平台（E22；讀書筆記 doc1 §6.3(3)，Hanada & Matsuura 2022 §4.3.3）。
# 一條鏈的 N 個樣本分成 n 組、每組 w 個，組平均的標準誤
#   Δ_w = sqrt( Σ_l (組平均_l − 總平均)² / (n (n − 1)) )
# 隨 w 變大，到自相關長度之後停住，平台值就是 MCSE。加倍時 Δ²_{2w} − Δ²_w ≈ (2 / n²) Σ_l a_l b_l，
# a_l、b_l 是相鄰兩組的偏差：相鄰組還相關時為正，不相關時為 0（書上式 4.10–4.12）。
# 統計文獻叫 batch means；對平均數它和刪一組 jackknife 代數上相同（G 筆記）。
# 2 τ_int ≈ (Δ_平台 / Δ_1)²，ESS ≈ s² / Δ_平台²。iid 時 τ_int = 1/2；AR(1) 是 (1 + ρ) / (2 (1 − ρ))。
#
# 平台的判準：連續兩次加倍，Δ 的變化都小於 5% 或小於該次的抽樣雜訊兩倍（取大者）。
# doc2 原本只寫 5%，但 Δ_w 本身的相對雜訊約 1 / sqrt(2 (n − 1))，組數 20 時是 16%：
# 固定 5% 幾乎永遠過不了，雜訊項讓判準在組數少時也有意義。
# 掃不到平台時（plateau = FALSE）Δ 還在升。w 遠大於自相關長度時 Δ²_w ≈ Δ²_∞ (1 − c / w)，所以用最後兩點外插：
# Δ²_∞ ≈ 2 Δ²_w − Δ²_{w/2}（Vats & Flegal, 2022, lugsail 的形式）。
# 鏈夠不夠長另外看 short = 2 τ_int / w_最大：組長要比自相關長度大得多，外插才對。AR(1) 模擬（4 條鏈，
# 每條 1000 到 10000 個）：short < 0.4 時 MCSE 平均是真值的 0.94 倍以上，每條鏈的有效樣本少於約 60 時幾乎都超過 0.4。
# 沒到平台不代表不能用：τ_int = 4.5、每條 1000 個時 89% 掃不到平台，MCSE 卻只小 3%。警告只看 short。

# 一條鏈、一個參數：回傳 list(mcse, w, tau, plateau, short)
binning_one <- function(x, min_batches = 20, rel_tol = 0.05) {
  x <- x[is.finite(x)]
  n_x <- length(x)
  if (n_x < 2 * min_batches || stats::var(x) == 0) {
    return(list(mcse = NA_real_, w = NA_integer_, tau = NA_real_, plateau = FALSE, short = NA_real_))
  }
  ws <- 2^(0:floor(log2(n_x / min_batches)))
  delta <- vapply(ws, \(w) {
    n_b <- floor(n_x / w)
    means <- colMeans(matrix(x[seq_len(n_b * w)], nrow = w))
    sqrt(sum((means - mean(means))^2) / (n_b * (n_b - 1)))
  }, numeric(1))
  n_b <- floor(n_x / ws)
  noise <- 1 / sqrt(2 * (n_b - 1))
  flat <- vapply(seq_along(ws)[-1], \(i) abs(delta[i] / delta[i - 1] - 1) < max(rel_tol, 2 * noise[i]), logical(1))
  pick <- NA_integer_
  for (i in seq_len(length(flat) - 1)) {
    if (flat[i] && flat[i + 1]) {
      pick <- i + 2
      break
    }
  }
  plateau <- !is.na(pick)
  if (!plateau) pick <- length(ws)
  # 平台上取三個 Δ 的最大值（保守）
  m <- if (plateau) max(delta[(pick - 2):pick]) else sqrt(max(delta[pick]^2, 2 * delta[pick]^2 - delta[pick - 1]^2))
  tau <- (m / delta[1])^2 / 2
  list(mcse = m, w = as.integer(ws[pick]), tau = tau, plateau = plateau, short = 2 * tau / ws[length(ws)])
}

# 刪一組 jackknife 的標準誤：非線性的量（分位數、SD）不能直接分箱（doc1 §6.3(3)、G 筆記附錄 D）。
# batch 是每個樣本所屬的組
jackknife_se <- function(x, batch, stat) {
  groups <- unique(batch)
  n_g <- length(groups)
  if (n_g < 2) return(NA_real_)
  th <- vapply(groups, \(g) stat(x[batch != g]), numeric(1))
  sqrt((n_g - 1) / n_g * sum((th - mean(th))^2))
}

# 每個參數的 MCSE 表。多鏈時 MCSE² = Σ_c N_c² Δ_c² / N²（各鏈獨立）；tau 是各鏈的平均；
# SD 與 2.5%、97.5% 分位數用刪一組 jackknife，組長取各鏈平台 w 的最大值，組不跨鏈
mcse_table <- function(draws, chain = NULL) {
  if (is.null(chain)) chain <- rep(1L, nrow(draws))
  by_chain <- split(seq_len(nrow(draws)), chain)
  n_all <- nrow(draws)
  rows <- lapply(seq_len(ncol(draws)), \(j) {
    per <- lapply(by_chain, \(r) binning_one(draws[r, j]))
    n_c <- lengths(by_chain)
    mc <- vapply(per, `[[`, numeric(1), "mcse")
    mcse <- sqrt(sum(n_c^2 * mc^2) / n_all^2)
    # 組長至少是平台的 w（組之間才近似獨立）；組長更大仍然有效，所以每鏈最多 25 組，
    # 否則 w = 1 時要算 N 次分位數
    w <- max(vapply(per, `[[`, integer(1), "w"), ceiling(max(n_c) / 25), na.rm = TRUE)
    batch <- unlist(lapply(seq_along(by_chain), \(c) paste(c, (seq_along(by_chain[[c]]) - 1) %/% w)))
    x <- draws[unlist(by_chain), j]
    # 最後一組不滿 w 時併進前一組會讓組長不等；jackknife 對組長不敏感，照用
    data.frame(mcse = mcse,
      mcse_sd = jackknife_se(x, batch, stats::sd),
      mcse_q025 = jackknife_se(x, batch, \(v) stats::quantile(v, 0.025, names = FALSE)),
      mcse_q975 = jackknife_se(x, batch, \(v) stats::quantile(v, 0.975, names = FALSE)),
      tau = mean(vapply(per, `[[`, numeric(1), "tau")),
      batch = w,
      plateau = all(vapply(per, `[[`, logical(1), "plateau")),
      short = mean(vapply(per, `[[`, numeric(1), "short")))
  })
  out <- do.call(rbind, rows)
  out <- cbind(par = colnames(draws), out)
  rownames(out) <- NULL
  out
}

# 熱化檢查（E23；doc1 §6.3(4) 與 Hanada & Matsuura §4.7）：保留的樣本裡，前 10% 的 log 後驗平均和後 50% 比，
# 用各段的分箱 MCSE 標準化。鏈還在往高機率區走時前段的 lp 系統性偏低，z 是大的負值。
# 回傳 list(z, gap, gap_ref)：gap = lp_mode − mean(lp)。後驗近似常態時 −2 (lp − lp_mode) ~ χ²_d，
# 所以 gap ≈ d / 2、SD sqrt(d / 2)；gap 是負的表示鏈找到比「眾數」更高的點（眾數沒找對）
lp_check <- function(lp, chain = NULL, lp_mode = NA_real_, d = NA_integer_) {
  if (is.null(chain)) chain <- rep(1L, length(lp))
  by_chain <- split(seq_along(lp), chain)
  z <- vapply(by_chain, \(r) {
    n <- length(r)
    head_r <- r[seq_len(max(2, floor(0.1 * n)))]
    tail_r <- r[seq(floor(0.5 * n) + 1, n)]
    # 前 10% 太短，自己分箱常掃不到平台（MCSE 偏小，z 偏大）。在定態下兩段的 τ 相同：
    # 用後段的 τ 換算前段的 MCSE = sqrt(var · 2τ / n)
    bt <- binning_one(lp[tail_r])
    se_tail <- bt$mcse
    se_head <- sqrt(stats::var(lp[head_r]) * 2 * bt$tau / length(head_r))
    if (!is.finite(se_head) || !is.finite(se_tail)) return(NA_real_)
    (mean(lp[head_r]) - mean(lp[tail_r])) / sqrt(se_head^2 + se_tail^2)
  }, numeric(1))
  list(z = unname(z), gap = lp_mode - mean(lp[is.finite(lp)]), gap_ref = d / 2)
}

# jaba_mcmc() 結束時的提醒（E22、E23）：鏈比自相關長度短（MCSE 偏小），或熱化不夠（|z| > 3）
mcmc_warnings <- function(out) {
  mt <- attr(out$summary, "mcse")
  short <- if (is.null(mt)) FALSE else mt$short > 0.4
  if (any(short, na.rm = TRUE)) {
    bad <- which(short)
    n_chain <- if (is.null(out$chain)) nrow(out$draws) else min(table(out$chain))
    warning(sprintf(paste0("jaba_mcmc: the chains are short for their autocorrelation in %s (about %d effective draws ",
      "per chain; at least 100 are advisable), so the MCSE may be too small; run more iterations (iter =)"),
      paste(mt$par[bad], collapse = ", "), round(min(n_chain / (2 * mt$tau[bad])))), call. = FALSE)
  }
  z <- out$lp_check$z
  if (any(abs(z) > 3, na.rm = TRUE)) {
    warning(sprintf(paste0("jaba_mcmc: in chain %s the log posterior of the first 10%% of the kept draws differs ",
      "from the last half by more than 3 Monte Carlo SEs (z = %s): the chain was still moving after warmup; ",
      "use a longer warmup"), paste(which(abs(z) > 3), collapse = ", "),
      paste(sprintf("%.1f", z[abs(z) > 3]), collapse = ", ")), call. = FALSE)
  }
  out
}
