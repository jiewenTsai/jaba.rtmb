# TMB／RTMB 物件內部的存取，全部收在這裡（doc2 §1.1，E3）。其他檔案不直接碰 obj$env：
# TMB 升版改了內部欄位時，只要改這一檔，test-l1-engine-tmb.R 的守門測試會最先壞。
# 每個函數註明依賴的是有記載的介面，還是 TMB 的實作細節。

# 參數清單（各參數原來的形狀；map 掉的元素補回起始值）。有記載：obj$env$parList
eng_par_list <- function(obj, par = NULL, full = NULL) {
  if (is.null(par)) return(obj$env$parList())
  if (is.null(full)) obj$env$parList(par) else obj$env$parList(par, full)
}

# 隨機效果在完整參數向量裡的位置（沒有時是 integer(0)）。有記載：obj$env$random
eng_random_index <- function(obj) obj$env$random %||% integer(0)

# 參數的 map（因子清單）。有記載：obj$env$map
eng_map <- function(obj) obj$env$map

# 完整參數向量（外層與隨機效果）的起始值。有記載：obj$env$par
eng_full_par <- function(obj) obj$env$par

# MakeADFun 收到的參數清單（原來的形狀、map 之前）。有記載：obj$env$parameters
eng_parameters <- function(obj) obj$env$parameters

# 最近一次 fn() 的完整參數向量（隨機效果在內層眾數）。實作細節：obj$env$last.par
eng_last_par <- function(obj) obj$env$last.par

# 內層眾數：先算一次 fn(psi)，再讀 last.par 的隨機效果
eng_inner_mode <- function(obj, psi) {
  obj$fn(psi)
  lp <- obj$env$last.par
  lp[eng_random_index(obj)]
}

# 內層 Hessian（隨機效果對隨機效果，稀疏）。內部：obj$env$spHess。
# 回傳的矩陣帶著 TMB 快取的因式分解（@factors，可能屬於別的值），要解方程式前先清掉（見 recentre.R）
eng_inner_hessian <- function(obj, full) obj$env$spHess(full, random = TRUE)

# 用 TMB 的壓縮 Hessian 磁帶建目標函數：build() 要建好 obj 並算一次 fn（TMB 在第一次內層 Newton 才錄
# Hessian 的磁帶，設定要在那時有效）。之後還原設定：之後的計算照常，不受壓縮的影響。
# 稠密的 Laplace 區塊（每個單位都連到全部的 random 元素，例如題目參數放 Laplace）用：TMB 的稀疏 Hessian
# 磁帶對每個非零元素各錄一段計算圖，稠密時隨元素數的平方長大。2026-12-06 實測（TPPCM 1000 人 30 題、
# 90 個 Laplace 元素）：7.9 GB → 0.88 GB，配適時間相同（45 秒）；設定一直開著時，之後每次計算都慢好幾倍
eng_with_hess_compress <- function(build) {
  old <- TMB::config(DLL = "RTMB")$tmbad.sparse_hessian_compress
  invisible(TMB::config(tmbad.sparse_hessian_compress = 1, DLL = "RTMB"))
  on.exit(invisible(TMB::config(tmbad.sparse_hessian_compress = old, DLL = "RTMB")), add = TRUE)
  build()
}

# 積掉求積變數（sr，位置 pos）之後，Laplace 區塊（idx）是否稠密：元素至少 10 個、非零比例超過一半。
# 給定 sr 時 Laplace 元素多半幾乎獨立（TPPCM：只有同一題的三個 b 相連），積掉 sr 後經由共同的單位連起來，
# 所以看 Schur 補數的結構：H_bb 加上 crossprod(H_sb)（兩個元素連到同一個 sr 元素就相連）
eng_dense_block <- function(hess, idx, pos) {
  k <- length(idx)
  if (k < 10) return(FALSE)
  h <- methods::as(hess, "generalMatrix")
  h <- (h + Matrix::t(h)) != 0
  h_bb <- h[idx, idx, drop = FALSE]
  h_sb <- h[pos, idx, drop = FALSE]
  coupled <- (h_bb + Matrix::crossprod(h_sb)) != 0
  Matrix::nnzero(coupled) / k^2 > 0.5
}

# 聯合負對數密度（不積分）在完整參數向量的值（order = 0）或梯度（order = 1）。內部：obj$env$f
eng_joint <- function(obj, full, order = 0) obj$env$f(full, order = order)

# MakeADFun 的 integrate 清單的順序（E65）。TMB 依清單順序，對每個元素各做一次依相依圖的消去：
#   - 巢狀（學生 theta 在學校 u 裡）：上層先列時，消去 u 要把同校所有學生的格點展開，磁帶隨每校人數 n
#     變成 q^n（實測 10 校、q = 11、每校 4 人：650 萬個運算）；下層先列是 n q²（7 千）。
#   - 同一單位的兩個變數（每人的 z1[i]、z2[i]）：順序無關；包成同一組（list(list(...))）反而大 7–9 倍。
# 所以不分組，把元素多的（下層）排前面。grids：以變數名稱命名的 TMB::SR() 清單；sizes：各變數的元素數
eng_sr_integrate <- function(grids, sizes) {
  if (length(grids) == 0) return(NULL)
  ord <- order(-as.numeric(sizes[names(grids)]))
  check_rules(grids[ord])
}

# 進編譯好的程式之前最後一關：TMB 不檢查點數，沒有點的規則會讓整個 R 當掉
check_rules <- function(rules) {
  bad <- vapply(rules, \(r) inherits(r, "SR") && !(length(r$x) > 0 && length(r$w) == length(r$x) && all(is.finite(c(r$x, r$w)))),
    logical(1))
  if (any(bad)) {
    stop("jaba.rtmb: the integration rule", if (!is.null(names(rules))) paste0(" of `", names(rules)[bad][1], "`"),
      " has no usable points; give two or more increasing nodes", call. = FALSE)
  }
  rules
}

# 內層下一次從 u0 開始找眾數，expr 求值完還原。de facto（tmbstan 也這樣改 random.start）
eng_with_inner_start <- function(obj, u0, expr) {
  env <- obj$env
  old_start <- env$random.start
  on.exit(env$random.start <- old_start, add = TRUE)
  env$jaba_u_start <- u0
  env$random.start <- quote(jaba_u_start)
  expr
}

# RTMB 的錄帶情境是否還開著。有記載：RTMB::ADoverload("[<-") 在沒有情境時回傳 base 的 `[<-`
# （不用 RTMB:::ad_context()）。TMB 內層 newton() 第一次用到稀疏 Hessian（spHess，延遲建立）時，
# 建到一半失敗（例如記憶體不夠）會讓 fn() 靜靜地回 NaN，而 RTMB 的錄帶情境停在開著：
# 之後這個 R session 裡一般矩陣的指定都變成 advector，錯誤在別處才冒出來
# （E40；最小例子：RTMB 2.0，3000 維稠密的 Laplace 區塊、ulimit -v 1.5 GB）
tape_left_open <- function() {
  !identical(RTMB::ADoverload("[<-"), get("[<-", envir = baseenv()))
}

# 在 jaba 自己沒有錄帶的地方發現情境開著：停下來，說明原因，不讓後面的計算在錄帶狀態下繼續
stop_if_tape_open <- function(caller) {
  if (!tape_left_open()) return(invisible())
  stop(caller, ": TMB failed while building the sparse Hessian of the Laplace layer (often memory: ",
    "std::bad_alloc), and RTMB's tape was left recording. Every later computation in this R session is ",
    "unreliable: restart R. For a dense Laplace layer (for example random item parameters next to quadrature ",
    "over theta) use control = list(laplace_engine = \"louis\"), or fewer quadrature points.", call. = FALSE)
}

# 內層的起點歸零（從上一次的隨機效果開始找眾數失敗時）。實作細節：last.par、last.par.best
eng_reset_inner <- function(obj) {
  rnd <- eng_random_index(obj)
  if (length(rnd) == 0) return(invisible(FALSE))
  obj$env$last.par.best[rnd] <- 0
  obj$env$last.par[rnd] <- 0
  invisible(TRUE)
}

# fn() 會改寫的狀態（清單照 tmbstan）。在 AGHQ 節點、SIR、MH 軌跡上呼叫 fn() 會改寫 last.par.best 與
# value.best；u 尺度含 Jacobian 的眾數不是 fn 的最小值，所以某個節點的 fn 可能更小。之後沒給 par.fixed 的
# sdreport()，以及內層的起點（random.start 預設讀 last.par.best），都會用到那個節點
eng_state_fields <- c("last.par.best", "random.start", "value.best", "last.par", "inner.control", "tracemgc")

eng_state_save <- function(obj) {
  env <- obj$env
  have <- eng_state_fields[vapply(eng_state_fields, exists, logical(1), envir = env, inherits = FALSE)]
  mget(have, envir = env)
}

eng_state_restore <- function(obj, state) {
  for (nm in names(state)) assign(nm, state[[nm]], envir = obj$env)
  invisible(NULL)
}

# 把 x 設成 obj 的「最佳點」：在 x 算一次 fn()，last.par.best 與 value.best 改成這一點。
# 外層眾數在 u 尺度（含 Jacobian），不是 fn 的最小值；找眾數的過程中 last.par.best 可能停在別處
# （實測 GLMM：σ = 0 的邊界）。設好之後，沒給 par.fixed 的 sdreport() 與內層起點都用眾數
eng_set_best <- function(obj, x) {
  v <- obj$fn(x)
  obj$env$last.par.best <- obj$env$last.par
  obj$env$value.best <- v
  invisible(v)
}

# expr 求值完，把 obj 的狀態還原成求值前的樣子（出錯也還原）
eng_with_state <- function(obj, expr) {
  state <- eng_state_save(obj)
  on.exit(eng_state_restore(obj, state), add = TRUE)
  expr
}
