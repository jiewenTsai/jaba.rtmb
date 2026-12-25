# 黃金值：測試組裡每個 jaba() 建的模式，記下目標函數在兩個點的值，改寫 IR（step 3）前後必須相同。
#   Rscript bench/golden/golden.R record   # 寫 bench/golden/golden.csv
#   Rscript bench/golden/golden.R check    # 和 golden.csv 比，印出不一致的模式
#   也可用環境變數 GOLDEN_MODE=record|check 指定；GOLDEN_CORES=4 平行跑（fork，Windows 上單核）
# 從套件根目錄執行。鍵是「測試檔 / 測試名稱 / 這個測試裡第幾次呼叫 jaba()」，不用模式內容的雜湊：
# step 3 會改 DSL 物件與參數名稱，內容雜湊會跟著變。兩個點：起始值，和逐元素的 1.01 * par + 0.01
# （和參數的順序無關，step 3 可能改順序）。也記參數個數
mode <- c(commandArgs(trailingOnly = TRUE), Sys.getenv("GOLDEN_MODE", NA))[1]
if (is.na(mode) || !mode %in% c("record", "check")) stop("usage: Rscript bench/golden/golden.R record|check")
Sys.setenv(OPENBLAS_NUM_THREADS = "1", NOT_CRAN = "true")
suppressMessages(pkgload::load_all(".", quiet = TRUE))
golden_file <- "bench/golden/golden.csv"

gold <- new.env()
gold$file <- NA_character_
gold$test <- NA_character_
gold$idx <- 0L
gold$rows <- list()

# 記下目前的測試檔與測試名稱
GoldenReporter <- R6::R6Class("GoldenReporter", inherit = testthat::Reporter, public = list(
  start_file = function(filename) {
    gold$file <- basename(filename)
  },
  start_test = function(context, test) {
    gold$test <- test
    gold$idx <- 0L
    # 有些測試沒設種子就抽資料：每個測試開頭固定種子，結果才不受前面測試（及新增的測試）影響
    set.seed(20261205)
  }
))

# jaba_build_code() 包一層（jaba() 和內部的重建都經過它）：照常建模，再在兩個點求目標函數。建模失敗（測試預期的錯誤）照常丟出
orig_jaba <- get("jaba_build_code", envir = asNamespace("jaba.rtmb"))
probe <- function(obj) {
  p0 <- obj$par
  f0 <- tryCatch(as.numeric(obj$fn(p0)), error = function(e) NA_real_)
  f1 <- tryCatch(as.numeric(obj$fn(1.01 * p0 + 0.01)), error = function(e) NA_real_)
  invisible(obj$fn(p0))
  c(n_par = length(p0), fn_start = f0, fn_moved = f1)
}
# 逐列對照（R/oracle.R）：產生的聯合目標函數 vs IR 上逐列直譯，兩個點中較大的相對差
oracle_probe <- function(mod) {
  oc <- tryCatch(ir_oracle_check(mod), error = function(e) {
    data.frame(point = NA, gen = NA, oracle = NA, diff = NA, skip = paste("error:", conditionMessage(e)))
  })
  ok <- is.na(oc$skip)
  if (!any(ok)) return(list(rel = NA_real_, skip = oc$skip[1]))
  list(rel = max(abs(oc$diff[ok]) / pmax(1, abs(oc$gen[ok]))), skip = NA_character_)
}
wrapped <- function(...) {
  mod <- orig_jaba(...)
  gold$idx <- gold$idx + 1L
  # jaba(..., method = ) 回傳估計結果，模式在 $model
  obj <- if (!is.null(mod$obj)) mod$obj else mod$model$obj
  pr <- tryCatch(probe(obj), error = function(e) c(n_par = NA, fn_start = NA, fn_moved = NA))
  oc <- if (!is.null(mod$obj)) oracle_probe(mod) else oracle_probe(mod$model)
  gold$rows[[length(gold$rows) + 1]] <- data.frame(file = gold$file, test = gold$test, call = gold$idx,
    n_par = pr[["n_par"]], fn_start = pr[["fn_start"]], fn_moved = pr[["fn_moved"]],
    oracle_rel = oc$rel, oracle_skip = oc$skip)
  mod
}
# load_all() 把匯出的函數複製到搜尋路徑上的 package:jaba.rtmb；測試從那裡呼叫，命名空間裡的內部呼叫從命名空間
set_jaba <- function(f) {
  assignInNamespace("jaba_build_code", f, "jaba.rtmb")
  pkg_env <- as.environment("package:jaba.rtmb")
  unlockBinding("jaba_build_code", pkg_env)
  assign("jaba_build_code", f, envir = pkg_env)
  lockBinding("jaba_build_code", pkg_env)
}
set_jaba(wrapped)
t0 <- proc.time()[["elapsed"]]
rep <- testthat::MultiReporter$new(list(testthat::SilentReporter$new(), GoldenReporter$new()))

# GOLDEN_CORES（預設 4）：測試檔分給幾個 fork 平行跑。每個測試開頭固定種子，所以結果和順序、分組無關
n_cores <- as.integer(Sys.getenv("GOLDEN_CORES", "4"))
test_files <- list.files("tests/testthat", pattern = "^test.*[.][rR]$", full.names = TRUE)
# 大的檔案先跑，分配比較平均
test_files <- test_files[order(file.size(test_files), decreasing = TRUE)]
run_file <- function(path) {
  gold$rows <- list()
  res <- testthat::test_file(path, reporter = rep, stop_on_failure = FALSE, load_package = "none")
  list(rows = gold$rows, res = as.data.frame(res))
}
parts <- if (n_cores > 1 && .Platform$OS.type == "unix") {
  parallel::mclapply(test_files, run_file, mc.cores = n_cores, mc.preschedule = FALSE)
} else {
  lapply(test_files, run_file)
}
failed_fork <- vapply(parts, inherits, logical(1), "try-error")
if (any(failed_fork)) stop("golden: these test files failed to run: ", paste(basename(test_files[failed_fork]), collapse = ", "))
set_jaba(orig_jaba)
cur <- do.call(rbind, unlist(lapply(parts, `[[`, "rows"), recursive = FALSE))
cur <- cur[order(cur$file, cur$test, cur$call), ]
res_df <- do.call(rbind, lapply(parts, `[[`, "res"))
n_fail <- sum(res_df$failed > 0 | res_df$error)
cat(sprintf("tests: %d blocks, %d failed or errored\n", nrow(res_df), n_fail))
if (n_fail > 0) print(res_df[res_df$failed > 0 | res_df$error, c("file", "test")], row.names = FALSE)
cat(sprintf("%d jaba() calls in %d tests, %.0f s\n", nrow(cur), length(unique(paste(cur$file, cur$test))),
  proc.time()[["elapsed"]] - t0))

# 逐列對照的結果（不寫進 golden.csv 的比較，只印出）
n_cmp <- sum(!is.na(cur$oracle_rel))
cat(sprintf("oracle: %d compared, max relative difference %.2g; %d skipped\n", n_cmp,
  if (n_cmp > 0) max(cur$oracle_rel, na.rm = TRUE) else NA, sum(!is.na(cur$oracle_skip))))
print(table(sub(":.*", "", cur$oracle_skip[!is.na(cur$oracle_skip)])))
bad_oracle <- !is.na(cur$oracle_rel) & cur$oracle_rel > 1e-8
if (any(bad_oracle)) print(cur[bad_oracle, c("file", "test", "call", "oracle_rel")], row.names = FALSE)
errs <- grepl("^error", cur$oracle_skip)
if (any(errs)) print(cur[errs, c("file", "test", "call", "oracle_skip")], row.names = FALSE)

if (mode == "record") {
  utils::write.csv(cur[setdiff(names(cur), c("oracle_rel", "oracle_skip"))], golden_file, row.names = FALSE)
  cat("written", golden_file, "\n")
} else {
  ref <- utils::read.csv(golden_file)
  ref$in_ref <- TRUE
  cur$in_now <- TRUE
  m <- merge(ref, cur, by = c("file", "test", "call"), suffixes = c("_ref", "_now"), all = TRUE)
  # NA 對 NA（兩邊都在 probe 失敗，例如 cut 的模式沒有單一目標函數）算相同；只有一邊有這一列算不同
  rel <- function(a, b) ifelse(is.na(a) & is.na(b), 0, abs(a - b) / pmax(1, abs(a)))
  same_n <- function(a, b) (is.na(a) & is.na(b)) | (!is.na(a) & !is.na(b) & a == b)
  m$bad <- is.na(m$in_ref) | is.na(m$in_now) | !same_n(m$n_par_ref, m$n_par_now) |
    rel(m$fn_start_ref, m$fn_start_now) > 1e-8 | rel(m$fn_moved_ref, m$fn_moved_now) > 1e-8
  m$bad[is.na(m$bad)] <- TRUE
  cat(sprintf("compared %d models: %d differ\n", nrow(m), sum(m$bad)))
  if (any(m$bad)) print(m[m$bad, c("file", "test", "call", "n_par_ref", "n_par_now", "fn_start_ref", "fn_start_now",
    "fn_moved_ref", "fn_moved_now")], row.names = FALSE)
}
