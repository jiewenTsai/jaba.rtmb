# 測試組裡每個 jaba() 建的模式能不能 obj$simulate()：在起始值上試一次，列出不能的原因。
# 從套件根目錄執行：Rscript bench/golden/simulate_coverage.R（寫 bench/golden/simulate_coverage.csv；
# 設了 COV_FILTER 時只印結果、不寫檔）
Sys.setenv(OPENBLAS_NUM_THREADS = "1", NOT_CRAN = "true")
suppressMessages(pkgload::load_all(".", quiet = TRUE))

cov_env <- new.env()
cov_env$file <- NA_character_
cov_env$test <- NA_character_
cov_env$rows <- list()
CovReporter <- R6::R6Class("CovReporter", inherit = testthat::Reporter, public = list(
  start_file = function(filename) cov_env$file <- basename(filename),
  start_test = function(context, test) {
    cov_env$test <- test
    set.seed(20261205)
  }
))
orig_jaba <- get("jaba", envir = asNamespace("jaba.rtmb"))
# 兩個引擎都在起始值上各試一次：rtmb（obj$simulate()，資料沒變也算失敗）與 ir（jaba 自己的順向抽樣）
try_sim <- function(mod) {
  model <- if (!is.null(mod$obj)) mod else mod$model
  obj <- model$laplace_obj %||% model$obj
  fit <- structure(list(model = model, par = model$obj$par), class = "jaba_fit")
  obs_vars <- unique(unlist(lapply(model$ir$decls, \(d) if (d$kind == "lik") d$target)))
  seed <- .Random.seed
  on.exit(assign(".Random.seed", seed, envir = globalenv()))
  blocker <- rtmb_sim_blocker(model)
  rtmb <- if (!is.null(blocker)) paste("refused:", blocker) else tryCatch({
    simulate_rtmb(fit, 1, obs_vars)
    "ok"
  }, error = \(e) conditionMessage(e))
  ir <- tryCatch({
    ir_simulate(fit, 1)
    "ok"
  }, error = \(e) conditionMessage(e))
  cross <- if (rtmb == "ok" && ir == "ok") tryCatch(cross_check(fit, obs_vars), error = \(e) conditionMessage(e)) else ""
  obj$fn(obj$par)
  c(rtmb = rtmb, ir = ir, cross = cross)
}

# 兩個引擎都能抽時，比較它們的抽樣分配（起始值上各抽 n_rep 組）。每個觀測變數：
# - 總平均的 z 值；
# - 總 SD 的比；
# - 逐元素平均的 z^2 的平均（分配相同時約為 1；索引放錯位置、某些元素用錯參數時變大）。
# 只看兩邊都是有限值的元素（設限資料的 Inf、缺失的 NA 不算）。回傳最差的變數
cross_check <- function(fit, obs_vars, n_rep = as.integer(Sys.getenv("COV_REP", "60"))) {
  s_rt <- simulate_rtmb(fit, n_rep, obs_vars)
  s_ir <- ir_simulate(fit, n_rep)
  obs <- fit$model$ir$observed
  worst <- c(z = 0, sd_ratio = 1, el_z2 = 1)
  for (v in obs_vars) {
    keep <- obs[[v]]
    m_rt <- matrix(sapply(s_rt, \(x) as.numeric(x[[v]])[keep]), ncol = n_rep)
    m_ir <- matrix(sapply(s_ir, \(x) as.numeric(x[[v]])[keep]), ncol = n_rep)
    ok <- apply(is.finite(m_rt) & is.finite(m_ir), 1, all)
    if (!any(ok)) next
    m_rt <- m_rt[ok, , drop = FALSE]
    m_ir <- m_ir[ok, , drop = FALSE]
    tot_rt <- colMeans(m_rt)
    tot_ir <- colMeans(m_ir)
    z <- (mean(tot_ir) - mean(tot_rt)) / sqrt(stats::var(tot_ir) / n_rep + stats::var(tot_rt) / n_rep + 1e-12)
    sd_ratio <- (stats::sd(m_ir) + 1e-12) / (stats::sd(m_rt) + 1e-12)
    var_el <- apply(m_ir, 1, stats::var) / n_rep + apply(m_rt, 1, stats::var) / n_rep
    el_z2 <- mean(((rowMeans(m_ir) - rowMeans(m_rt))^2 / var_el)[var_el > 0])
    if (is.nan(el_z2)) el_z2 <- 1
    if (abs(z) > abs(worst[["z"]])) worst[["z"]] <- z
    if (abs(log(sd_ratio)) > abs(log(worst[["sd_ratio"]]))) worst[["sd_ratio"]] <- sd_ratio
    if (el_z2 > worst[["el_z2"]]) worst[["el_z2"]] <- el_z2
  }
  sprintf("z=%.2f sd_ratio=%.3f el_z2=%.2f", worst[["z"]], worst[["sd_ratio"]], worst[["el_z2"]])
}
wrapped <- function(...) {
  mod <- orig_jaba(...)
  reason <- tryCatch(try_sim(mod), error = \(e) rep(paste("probe failed:", conditionMessage(e)), 3))
  dists <- tryCatch({
    model <- if (!is.null(mod$obj)) mod else mod$model
    paste(sort(unique(vapply(Filter(\(d) d$kind == "lik", model$ir$decls), \(d) d$dist, ""))), collapse = " ")
  }, error = \(e) NA_character_)
  cov_env$rows[[length(cov_env$rows) + 1]] <- data.frame(file = cov_env$file, test = cov_env$test,
    lik_dists = dists, rtmb = substr(reason[[1]], 1, 120), ir = substr(reason[[2]], 1, 120),
    cross = substr(reason[[3]], 1, 120))
  mod
}
set_jaba <- function(f) {
  assignInNamespace("jaba", f, "jaba")
  pkg_env <- as.environment("package:jaba.rtmb")
  unlockBinding("jaba", pkg_env)
  assign("jaba", f, envir = pkg_env)
  lockBinding("jaba", pkg_env)
}
set_jaba(wrapped)
rep <- testthat::MultiReporter$new(list(testthat::SilentReporter$new(), CovReporter$new()))
# COV_FILTER：只跑檔名符合的測試檔（正規表示式）；COV_REP：每個引擎抽幾組（預設 60）
cov_filter <- Sys.getenv("COV_FILTER", "")
res <- testthat::test_dir("tests/testthat", reporter = rep, stop_on_failure = FALSE, load_package = "none",
  filter = if (nzchar(cov_filter)) cov_filter else NULL)
set_jaba(orig_jaba)
cur <- do.call(rbind, cov_env$rows)
if (!nzchar(cov_filter)) utils::write.csv(cur, "bench/golden/simulate_coverage.csv", row.names = FALSE)
any_ok <- cur$rtmb == "ok" | cur$ir == "ok"
cat(sprintf("%d models: rtmb %d, ir %d, either %d\n", nrow(cur), sum(cur$rtmb == "ok"), sum(cur$ir == "ok"), sum(any_ok)))
short <- \(x) ifelse(x == "ok", "ok", sub(" \\(.*", "", x))
cat("\nrtmb:\n")
print(sort(table(short(cur$rtmb)), decreasing = TRUE))
cat("\nir:\n")
print(sort(table(short(cur$ir)), decreasing = TRUE))
cat("\nneither engine:\n")
print(cur[!any_ok, c("file", "test", "lik_dists", "ir")], right = FALSE)

# 兩個引擎不一致的模式：|z| > 4、SD 比偏離 1 超過 15%、逐元素 z^2 的平均 > 2
num <- \(key) suppressWarnings(as.numeric(sub(paste0("^.*\\b", key, "=([-0-9.eINFNAinfa]+).*$"), "\\1", cur$cross)))
z <- num("z")
sd_ratio <- num("sd_ratio")
el_z2 <- num("el_z2")
both <- cur$cross != ""
flag <- both & (is.na(z) | abs(z) > 4 | abs(log(sd_ratio)) > log(1.15) | el_z2 > 2)
cat(sprintf("\ncross-check on %d models: %d flagged\n", sum(both), sum(flag, na.rm = TRUE)))
print(cur[which(flag), c("file", "test", "lik_dists", "cross")], right = FALSE)
