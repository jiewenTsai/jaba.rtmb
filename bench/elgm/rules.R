# 階段 4（doc2 E5＋E55）：外層格點預設值的依據。比較乘積格點的 k、稀疏格點的一維規則（GHe 對 nHe）與 level。
# 參考值同 grids.R：eight schools 用乘積 k = 15 的 SD（平均用暴力積分），GLMM 用乘積 k = 5，2PL 用重要性抽樣。
# 從套件根目錄執行：BENCH_CORES=1 Rscript bench/elgm/rules.R（輸出 bench/elgm/rules_<CASES>.csv）
# CASES 環境變數可只跑部分例子，例如 CASES=eight,glmm
src <- readLines("bench/elgm/grids.R")
eval(parse(text = src[1:(grep("^run_case\\(bench_eight", src) - 1)]))

# grids.R 的 run_case() 每個格點各跑一次 jaba_elgm()；這裡另外讓每個格點可以指定稀疏格點的一維規則
run_rules <- function(cs, ref_grid, grids) {
  rows <<- list()
  run_ref <- function() {
    if (identical(ref_grid$grid, "is")) {
      f1 <- suppressMessages(jaba_elgm(cs$model, k = 1))
      t0 <- tic()
      isr <- is_reference(f1)
      add(cs$name, sprintf("IS (reference; ESS %.0f, SE of log p(y) %.4f)", isr$ess, isr$se), 10000, tic() - t0,
        isr$log_ml, list(mean = isr$mean, sd = isr$sd), isr$mean, isr$sd)
      list(mean = isr$mean, sd = isr$sd)
    } else {
      ref_fit <- suppressMessages(jaba_elgm(cs$model, grid = ref_grid$grid, k = ref_grid$k, cores = bench_cores))
      ref_mom <- list(mean = ref_fit$summary$mean, sd = ref_fit$summary$sd)
      ref_mean <- if (is.null(cs$ref)) ref_mom$mean else cs$ref
      add(cs$name, sprintf("%s %d (reference)", ref_grid$grid, ref_grid$k), ref_fit$checks$n_nodes, ref_fit$sec,
        ref_fit$log_ml, ref_mom, ref_mean, ref_mom$sd)
      list(mean = ref_mean, sd = ref_mom$sd)
    }
  }
  ref <- run_ref()
  for (g in grids) {
    old <- options(jaba.rtmb.sparse_rule = g$rule %||% "nHe")
    f <- tryCatch(suppressMessages(jaba_elgm(cs$model, grid = g$grid, k = g$k, cores = bench_cores)),
      error = function(e) e)
    options(old)
    lab <- if (g$grid == "sparse") sprintf("sparse %s %d", g$rule, g$k) else sprintf("product %d", g$k)
    if (inherits(f, "error")) {
      message(cs$name, " ", lab, ": ", conditionMessage(f))
      next
    }
    add(cs$name, lab, f$checks$n_nodes, f$sec, f$log_ml, list(mean = f$summary$mean, sd = f$summary$sd),
      ref$mean, ref$sd)
  }
  do.call(rbind, rows)
}

cases <- strsplit(Sys.getenv("CASES", "eight,glmm,2pl"), ",")[[1]]
out <- list()
if ("eight" %in% cases) {
  out$eight <- run_rules(bench_eight(), list(grid = "product", k = 15), list(
    list(grid = "product", k = 3), list(grid = "product", k = 5), list(grid = "product", k = 7),
    list(grid = "sparse", rule = "GHe", k = 3), list(grid = "sparse", rule = "nHe", k = 4)))
}
if ("glmm" %in% cases) {
  out$glmm <- run_rules(bench_glmm(), list(grid = "product", k = 5), list(
    list(grid = "product", k = 3),
    list(grid = "sparse", rule = "GHe", k = 3), list(grid = "sparse", rule = "GHe", k = 4),
    list(grid = "sparse", rule = "nHe", k = 3), list(grid = "sparse", rule = "nHe", k = 4),
    list(grid = "sparse", rule = "nHe", k = 5)))
}
if ("2pl" %in% cases) {
  out$twopl <- run_rules(bench_2pl(), list(grid = "is"), list(
    list(grid = "sparse", rule = "GHe", k = 3), list(grid = "sparse", rule = "nHe", k = 3),
    list(grid = "sparse", rule = "nHe", k = 4)))
}
res <- do.call(rbind, out)
utils::write.csv(res, sprintf("bench/elgm/rules_%s.csv", paste(cases, collapse = "_")), row.names = FALSE)
print(res, digits = 4, row.names = FALSE)
