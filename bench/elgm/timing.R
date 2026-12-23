# jaba_elgm() 各階段的時間（2PL，d = 16，6 核，稀疏格點 level 3），宣稱速度前先跑這個。
# 輸出 bench/elgm/timing.csv：階段、呼叫次數、秒數，以及總時間與 log p(y)（改速度時 log p(y) 不應變）。
# 計時的做法：把內部函數換成包一層計時的版本（assignInNamespace），只在這個 R 行程有效
source("bench/elgm/common.R")
cs <- bench_2pl()
stages <- c("adaptive_ml", "adaptive_obj", "recentred_ff", "outer_mode", "grid_normalize", "elgm_checks")
tm <- new.env()
for (nm in stages) {
  local({
    name <- nm
    f <- get(name, envir = asNamespace("jaba.rtmb"))
    assignInNamespace(name, function(...) {
      t0 <- tic()
      on.exit(tm[[name]] <- c(tm[[name]], tic() - t0))
      f(...)
    }, "jaba")
  })
}
t0 <- tic()
fit <- suppressMessages(jaba_elgm(cs$model, cores = bench_cores))
total <- tic() - t0
out <- data.frame(stage = stages, calls = vapply(stages, \(s) length(tm[[s]]), integer(1)),
  sec = vapply(stages, \(s) round(sum(tm[[s]]), 2), numeric(1)), row.names = NULL)
out <- rbind(out, data.frame(stage = "total", calls = 1L, sec = round(total, 2)))
out$log_ml <- c(rep(NA, length(stages)), fit$log_ml)
out$date <- format(Sys.Date())
out$commit <- tryCatch(system("git rev-parse --short HEAD", intern = TRUE), error = function(e) NA_character_)
utils::write.csv(out, "bench/elgm/timing.csv", row.names = FALSE)
print(out)
