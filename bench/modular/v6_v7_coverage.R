# V6–V7（doc3 §5）：兩步 cut() 估計的 SE 與區間
#   V6：堆疊三明治（cut(se = "sandwich")）的 SE 對上估計值的實際抽樣 SD 嗎？含交叉項 R_I 的正負號
#   V7：四種區間（不修正、修正、三明治、PBMI）的覆蓋率；模式設錯時差在哪裡
#
# 跑法（重，給使用者自己跑；共用機器，ncores 不超過 2）：
#   R CMD INSTALL .
#   OPENBLAS_NUM_THREADS=1 Rscript bench/modular/v6_v7_coverage.R
#   環境變數：REPS（預設 500）、NCORES（預設 2）、N_BOOT（PBMI 的抽樣數，預設 0 = 不跑 PBMI）、NS、MIS、OUT_DIR
# 時間（2026-12-06 實測，單執行緒）：一次擬合 n = 200 約 4 秒、n = 500 約 12 秒；PBMI 每個抽樣約等於一次擬合。
#   V6（N_BOOT = 0，REPS = 500）：約 6 × 500 × 8 秒 / 2 核 ≈ 7 小時
#   V7 含 PBMI（建議 REPS = 200、N_BOOT = 50）：約 6 × 200 × 51 × 8 秒 / 2 核 ≈ 3 天；可以先只跑 n = 200
# 結果寫進 bench/modular/v6_v7_coverage[_pbmi].rds 與 .csv（不 commit）
#
# 模式：兩因子 SEM，eta2 = beta * eta1 + e，每個因子三個指標（同 test-l4-cut.R 的 HolzingerSwineford1939 例）。
# 量測部分 cut()，beta 在第二步估。
# 條件：
#   n         200、500
#   mis       none：模式正確
#             heavy：指標殘差是 t(5)（尺度調成 SD 0.6），資訊等式不成立；三明治與 PBMI 應比修正 SE 準
#             crossload：指標 4（屬 eta2）也載在 eta1 上（0.4），量測部分沒寫這一條。兩步估計的目標是
#             偽真值（pseudo-true），所以覆蓋率以估計值在所有重複的平均數為中心另算一欄（cover_mean）
# 評估：beta 的平均估計、實際 SD、各方法平均 SE / 實際 SD、95% 覆蓋率（以真值 0.4，以及以估計平均為中心）
# 注意：第一步 eta2 ~ N(0, 1)，但 eta2 的真實邊際變異是 1 + 0.4^2，所以第二步的 beta 落在第一步的尺度上，
# 目標值是 0.4 / sqrt(1.16) = 0.371，不是 0.4（doc3 §5）。cut() 在第二步自動放開 eta2 的位置與尺度

library(SimDesign)

# NS：要跑的 n（逗號分隔），例如 NS=200 只跑 n = 200
# MIS：要跑的誤設條件（逗號分隔）
design <- createDesign(n = as.numeric(strsplit(Sys.getenv("NS", "200,500"), ",")[[1]]),
  mis = strsplit(Sys.getenv("MIS", "none,heavy,crossload"), ",")[[1]])

fixed <- list(beta = 0.4, lambda = c(1, 0.8, 0.7, 1, 0.8, 0.7), sigma = 0.6, cross = 0.4,
  n_boot = as.numeric(Sys.getenv("N_BOOT", "0")))
# OUT_DIR：結果與 SimDesign 暫存檔的資料夾；同時跑兩個設定時各給一個，暫存檔才不會互相覆蓋
out_dir <- normalizePath(Sys.getenv("OUT_DIR", "bench/modular"), mustWork = TRUE)
setwd(out_dir)
out_name <- if (fixed$n_boot > 0) "v6_v7_coverage_pbmi" else "v6_v7_coverage"

Generate <- function(condition, fixed_objects) {
  n <- condition$n
  eta1 <- rnorm(n)
  eta2 <- fixed_objects$beta * eta1 + rnorm(n)
  load1 <- c(fixed_objects$lambda[1:3], 0, 0, 0)
  load2 <- c(0, 0, 0, fixed_objects$lambda[4:6])
  if (condition$mis == "crossload") {
    load1[4] <- fixed_objects$cross
  }
  mu <- outer(eta1, load1) + outer(eta2, load2)
  err <- if (condition$mis == "heavy") {
    # t(5) 的 SD 是 sqrt(5 / 3)
    matrix(rt(n * 6, df = 5), n) * fixed_objects$sigma / sqrt(5 / 3)
  } else {
    matrix(rnorm(n * 6, 0, fixed_objects$sigma), n)
  }
  y_wide <- mu + err
  list(y = as.vector(y_wide), person = rep(seq_len(n), 6), ind = rep(1:6, each = n),
    f1 = c(1, 1, 1, 0, 0, 0), f2 = c(0, 0, 0, 1, 1, 1), n = n, n_ind = 6)
}

Analyse <- function(condition, dat, fixed_objects) {
  # 已安裝的 jaba（0.6.1）還沒匯出 jaba_model()，所以用 :::
  m <- jaba.rtmb:::jaba_model({
    nu ~ normal(0, 10, dim = n_ind) |> cut(se = "sandwich")
    lambda ~ normal(0, 10, dim = n_ind) |> cut()
    sigma ~ half_normal(10, dim = n_ind) |> cut()
    beta ~ normal(0, 10)
    eta1 ~ normal(0, 1, dim = n) |> laplace()
    eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
    y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind])
  })
  fit <- suppressMessages(jaba.rtmb::jaba(m, data = dat, method = "ml"))
  est <- fit$par[["beta"]]
  se_of <- function(v) sqrt(diag(v))[["beta"]]
  out <- c(est = est, se_naive = se_of(fit$modular$cov_naive), se_corrected = se_of(fit$modular$cov_corrected),
    se_sandwich = se_of(vcov(fit)))
  # SimDesign 把含 NA 的結果當成失敗而重抽，所以不跑 PBMI 時不放 pb_ 欄位
  if (fixed_objects$n_boot > 0) {
    pb <- jaba.rtmb::jaba_pbmi(fit, n_boot = fixed_objects$n_boot, seed = sample.int(1e6, 1))
    row <- pb$summary[pb$summary$par == "beta", ]
    out <- c(out, pb_sd = row$boot_sd, pb_lower = row$lower, pb_upper = row$upper)
  }
  out
}

Summarise <- function(condition, results, fixed_objects) {
  r <- as.data.frame(results)
  truth <- fixed_objects$beta
  centre <- mean(r$est)
  emp_sd <- sd(r$est)
  z <- qnorm(0.975)
  cover <- function(se, at) mean(abs(r$est - at) <= z * se)
  out <- c(mean_est = centre, bias = centre - truth, emp_sd = emp_sd,
    ratio_naive = mean(r$se_naive) / emp_sd, ratio_corrected = mean(r$se_corrected) / emp_sd,
    ratio_sandwich = mean(r$se_sandwich) / emp_sd,
    cover_naive = cover(r$se_naive, truth), cover_corrected = cover(r$se_corrected, truth),
    cover_sandwich = cover(r$se_sandwich, truth),
    cover_mean_naive = cover(r$se_naive, centre), cover_mean_corrected = cover(r$se_corrected, centre),
    cover_mean_sandwich = cover(r$se_sandwich, centre))
  if ("pb_sd" %in% names(r)) {
    out <- c(out, ratio_pbmi = mean(r$pb_sd, na.rm = TRUE) / emp_sd,
      cover_pbmi = mean(r$pb_lower <= truth & truth <= r$pb_upper, na.rm = TRUE),
      cover_mean_pbmi = mean(r$pb_lower <= centre & centre <= r$pb_upper, na.rm = TRUE))
  }
  out
}

res <- runSimulation(design, replications = as.numeric(Sys.getenv("REPS", "500")), generate = Generate,
  analyse = Analyse, summarise = Summarise, fixed_objects = fixed, packages = "jaba",
  parallel = as.numeric(Sys.getenv("NCORES", "2")) > 1, ncores = as.numeric(Sys.getenv("NCORES", "2")),
  seed = 20261206 + seq_len(nrow(design)), filename = out_name, save = TRUE)
utils::write.csv(as.data.frame(res), paste0(out_name, ".csv"), row.names = FALSE)
print(res)
