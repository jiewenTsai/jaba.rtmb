# V6b（doc3 §5、§6 風險 6）：群集數少時，cut() 的三明治 SE 偏小多少。
# 模式：多層 Rasch（同 test-l4-cut.R），學生巢套在學校，學校截距 u ~ N(gamma * z, tau)，難度 b 在模組 1 cut。
# 三明治的單位是學校（doc3 §4.4），所以有效樣本數是學校數 G。
# 條件：G = 10、20、40（每校 20 人，6 題）
# 評估：gamma 與 tau 的平均估計、實際 SD、naive／修正／三明治／MD（Mancl–DeRouen 修正的三明治）SE 的
#   平均 / 實際 SD、95% 覆蓋率
#   （以真值，以及以估計平均為中心）。gamma 的真值 0.5；第一步只吸收位置與尺度，gamma 不受尺度慣例影響
#   （theta 的 SD 在第一步自由估），所以以真值為中心也有意義
# 從套件根目錄執行。用目前工作樹的 jaba（另外裝在 JABA_LIB），不動已安裝的版本：
#   R CMD INSTALL -l <JABA_LIB> .
#   JABA_LIB=<JABA_LIB> REPS=300 NCORES=3 OUT_DIR=<資料夾> Rscript bench/modular/v6b_few_clusters.R
# 環境變數：REPS（預設 300）、NCORES（預設 3）、GS（逗號分隔，預設 10,20,40）、OUT_DIR、JABA_LIB
lib <- Sys.getenv("JABA_LIB", "")
if (nzchar(lib)) {
  # 平行的 worker 是新開的 R：用 R_LIBS 讓它們也先找 JABA_LIB
  Sys.setenv(R_LIBS = paste(c(lib, Sys.getenv("R_LIBS")), collapse = ":"))
  .libPaths(c(lib, .libPaths()))
}
library(SimDesign)

design <- createDesign(n_school = as.numeric(strsplit(Sys.getenv("GS", "10,20,40"), ",")[[1]]))
fixed <- list(gamma = 0.5, tau = 0.6, sw = 1, per = 20, n_item = 6, lib = lib)
out_dir <- normalizePath(Sys.getenv("OUT_DIR", "bench/modular"), mustWork = TRUE)
setwd(out_dir)

Generate <- function(condition, fixed_objects) {
  n_school <- condition$n_school
  per <- fixed_objects$per
  n_item <- fixed_objects$n_item
  school <- rep(seq_len(n_school), each = per)
  n_person <- length(school)
  z <- rnorm(n_school)
  u0 <- fixed_objects$gamma * z + rnorm(n_school, 0, fixed_objects$tau)
  th <- rnorm(n_person, u0[school], fixed_objects$sw)
  b0 <- seq(-1.5, 1.5, length.out = n_item)
  y_wide <- matrix(rbinom(n_person * n_item, 1, plogis(outer(th, b0, "-"))), n_person)
  list(y = as.vector(y_wide), person = rep(seq_len(n_person), times = n_item),
    item = rep(seq_len(n_item), each = n_person), school = school, z = z, n_person = n_person, n_item = n_item,
    n_school = n_school)
}

Analyse <- function(condition, dat, fixed_objects) {
  if (nzchar(fixed_objects$lib)) .libPaths(c(fixed_objects$lib, .libPaths()))
  # cut(se = "md")：vcov() 是 Mancl–DeRouen 修正（doc3 §3.2b），未修正的三明治在 fit$modular$sandwich$cov。
  # 2026-12-06 的 1000 次結果是用原型開關 options(jaba.rtmb.cut_md = TRUE) 加 se = "sandwich" 跑的，數值相同
  m <- jaba.rtmb::jaba_model({
    b ~ normal(0, 5, dim = n_item) |> cut(se = "md")
    gamma ~ normal(0, 5)
    tau ~ half_normal(2)
    sw ~ half_normal(2)
    u ~ normal(gamma * z, tau, dim = n_school) |> laplace()
    theta ~ normal(u[school], sw, dim = n_person) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item])
  })
  fit <- suppressMessages(jaba.rtmb::jaba(m, data = dat, method = "ml"))
  # fit$par 與 vcov() 的 tau 都在自然尺度（2026-12-06 第一版誤當成 log(tau)，真值寫錯；結果檔的 ltau 欄其實是 tau）
  par <- fit$par
  pick <- c("gamma", "tau")
  se_of <- function(v) sqrt(diag(v))[pick]
  out <- c(est = par[pick], se_naive = se_of(fit$modular$cov_naive),
    se_corrected = se_of(fit$modular$cov_corrected), se_sandwich = se_of(fit$modular$sandwich$cov),
    se_md = se_of(vcov(fit)))
  names(out) <- c("est_gamma", "est_tau", "naive_gamma", "naive_tau", "corrected_gamma", "corrected_tau",
    "sandwich_gamma", "sandwich_tau", "md_gamma", "md_tau")
  if (any(!is.finite(out))) stop("non-finite estimate or SE")
  out
}

Summarise <- function(condition, results, fixed_objects) {
  r <- as.data.frame(results)
  z <- qnorm(0.975)
  truth <- c(gamma = fixed_objects$gamma, tau = fixed_objects$tau)
  out <- c()
  for (p in names(truth)) {
    est <- r[[paste0("est_", p)]]
    centre <- mean(est)
    emp_sd <- sd(est)
    out[paste0(p, "_mean")] <- centre
    out[paste0(p, "_emp_sd")] <- emp_sd
    for (s in c("naive", "corrected", "sandwich", "md")) {
      se <- r[[paste0(s, "_", p)]]
      out[paste0(p, "_ratio_", s)] <- mean(se) / emp_sd
      # MD 在 G 小於堆疊參數個數時會有極端值（A - A_b 不正定），平均數被拉走，所以也報中位數
      out[paste0(p, "_ratio_median_", s)] <- median(se) / emp_sd
      out[paste0(p, "_cover_", s)] <- mean(abs(est - truth[[p]]) <= z * se)
      out[paste0(p, "_cover_mean_", s)] <- mean(abs(est - centre) <= z * se)
    }
  }
  out
}

res <- runSimulation(design, replications = as.numeric(Sys.getenv("REPS", "300")), generate = Generate,
  analyse = Analyse, summarise = Summarise, fixed_objects = fixed, packages = "jaba",
  parallel = as.numeric(Sys.getenv("NCORES", "3")) > 1, ncores = as.numeric(Sys.getenv("NCORES", "3")),
  seed = 20261220 + seq_len(nrow(design)), save = FALSE)
saveRDS(res, "v6b_few_clusters.rds")
utils::write.csv(as.data.frame(res), "v6b_few_clusters.csv", row.names = FALSE)
print(res)
