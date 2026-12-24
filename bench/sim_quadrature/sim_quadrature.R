# ADEMP 模擬：每單位觀測數 J 少時，四種積分方式的偏誤、RMSE、覆蓋率與時間
# 計畫書見同資料夾的 README.md。
#
# 執行：
#   SIM_REPS=500 SIM_CORES=8 Rscript bench/sim_quadrature/sim_quadrature.R
# 小規模試跑（預設）：SIM_REPS=5，結果寫到 SIM_OUT（預設 bench/sim_quadrature/report_smoke）

library(SimDesign)
# SIM_DEV = 套件原始碼路徑時用 load_all（只限單核心）；否則用已安裝的 jaba
if (nzchar(Sys.getenv("SIM_DEV"))) devtools::load_all(Sys.getenv("SIM_DEV"), quiet = TRUE) else library(jaba.rtmb)

n_reps <- as.integer(Sys.getenv("SIM_REPS", "5"))
n_cores <- as.integer(Sys.getenv("SIM_CORES", "1"))
out_dir <- Sys.getenv("SIM_OUT", file.path("bench", "sim_quadrature",
  if (n_reps >= 100) "report" else "report_smoke"))

# D：每單位觀測數 J 與隨機截距的 SD tau；單位數固定 200
design <- createDesign(
  n_obs = c(5, 10, 20, 40),
  tau = c(0.5, 1.5)
)

fixed_objects <- list(
  n_unit = 200,
  b0 = -1,
  b1 = 0.5,
  methods = c("laplace", "aghq5", "aghq10", "grid")
)

model_code <- quote({
  for (j in 1:G) u[j] ~ dnorm(0, sd = tau)
  for (i in 1:N) y[i] ~ dbern(ilogit(b0 + b1 * x[i] + u[g[i]]))
})

# 固定格點要用非中心化寫法（jaba 的文件與警告）：格點放在標準常態 z 上，tau 是係數，正負號不可識別
model_code_nc <- quote({
  for (j in 1:G) z[j] ~ dnorm(0, 1)
  for (i in 1:N) y[i] ~ dbern(ilogit(b0 + b1 * x[i] + tau * z[g[i]]))
})

# 方法 → BUGS 碼與 jaba() 的積分設定
method_args <- function(method) {
  switch(method,
    laplace = list(code = model_code, latent = list(laplace = "u")),
    aghq5 = list(code = model_code, latent = list(quadrature = "u"), sr_adaptive = 5),
    aghq10 = list(code = model_code, latent = list(quadrature = "u"), sr_adaptive = 10),
    grid = list(code = model_code_nc, latent = list(grid = "z"))
  )
}

generate <- function(condition, fixed_objects) {
  n_unit <- fixed_objects$n_unit
  n_obs <- condition$n_obs
  g <- rep(seq_len(n_unit), each = n_obs)
  x <- rnorm(n_unit * n_obs)
  u <- rnorm(n_unit, 0, condition$tau)
  eta <- fixed_objects$b0 + fixed_objects$b1 * x + u[g]
  y <- rbinom(length(eta), 1, plogis(eta))
  list(y = y, x = x, g = g, N = length(y), G = n_unit)
}

# 一個方法：估計值、Wald 區間、估計時間；失敗時全為 NA。
# tau 的區間：Laplace 與 AGHQ 在 log 尺度上算（summary(scale = "original")）；格點組的 tau 是係數，
# 取絕對值，區間跟著翻轉（Wald 區間在 tau 尺度上）
fit_one <- function(dat, method) {
  na_out <- c(est = rep(NA_real_, 3), lower = rep(NA_real_, 3), upper = rep(NA_real_, 3), time = NA_real_,
    fail = 1)
  res <- tryCatch({
    model <- suppressMessages(do.call(jaba, c(list(data = dat), method_args(method)), quote = TRUE))
    t0 <- proc.time()[["elapsed"]]
    fit <- suppressWarnings(jaba_ml(model))
    secs <- proc.time()[["elapsed"]] - t0
    tab <- suppressWarnings(summary(fit, scale = "original"))
    tab <- tab[match(c("b0", "b1", "tau"), tab$par), ]
    if (tab$est[3] < 0) {
      tab[3, c("est", "lower", "upper")] <- -tab[3, c("est", "upper", "lower")]
    }
    c(est = tab$est, lower = tab$lower, upper = tab$upper, time = secs, fail = as.numeric(fit$convergence != 0))
  }, error = function(e) na_out)
  res
}

analyse <- function(condition, dat, fixed_objects) {
  out <- lapply(fixed_objects$methods, \(m) {
    r <- fit_one(dat, m)
    names(r) <- paste(m, names(r), sep = ".")
    r
  })
  unlist(out)
}

summarise <- function(condition, results, fixed_objects) {
  truth <- c(b0 = fixed_objects$b0, b1 = fixed_objects$b1, tau = condition$tau)
  pars <- names(truth)
  rows <- list()
  for (m in fixed_objects$methods) {
    for (k in seq_along(pars)) {
      est <- results[[sprintf("%s.est%d", m, k)]]
      lower <- results[[sprintf("%s.lower%d", m, k)]]
      upper <- results[[sprintf("%s.upper%d", m, k)]]
      ok <- is.finite(est)
      err <- est[ok] - truth[[k]]
      covered <- lower[ok] <= truth[[k]] & truth[[k]] <= upper[ok]
      # 沒有區間（估計在邊界上、SE 是 NA）算沒有覆蓋，另外記比例
      no_ci <- is.na(covered)
      covered[no_ci] <- FALSE
      n_ok <- sum(ok)
      rows[[paste(m, pars[k], sep = ".bias.")]] <- mean(err)
      rows[[paste(m, pars[k], sep = ".mcse_bias.")]] <- stats::sd(err) / sqrt(n_ok)
      rows[[paste(m, pars[k], sep = ".rmse.")]] <- sqrt(mean(err^2))
      rows[[paste(m, pars[k], sep = ".cover.")]] <- mean(covered)
      rows[[paste(m, pars[k], sep = ".no_ci.")]] <- mean(no_ci)
      rows[[paste(m, pars[k], sep = ".mcse_cover.")]] <- sqrt(0.95 * 0.05 / n_ok)
    }
    rows[[paste0(m, ".time")]] <- mean(results[[paste0(m, ".time")]], na.rm = TRUE)
    rows[[paste0(m, ".fail")]] <- mean(results[[paste0(m, ".fail")]])
  }
  unlist(rows)
}

res <- runSimulation(design, replications = n_reps, generate = generate, analyse = analyse,
  summarise = summarise, fixed_objects = fixed_objects, seed = genSeeds(design, iseed = 20261204),
  parallel = n_cores > 1, ncores = n_cores, packages = if (n_cores > 1) c("jaba", "nimble"), save_results = FALSE,
  progress = TRUE)

# 長格式：一列一個條件 × 方法 × 參數
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
res_df <- as.data.frame(res)
long <- do.call(rbind, lapply(seq_len(nrow(res_df)), \(i) {
  r <- res_df[i, ]
  do.call(rbind, lapply(fixed_objects$methods, \(m) {
    data.frame(
      n_obs = r$n_obs, tau_true = r$tau, method = m, par = c("b0", "b1", "tau"),
      bias = unlist(r[paste0(m, ".bias.", c("b0", "b1", "tau"))]),
      mcse_bias = unlist(r[paste0(m, ".mcse_bias.", c("b0", "b1", "tau"))]),
      rmse = unlist(r[paste0(m, ".rmse.", c("b0", "b1", "tau"))]),
      coverage = unlist(r[paste0(m, ".cover.", c("b0", "b1", "tau"))]),
      mcse_coverage = unlist(r[paste0(m, ".mcse_cover.", c("b0", "b1", "tau"))]),
      no_ci_rate = unlist(r[paste0(m, ".no_ci.", c("b0", "b1", "tau"))]),
      seconds = r[[paste0(m, ".time")]],
      fail_rate = r[[paste0(m, ".fail")]],
      row.names = NULL
    )
  }))
}))
utils::write.csv(long, file.path(out_dir, "table_recovery.csv"), row.names = FALSE)
writeLines(c(
  sprintf("replications %d", n_reps),
  sprintf("date %s", format(Sys.time(), "%Y-%m-%d %H:%M")),
  sprintf("jaba %s", as.character(utils::packageVersion("jaba.rtmb"))),
  sprintf("SimDesign %s", as.character(utils::packageVersion("SimDesign"))),
  sprintf("R %s", getRversion())
), file.path(out_dir, "VERSION"))
print(long, digits = 3, row.names = FALSE)
