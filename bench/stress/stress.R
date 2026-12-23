# 重複模擬壓力測試：同一個模式換 n_rep 組種子，檢查估計器本身穩不穩
# 用法：Rscript stress.R <模式> [n_rep]
#   模式：2pl_sr、2pl_lap、lca、lca8、glmm、crossed
# 每組記錄：收斂碼、最大梯度、Hessian 正定、SE 是否有限、−logLik、真值處 −logLik、時間、錯誤與警告
# 「估計值的 −logLik ≤ 真值處的 −logLik」是找到全域極值的必要條件，不成立就是卡在局部極值
suppressPackageStartupMessages(library(jaba.rtmb))
args <- commandArgs(trailingOnly = TRUE)
model_name <- args[1]
n_rep <- if (length(args) >= 2) as.integer(args[2]) else 50
elapsed <- function() proc.time()[["elapsed"]]

# ---- 模式 ----
code_2pl <- quote({
  for (j in 1:J) {
    a[j] ~ dlnorm(0, sdlog = 1)
    b[j] ~ dnorm(0, sd = 2)
  }
  for (p in 1:P) {
    theta[p] ~ dnorm(0, sd = 1)
    for (j in 1:J) {
      y[p, j] ~ dbern(ilogit(a[j] * (theta[p] - b[j])))
    }
  }
})

code_lca <- quote({
  for (k in 1:K) {
    for (j in 1:J) lp[k, j] ~ dnorm(0, sd = 10)
  }
  for (g in 1:2) a_logit[g] ~ dnorm(0, sd = 10)
  ea[1] <- exp(a_logit[1])
  ea[2] <- exp(a_logit[2])
  ea[3] <- 1
  for (k in 1:K) alpha[k] <- ea[k] / (ea[1] + ea[2] + ea[3])
  for (i in 1:N) {
    cls[i] ~ dcat(alpha[1:K])
    for (j in 1:J) {
      y[i, j] ~ dbern(ilogit(lp[cls[i], j]))
    }
  }
})

code_glmm <- quote({
  beta0 ~ dnorm(0, sd = 10)
  beta1 ~ dnorm(0, sd = 10)
  sigma ~ dunif(0, 10)
  for (g in 1:G) {
    u[g] ~ dnorm(0, sd = sigma)
  }
  for (i in 1:N) {
    y[i] ~ dbern(ilogit(beta0 + beta1 * x[i] + u[group[i]]))
  }
})

code_crossed <- quote({
  mu_b ~ dnorm(0, sd = 10)
  sigma_b ~ dunif(0, 10)
  for (j in 1:J) {
    a[j] ~ dlnorm(0, sdlog = 1)
    b[j] ~ dnorm(mu_b, sd = sigma_b)
  }
  for (p in 1:P) {
    theta[p] ~ dnorm(0, sd = 1)
    for (j in 1:J) {
      y[p, j] ~ dbern(ilogit(a[j] * (theta[p] - b[j])))
    }
  }
})

sim_2pl <- function(n_person, n_item) {
  a_true <- exp(rnorm(n_item, 0, 0.3))
  b_true <- rnorm(n_item, 0, 1)
  theta_true <- rnorm(n_person)
  eta <- outer(theta_true, b_true, "-") * rep(a_true, each = n_person)
  y <- matrix(rbinom(n_person * n_item, 1, plogis(eta)), n_person)
  list(y = y, a = a_true, b = b_true)
}

# 每個情境：產生資料、建模、真值（obj$par 的尺度與順序）、要比較的參數
setups <- list(
  `2pl_sr` = function() {
    dat <- sim_2pl(500, 10)
    md <- jaba(code_2pl, data = list(y = dat$y), constants = list(P = 500, J = 10),
      inits = list(a = rep(1, 10), b = rep(0, 10), theta = rep(0, 500)),
      fixed = c("a", "b"), sr = "theta", log_par = "a")
    list(model = md, truth = c(log(dat$a), dat$b))
  },
  `2pl_lap` = function() {
    dat <- sim_2pl(500, 10)
    md <- jaba(code_2pl, data = list(y = dat$y), constants = list(P = 500, J = 10),
      inits = list(a = rep(1, 10), b = rep(0, 10), theta = rep(0, 500)),
      fixed = c("a", "b"), random = "theta", log_par = "a")
    list(model = md, truth = c(log(dat$a), dat$b))
  },
  lca = function() {
    n <- 500
    lp_true <- rbind(c(-2, -2, -1, -2), c(0, 1, 0, 0), c(2, 2, 1, 2))
    cls <- sample(1:3, n, TRUE, c(0.5, 0.3, 0.2))
    y <- matrix(rbinom(n * 4, 1, plogis(lp_true[cls, ])), n)
    md <- jaba(code_lca, data = list(y = y), constants = list(N = n, J = 4, K = 3),
      inits = list(lp = lp_true * 0.5, a_logit = c(0, 0), cls = rep(1, n)),
      fixed = c("lp", "a_logit"), marginalize = "cls")
    list(model = md, truth = c(as.vector(lp_true), log(0.5 / 0.2), log(0.3 / 0.2)))
  },
  # 可識別的設計：8 題 3 類，n = 1000（26 個參數，資料有 255 個自由度）
  lca8 = function() {
    n <- 1000
    lp_true <- rbind(c(-2, -2, -1, -2, -1.5, -2, -1, -1.5), c(0, 1, 0, 0, 1, -0.5, 0.5, 0),
      c(2, 2, 1, 2, 1.5, 2, 1, 1.5))
    cls <- sample(1:3, n, TRUE, c(0.5, 0.3, 0.2))
    y <- matrix(rbinom(n * 8, 1, plogis(lp_true[cls, ])), n)
    md <- jaba(code_lca, data = list(y = y), constants = list(N = n, J = 8, K = 3),
      inits = list(lp = lp_true * 0.5, a_logit = c(0, 0), cls = rep(1, n)),
      fixed = c("lp", "a_logit"), marginalize = "cls")
    list(model = md, truth = c(as.vector(lp_true), log(0.5 / 0.2), log(0.3 / 0.2)))
  },
  glmm = function() {
    n_group <- 30
    n_per <- 20
    group <- rep(seq_len(n_group), each = n_per)
    x <- rnorm(n_group * n_per)
    u_true <- rnorm(n_group, 0, 0.8)
    y <- rbinom(n_group * n_per, 1, plogis(-0.5 + 1 * x + u_true[group]))
    md <- jaba(code_glmm, data = list(y = y, x = x), constants = list(N = length(y), G = n_group, group = group),
      inits = list(beta0 = 0, beta1 = 0, sigma = 1, u = rep(0, n_group)),
      fixed = c("beta0", "beta1", "sigma"), random = "u")
    list(model = md, truth = c(-0.5, 1, 0.8))
  },
  crossed = function() {
    dat <- sim_2pl(200, 10)
    dat$b <- rnorm(10, 0, 1)
    eta <- outer(rnorm(200), dat$b, "-") * rep(dat$a, each = 200)
    y <- matrix(rbinom(200 * 10, 1, plogis(eta)), 200)
    md <- jaba(code_crossed, data = list(y = y), constants = list(P = 200, J = 10),
      inits = list(a = rep(1, 10), b = rep(0, 10), mu_b = 0, sigma_b = 1, theta = rep(0, 200)),
      fixed = c("a", "mu_b", "sigma_b"), random = "b", sr = "theta", log_par = "a", sr_grid = seq(-6, 6, 0.2))
    list(model = md, truth = c(log(dat$a), 0, 1))
  }
)

# 真值向量依 obj$par 的名稱順序排：各情境的 truth 已照 fixed 的宣告順序寫
one_rep <- function(rep) {
  set.seed(1000 + rep)
  warn <- character()
  res <- withCallingHandlers(tryCatch({
    t0 <- elapsed()
    st <- setups[[model_name]]()
    sec_build <- elapsed() - t0
    md <- st$model
    par_names <- names(md$obj$par)
    if (length(st$truth) != length(par_names)) stop("truth length ", length(st$truth), " != ", length(par_names))
    nll_truth <- md$obj$fn(st$truth)
    t1 <- elapsed()
    fit <- jaba_ml(md)
    sec_fit <- elapsed() - t1
    t2 <- elapsed()
    sm <- summary(fit)
    sec_se <- elapsed() - t2
    se_ok <- all(is.finite(sm$se))
    list(rep = rep, ok = TRUE, error = NA_character_, convergence = fit$convergence, max_grad = fit$max_grad,
      se_ok = se_ok, nll = fit$nll, nll_truth = nll_truth, gap = fit$nll - nll_truth,
      rmse = sqrt(mean((fit$par - st$truth)^2)), max_abs_err = max(abs(fit$par - st$truth)),
      sec_build = sec_build, sec_fit = sec_fit, sec_se = sec_se, mem_mb = NA_real_)
  }, error = function(e) list(rep = rep, ok = FALSE, error = conditionMessage(e))),
  warning = function(w) {
    warn <<- c(warn, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  res$warnings <- paste(unique(warn), collapse = " | ")
  res
}

out_file <- sprintf("res_stress_%s.rds", model_name)
results <- list()
for (r in seq_len(n_rep)) {
  results[[r]] <- one_rep(r)
  gc()
  results[[r]]$mem_mb <- sum(gc()[, 2])
  saveRDS(results, out_file)
  x <- results[[r]]
  if (isTRUE(x$ok)) {
    cat(sprintf("%s rep %2d conv %d grad %.1e se %s gap %+.4f rmse %.3f fit %.1fs se %.1fs mem %.0fMB %s\n",
      model_name, r, x$convergence, x$max_grad, x$se_ok, x$gap, x$rmse, x$sec_fit, x$sec_se, x$mem_mb, x$warnings))
  } else {
    cat(sprintf("%s rep %2d ERROR %s\n", model_name, r, x$error))
  }
}
