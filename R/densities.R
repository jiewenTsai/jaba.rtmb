# 對數密度與決定性函數：IR 的標準名稱 → AD 可用的 R 函數（逐元素向量）。
# 密度盡量用 RTMB 的 d* 函數；RTMB 沒有的（dinvgamma、dzipois、Wishart、序位與部分給分等）才自己寫。
# dpois 自己寫：lambda 可能剛好是 0（見下）

# log|M|（對稱正定）：用 RTMB::dmvnorm 在 0 的值反推，行列式走 RTMB 的 atomic，不在帶子上逐元素做 Cholesky
ad_logdet <- function(m_sym) {
  p <- nrow(m_sym)
  zero <- rep(0, p)
  -2 * RTMB::dmvnorm(zero, zero, m_sym, log = TRUE) - p * log(2 * pi)
}

# ---- 對數密度：參數名稱用 IR 的標準名稱，回傳逐元素向量 ----
vec_dist <- list(
  dnorm = function(x, mean, sd) RTMB::dnorm(x, mean, sd, log = TRUE),
  dlnorm = function(x, meanlog, sdlog) RTMB::dlnorm(x, meanlog, sdlog, log = TRUE),
  dbern = function(x, size = 1, prob) RTMB::dbinom(x, 1, prob, log = TRUE),
  dbin = function(x, prob, size) RTMB::dbinom(x, size, prob, log = TRUE),
  # dbern(ilogit(eta)) 與 dbin(ilogit(eta), n) 改寫成這兩個（見 build.R 的 stmt_row）：
  # 在 logit 尺度上算，eta > 37 時 ilogit 不會變成 1，log(1 - p) 不會是 -Inf
  # obj$simulate()（x 是 simref）：RTMB 沒有 rbinom_robust，改用 dbinom(plogis(eta)) 抽
  dbern_logit = function(x, size = 1, eta) {
    if (inherits(x, "simref")) return(RTMB::dbinom(x, 1, RTMB::plogis(eta), log = TRUE))
    RTMB::dbinom_robust(x, 1, eta, log = TRUE)
  },
  dbin_logit = function(x, size, eta) {
    if (inherits(x, "simref")) return(RTMB::dbinom(x, size, RTMB::plogis(eta), log = TRUE))
    RTMB::dbinom_robust(x, size, eta, log = TRUE)
  },
  # probit：log Phi(eta) 與 log Phi(-eta) 用 RTMB 的 log.p（eta = -40 時仍準）
  dbern_probit = function(x, size = 1, eta) {
    x * RTMB::pnorm(eta, log.p = TRUE) + (1 - x) * RTMB::pnorm(-eta, log.p = TRUE)
  },
  dbin_probit = function(x, size, eta) {
    lchoose(size, x) + x * RTMB::pnorm(eta, log.p = TRUE) + (size - x) * RTMB::pnorm(-eta, log.p = TRUE)
  },
  # cloglog：p = 1 - exp(-exp(eta))，log(1 - p) = -exp(eta)，log p = log(1 - exp(-exp(eta)))
  dbern_cloglog = function(x, size = 1, eta) {
    x * RTMB::logspace_sub(0 * eta, -exp(eta)) - (1 - x) * exp(eta)
  },
  dbin_cloglog = function(x, size, eta) {
    lchoose(size, x) + x * RTMB::logspace_sub(0 * eta, -exp(eta)) - (size - x) * exp(eta)
  },
  # lambda 可能剛好是 0（零膨脹寫成 dpois(lambda * (1 - zero[i]))，邊際化時的結構零那一類）：
  # 加 1e-300 讓 log(0) 與導數都有限（y > 0 時 log p 約 -690 y，等於機率 0）
  dpois = function(x, lambda) {
    if (inherits(x, "simref")) return(RTMB::dpois(x, lambda, log = TRUE))
    x * log(lambda + 1e-300) - lambda - lgamma(x + 1)
  },
  # dpois(exp(eta)) 改寫成這個（見 build.R 的 stmt_row）：log(lambda) 直接用 eta，eta < -745 時不會是 log(0)
  dpois_log = function(x, log_lambda) {
    if (inherits(x, "simref")) return(RTMB::dpois(x, exp(log_lambda), log = TRUE))
    x * log_lambda - exp(log_lambda) - lgamma(x + 1)
  },
  dexp = function(x, rate) RTMB::dexp(x, rate, log = TRUE),
  # 自訂對數概似：x 只是佔位，每列的對數密度直接給
  dloglik = function(x, ll) ll + 0 * x,
  dgamma = function(x, shape, scale) RTMB::dgamma(x, shape, scale = scale, log = TRUE),
  # 逆 Gamma 的標準形式是 (shape, rate)，scale = 1 / rate
  dinvgamma = function(x, shape, rate) {
    scale <- 1 / rate
    shape * log(scale) - lgamma(shape) - (shape + 1) * log(x) - scale / x
  },
  dbeta = function(x, shape1, shape2) RTMB::dbeta(x, shape1, shape2, log = TRUE),
  # 支撐由界限處理：外層參數的 lower／upper 取自 min、max（default_bounds），sr 格點必須落在支撐內
  dunif = function(x, min, max) 0 * x - log(max - min),
  dlogis = function(x, location, scale) RTMB::dlogis(x, location, scale, log = TRUE),
  dt = function(x, df, mu, sigma) RTMB::dt((x - mu) / sigma, df, log = TRUE) - log(sigma),
  dweib = function(x, shape, scale) RTMB::dweibull(x, shape, scale, log = TRUE),
  dnegbin = function(x, prob, size) RTMB::dnbinom(x, size, prob, log = TRUE),
  # log-mu 參數化負二項（避免大 eta 時 prob = size / (size + exp(eta)) 下溢）
  dnegbin_log = function(x, log_mu, size) {
    if (inherits(x, "simref")) return(RTMB::dnbinom(x, size = size, mu = exp(log_mu), log = TRUE))
    log_s <- log(size)
    lgamma(x + size) - lgamma(size) - lgamma(x + 1) +
      size * log_s + x * log_mu - (x + size) * RTMB::logspace_add(log_s, log_mu)
  },
  # 零膨脹 Poisson：機率 zi 是結構零。y = 0 時 log(zi + (1 - zi) e^-lambda)（logspace_add，lambda 大時不失準）
  dzipois = function(x, lambda, zi) {
    zero <- as.numeric(x == 0)
    log_pois <- x * log(lambda + 1e-300) - lambda - lgamma(x + 1)
    zero * RTMB::logspace_add(log(zi), log(1 - zi) - lambda) + (1 - zero) * (log(1 - zi) + log_pois)
  },
  # logit/log 尺度零膨脹 Poisson（Mplus ZIP 迴歸用，避免 ilogit 飽和成 log(0)）
  dzipois_logit = function(x, log_lambda, logit_zi) {
    zero <- as.numeric(x == 0)
    log_zi <- -RTMB::logspace_add(0 * logit_zi, -logit_zi)
    log_1mzi <- -RTMB::logspace_add(0 * logit_zi, logit_zi)
    log_pois <- x * log_lambda - exp(log_lambda) - lgamma(x + 1)
    zero * RTMB::logspace_add(log_zi, log_1mzi - exp(log_lambda)) + (1 - zero) * (log_1mzi + log_pois)
  },
  # 零膨脹負二項（Mplus ZINB）
  dzinb = function(x, prob, size, zi) {
    zero <- as.numeric(x == 0)
    log_nb <- RTMB::dnbinom(x, size, prob, log = TRUE)
    log_nb0 <- size * log(prob + 1e-300)
    zero * RTMB::logspace_add(log(zi), log(1 - zi) + log_nb0) + (1 - zero) * (log(1 - zi) + log_nb)
  },
  # 3PL IRT（Mplus M3）：P(y = 1) = g + (1 - g) * ilogit(eta)，全在對數尺度計算避免飽和
  dbern_3pl = function(x, eta, g) {
    log_g <- log(g + 1e-300)
    log_1mg <- log(1 - g + 1e-300)
    log_p_irt <- -RTMB::logspace_add(0 * eta, -eta)
    log_q_irt <- -RTMB::logspace_add(0 * eta, eta)
    log_p1 <- RTMB::logspace_add(log_g, log_1mg + log_p_irt)
    log_p0 <- log_1mg + log_q_irt
    x * log_p1 + (1 - x) * log_p0
  },
  # sinh-arcsinh（Jones & Pewsey 2009；gamlss 的 SHASHo）：nu 偏態、tau 尾部（tau < 1 厚尾）。
  # r = sinh(u) ~ N(0, 1)，u = tau * asinh(z) - nu。自己寫是因為 RTMB 3.0 起沒有匯出 dSHASHo
  dshash = function(x, mu, sigma, nu, tau) {
    z <- (x - mu) / sigma
    u <- tau * asinh(z) - nu
    log_cosh <- RTMB::logspace_add(u, -u) - log(2)
    log(tau) - log(sigma) - 0.5 * log(2 * pi) + log_cosh - 0.5 * log(1 + z * z) - 0.5 * sinh(u)^2
  },
  # 非對稱 Laplace（Yu & Moyeed 2001）：mu 是 tau 分量，貝氏分量迴歸的概似。
  # 在 x = mu 不可微：ML 的梯度在那裡不連續（同 rq 的檢查函數），貝氏外層（MCMC）沒有這個問題
  dald = function(x, mu, sigma, tau) {
    u <- (x - mu) / sigma
    log(tau) + log(1 - tau) - log(sigma) - 0.5 * (abs(u) + (2 * tau - 1) * u)
  },
  # PC prior（Simpson et al. 2017）：P(sigma > u) = alpha，lambda = -log(alpha) / u
  # dpc_sd 給標準差（就是指數分配）；dpc_prec 給精準度 tau = 1 / sigma^2（INLA 的 pc.prec）
  dpc_sd = function(x, u, alpha) {
    lambda <- -log(alpha) / u
    log(lambda) - lambda * x
  },
  dpc_prec = function(x, u, alpha) {
    lambda <- -log(alpha) / u
    log(lambda / 2) - 1.5 * log(x) - lambda / sqrt(x)
  },
  dflat = function(x) 0 * x,
  dhalfflat = function(x) 0 * x,
  # log(p) 用平滑正值版（見 log_pos_call()）：序位類別的累積機率相減在極端點會是 0 或負的捨入誤差
  dcat = function(x, prob) {
    p <- prob[x]
    log(0.5 * (p + sqrt(p * p + 1e-30))) - log(sum(prob))
  },
  # 序位 logit：P(y = k) = F(cut[k] - eta) - F(cut[k - 1] - eta)，F = plogis。逐列版（cut 是向量）
  dordlogit = function(x, eta, cut) {
    do.call(ordlogit_cols, c(list(x, eta), lapply(seq_along(cut), \(k) cut[k])))
  },
  # 向量化版：每個切點一個引數（長度 1 或和 x 一樣長，例如 cut[item, k]）
  dordlogit_cols = function(x, eta, ...) ordlogit_cols(x, eta, ...),
  # 序位 probit（Blimp 的 ORDINAL）：F = pnorm
  dordprobit = function(x, eta, cut) {
    do.call(ordprobit_cols, c(list(x, eta), lapply(seq_along(cut), \(k) cut[k])))
  },
  dordprobit_cols = function(x, eta, ...) ordprobit_cols(x, eta, ...),
  dpcm = function(x, eta, cut, disc) {
    do.call(pcm_cols, c(list(x, eta, disc), lapply(seq_along(cut), \(k) cut[k])))
  },
  dpcm_cols = function(x, eta, disc, ...) pcm_cols(x, eta, disc, ...),
  # 兩參數部分給分（TPPCM；Yu 1991）：每個步驟自己的斜率，z_k = z_{k-1} + disc[k - 1] * (eta - cut[k - 1])
  dtppcm = function(x, eta, cut, disc) {
    do.call(tppcm_cols, c(list(x, eta), lapply(seq_along(cut), \(k) cut[k]), lapply(seq_along(disc), \(k) disc[k])))
  },
  # 向量化版：前一半是切點、後一半是斜率
  dtppcm_cols = function(x, eta, ...) tppcm_cols(x, eta, ...),
  # 類別 logit（nominal response model、多項 logit）：log P(x) = z[x] - log sum exp(z)，類別 1..K
  dcatlogit = function(x, z) do.call(catlogit_cols, c(list(x), lapply(seq_along(z), \(k) z[k]))),
  dcatlogit_cols = function(x, ...) catlogit_cols(x, ...),
  # jaba(dcat_sum_one = TRUE)：機率已加總為 1，不正規化
  dcat_sum_one = function(x, prob) {
    p <- prob[x]
    log(0.5 * (p + sqrt(p * p + 1e-30)))
  },
  # 多變量常態：IR 的標準形式是共變異數矩陣（見 ir_standardize_mv()）
  dmnorm = function(x, mean, cov) RTMB::dmvnorm(x, mean, cov, log = TRUE),
  ddirch = function(x, alpha) lgamma(sum(alpha)) - sum(lgamma(alpha)) + sum((alpha - 1) * log(x)),
  # Wishart(df, scale)：E[x] = df * scale
  dwish = function(x, df, scale) {
    p <- nrow(x)
    log_det_x <- ad_logdet(x)
    log_det_scale <- ad_logdet(scale)
    trace_term <- sum(diag(solve(scale, x)))
    lmgamma <- p * (p - 1) / 4 * log(pi) + sum(lgamma(df / 2 + (1 - seq_len(p)) / 2))
    (df - p - 1) / 2 * log_det_x - trace_term / 2 - df * p / 2 * log(2) - df / 2 * log_det_scale - lmgamma
  },
  # 逆 Wishart(df, scale)：scale 是 Ψ，E[x] = Ψ / (df - p - 1)
  dinvwish = function(x, df, scale) {
    p <- nrow(x)
    log_det_x <- ad_logdet(x)
    log_det_psi <- ad_logdet(scale)
    trace_term <- sum(diag(scale %*% solve(x)))
    lmgamma <- p * (p - 1) / 4 * log(pi) + sum(lgamma(df / 2 + (1 - seq_len(p)) / 2))
    df / 2 * log_det_psi - (df + p + 1) / 2 * log_det_x - trace_term / 2 - df * p / 2 * log(2) - lmgamma
  }
)

# ---- 決定性函數（BUGS 的名稱 → AD 可用的 R 函數）----
# 比較未知數的大小、把未知數變成整數：錄下來的只有一個分支。訊息是同一句，what 是使用者寫的函數。
# jump：函數值會跳（ecm 的格點也不可靠），只建議 cond_gibbs()
stop_compares <- function(what, jump = TRUE) {
  stop("jaba.rtmb: the model compares unknowns, in ", what, " on a parameter or a latent variable. RTMB ",
    "records one branch only (also for rounding), so such a model cannot be fitted here. Use ",
    if (!jump) "cond_ecm() or ", "cond_gibbs() of the package jaba, or write the formula without ", if (jump) "the jump" else "the comparison", call. = FALSE)
}
is_ad <- function(...) any(vapply(list(...), inherits, logical(1), "advector"))

# 只收數值（資料與類別）的函數：碰到未知數停下來說明。f(...) 其餘照舊
data_only <- function(f, what) {
  force(f)
  force(what)
  function(...) if (is_ad(...)) stop_compares(what) else f(...)
}

# max()、min()：RTMB 錄的是函數本身，不是錄帶那一點選到的分支，換到別的值也對。函數值連續，只有折角。
# 先全部接成一個 AD 向量：第一個引數是一般數字時（max(0, x - k)），base::max 不會轉到 AD 的版本
ad_extreme <- function(f) {
  force(f)
  function(..., na.rm = FALSE) {
    if (!is_ad(...)) return(f(..., na.rm = na.rm))
    f(do.call(c, lapply(list(...), \(v) RTMB::AD(as.vector(v)))), na.rm = na.rm)
  }
}

# pmax()、pmin()：base 的版本用比較，RTMB 不收；逐元素用上面的 max()、min()
ad_pextreme <- function(f, pf) {
  force(f)
  force(pf)
  function(..., na.rm = FALSE) {
    if (!is_ad(...)) return(pf(..., na.rm = na.rm))
    x <- lapply(list(...), \(v) RTMB::AD(as.vector(v)))
    if (any(lengths(x) == 0)) return(x[[which(lengths(x) == 0)[1]]])
    out <- do.call(c, lapply(seq_len(max(lengths(x))), \(i) {
      f(do.call(c, lapply(x, \(v) v[(i - 1) %% length(v) + 1])), na.rm = na.rm)
    }))
    if (length(out) == length(..1)) dim(out) <- dim(..1)
    out
  }
}

vec_fun <- list(
  expit = function(x) 1 / (1 + exp(-x)),
  ilogit = function(x) 1 / (1 + exp(-x)),
  logit = function(x) log(x / (1 - x)),
  icloglog = function(x) 1 - exp(-exp(x)),
  cloglog = function(x) log(-log(1 - x)),
  phi = function(x) RTMB::pnorm(x),
  iprobit = function(x) RTMB::pnorm(x),
  probit = function(x) RTMB::qnorm(x),
  pow = function(a, b) a^b,
  inprod = function(v1, v2) sum(v1 * v2),
  equals = function(a, b) as.numeric(a == b),
  nimC = function(...) c(...),
  nimEquals = function(a, b) as.numeric(a == b),
  # tanh：RTMB 對 advector 原生支援 tanh，兩端都不會溢位成 NaN
  tanh = function(x) base::tanh(x),
  atanh = function(x) 0.5 * log((1 + x) / (1 - x)),
  inverse = function(x) solve(x),
  # step(x) = 1(x ≥ 0)、sign(x)、取整數：未知數的函數值在某一點跳一下，那裡的導數不存在，
  # 求積和 Laplace 都會不聲不響地算錯。只收數值（資料與類別），未知數停下來說明
  step = data_only(\(x) as.numeric(x >= 0), "step()"),
  nimStep = data_only(\(x) as.numeric(x >= 0), "step()"),
  sign = data_only(base::sign, "sign()"),
  floor = data_only(base::floor, "floor()"),
  ceiling = data_only(base::ceiling, "ceiling()"),
  trunc = data_only(base::trunc, "trunc()"),
  round = data_only(base::round, "round()"),
  signif = data_only(base::signif, "signif()"),
  as.integer = data_only(base::as.integer, "as.integer()"),
  `%%` = data_only(base::`%%`, "%%"),
  `%/%` = data_only(base::`%/%`, "%/%"),
  # ifelse() 沒選到的那一邊也會算：資料的 log(-1) 不必每錄一次警告一次（整個目標函數不是有限值時另有說明）
  log = \(x, ...) suppressWarnings(base::log(x, ...)),
  sqrt = \(x) suppressWarnings(base::sqrt(x)),
  max = ad_extreme(base::max),
  min = ad_extreme(base::min),
  pmax = ad_pextreme(base::max, base::pmax),
  pmin = ad_pextreme(base::min, base::pmin),
  # diag(向量) → 對角矩陣（AD 也可）；diag(矩陣) → 對角元素
  diag = function(x) {
    if (length(dim(x)) == 2) return(base::diag(x))
    if (length(x) == 1 && !inherits(x, "advector")) return(base::diag(x))
    # 向量 x 沿欄循環：(i, j) 元素是 x_i × 1(i = j)
    RTMB::AD(base::diag(length(x))) * x
  },
  logdet = function(x) ad_logdet(x),
  log_mix = function(w, ll1, ll2) {
    RTMB::logspace_add(log(w) + ll1, log(1 - w) + ll2)
  },
  # K 成分混合：jaba.ir 把 K >= 3 的 mixture() 展開成 log_mix_k(w[1:K], 成分1, ..., 成分K)，
  # w 是權重向量；逐項 logspace_add 累加 log w_k + 成分 k（2026-12-21 補上，之前 K >= 3 會找不到函數）
  log_mix_k = function(w, ...) {
    lps <- list(...)
    acc <- log(w[1]) + lps[[1]]
    for (k in seq_along(lps)[-1]) acc <- RTMB::logspace_add(acc, log(w[k]) + lps[[k]])
    acc
  }
)

# ---- 使用者自己的函數 ----
# 它們的環境看不到上面的版本，裡面的 floor()、%% 之類碰到 AD 值會不聲不響地算錯。包一層環境，
# 把這些名稱（使用者自己沒有重新定義的）換成上面的版本（會停下來說明，或 max() 這幾個算得對的）；它呼叫的其他自訂函數一起換
own_guards <- c(vec_fun[c("step", "sign", "floor", "ceiling", "trunc", "round", "signif", "as.integer", "%%", "%/%", "max", "min",
  "pmax", "pmin")],
  list(ifelse = RTMB::ifelse), lapply(c(findInterval = "findInterval()", cut = "cut()", as.logical = "as.logical()", order = "order()",
  sort = "sort()", rank = "rank()", which.max = "which.max()", which.min = "which.min()"), \(w) {
  data_only(get(sub("()", "", w, fixed = TRUE), envir = baseenv()), w)
}))

is_own_fun <- function(f) {
  if (!is.function(f) || is.primitive(f)) return(FALSE)
  # RTMB 的泛型函數有自己的環境，要看最上層；jaba.rtmb 只看函數本身的環境（測試裡定義的函數，上層也是這個套件）
  !environmentName(topenv(environment(f))) %in% c("base", "stats", "utils", "methods", "RTMB", "TMB", "Matrix", "jaba.ir") &&
    !identical(environment(f), topenv())
}

# 式子裡被呼叫的函數名稱（和函數同名的變數不算，例如索引叫 it）
called_funs <- function(e) {
  if (!is.call(e) && !is.pairlist(e)) return(character())
  unique(c(if (is.call(e) && is.name(e[[1]])) as.character(e[[1]]), unlist(lapply(as.list(e), \(x) {
    if (!missing(x)) called_funs(x)
  }))))
}

# seen：已經換過的函數（互相呼叫、遞迴時不重做）
guard_own_fun <- function(f, name, seen = new.env(parent = emptyenv())) {
  from <- environment(f)
  env <- new.env(parent = from)
  environment(f) <- env
  assign(name, f, envir = seen)
  for (nm in called_funs(body(f))) {
    g <- get0(nm, envir = from, mode = "function")
    if (!is.null(seen[[nm]])) {
      assign(nm, seen[[nm]], envir = env)
    } else if (is_own_fun(g)) {
      assign(nm, guard_own_fun(g, nm, seen), envir = env)
    } else if (!is.null(own_guards[[nm]])) {
      assign(nm, own_guards[[nm]], envir = env)
    }
  }
  f
}

# 模式裡呼叫的自訂函數：options(jaba.ir.custom_funs = )、jaba_register()，或寫模式的地方看得到的函數
own_functions <- function(decls, fun_env) {
  # T() 是截斷，不是函數；查名稱 T 也會碰到 R CMD check 對 T 的檢查
  called <- setdiff(unique(unlist(lapply(decls, \(d) called_funs(d$code)))), c("T", "~", "<-", names(vec_dist)))
  reg <- utils::modifyList(.jaba_reg$fun, getOption("jaba.ir.custom_funs", list()))
  out <- lapply(stats::setNames(called, called), \(nm) {
    f <- reg[[nm]]
    if (is.null(f) && is.null(vec_fun[[nm]]) && is.environment(fun_env)) f <- get0(nm, envir = fun_env, mode = "function")
    if (is_own_fun(f)) guard_own_fun(f, nm)
  })
  Filter(Negate(is.null), out)
}

# 用數值逐列求值時的函數：內建的、登記的，和模式用到的自訂函數
value_fun_env <- function(ir) {
  list2env(c(utils::modifyList(vec_fun, .jaba_reg$fun %||% list()), ir$own_funs), parent = baseenv())
}

# 自動將所有 vec_dist 綁定為 lpdf_<dist>（供 jaba.ir mixture() 展開式使用）
for (.dn in names(vec_dist)) {
  vec_fun[[paste0("lpdf_", .dn)]] <- vec_dist[[.dn]]
}
rm(.dn)

# 可以逐元素向量化的函數
elementwise_fns <- c("+", "-", "*", "/", "^", "(", "exp", "log", "sqrt", "expit", "ilogit", "logit",
  ".lse_n", "icloglog", "cloglog", "phi", "iprobit", "probit", "pow", "lgamma", "gamma", "abs", "pnorm", "tanh", "atanh", "step", "nimStep", "sign",
  "log_mix", paste0("lpdf_", names(vec_dist)))


# 多列版：x 是 n × p 矩陣，回傳每列的對數密度
vec_dist$dmnorm_rows <- function(x, mean, cov) {
  ones <- matrix(1, nrow(x), 1)
  xc <- x - ones %*% matrix(mean, 1)
  RTMB::dmvnorm(xc, 0 * mean, cov, log = TRUE)
}


# 序位 logit 的對數機率，全程在 log 尺度（不會出現 F(a) - F(b) 相減的捨入誤差）：
#   k = 1：log F(c1 - eta) = -log(1 + exp(-(c1 - eta)))
#   k = K：log(1 - F(c_{K-1} - eta)) = -log(1 + exp(c_{K-1} - eta))
#   其他：log(exp(a) - exp(b)) - log(1 + exp(a)) - log(1 + exp(b))，a = c_k - eta、b = c_{k-1} - eta
# x 是資料（類別 1..K）；eta 與每個切點是長度 1 或 n 的向量
ordlogit_cols <- function(x, eta, ...) {
  ord_cols(x, eta, list(...), ord_links$logit)
}

# 序位 probit 的對數機率：log F 用 pnorm(log.p = TRUE)，中間類別 log(F(a) - F(b)) 用 logspace_sub
ordprobit_cols <- function(x, eta, ...) {
  ord_cols(x, eta, list(...), ord_links$probit)
}

# 兩個連結只差三個式子：最低類別 log F(a)、最高類別 log(1 - F(b))、中間類別 log(F(a) - F(b))
# （a、b 是門檻減 eta）。logit 寫成 logspace_add，避免 exp 溢位
ord_links <- list(
  logit = list(
    low = function(a) -RTMB::logspace_add(0 * a, -a),
    high = function(b) -RTMB::logspace_add(0 * b, b),
    mid = function(a, b) RTMB::logspace_sub(a, b) - RTMB::logspace_add(0 * a, a) - RTMB::logspace_add(0 * b, b)
  ),
  probit = list(
    low = function(a) RTMB::pnorm(a, log.p = TRUE),
    high = function(b) RTMB::pnorm(-b, log.p = TRUE),
    mid = function(a, b) RTMB::logspace_sub(RTMB::pnorm(a, log.p = TRUE), RTMB::pnorm(b, log.p = TRUE))
  )
)

# 部分給分的對數機率：z_1 = 0、z_k = z_{k-1} + disc * (eta - cut[k - 1])，log P(x) = z_x - log sum exp(z)
pcm_cols <- function(x, eta, disc, ...) {
  cuts <- list(...)
  pcm_core(x, eta, rep(list(disc), length(cuts)), cuts)
}

# TPPCM：... 是 K - 1 個切點接著 K - 1 個斜率
tppcm_cols <- function(x, eta, ...) {
  a <- list(...)
  h <- length(a) / 2
  pcm_core(x, eta, a[h + seq_len(h)], a[seq_len(h)])
}

pcm_core <- function(x, eta, discs, cuts) {
  n <- max(length(x), length(eta), vapply(c(discs, cuts), length, integer(1)))
  full <- function(v) if (length(v) == 1) v[rep(1, n)] else v
  eta <- full(eta)
  z <- list(0 * eta)
  for (k in seq_along(cuts)) z[[k + 1]] <- z[[k]] + full(discs[[k]]) * (eta - full(cuts[[k]]))
  logit_pick(x, z, n)
}

# 類別 logit：每個類別一個 logit（長度 1 或 n）
catlogit_cols <- function(x, ...) {
  z <- list(...)
  n <- max(length(x), vapply(z, length, integer(1)))
  full <- function(v) if (length(v) == 1) v[rep(1, n)] else v
  logit_pick(x, lapply(z, full), n)
}

# 逐列的 log sum_k exp(z_k)（z 是等長向量的清單）：s + log sum_k exp(z_k - s)。
# 平移量 s 取任何值都精確（值和各階導數都一樣），只影響溢位，所以不必對 s 微分得「正確」。
# 原本用 Reduce(RTMB::logspace_add, z)：它是 atomic 函數，二階、三階導數很貴，louis 的加權 Hessian 與
# 三階項 t2 大半時間花在這裡（E46：手寫 TPPCM 列、10 個節點，t2 0.296 秒，一般運算 0.084 秒）。
# 平移量用 logits 的平均（E48）：最大項至少 exp(0)，所以不會全部下溢；一列的 logits 全距超過約 900
# 才會溢位。louis fn + gr 0.78 → 0.48 秒。比較過的另外兩種：(a + b + |a - b|) / 2 疊出的最大值不會溢位，
# 但 abs 在 TMBad 裡也貴（0.58 秒）；logspace_add 本身（0.78 秒）。TPPCM 在 μ_a = 8、μ_b = ±40 等極端外層值
# 的 fn 和 logspace_add 相同到 1e-11（內層眾數把 logits 拉回合理範圍）；內層線搜尋的試探步溢位時，
# 內層會因為非有限值縮小步長。
# 有非有限的常數 logit（例如 -Inf）時用 logspace_add：-Inf 會讓平均變成 -Inf
lse_cols <- function(z) {
  has_inf <- any(vapply(z, \(v) !inherits(v, "advector") && any(!is.finite(v)), logical(1)))
  if (has_inf || length(z) == 1) return(Reduce(RTMB::logspace_add, z))
  s <- Reduce(`+`, z) / length(z)
  s + log(Reduce(`+`, lapply(z, \(v) exp(v - s))))
}

# log P(x) = z_x - log sum exp(z)；x 不是 1..K 的列給 -Inf
logit_pick <- function(x, z, n) {
  "[<-" <- RTMB::ADoverload("[<-")
  x <- rep_len(as.numeric(x), n)
  lse <- lse_cols(z)
  out <- RTMB::AD(numeric(n))
  for (k in seq_along(z)) {
    sel <- which(x == k)
    if (length(sel) > 0) out[sel] <- z[[k]][sel] - lse[sel]
  }
  if (any(!x %in% seq_along(z))) out[!x %in% seq_along(z)] <- -Inf
  out
}

ord_cols <- function(x, eta, cuts, link) {
  "[<-" <- RTMB::ADoverload("[<-")
  k_max <- length(cuts) + 1
  n <- max(length(x), length(eta))
  x <- rep_len(as.numeric(x), n)
  at <- function(v, sel) if (length(v) == 1) v[rep(1, length(sel))] else v[sel]
  out <- RTMB::AD(numeric(n))
  for (k in seq_len(k_max)) {
    sel <- which(x == k)
    if (length(sel) == 0) next
    e <- at(eta, sel)
    if (k == 1) {
      val <- link$low(at(cuts[[1]], sel) - e)
    } else if (k == k_max) {
      val <- link$high(at(cuts[[k_max - 1]], sel) - e)
    } else {
      val <- link$mid(at(cuts[[k]], sel) - e, at(cuts[[k - 1]], sel) - e)
    }
    out[sel] <- val
  }
  if (any(!x %in% seq_len(k_max))) out[!x %in% seq_len(k_max)] <- -Inf
  out
}

# ---- obj$simulate()：jaba 自己的密度怎麼抽 ----
# RTMB 模擬時，標成 OBS() 的觀測值是 simref：密度寫入抽出的值（x[] <- 抽樣）並回傳 0（同 RTMB 的 dGenericSim）。
# 參數這時是一般數值。抽樣用 R 的亂數（obj$simulate() 照 set.seed()）
sim_fill <- function(x, draws) {
  x[] <- draws
  rep(0, length(x))
}

# 有限個類別 1..K：每個 k 用密度本身算 log P(x = k)，逐列抽一個類別（n 個）
draw_discrete <- function(n, n_cat, logp) {
  lp <- vapply(seq_len(n_cat), \(k) rep_len(as.numeric(logp(rep(k, n))), n), numeric(n))
  lp <- matrix(lp, n, n_cat)
  p <- exp(lp - apply(lp, 1, max))
  p <- p / rowSums(p)
  cum <- matrix(t(apply(p, 1, cumsum)), n, n_cat)
  u <- stats::runif(n)
  pmin(1 + rowSums(u > cum), n_cat)
}

sim_discrete <- function(x, n_cat, logp) sim_fill(x, draw_discrete(length(x), n_cat, logp))

# 每個離散密度的類別數（由參數決定）
sim_n_cat <- list(
  dcat = \(prob) length(prob),
  dcat_sum_one = \(prob) length(prob),
  dordlogit = \(eta, cut) length(cut) + 1,
  dordprobit = \(eta, cut) length(cut) + 1,
  dordlogit_cols = \(eta, ...) ...length() + 1,
  dordprobit_cols = \(eta, ...) ...length() + 1,
  dpcm = \(eta, cut, disc) length(cut) + 1,
  dpcm_cols = \(eta, disc, ...) ...length() + 1,
  dtppcm = \(eta, cut, disc) length(cut) + 1,
  dtppcm_cols = \(eta, ...) ...length() / 2 + 1,
  dcatlogit = \(z) length(z),
  dcatlogit_cols = \(...) ...length()
)

for (nm in names(sim_n_cat)) {
  vec_dist[[nm]] <- local({
    dens <- vec_dist[[nm]]
    n_cat <- sim_n_cat[[nm]]
    function(x, ...) {
      if (inherits(x, "simref")) return(sim_discrete(x, n_cat(...), \(k) dens(k, ...)))
      dens(x, ...)
    }
  })
}

# 連續（與計數）分配裡 RTMB 不會抽的
sim_draw <- list(
  # SHASHo：Z = sinh(tau * asinh((x - mu) / sigma) - nu) ~ N(0, 1)
  dshash = \(n, mu, sigma, nu, tau) mu + sigma * sinh((asinh(stats::rnorm(n)) + nu) / tau),
  # 非對稱 Laplace：u = (x - mu) / sigma 機率 1 - tau 為正（Exp(tau)），否則負（Exp(1 - tau)）
  dald = \(n, mu, sigma, tau) {
    pos <- stats::runif(n) > tau
    u <- ifelse(pos, stats::rexp(n, tau), -stats::rexp(n, 1 - tau))
    mu + sigma * u
  },
  # 逆 Gamma(shape, rate)：1 / x ~ Gamma(shape, rate = 1 / rate)（見 vec_dist$dinvgamma 的 scale）
  dinvgamma = \(n, shape, rate) 1 / stats::rgamma(n, shape, rate = 1 / rate),
  dzipois = \(n, lambda, zi) ifelse(stats::runif(n) < zi, 0, stats::rpois(n, lambda)),
  # 連結尺度上算的 Bernoulli／二項（probit、cloglog）
  dbern_probit = \(n, size = 1, eta) stats::rbinom(n, 1, stats::pnorm(eta)),
  dbin_probit = \(n, size, eta) stats::rbinom(n, size, stats::pnorm(eta)),
  dbern_cloglog = \(n, size = 1, eta) stats::rbinom(n, 1, 1 - exp(-exp(eta))),
  dbin_cloglog = \(n, size, eta) stats::rbinom(n, size, 1 - exp(-exp(eta)))
)

for (nm in names(sim_draw)) {
  vec_dist[[nm]] <- local({
    dens <- vec_dist[[nm]]
    draw <- sim_draw[[nm]]
    function(x, ...) {
      if (inherits(x, "simref")) {
        args <- lapply(list(...), as.numeric)
        return(sim_fill(x, do.call(draw, c(list(length(x)), args))))
      }
      dens(x, ...)
    }
  })
}
