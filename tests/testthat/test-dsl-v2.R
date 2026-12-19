# End-to-End DSL v2 Verification Suite for jaba (RTMB, strict = TRUE)
# Covers all 5 DSL v2 knives on the RTMB engine:
#   K1: 3-component mixture() + log_mix_k(), composable |> cut() |> fix()
#   K2: |> ordered(axis = ), multi_normal(sd = expr, corr = R) + lkj_corr()
#   K3: |> tie(map) (3D multi-group partial invariance) + coords
#   K4: markov() |> enumerate() (AD-safe RTMB Forward algorithm vs exact K^T)
#   K5: |> latent() + dsl_set_inference() / inference = list(...)

test_that("DSL v2 K1+K2 (RTMB): 3-component mixture() with ordered() fits in strict mode", {
  old_opt <- options(jaba.ir.strict = TRUE)
  on.exit(options(old_opt), add = TRUE)

  set.seed(42)
  y_mix <- c(rnorm(25, -2.5, 0.7), rnorm(35, 0.0, 0.7), rnorm(20, 2.5, 0.7))
  dat <- list(y = y_mix, alpha = c(2, 2, 2))
  m <- jaba_model({
    w ~ dirichlet(alpha)
    mu ~ normal(0, 3, dim = 3) |> ordered()
    sig ~ half_normal(2)
    y ~ mixture(w, normal(mu[1], sig), normal(mu[2], sig), normal(mu[3], sig), observed = TRUE)
  })
  fit <- suppressWarnings(suppressMessages(
    jaba(m, dat, method = "ml",
      inits = list(w = c(0.3, 0.4, 0.3), mu = c(-2, 0, 2), sig = 0.8))
  ))
  expect_equal(fit$opt$convergence, 0L)
  mu_hat <- as.numeric(jaba_values(fit)$mu)
  expect_true(all(diff(mu_hat) > 0))
  expect_lt(abs(mu_hat[1] - (-2.5)), 0.5)
  expect_lt(abs(mu_hat[3] - 2.5), 0.5)
})

test_that("DSL v2 K1 (RTMB): composable |> cut() |> fix() works in any pipe order", {
  old_opt <- options(jaba.ir.strict = TRUE)
  on.exit(options(old_opt), add = TRUE)

  set.seed(101)
  N <- 30L; J <- 4L
  th <- rnorm(N)
  a <- c(1.0, 1.2, 0.9, 1.1)
  b <- c(-0.8, -0.2, 0.3, 0.9)
  p <- rep(seq_len(N), each = J)
  it <- rep(seq_len(J), times = N)
  y <- rbinom(N * J, 1L, plogis(a[it] * (th[p] - b[it])))
  x <- rnorm(N)
  y2 <- rnorm(N, 0.6 * th + 0.4 * x, 0.7)
  dat <- list(y = y, person = p, item = it, y2 = y2, x = x,
    N = N, J = J, f_a = c(1, NA, NA, NA))
  m <- jaba_model({
    a ~ normal(1, 2, dim = J) |> cut() |> fix(f_a)
    b ~ normal(0, 3, dim = J) |> cut()
    beta ~ normal(0, 2)
    sig ~ half_normal(2)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
    y2 ~ normal(beta * theta, sig, observed = TRUE)
  })
  fit <- suppressWarnings(suppressMessages(jaba(m, dat, method = "ml")))
  expect_s3_class(fit, "jaba_cut")
  expect_true(is.finite(coef(fit)["beta"]))
})

test_that("DSL v2 K2+K3+K5 (RTMB): 3D GRM with coords, ordered(axis=), tie(), latent(), dsl_set_inference()", {
  old_opt <- options(jaba.ir.strict = TRUE)
  on.exit(options(old_opt), add = TRUE)

  set.seed(7)
  N <- 40L; J <- 4L; K <- 2L; G <- 2L
  grp_p <- rep(1:2, each = N / 2L)
  th <- rnorm(N)
  cut_true <- array(0, dim = c(J, K, G))
  cut_true[1, , ] <- c(-1.0, 1.0)
  cut_true[2, , ] <- c(-0.5, 0.8)
  cut_true[3, , ] <- c(-0.8, 0.6)
  cut_true[4, , 1] <- c(-1.2, 0.2)
  cut_true[4, , 2] <- c(-0.2, 1.2)
  p <- rep(seq_len(N), each = J)
  it <- rep(seq_len(J), times = N)
  g <- grp_p[p]
  y <- integer(length(p))
  for (r in seq_along(p)) {
    cc <- cut_true[it[r], , g[r]]
    p_le <- plogis(cc - th[p[r]])
    probs <- c(p_le[1], p_le[2] - p_le[1], 1 - p_le[2])
    y[r] <- sample.int(3L, 1L, prob = pmax(probs, 1e-6))
  }
  tie_3d <- array(NA_character_, dim = c(J, K, G))
  for (jj in 1:3) for (kk in 1:K) tie_3d[jj, kk, ] <- paste0("inv_", jj, "_", kk)
  coords <- list(person = paste0("P", 1:N), item = paste0("I", 1:J),
    step = c("s1", "s2"), group = c("G1", "G2"))
  dat <- list(y = y, person = p, item = it, group = g, tie_3d = tie_3d)

  m <- jaba_model({
    cut ~ normal(0, 4, dim = c("item", "step", "group")) |> ordered(axis = "step") |> tie(tie_3d)
    theta ~ normal(0, 1, dim = "person") |> latent()
    y ~ ordered_logistic(theta[person], cut[item, , group], observed = TRUE)
  })
  m_q <- dsl_set_inference(m, theta = list("quadrature", points = 7L))
  fit_q <- suppressWarnings(suppressMessages(jaba(m_q, dat, method = "ml", coords = coords)))
  fit_l <- suppressWarnings(suppressMessages(jaba(m, dat, method = "ml", coords = coords,
    inference = list(theta = "laplace"))))
  expect_true(is.finite(as.numeric(logLik(fit_q))))
  expect_true(is.finite(as.numeric(logLik(fit_l))))
  expect_equal(length(jaba_values(fit_q)$cut_free), 10L)
})

test_that("DSL v2 K2 (RTMB): multi_normal(sd = exp(log_s), corr = R) + lkj_corr()", {
  old_opt <- options(jaba.ir.strict = TRUE)
  on.exit(options(old_opt), add = TRUE)

  set.seed(11)
  N <- 80L
  S_true <- matrix(c(1.5^2, 1.5 * 2.0 * 0.6, 1.5 * 2.0 * 0.6, 2.0^2), 2, 2)
  L_true <- t(chol(S_true))
  Y <- t(L_true %*% matrix(rnorm(2 * N), 2, N))
  dat <- list(Y = Y, N = N, mu0 = c(0, 0))
  m <- jaba_model({
    log_s ~ normal(0, 1, dim = 2)
    R ~ lkj_corr(2, dim = 2)
    Y ~ multi_normal(mu0, sd = exp(log_s), corr = R, observed = TRUE)
  })
  fit <- suppressWarnings(suppressMessages(jaba(m, dat, method = "ml")))
  expect_equal(fit$opt$convergence, 0L)
  vals <- jaba_values(fit)
  sd_hat <- exp(as.numeric(vals$log_s))
  expect_lt(abs(sd_hat[1] - 1.5), 0.35)
  expect_lt(abs(sd_hat[2] - 2.0), 0.35)
  expect_lt(abs(vals$R[1, 2] - 0.6), 0.25)
})

test_that("DSL v2 K4 (RTMB): markov() |> enumerate() Forward algorithm matches brute-force K^T", {
  old_opt <- options(jaba.ir.strict = TRUE)
  on.exit(options(old_opt), add = TRUE)

  set.seed(19)
  N <- 25L; Tt <- 4L; K <- 2L; J <- 3L
  pi0_t <- c(0.6, 0.4)
  A_t <- matrix(c(0.8, 0.2, 0.3, 0.7), K, K, byrow = TRUE)
  eta_t <- matrix(c(-1.2, -0.8, -1.0, 1.1, 0.9, 1.3), K, J, byrow = TRUE)
  Z <- matrix(0L, N, Tt)
  for (i in seq_len(N)) {
    Z[i, 1] <- sample.int(K, 1L, prob = pi0_t)
    for (t in 2:Tt) Z[i, t] <- sample.int(K, 1L, prob = A_t[Z[i, t - 1], ])
  }
  grid <- expand.grid(i = seq_len(N), t = seq_len(Tt), j = seq_len(J))
  y <- rbinom(nrow(grid), 1L, plogis(eta_t[cbind(Z[cbind(grid$i, grid$t)], grid$j)]))
  dat <- list(y = y, pid = grid$i, tid = grid$t, item = grid$j,
    N = N, Tt = Tt, K = K, J = J, alpha = c(2, 2))
  m <- jaba_model({
    pi0 ~ dirichlet(alpha)
    A ~ dirichlet(alpha, dim = K)
    eta ~ normal(0, 2, dim = c(K, J))
    z ~ markov(pi0, A, dim = c(N, Tt)) |> enumerate()
    y ~ bernoulli(logit = eta[z[pid, tid], item], observed = TRUE)
  })
  mod <- jaba(m, dat, method = NULL, inits = list(pi0 = pi0_t, A = A_t, eta = eta_t))
  nll_fwd <- as.numeric(mod$obj$fn(mod$obj$par))

  paths <- as.matrix(do.call(expand.grid, rep(list(seq_len(K)), Tt)))
  ll_exact <- 0
  for (i in seq_len(N)) {
    lps <- numeric(nrow(paths))
    for (r in seq_len(nrow(paths))) {
      st <- paths[r, ]
      lp <- log(pi0_t[st[1]]) + sum(log(A_t[cbind(st[-Tt], st[-1])]))
      idx_i <- which(grid$i == i)
      p_ij <- plogis(eta_t[cbind(st[grid$t[idx_i]], grid$j[idx_i])])
      lp <- lp + sum(dbinom(y[idx_i], 1L, p_ij, log = TRUE))
      lps[r] <- lp
    }
    m_lp <- max(lps)
    ll_exact <- ll_exact + m_lp + log(sum(exp(lps - m_lp)))
  }
  expect_lt(abs(nll_fwd - (-ll_exact)), 1e-11)

  fit <- suppressWarnings(suppressMessages(
    jaba(m, dat, method = "ml", inits = list(pi0 = pi0_t, A = A_t, eta = eta_t))
  ))
  expect_equal(fit$opt$convergence, 0L)
})

# --- Adversarial Audit Regression Tests (E34) ---

test_that("Audit #1 & #10 (RTMB): markov() MVN emission, row-loop emission, and post_class match exact K^T", {
  old_opt <- options(jaba.ir.strict = TRUE)
  on.exit(options(old_opt), add = TRUE)

  # MVN LTA (N = 8, T = 3, K = 2, P = 2)
  set.seed(101)
  N <- 8L; Tt <- 3L; K <- 2L; P <- 2L
  pi0 <- c(0.6, 0.4)
  A <- matrix(c(0.8, 0.2, 0.3, 0.7), K, K, byrow = TRUE)
  mu <- matrix(c(-1.0, -0.5, 1.2, 0.8), K, P, byrow = TRUE)
  Sig <- matrix(c(1.0, 0.3, 0.3, 1.2), P, P)
  L <- t(chol(Sig))
  Z <- matrix(0L, N, Tt)
  for (i in seq_len(N)) {
    Z[i, 1] <- sample.int(K, 1L, prob = pi0)
    for (t in 2:Tt) Z[i, t] <- sample.int(K, 1L, prob = A[Z[i, t - 1], ])
  }
  grid <- expand.grid(pid = seq_len(N), tid = seq_len(Tt))
  Y <- matrix(0, nrow(grid), P)
  for (r in seq_len(nrow(grid))) Y[r, ] <- mu[Z[grid$pid[r], grid$tid[r]], ] + as.numeric(L %*% rnorm(P))
  dat <- list(Y = Y, pid = grid$pid, tid = grid$tid, N = N, Tt = Tt, K = K, P = P,
    alpha = c(2, 2), S0 = diag(P))
  m_mvn <- jaba_model({
    pi0 ~ dirichlet(alpha)
    A ~ dirichlet(alpha, dim = K)
    mu ~ normal(0, 3, dim = c(K, P))
    Sig ~ inv_wishart(P + 2, S0)
    z ~ markov(pi0, A, dim = c(N, Tt)) |> enumerate()
    Y ~ multi_normal(mu[z[pid, tid], ], Sig, observed = TRUE)
  })
  mod <- jaba(m_mvn, dat, method = NULL, inits = list(pi0 = pi0, A = A, mu = mu, Sig = Sig))
  nll_rtmb <- as.numeric(mod$obj$fn(mod$obj$par))

  # Exact brute-force K^T + posterior marginals
  dmvn <- function(x, m, S) {
    R <- chol(S)
    z <- backsolve(R, x - m, transpose = TRUE)
    -0.5 * (length(x) * log(2 * pi) + 2 * sum(log(diag(R))) + sum(z^2))
  }
  paths <- as.matrix(do.call(expand.grid, rep(list(seq_len(K)), Tt)))
  ll_ex <- 0
  pc_ex <- array(0, dim = c(N, Tt, K))
  for (i in seq_len(N)) {
    lps <- numeric(nrow(paths))
    for (r in seq_len(nrow(paths))) {
      st <- paths[r, ]
      lp <- log(pi0[st[1]]) + sum(log(A[cbind(st[-Tt], st[-1])]))
      for (t in seq_len(Tt)) {
        row_it <- which(grid$pid == i & grid$tid == t)
        lp <- lp + dmvn(Y[row_it, ], mu[st[t], ], Sig)
      }
      lps[r] <- lp
    }
    ml <- max(lps)
    lse <- ml + log(sum(exp(lps - ml)))
    ll_ex <- ll_ex + lse
    w_p <- exp(lps - lse)
    for (t in seq_len(Tt)) for (k in seq_len(K)) pc_ex[i, t, k] <- sum(w_p[paths[, t] == k])
  }
  expect_lt(abs(nll_rtmb - (-ll_ex)), 1e-11)

  # Exact post_class via Forward-Backward in RTMB REPORT
  pc_rtmb <- mod$obj$report(mod$obj$par)$post_class
  expect_equal(dim(pc_rtmb), c(N, Tt, K))
  expect_lt(max(abs(pc_rtmb - pc_ex)), 1e-12)

  # Row-loop emission with custom registered function
  jaba_register(fun = list(test_shift_mk = function(v) v + 0.1))
  y1 <- Y[, 1]
  dat_rl <- list(y = y1, pid = grid$pid, tid = grid$tid, N = N, Tt = Tt, K = K, alpha = c(2, 2))
  m_rl <- jaba_model({
    pi0 ~ dirichlet(alpha)
    A ~ dirichlet(alpha, dim = K)
    mu1 ~ normal(0, 3, dim = K)
    s ~ half_normal(2)
    z ~ markov(pi0, A, dim = c(N, Tt)) |> enumerate()
    y ~ normal(test_shift_mk(mu1[z[pid, tid]]), s, observed = TRUE)
  })
  mod_rl <- jaba(m_rl, dat_rl, method = NULL, inits = list(pi0 = pi0, A = A, mu1 = c(-1, 1), s = 1))
  nll_rl <- as.numeric(mod_rl$obj$fn(mod_rl$obj$par))
  ll_rl_ex <- 0
  for (i in seq_len(N)) {
    lps <- numeric(nrow(paths))
    for (r in seq_len(nrow(paths))) {
      st <- paths[r, ]
      lp <- log(pi0[st[1]]) + sum(log(A[cbind(st[-Tt], st[-1])]))
      for (t in seq_len(Tt)) {
        row_it <- which(grid$pid == i & grid$tid == t)
        lp <- lp + dnorm(y1[row_it], c(-1, 1)[st[t]] + 0.1, 1, log = TRUE)
      }
      lps[r] <- lp
    }
    ml <- max(lps)
    ll_rl_ex <- ll_rl_ex + ml + log(sum(exp(lps - ml)))
  }
  expect_lt(abs(nll_rl - (-ll_rl_ex)), 1e-11)
})

test_that("Audit #3 & #9 (RTMB): ordered() summary marks est_orig NA, labels match block order, positive priors get positive inits", {
  old_opt <- options(jaba.ir.strict = TRUE)
  on.exit(options(old_opt), add = TRUE)

  # Positive prior + ordered()
  set.seed(12)
  y_ord <- sample.int(4L, 60L, replace = TRUE)
  m_pos <- jaba_model({
    cut ~ gamma(2, 1, dim = 3) |> ordered()
    y ~ ordered_logistic(0, cut, observed = TRUE)
  })
  mod_pos <- jaba(m_pos, list(y = y_ord), method = NULL, bayes = TRUE)
  expect_true(is.finite(as.numeric(mod_pos$obj$fn(mod_pos$obj$par))))

  fit_pos <- suppressWarnings(suppressMessages(jaba(m_pos, list(y = y_ord), method = "ml")))
  sm <- summary(fit_pos)
  expect_true(all(is.na(sm$est_orig)))
  expect_true("ordered_par" %in% names(fit_pos$model$layers))

  # 3D ordered(axis = 2) labels follow block order (not scrambled column-major)
  m_3d <- jaba_model({
    cut ~ normal(0, 5, dim = c(2, 3, 2)) |> ordered(axis = 2)
    y ~ ordered_logistic(0, cut[it, , grp], observed = TRUE)
  })
  dat_3d <- list(y = rep(1:4, 4), it = rep(1:2, 8), grp = rep(1:2, each = 8))
  mod_3d <- jaba(m_3d, dat_3d, method = NULL)
  labs <- jaba:::outer_labels(mod_3d)
  expect_equal(labs[1:3], c("cut[1, 1, 1]", "log_gap(cut[1, 2, 1])", "log_gap(cut[1, 3, 1])"))
})

test_that("Audit #6 & #7 (RTMB): tie() |> cut() and cut() + Stage-2-only inference work cleanly", {
  old_opt <- options(jaba.ir.strict = TRUE)
  on.exit(options(old_opt), add = TRUE)

  set.seed(33)
  G <- 4L; N <- 40L; J <- 4L
  sch <- rep(seq_len(G), each = N / G)
  u_t <- rnorm(G, 0, 0.5)
  th <- rnorm(N, u_t[sch], 0.8)
  b <- c(-0.6, -0.6, 0.2, 0.8)
  p <- rep(seq_len(N), each = J)
  it <- rep(seq_len(J), times = N)
  y <- rbinom(N * J, 1L, plogis(th[p] - b[it]))
  dat <- list(y = y, p = p, it = it, sch = sch, N = N, J = J, G = G,
    tie_b = c(1L, 1L, 2L, 3L))
  m <- jaba_model({
    b ~ normal(0, 3, dim = J) |> tie(tie_b) |> cut(se = "corrected")
    su ~ half_normal(2)
    sw ~ half_normal(2)
    u ~ normal(0, su, dim = G) |> latent()
    theta ~ normal(u[sch], sw, dim = N) |> latent()
    y ~ bernoulli(logit = theta[p] - b[it], observed = TRUE)
  })
  fit <- suppressWarnings(suppressMessages(
    jaba(m, dat, method = "ml", inference = list(u = "laplace", theta = list("quadrature", points = 5L)))
  ))
  expect_s3_class(fit, "jaba_cut")
  expect_true(all(is.finite(coef(fit))))
})


# --- Carbon Full-Stack Adversarial Audit Regressions (E35) ---

test_that("Carbon P0-5 & P1-5 (RTMB): factor/character coords indexing and mixture() with NA observed outcomes", {
  old_opt <- options(jaba.ir.strict = TRUE)
  on.exit(options(old_opt), add = TRUE)

  # P0-5: non-alphabetical coords with factor/character index in quadrature()
  set.seed(101)
  coords <- list(person = c("Bob", "Alice", "Carol"), item = c("Q2", "Q1"))
  grid <- expand.grid(p = coords$person, it = coords$item, stringsAsFactors = FALSE)
  p_true <- c(Bob = 1.5, Alice = -1.5, Carol = 0.0)
  b_true <- c(Q2 = -0.5, Q1 = 0.5)
  y <- rnorm(nrow(grid), p_true[grid$p] - b_true[grid$it], 0.3)
  m_fac <- jaba_model({
    b ~ normal(0, 3, dim = "item")
    s ~ half_normal(2)
    theta ~ normal(0, 1, dim = "person") |> quadrature(points = 7)
    y ~ normal(theta[p] - b[it], s, observed = TRUE)
  })
  fit_chr <- suppressWarnings(suppressMessages(
    jaba(m_fac, list(p = grid$p, it = grid$it, y = y), method = "ml", coords = coords)
  ))
  fit_fac <- suppressWarnings(suppressMessages(
    jaba(m_fac, list(p = factor(grid$p), it = factor(grid$it), y = y), method = "ml", coords = coords)
  ))
  expect_equal(as.numeric(logLik(fit_chr)), as.numeric(logLik(fit_fac)), tolerance = 1e-10)
  expect_equal(unname(coef(fit_chr)), unname(coef(fit_fac)), tolerance = 1e-8)

  # P1-5: mixture(..., observed = TRUE) with NA in y matches non-NA subset exactly
  y_mix <- c(-2.1, -1.8, NA_real_, 2.0, 2.3, NA_real_)
  m_mix <- jaba_model({
    w ~ dirichlet(c(2, 2))
    mu ~ normal(0, 5, dim = 2) |> ordered()
    y ~ mixture(w, normal(mu[1], 1), normal(mu[2], 1), observed = TRUE)
  })
  mod_na <- jaba(m_mix, list(y = y_mix), method = NULL, inits = list(w = c(0.5, 0.5), mu = c(-2, 2)))
  mod_ok <- jaba(m_mix, list(y = y_mix[!is.na(y_mix)]), method = NULL, inits = list(w = c(0.5, 0.5), mu = c(-2, 2)))
  expect_equal(as.numeric(mod_na$obj$fn(mod_na$obj$par)), as.numeric(mod_ok$obj$fn(mod_ok$obj$par)), tolerance = 1e-12)
})

test_that("Carbon P1-1, P1-4, P1-6, P2-2 (RTMB): positive ordered() constraint, 3D markov LCA summary, tie() inits, and cut() strict env", {
  old_opt <- options(jaba.ir.strict = TRUE)
  on.exit(options(old_opt), add = TRUE)

  # P1-1: positive prior + ordered() enforces s[1] > 0 even when data pulls s[1] negative under ML
  y_pull <- c(-3.0, -2.5, -2.0, 0.5, 1.0)
  m_pos_ord <- jaba_model({
    s ~ lognormal(0, 1, dim = 2) |> ordered()
    y ~ normal(s[grp], 0.5, observed = TRUE)
  })
  fit_po <- suppressWarnings(suppressMessages(
    jaba(m_pos_ord, list(y = y_pull, grp = c(1L, 1L, 1L, 2L, 2L)), method = "ml")
  ))
  s_hat <- jaba_values(fit_po)$s
  expect_gt(s_hat[1L], 0)
  expect_gt(s_hat[2L], s_hat[1L])

  # Bad user inits on positive ordered() fail fast instead of being silently overwritten
  expect_error(
    jaba(m_pos_ord, list(y = y_pull, grp = c(1L, 1L, 1L, 2L, 2L)), method = NULL, inits = list(s = c(-1, 1))),
    "strictly positive"
  )

  # P1-4: 3D markov() |> enumerate() works in warn_identical_classes and jaba_lca_summary
  set.seed(102)
  N <- 10L; Tt <- 3L; K <- 2L
  grid <- expand.grid(pid = seq_len(N), tid = seq_len(Tt))
  y_mk <- ifelse(grid$pid <= 5L, rnorm(nrow(grid), -2, 0.5), rnorm(nrow(grid), 2, 0.5))
  m_mk <- jaba_model({
    pi0 ~ dirichlet(c(2, 2))
    A ~ dirichlet(c(2, 2), dim = 2)
    mu ~ normal(0, 3, dim = 2) |> ordered()
    z ~ markov(pi0, A, dim = c(N, Tt)) |> enumerate()
    y ~ normal(mu[z[pid, tid]], 0.6, observed = TRUE)
  })
  fit_mk <- suppressWarnings(suppressMessages(
    jaba(m_mk, list(y = y_mk, pid = grid$pid, tid = grid$tid, N = N, Tt = Tt), method = "ml",
      inits = list(pi0 = c(0.5, 0.5), A = matrix(c(0.8, 0.2, 0.2, 0.8), 2, 2, byrow = TRUE), mu = c(-1.5, 1.5)))
  ))
  lca_sm <- jaba_lca_summary(fit_mk)
  expect_s3_class(lca_sm, "jaba_lca_summary")
  expect_equal(lca_sm$n, N)
  expect_equal(sum(lca_sm$classes$modal_n), N * Tt)

  # P1-6: user inits supplied under |> tie() declared variable name map to <var>_free
  m_tie_in <- jaba_model({
    b ~ normal(0, 3, dim = 3) |> tie(c(1, 1, 2))
    y ~ normal(b[idx], 1, observed = TRUE)
  })
  mod_ti <- jaba(m_tie_in, list(y = c(1, 1, 2), idx = 1:3), method = NULL, inits = list(b = c(0.7, 0.7, -0.4)))
  expect_equal(unname(mod_ti$obj$par), c(0.7, -0.4), tolerance = 1e-12)
  expect_error(
    jaba(m_tie_in, list(y = c(1, 1, 2), idx = 1:3), method = NULL, inits = list(b = c(0.7, 0.9, -0.4))),
    "different starting values to tied elements"
  )

  # P2-2: cut() option symbol in data resolves without leaking caller env in strict mode
  m_cut_d <- jaba_model({
    a ~ normal(0, 2) |> cut(draws = D_in_data, se = "naive")
    b ~ normal(0, 2)
    y1 ~ normal(a, 1, observed = TRUE)
    y2 ~ normal(a + b, 1, observed = TRUE)
  })
  mods_cd <- jaba:::cut_modules(m_cut_d, list(y1 = rnorm(8), y2 = rnorm(8), D_in_data = 12L))
  expect_equal(mods_cd$draws, 12L)
})
