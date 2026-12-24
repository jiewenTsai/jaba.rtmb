# 有範圍的先驗與資料（lower =、upper =、uniform、ordered）。對照值全部手寫：stats 的密度、分佈函數與格點積分
trq <- function(e) suppressWarnings(suppressMessages(e))
set.seed(11)
tr_j <- 6L
tr_d <- list(item = rep(seq_len(tr_j), 8), J = tr_j, lo1 = 0.4, lo = seq(0.1, 0.35, length.out = tr_j),
  hi = seq(0.4, 0.9, length.out = tr_j))
tr_d$y <- stats::rnorm(length(tr_d$item), seq(0, 1.2, length.out = tr_j)[tr_d$item], 1)
tr_mean <- as.numeric(tapply(tr_d$y, tr_d$item, mean))

# y ~ normal(b[item], 1)，b 的先驗換著用：每題的眾數可以各自用 optimize() 找。
# 正值先驗的眾數在 log 尺度（jac = log b），beta 在 logit 尺度
tr_prior <- function(prior) {
  eval(parse(text = sprintf("jaba.ir::jaba_model({ b ~ %s; y ~ normal(b[item], 1, observed = TRUE) })", prior)))
}
tr_hand <- function(ld, lo, hi, jac = \(b) 0) {
  lo <- rep_len(lo, tr_j)
  hi <- rep_len(hi, tr_j)
  vapply(seq_len(tr_j), \(j) {
    f <- \(b) stats::dnorm(tr_mean[j], b, 1 / sqrt(8), log = TRUE) + ld(b) + jac(b)
    stats::optimize(f, c(lo[j], hi[j]), maximum = TRUE, tol = 1e-10)$maximum
  }, numeric(1))
}
tr_cases <- list(
  list("normal(0, 1, lower = -0.2, upper = 0.3, dim = J)", \(b) stats::dnorm(b, log = TRUE), -0.2, 0.3),
  list("normal(0, 1, lower = lo, upper = hi, dim = J)", \(b) stats::dnorm(b, log = TRUE), tr_d$lo, tr_d$hi),
  list("normal(0, 1, lower = lo1, dim = J)", \(b) stats::dnorm(b, log = TRUE), 0.4, 9),
  list("student_t(4, 0, 1, upper = hi, dim = J)", \(b) stats::dt(b, 4, log = TRUE), -9, tr_d$hi),
  list("uniform(lo, 0.8, dim = J)", \(b) 0 * b, tr_d$lo, 0.8),
  list("lognormal(0, 0.7, lower = 0.5, dim = J)", \(b) stats::dlnorm(b, 0, 0.7, log = TRUE), 0.5, 9, log),
  list("lognormal(0, 0.7, upper = 0.4, dim = J)", \(b) stats::dlnorm(b, 0, 0.7, log = TRUE), 1e-8, 0.4, log),
  list("gamma(2, 2, lower = lo, upper = hi, dim = J)", \(b) stats::dgamma(b, 2, 2, log = TRUE), tr_d$lo, tr_d$hi, log),
  list("exponential(1, lower = 0.5, dim = J)", \(b) stats::dexp(b, 1, log = TRUE), 0.5, 9, log),
  list("beta(2, 3, lower = 0.3, upper = 0.5, dim = J)", \(b) stats::dbeta(b, 2, 3, log = TRUE), 0.3, 0.5))

test_that("the posterior mode stays inside the bounds of the prior, for every distribution that takes them", {
  for (cs in tr_cases) {
    f <- trq(jaba(tr_prior(cs[[1]]), data = tr_d, method = "map"))
    b <- as.numeric(jaba_values(f)$b)
    jac <- if (length(cs) > 4) cs[[5]] else if (startsWith(cs[[1]], "beta")) \(b) log(b) + log1p(-b) else \(b) 0
    expect_true(all(b >= rep_len(cs[[3]], tr_j) - 1e-6 & b <= rep_len(cs[[4]], tr_j) + 1e-6), label = cs[[1]])
    expect_equal(b, tr_hand(cs[[2]], cs[[3]], cs[[4]], jac), tolerance = 2e-4, label = cs[[1]])
    ll <- sum(stats::dnorm(tr_d$y, b[tr_d$item], 1, log = TRUE))
    expect_equal(as.numeric(logLik(f)), ll, tolerance = 1e-7, label = cs[[1]])
  }
})

test_that("a bound computed from the data, and starting values outside the range, work", {
  m <- jaba.ir::jaba_model({
    low <- lo * 2
    b ~ normal(0, 1, lower = low, dim = J)
    y ~ normal(b[item], 1, observed = TRUE)
  })
  want <- tr_hand(\(b) stats::dnorm(b, log = TRUE), 2 * tr_d$lo, 9)
  expect_equal(as.numeric(jaba_values(trq(jaba(m, data = tr_d, method = "map")))$b), want, tolerance = 2e-4)
  expect_message(f <- jaba(m, data = tr_d, method = "map", inits = list(b = rep(-3, tr_j))), "outside the range")
  expect_equal(as.numeric(jaba_values(f)$b), want, tolerance = 2e-4)
})

test_that("draws and the ELGM summary respect the bounds and have the moments of the bounded posterior", {
  d <- list(y = c(0.1, 0.4, -0.3, 0.9), n = 4L)
  m <- jaba.ir::jaba_model({
    b ~ normal(0, 1, lower = 0.2, upper = 1.1)
    y ~ normal(b, 1, dim = n, observed = TRUE)
  })
  x <- seq(0.2, 1.1, length.out = 20001)
  w <- stats::dnorm(x) * stats::dnorm(mean(d$y), x, 0.5)
  w <- w / sum(w)
  e <- trq(jaba_elgm(m, d))
  expect_equal(e$summary$mean, sum(w * x), tolerance = 0.01)
  mc <- trq(jaba_mcmc(m, d, iter = 6000, warmup = 1000, chains = 2, seed = 1))
  expect_true(all(mc$draws >= 0.2 & mc$draws <= 1.1))
  expect_equal(mean(mc$draws), sum(w * x), tolerance = 0.03)
  expect_equal(stats::sd(mc$draws), sqrt(sum(w * x^2) - sum(w * x)^2), tolerance = 0.05)
})

test_that("the truncation constant is right when the parameters of the distribution are estimated", {
  # 目標函數對手寫的截斷密度，數值與梯度；界限是數字或向量，一端或兩端
  n <- 5L
  lo <- c(0.1, 0.3, 0.2, 0.05, 0.25)
  hi <- c(0.7, 0.9, 0.95, 0.6, 0.8)
  y <- c(0.3, 0.5, 0.6, 0.2, 0.7)
  dists <- list(
    list("dnorm(p, sd = q)", \(x, p, q) stats::dnorm(x, p, q, log = TRUE), \(x, p, q) stats::pnorm(x, p, q)),
    list("dlnorm(p, sdlog = q)", \(x, p, q) stats::dlnorm(x, p, q, log = TRUE), \(x, p, q) stats::plnorm(x, p, q)),
    list("dgamma(p, rate = q)", \(x, p, q) stats::dgamma(x, p, q, log = TRUE), \(x, p, q) stats::pgamma(x, p, q)),
    list("dbeta(p, q)", \(x, p, q) stats::dbeta(x, p, q, log = TRUE), \(x, p, q) stats::pbeta(x, p, q)),
    list("dexp(p * q)", \(x, p, q) stats::dexp(x, p * q, log = TRUE), \(x, p, q) stats::pexp(x, p * q)),
    list("dlogis(p, scale = q)", \(x, p, q) stats::dlogis(x, p, q, log = TRUE), \(x, p, q) stats::plogis(x, p, q)),
    list("dweib(p, scale = q)", \(x, p, q) stats::dweibull(x, p, q, log = TRUE), \(x, p, q) stats::pweibull(x, p, q)),
    list("dt(p, sigma = q, df = 5)", \(x, p, q) stats::dt((x - p) / q, 5, log = TRUE) - log(q),
      \(x, p, q) stats::pt((x - p) / q, 5)))
  bounds <- list("0.05, 0.99" = list(0.05, 0.99), "lo[i], hi[i]" = list(lo, hi), "lo[i], " = list(lo, Inf),
    ", hi[i]" = list(-Inf, hi))
  # p = 0.9 也是一個界限：界限剛好在位置參數上時梯度也要對
  at <- c(0.9, 1.3)
  for (ds in dists) for (b in names(bounds)) {
    txt <- sprintf("{ p ~ dunif(0, 5); q ~ dunif(0, 5); for (i in 1:n) y[i] ~ T(%s, %s) }", ds[[1]], b)
    md <- trq(jaba.rtmb:::jaba_build_code(parse(text = txt)[[1]], data = list(y = y), constants = list(n = n, lo = lo, hi = hi),
      inits = list(p = 1, q = 1), fixed = c("p", "q"), bayes = FALSE))
    hand <- \(v) -sum(ds[[2]](y, v[1], v[2]) - log(ds[[3]](bounds[[b]][[2]], v[1], v[2]) - ds[[3]](bounds[[b]][[1]], v[1], v[2])))
    expect_equal(as.numeric(md$obj$fn(at)), hand(at), tolerance = 1e-8, label = paste(ds[[1]], b))
    num <- vapply(1:2, \(k) (hand(at + 1e-5 * (1:2 == k)) - hand(at - 1e-5 * (1:2 == k))) / 2e-5, numeric(1))
    expect_equal(as.numeric(md$obj$gr(at)), num, tolerance = 1e-5, label = paste(ds[[1]], b, "gradient"))
  }
})

test_that("bounded parameters with an estimated scale use the right constant", {
  # b[j] 有界，它的 SD tau 也估計：聯合密度的常數隨 tau 改變
  txt <- quote({
    tau ~ dexp(1)
    for (j in 1:J) b[j] ~ T(dnorm(0, sd = tau), lo[j], 0.6)
    for (i in 1:n) y[i] ~ dnorm(b[item[i]], sd = 1)
  })
  cons <- list(J = tr_j, n = length(tr_d$y), item = tr_d$item, lo = tr_d$lo)
  md <- trq(jaba.rtmb:::jaba_build_code(txt, data = list(y = tr_d$y), constants = cons,
    inits = list(tau = 1, b = rep(0.5, tr_j)), fixed = c("tau", "b"), log_par = "tau", bayes = TRUE))
  hand <- function(lt, b) {
    s <- exp(lt)
    -(stats::dexp(s, 1, log = TRUE) + lt + sum(stats::dnorm(tr_d$y, b[tr_d$item], 1, log = TRUE)) +
      sum(stats::dnorm(b, 0, s, log = TRUE) - log(stats::pnorm(0.6, 0, s) - stats::pnorm(tr_d$lo, 0, s))))
  }
  b <- seq(0.36, 0.55, length.out = tr_j)
  for (lt in c(-2, 0, 1.5)) {
    par <- ifelse(names(md$obj$par) == "tau", lt, 0)
    par[names(md$obj$par) == "b"] <- b
    expect_equal(as.numeric(md$obj$fn(par)), hand(lt, b), tolerance = 1e-9)
  }
  expect_equal(unname(md$lower[names(md$obj$par) == "b"]), tr_d$lo, tolerance = 1e-6)
  expect_equal(unname(md$upper[names(md$obj$par) == "b"]), rep(0.6, tr_j), tolerance = 1e-6)
})

test_that("far in the tail the constant stays finite", {
  mass <- \(d, ...) jaba.rtmb:::log_mass_fun(jaba.rtmb:::log_mass_table[[d]])(...)
  expect_equal(mass("dnorm", 40, Inf, mean = 0, sd = 1), stats::pnorm(40, lower.tail = FALSE, log.p = TRUE))
  expect_equal(mass("dnorm", 30, 31, mean = 0, sd = 1), stats::pnorm(30, lower.tail = FALSE, log.p = TRUE), tolerance = 1e-10)
  expect_equal(mass("dnorm", -31, -30, mean = 0, sd = 1), stats::pnorm(-30, log.p = TRUE), tolerance = 1e-10)
  expect_equal(mass("dexp", 900, 901, rate = 1), -900 + log(1 - exp(-1)))
  expect_equal(mass("dgamma", 800, Inf, shape = 2, scale = 1), stats::pgamma(800, 2, lower.tail = FALSE, log.p = TRUE))
})

set.seed(1)
tr_n <- 30L
tr_p <- list(person = rep(seq_len(tr_n), tr_j), item = rep(seq_len(tr_j), each = tr_n), N = tr_n, J = tr_j)
tr_th <- stats::rnorm(tr_n)
tr_p$y <- stats::rbinom(tr_n * tr_j, 1, stats::plogis(tr_th[tr_p$person] - seq(-1, 1, length.out = tr_j)[tr_p$item]))
tr_lse <- \(m) {
  top <- apply(m, 1, max)
  top + log(rowSums(exp(m - top)))
}
# 每人一個潛在變數的邊際對數概似：f(t) 是每筆資料的對數密度，lp(t) 是 t 的對數先驗
tr_marg <- function(d, f, lp = \(t) stats::dnorm(t, log = TRUE), lo = -9, hi = 9, n = 4001) {
  h <- (hi - lo) / n
  g <- lo + h * (seq_len(n) - 0.5)
  sum(tr_lse(vapply(g, \(t) rowsum(f(t), d$person)[, 1] + lp(t), numeric(d$N)))) + d$N * log(h)
}
tr_bern <- \(y, eta) stats::plogis(ifelse(y == 1, eta, -eta), log.p = TRUE)

test_that("an outcome truncated at a vector of the data has the likelihood of the truncated density", {
  d <- tr_p
  d$cens <- seq(-2, -1, length.out = length(d$person))
  set.seed(4)
  mu <- tr_th[d$person] - seq(-1, 1, length.out = tr_j)[d$item]
  d$y <- mu + 0.7 * stats::qnorm(stats::runif(length(mu), stats::pnorm((d$cens - mu) / 0.7), 1))
  m <- jaba.ir::jaba_model({
    b ~ normal(0, 2, dim = J)
    s ~ half_normal(1)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 21)
    y ~ normal(theta[person] - b[item], s, lower = cens, observed = TRUE)
  })
  f <- trq(jaba(m, data = d, method = "map"))
  v <- jaba_values(f)
  hand <- tr_marg(d, \(t) stats::dnorm(d$y, t - v$b[d$item], v$s, log = TRUE) -
    stats::pnorm(d$cens, t - v$b[d$item], v$s, lower.tail = FALSE, log.p = TRUE))
  expect_equal(as.numeric(logLik(f)), hand, tolerance = 1e-5)
})

test_that("censored rows of a truncated outcome divide by the truncation mass too", {
  y <- c(0.2, 0.7, 1.1, NA, NA)
  txt <- quote({
    mu ~ dnorm(0, sd = 5)
    for (i in 1:n) {
      y[i] ~ T(dnorm(mu, sd = 1.2), 0, )
      up[i] ~ dinterval(y[i], 1.5)
    }
  })
  md <- trq(jaba.rtmb:::jaba_build_code(txt, data = list(y = y, up = c(0, 0, 0, 1, 1)), constants = list(n = 5L),
    inits = list(mu = 0), fixed = "mu", bayes = FALSE))
  hand <- \(mu) -(sum(stats::dnorm(y[1:3], mu, 1.2, log = TRUE)) + 2 * stats::pnorm(1.5, mu, 1.2, lower.tail = FALSE, log.p = TRUE) -
    5 * stats::pnorm(0, mu, 1.2, lower.tail = FALSE, log.p = TRUE))
  for (mu in c(-1, 0.4, 2)) expect_equal(as.numeric(md$obj$fn(mu)), hand(mu), tolerance = 1e-9)
})

test_that("ranges that move with an estimate, and data outside their range, stop with the names", {
  m1 <- jaba.ir::jaba_model({
    low ~ normal(0, 1)
    b ~ normal(0, 1, lower = low, dim = J)
    y ~ normal(b[item], 1, observed = TRUE)
  })
  expect_error(trq(jaba(m1, data = tr_d, method = "map")), "`b`.*depends on `low`.*cond_gibbs")
  m2 <- jaba.ir::jaba_model({
    b ~ normal(0, 1, dim = J)
    y ~ normal(b[item], 1, lower = 0, observed = TRUE)
  })
  expect_error(trq(jaba(m2, data = tr_d, method = "map")), "y\\[.*outside its range \\[0, Inf\\]")
  m3 <- jaba.ir::jaba_model({
    b ~ normal(0, 1, lower = 2, upper = lo, dim = J)
    y ~ normal(b[item], 1, observed = TRUE)
  })
  expect_error(trq(jaba(m3, data = tr_d, method = "map")), "no possible value")
})

test_that("`lower` and `upper` of jaba() can narrow the range of a prior, not widen it", {
  m <- tr_prior("normal(0, 1, lower = 0.4, dim = J)")
  expect_message(f <- jaba(m, data = tr_d, method = "map", lower = c(b = -5)), "range of its prior")
  expect_equal(min(jaba_values(f)$b), 0.4, tolerance = 1e-6)
  f <- trq(jaba(m, data = tr_d, method = "map", upper = c(b = 0.5)))
  expect_equal(max(jaba_values(f)$b), 0.5, tolerance = 1e-6)
})

# ---- 範圍有限的潛在變數 ----
tr_lat <- function(prior, how = "quadrature(points = 61)") {
  eval(parse(text = sprintf(paste("jaba.ir::jaba_model({ b ~ normal(0, 1, dim = J); theta ~ %s |> %s;",
    "y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) })"), prior, how)))
}

test_that("a latent variable with a range stops, and the advised formula gives the right likelihood", {
  cases <- list(
    list("normal(0.5, 2, lower = -1, dim = N)", \(x) stats::dnorm(x, 0.5, 2, log = TRUE) -
      stats::pnorm(-1, 0.5, 2, lower.tail = FALSE, log.p = TRUE), -1, 17),
    list("normal(0, 1, upper = 1, dim = N)", \(x) stats::dnorm(x, log = TRUE) - stats::pnorm(1, log.p = TRUE), -9, 1),
    list("uniform(-2, 3, dim = N)", \(x) stats::dunif(x, -2, 3, log = TRUE), -2, 3),
    list("exponential(1.5, dim = N)", \(x) stats::dexp(x, 1.5, log = TRUE), 0, 20),
    list("lognormal(0, 0.5, dim = N)", \(x) stats::dlnorm(x, 0, 0.5, log = TRUE), 0, 40))
  for (cs in cases) {
    msg <- tryCatch(trq(jaba(tr_lat(cs[[1]]), data = tr_p, method = "map")), error = conditionMessage)
    expect_match(msg, "`theta`.*The likelihood would be wrong.*theta <- ")
    form <- sub("\\. Use cond_gibbs.*$", "", sub("^.* then theta <- ", "", msg))
    m <- eval(parse(text = sprintf(paste("jaba.ir::jaba_model({ b ~ normal(0, 1, dim = J);",
      "z ~ normal(0, 1, dim = N) |> quadrature(points = 61); theta <- %s;",
      "y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) })"), form)))
    f <- trq(jaba(m, data = tr_p, method = "map"))
    b <- jaba_values(f)$b
    hand <- tr_marg(tr_p, \(t) tr_bern(tr_p$y, t - b[tr_p$item]), cs[[2]], cs[[3]], cs[[4]], n = 20000)
    expect_equal(as.numeric(logLik(f)), hand, tolerance = 2e-5, label = cs[[1]])
  }
  for (p in c("gamma(2, 2, dim = N)", "beta(2, 2, dim = N)")) {
    expect_error(trq(jaba(tr_lat(p), data = tr_p, method = "map")), "cond_gibbs")
  }
  for (p in c("exponential(1, dim = N)", "gamma(2, 2, dim = N)")) {
    expect_error(trq(jaba(tr_lat(p, "laplace()"), data = tr_p, method = "map")), "Laplace approximation")
  }
})

# ---- ordered() ----
test_that("ordered() is enforced: a fit in the right order is unchanged, one that needs another order stops", {
  rasch <- function(prior) eval(parse(text = sprintf(paste("jaba.ir::jaba_model({ b ~ %s;",
    "theta ~ normal(0, 1, dim = N) |> quadrature(points = 15);",
    "y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) })"), prior)))
  d <- tr_p
  # 每題答對的人數 25、21、…、5：b 遞增
  d$y <- as.integer(d$person <= 29 - 4 * d$item)
  free <- trq(jaba(rasch("normal(0, 2, dim = J)"), data = d, method = "map"))
  expect_true(all(diff(jaba_values(free)$b) > 0.05))
  ord <- trq(jaba(rasch("normal(0, 2, dim = J) |> ordered()"), data = d, method = "map"))
  expect_equal(jaba_values(ord)$b, jaba_values(free)$b, tolerance = 1e-5)
  expect_equal(as.numeric(logLik(ord)), as.numeric(logLik(free)), tolerance = 1e-8)
  mc <- trq(jaba_mcmc(ord$model, iter = 2500, warmup = 1000, chains = 1, seed = 1))
  expect_true(all(apply(mc$draws, 1, diff) > 0))
  rev_d <- d
  rev_d$item <- tr_j + 1L - d$item
  expect_error(trq(jaba(rasch("normal(0, 2, dim = J) |> ordered()"), data = rev_d, method = "map")),
    "`b` is ordered\\(\\), but the estimates of b\\[[0-9]\\] and b\\[[0-9]\\] end up equal")
})
