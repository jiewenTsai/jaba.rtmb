# 兩個以上的 enumerate() 變數：對所有組合加總。對照值在同一組參數上手寫加總
sc_n <- 40L
sc_j <- 6L
set.seed(3)
sc <- list(person = rep(1:sc_n, sc_j), item = rep(1:sc_j, each = sc_n), N = sc_n, J = sc_j, K = 3L,
  q1 = c(1, 0, 1, 1, 0, 1), q2 = c(0, 1, 1, 0, 1, 1), a3 = c(2, 3, 2), a2 = c(3, 2))
sc_a1 <- stats::rbinom(sc_n, 1, 0.6)
sc_a2 <- stats::rbinom(sc_n, 1, 0.4)
sc$y <- stats::rbinom(sc_n * sc_j, 1, ifelse(sc_a1[sc$person]^sc$q1[sc$item] * sc_a2[sc$person]^sc$q2[sc$item] == 1, 0.85, 0.2))
sc_Y <- matrix(sc$y, sc_n)
sc_lse <- function(M) {
  m <- apply(M, 1, max)
  sum(m + log(rowSums(exp(M - m))))
}
sc_ll <- \(p) rowSums(sapply(1:sc_j, \(j) stats::dbinom(sc_Y[, j], 1, rep_len(p, sc_j)[j], log = TRUE)))
sc_bern <- \(x, p) stats::dbinom(x, 1, p, log = TRUE)
sc_dina <- jaba.ir::jaba_model({
  p1 ~ beta(2, 2)
  p2 ~ beta(2, 2)
  alpha1 ~ bernoulli(p1, dim = N) |> enumerate()
  alpha2 ~ bernoulli(p2, dim = N) |> enumerate()
  g ~ beta(2, 5, dim = J)
  s ~ beta(2, 5, dim = J)
  eta <- alpha1[person]^q1[item] * alpha2[person]^q2[item]
  y ~ bernoulli(g[item] + (1 - s[item] - g[item]) * eta, observed = TRUE)
})
sc_dina_hand <- function(v) {
  A <- expand.grid(0:1, 0:1)
  sapply(1:4, \(r) sc_ll(v$g + (1 - v$s - v$g) * A[r, 1]^sc$q1 * A[r, 2]^sc$q2) +
    sc_bern(A[r, 1], v$p1) + sc_bern(A[r, 2], v$p2))
}

test_that("two binary attributes written as two variables are both summed out", {
  f <- jaba(sc_dina, data = sc, method = "map")
  L <- sc_dina_hand(jaba_values(f))
  expect_equal(as.numeric(logLik(f)), sc_lse(L))
  P <- post_class(f)
  expect_equal(unname(P), exp(L - log(rowSums(exp(L)))))
  expect_equal(colnames(P), c("alpha1=0,alpha2=0", "alpha1=1,alpha2=0", "alpha1=0,alpha2=1", "alpha1=1,alpha2=1"))
})

test_that("two variables give the same fit as one matrix of attributes", {
  f <- jaba(sc_dina, data = sc, method = "map")
  m <- jaba.ir::jaba_model({
    p ~ beta(2, 2, dim = 2)
    alpha ~ bernoulli(p, dim = c(N, 2)) |> enumerate()
    g ~ beta(2, 5, dim = J)
    s ~ beta(2, 5, dim = J)
    eta <- alpha[person, 1]^q1[item] * alpha[person, 2]^q2[item]
    y ~ bernoulli(g[item] + (1 - s[item] - g[item]) * eta, observed = TRUE)
  })
  f2 <- jaba(m, data = sc, method = "map")
  expect_equal(as.numeric(logLik(f)), as.numeric(logLik(f2)), tolerance = 1e-6)
  expect_equal(unname(post_class(f)), unname(post_class(f2)), tolerance = 1e-4)
})

test_that("known values of one of the variables leave only the matching combinations", {
  d <- c(sc, list(alpha2 = replace(rep(NA, sc_n), 1:20, sc_a2[1:20])))
  f <- suppressMessages(jaba(sc_dina, data = d, method = "map"))
  L <- sc_dina_hand(jaba_values(f))
  for (i in 1:20) L[i, c(0, 0, 1, 1) != d$alpha2[i]] <- -1e6
  expect_equal(as.numeric(logLik(f)), sc_lse(L), tolerance = 1e-7)
})

test_that("a class whose prior depends on another class is summed out", {
  f <- jaba(jaba.ir::jaba_model({
    w ~ dirichlet(a3)
    A ~ dirichlet(a2, dim = K)
    b ~ normal(0, 1, dim = c(J, 2))
    h ~ normal(0, 1, dim = K)
    z1 ~ categorical(w, dim = N) |> enumerate()
    z2 ~ categorical(A[z1, ], dim = N) |> enumerate()
    y ~ bernoulli(logit = b[item, z2[person]] + h[z1[person]], observed = TRUE)
  }), data = sc, method = "map", inits = list(b = cbind(rep(-1, sc_j), rep(1, sc_j)), h = c(-1, 0, 1)))
  v <- jaba_values(f)
  G <- expand.grid(1:3, 1:2)
  L <- sapply(1:6, \(r) sc_ll(stats::plogis(v$b[, G[r, 2]] + v$h[G[r, 1]])) + log(v$w[G[r, 1]]) + log(v$A[G[r, 1], G[r, 2]]))
  expect_equal(as.numeric(logLik(f)), sc_lse(L))
  # 經過一個決定性變數
  f <- jaba(jaba.ir::jaba_model({
    w ~ dirichlet(a2)
    pa ~ beta(2, 2, dim = 2)
    r ~ normal(0, 1, dim = 2)
    b ~ normal(0, 1, dim = J)
    z ~ categorical(w, dim = N) |> enumerate()
    u <- pa[z]
    al ~ bernoulli(u, dim = N) |> enumerate()
    y ~ bernoulli(logit = b[item] + 2 * al[person] + r[z[person]], observed = TRUE)
  }), data = sc, method = "map", inits = list(r = c(-1, 1), pa = c(0.3, 0.7)))
  v <- jaba_values(f)
  G <- expand.grid(1:2, 0:1)
  L <- sapply(1:4, \(q) sc_ll(stats::plogis(v$b + 2 * G[q, 2] + v$r[G[q, 1]])) + log(v$w[G[q, 1]]) +
    sc_bern(G[q, 2], v$pa[G[q, 1]]))
  expect_equal(as.numeric(logLik(f)), sc_lse(L))
})

test_that("two attributes that depend on a quadrature variable are summed out inside the integral", {
  f <- jaba(jaba.ir::jaba_model({
    c1 ~ normal(0, 1)
    c2 ~ normal(0, 1)
    l1 ~ half_normal(1)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    alpha1 ~ bernoulli(logit = c1 + l1 * theta, dim = N) |> enumerate()
    alpha2 ~ bernoulli(logit = c2 + l1 * theta, dim = N) |> enumerate()
    g ~ beta(2, 5, dim = J)
    s ~ beta(2, 5, dim = J)
    eta <- alpha1[person]^q1[item] * alpha2[person]^q2[item]
    y ~ bernoulli(g[item] + (1 - s[item] - g[item]) * eta, observed = TRUE)
  }), data = sc, method = "map")
  v <- jaba_values(f)
  A <- expand.grid(0:1, 0:1)
  item_part <- sapply(1:4, \(r) sc_ll(v$g + (1 - v$s - v$g) * A[r, 1]^sc$q1 * A[r, 2]^sc$q2))
  nodes <- seq(-8, 8, length.out = 201)
  lik <- 0
  for (t in nodes) for (r in 1:4) {
    lik <- lik + 0.08 * stats::dnorm(t) * exp(item_part[, r] + sc_bern(A[r, 1], stats::plogis(v$c1 + v$l1 * t)) +
      sc_bern(A[r, 2], stats::plogis(v$c2 + v$l1 * t)))
  }
  expect_equal(as.numeric(logLik(f)), sum(log(lik)), tolerance = 1e-5)
})

test_that("classes of different units stop with what to write", {
  m <- jaba.ir::jaba_model({
    w ~ dirichlet(a2)
    v ~ dirichlet(a2)
    m ~ normal(0, 1, dim = c(2, 2))
    z1 ~ categorical(w, dim = N) |> enumerate()
    z2 ~ categorical(v, dim = J) |> enumerate()
    y ~ bernoulli(logit = m[z1[person], z2[item]], observed = TRUE)
  })
  expect_error(jaba(m, data = sc, method = "map"), "they have 40 and 6 units.*Write one class variable")
})

test_that("unit log-likelihoods with two classes add up to the log-likelihood", {
  f <- jaba(sc_dina, data = sc, method = "map")
  cw <- jaba_casewise(f)
  L <- sc_dina_hand(jaba_values(f))
  expect_equal(sort(as.numeric(cw$loglik)), sort(log(rowSums(exp(L)))), tolerance = 1e-8)
})

test_that("a data column may have the name of the argument of the generated function", {
  m <- \(id) eval(substitute(jaba.ir::jaba_model({
    b ~ normal(0, 1, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[ID] - b[item], observed = TRUE)
  }), list(ID = as.name(id))))
  f <- jaba(m("person"), data = sc, method = "map")
  f2 <- jaba(m("pars"), data = stats::setNames(sc, sub("person", "pars", names(sc))), method = "map")
  expect_equal(f2$par, f$par)
  expect_equal(jaba_casewise(f2)$loglik, jaba_casewise(f)$loglik)
})

test_that("missing outcomes are left out and missing covariates are unknowns, and the message says which", {
  set.seed(5)
  d <- list(x = replace(stats::rnorm(30), 1:3, NA), n = 30L)
  d$y <- replace(stats::rnorm(30, 0.5), 10:14, NA)
  m <- jaba.ir::jaba_model({
    g ~ normal(0, 1)
    m ~ normal(0, 1)
    x ~ normal(m, 1, observed = TRUE)
    y ~ normal(g * x, 1, observed = TRUE)
  })
  txt <- testthat::capture_messages(f <- jaba(m, data = d, method = "map"))
  expect_match(txt, "3 of the 30 values of `x` are NA; other statements read them, so they are unknowns", all = FALSE)
  expect_match(txt, "5 of the 30 values of `y` are NA; they are left out", all = FALSE)
  v <- jaba_values(f)
  mi <- is.na(d$x)
  hand <- function(q) {
    sd <- sqrt(1 + ifelse(mi, q[1]^2, 0))
    sum(stats::dnorm(q, log = TRUE)) + sum(stats::dnorm(d$x[!mi], q[2], 1, log = TRUE)) +
      sum(stats::dnorm(d$y, q[1] * ifelse(mi, q[2], d$x), sd, log = TRUE), na.rm = TRUE)
  }
  best <- stats::optim(c(0, 0), hand, control = list(fnscale = -1, reltol = 1e-12))
  expect_equal(c(v$g, v$m), best$par, tolerance = 1e-3)
})

test_that("a jump in an unknown stops with the reason, whatever function makes it", {
  eta <- c("step(theta[person] - b[item]) - 0.4", "sign(theta[person]) - b[item]",
    "floor(theta[person]) - b[item]", "theta[person] - b[item] * equals(theta[person], 0)")
  for (e in eta) {
    m <- eval(parse(text = sprintf(paste("jaba.ir::jaba_model({ b ~ normal(0, 1, dim = J);",
      "theta ~ normal(0, 1, dim = N) |> quadrature(); y ~ bernoulli(logit = %s, observed = TRUE) })"), e)))
    expect_error(suppressMessages(jaba(m, data = sc, method = "map")), "^jaba.rtmb: the model compares unknowns|^jaba_model: .*jumps", label = e)
  }
  m <- jaba.ir::jaba_model({
    p1 ~ beta(2, 2)
    x1 ~ bernoulli(p1, dim = N) |> enumerate()
    g ~ beta(2, 5)
    y ~ bernoulli(max(x1[person] * 0.5, g), observed = TRUE)
  })
  # max() 不是比較：連續，錄的是函數本身
  f <- suppressMessages(jaba(m, data = c(sc, n = length(sc$y)), method = "map"))
  v <- jaba_values(f)
  each <- \(a) rowsum(stats::dbinom(sc$y, 1, max(a * 0.5, v$g), log = TRUE), sc$person)[, 1] + stats::dbinom(a, 1, v$p1, log = TRUE)
  expect_equal(as.numeric(logLik(f)), sum(log(exp(each(0)) + exp(each(1)))), tolerance = 1e-7)
})

test_that("a line of its own that reads only classes and data can be compared", {
  one <- jaba.ir::jaba_model({
    p1 ~ beta(2, 2)
    x1 ~ bernoulli(p1, dim = N) |> enumerate()
    g ~ beta(2, 5, dim = J)
    s ~ beta(2, 5, dim = J)
    y ~ bernoulli(ifelse(x1[person] * q1[item] == 1, 1 - s[item], g[item]), observed = TRUE)
  })
  two <- jaba.ir::jaba_model({
    p1 ~ beta(2, 2)
    x1 ~ bernoulli(p1, dim = N) |> enumerate()
    g ~ beta(2, 5, dim = J)
    s ~ beta(2, 5, dim = J)
    eta <- x1[person] * q1[item]
    y ~ bernoulli(ifelse(eta == 1, 1 - s[item], g[item]), observed = TRUE)
  })
  stp <- jaba.ir::jaba_model({
    p1 ~ beta(2, 2)
    x1 ~ bernoulli(p1, dim = N) |> enumerate()
    g ~ beta(2, 5, dim = J)
    s ~ beta(2, 5, dim = J)
    half <- 0 * q1 + 0.5
    eta <- x1[person] * q1[item]
    y ~ bernoulli(g[item] + step(eta - half[item]) * (1 - s[item] - g[item]), observed = TRUE)
  })
  f <- lapply(list(one, two, stp), \(m) jaba(m, data = sc, method = "map"))
  v <- jaba_values(f[[2]])
  hand <- sc_lse(sapply(0:1, \(a) sc_ll(ifelse(a * sc$q1 == 1, 1 - v$s, v$g)) + sc_bern(a, v$p1)))
  expect_equal(as.numeric(logLik(f[[2]])), hand)
  for (k in c(1, 3)) expect_equal(as.numeric(logLik(f[[k]])), hand, tolerance = 1e-6)
  expect_equal(post_class(f[[2]]), post_class(f[[1]]), tolerance = 1e-4)
})

test_that("classes with different units stop, and the message names a function that can fit them", {
  d <- list(y = stats::rnorm(36), p = rep(1:6, 6), i = rep(1:6, each = 6), N = 6L, a = c(1, 1))
  m <- jaba.ir::jaba_model({
    w ~ dirichlet(a)
    u ~ dirichlet(a)
    m ~ normal(0, 2, dim = 2)
    h ~ normal(0, 2, dim = 2)
    z1 ~ categorical(w, dim = N) |> enumerate()
    z2 ~ categorical(u, dim = N) |> enumerate()
    y ~ normal(m[z1[p]] + h[z2[i]], 1, observed = TRUE)
  })
  msg <- tryCatch(suppressMessages(jaba(m, data = d, method = "map")), error = conditionMessage)
  expect_match(msg, "cond_gibbs\\(\\)")
  expect_no_match(msg, "cond_ecm")
})

test_that("ifelse() and max() on binary classes are summed out in every form", {
  A <- expand.grid(0:1, 0:1)
  or <- \(a) pmax(a[1] * sc$q1, a[2] * sc$q2)
  and <- \(a) a[1]^sc$q1 * a[2]^sc$q2
  al <- "alpha ~ bernoulli(0.5, dim = c(N, 2)) |> enumerate();"
  two <- "a1 ~ bernoulli(0.5, dim = N) |> enumerate(); a2 ~ bernoulli(0.5, dim = N) |> enumerate();"
  forms <- list(
    list(al, "eta <- max(alpha[person, 1] * q1[item], alpha[person, 2] * q2[item]);", "eta", or),
    list(al, "", "max(alpha[person, 1] * q1[item], alpha[person, 2] * q2[item])", or),
    list(al, "eta <- alpha[person, 1]^q1[item] * alpha[person, 2]^q2[item];", "eta", and),
    list(al, "eta <- prod(alpha[person, ]^Q[item, ]);", "eta", and),
    list(two, "eta <- max(a1[person] * q1[item], a2[person] * q2[item]);", "eta", or),
    list(two, "eta <- a1[person]^q1[item] * a2[person]^q2[item];", "eta", and))
  d <- c(sc[setdiff(names(sc), c("a2", "a3"))], list(Q = cbind(sc$q1, sc$q2)))
  for (fm in forms) {
    m <- eval(parse(text = sprintf(paste("jaba.ir::jaba_model({ %s g ~ beta(2, 5, dim = J); s ~ beta(2, 5, dim = J); %s",
      "y ~ bernoulli(ifelse(%s == 1, 1 - s[item], g[item]), observed = TRUE) })"), fm[[1]], fm[[2]], fm[[3]])))
    v <- jaba_values(f <- jaba(m, data = d, method = "map"))
    L <- sapply(1:4, \(r) sc_ll(ifelse(fm[[4]](unlist(A[r, ])) == 1, 1 - v$s, v$g)) + 2 * log(0.5))
    expect_equal(as.numeric(logLik(f)), sc_lse(L), label = paste(fm[[2]], fm[[3]]))
  }
})
