# 每人的 theta 後驗有兩個峰（theta^2、展開模式、abs(theta)）：對數概似對手寫的格點積分
set.seed(1)
tp_n <- 30L
tp_j <- 6L
tp <- list(person = rep(seq_len(tp_n), tp_j), item = rep(seq_len(tp_j), each = tp_n), N = tp_n, J = tp_j)
tp$y <- stats::rbinom(tp_n * tp_j, 1, stats::plogis(stats::rnorm(tp_n)[tp$person] - seq(-1, 1, length.out = tp_j)[tp$item]))
tp_g <- seq(-9, 9, length.out = 3601)
tp_joint <- \(eta) vapply(tp_g, \(t) rowsum(stats::plogis(ifelse(tp$y == 1, 1, -1) * eta(t), log.p = TRUE), tp$person)[, 1] +
  stats::dnorm(t, log = TRUE), numeric(tp_n))
tp_lse <- \(m) apply(m, 1, \(x) max(x) + log(sum(exp(x - max(x)))))
tp_model <- function(eta, how = "quadrature(points = 15)", extra = "") {
  eval(parse(text = sprintf(paste("jaba.ir::jaba_model({ b ~ normal(0, 1, dim = J); %s theta ~ normal(0, 1, dim = N) |> %s;",
    "y ~ bernoulli(logit = %s, observed = TRUE) })"), extra, how, eta)))
}

test_that("models with a two-peaked posterior of theta give the right log-likelihood", {
  cases <- list(
    list("b[item] + a * theta[person]^2", "a ~ normal(0, 1);", \(v) \(t) v$b[tp$item] + v$a * t^2, list(a = 1)),
    list("a - (theta[person] - b[item])^2", "a ~ normal(0, 1);", \(v) \(t) v$a - (t - v$b[tp$item])^2, list()),
    list("abs(theta[person]) - b[item]", "", \(v) \(t) abs(t) - v$b[tp$item], list()))
  for (cs in cases) {
    expect_message(f <- suppressWarnings(jaba(tp_model(cs[[1]], extra = cs[[2]]), data = tp, method = "map", inits = cs[[4]])),
      "more than one peak")
    hand <- tp_lse(tp_joint(cs[[3]](jaba_values(f)))) + log(diff(tp_g)[1])
    expect_equal(as.numeric(logLik(f)), sum(hand), tolerance = 1e-4, label = cs[[1]])
    expect_equal(f$convergence, 0)
    cw <- jaba_casewise(f)
    expect_equal(as.numeric(cw$loglik), as.numeric(hand), tolerance = 1e-3, label = paste(cs[[1]], "casewise"))
  }
})

test_that("posterior means of theta come from the whole distribution, not one peak", {
  m <- tp_model("b[item] + a * theta[person]^2", extra = "a ~ normal(0, 1);")
  f <- suppressWarnings(suppressMessages(jaba(m, data = tp, method = "map", inits = list(a = 1))))
  v <- jaba_values(f)
  L <- tp_joint(\(t) v$b[tp$item] + v$a * t^2)
  w <- exp(L - tp_lse(L))
  cw <- jaba_casewise(f)
  # theta 與 -theta 分不開：平均是 0，SD 是整個分佈的
  expect_equal(as.numeric(cw$eap), rep(0, tp_n), tolerance = 1e-6)
  expect_equal(as.numeric(cw$post_sd), sqrt(as.numeric(w %*% tp_g^2)), tolerance = 1e-4)
  # ELGM 也用同一組格點
  e <- suppressWarnings(suppressMessages(jaba_elgm(f$model, start = f$par)))
  expect_equal(as.numeric(logLik(e)), as.numeric(logLik(f)), tolerance = 1e-5)
})

test_that("the priors are separated from the likelihood when the Laplace approximation has no value", {
  m <- tp_model("b[item] + a * theta[person]^2", extra = "a ~ normal(0, 1);")
  f <- suppressWarnings(suppressMessages(jaba(m, data = tp, method = "map", inits = list(a = 1))))
  v <- jaba_values(f)
  prior <- sum(stats::dnorm(c(v$a, v$b), log = TRUE))
  expect_equal(jaba.rtmb:::outer_log_prior(f$model, f$par, "test"), prior, tolerance = 1e-8)
})

test_that("a Laplace fit says that theta has two peaks; a model with one peak gives no message", {
  m <- tp_model("b[item] + 0.3 * theta[person] + 1.2 * theta[person]^2", "laplace()")
  expect_warning(suppressMessages(jaba(m, data = tp, method = "map")), "more than one peak")
  rasch <- tp_model("theta[person] - b[item]")
  expect_no_message(jaba(rasch, data = tp, method = "map"), message = "more than one peak")
})
