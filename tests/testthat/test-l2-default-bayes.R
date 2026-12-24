# jaba() 的預設是貝氏；最大概似的入口結果不變；|> variational() 和 |> vi() 相同

ri_case <- function() {
  set.seed(4)
  g <- rep(1:15, each = 6)
  list(data = list(y = 1 + rnorm(15)[g] + rnorm(90), g = g, G = 15), model = jaba_model({
    mu ~ normal(0, 1)
    tau ~ half_normal(1)
    sigma ~ half_normal(1)
    u ~ normal(0, tau, dim = G) |> laplace()
    y ~ normal(mu + u[g], sigma, observed = TRUE)
  }))
}

test_that("jaba() builds the posterior by default, and method = 'ml' and 'vi' leave the priors out", {
  x <- ri_case()
  m <- jaba(x$model, x$data)
  mb <- jaba(x$model, x$data, bayes = TRUE)
  ml <- jaba(x$model, x$data, bayes = FALSE)
  p <- m$obj$par + 0.1
  expect_true(m$bayes)
  expect_equal(m$obj$fn(p), mb$obj$fn(p))
  expect_gt(abs(m$obj$fn(p) - ml$obj$fn(p)), 0.1)
  fit <- jaba(x$model, x$data, method = "ml")
  expect_false(fit$model$bayes)
  expect_equal(fit$nll, jaba_ml(ml)$nll, tolerance = 1e-10)
  expect_false(jaba(x$model, x$data, method = "vi")$model$bayes)
})

test_that("jaba_ml() and jaba_vi() drop priors that were added by default, and keep those that were asked for", {
  x <- ri_case()
  m <- jaba(x$model, x$data)
  ref <- jaba(x$model, x$data, method = "ml")
  expect_message(fit <- jaba_ml(m), "without the priors")
  expect_equal(coef(fit), coef(ref), tolerance = 1e-8)
  expect_no_message(expect_equal(coef(jaba_ml(x$model, x$data)), coef(ref), tolerance = 1e-8))
  expect_message(v <- jaba_vi(m), "without the priors")
  expect_false(v$model$bayes)
  # 使用者自己寫 bayes = TRUE：後驗眾數，和 method = "map" 相同
  map <- jaba(x$model, x$data, method = "map")
  expect_no_message(own <- jaba_ml(jaba(x$model, x$data, bayes = TRUE)))
  expect_equal(coef(own), coef(map), tolerance = 1e-8)
  expect_gt(max(abs(coef(map) - coef(ref))), 1e-3)
  # 貝氏估計器直接用預設的模式，不重建
  expect_no_message(b <- jaba_elgm(m, k = 1), message = "rebuilding")
  expect_true(b$model$bayes)
})

test_that("|> variational() and method = 'variational' are the same as vi", {
  x <- ri_case()
  mod <- function(pipe) {
    x$model$expr <- eval(bquote(substitute(.(x$model$expr), list(laplace = as.name(pipe)))))
    x$model
  }
  f1 <- jaba(mod("vi"), x$data)
  f2 <- jaba(mod("variational"), x$data)
  expect_s3_class(f2, "jaba_vi")
  expect_false(f2$model$bayes)
  expect_equal(f2$par, f1$par)
  expect_equal(jaba(x$model, x$data, method = "variational")$par, f1$par)
})
