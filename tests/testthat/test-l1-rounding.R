# 把未知數變成整數、比較未知數的函數：停下來說明，不要給錯的數字
rd <- list(person = rep(1:20, 4), item = rep(1:4, each = 20), N = 20L, J = 4L, y = rep(c(0, 1, 1, 0, 1), 16),
  x = rep(c(-1, 2), 40))
rd_fit <- function(eta, extra = "", env = parent.frame()) {
  m <- eval(parse(text = sprintf(paste("jaba.ir::jaba_model({ b ~ normal(0, 1, dim = J); %s theta ~ normal(0, 1, dim = N) |>",
    "quadrature(); y ~ bernoulli(logit = %s - b[item], observed = TRUE) })"), extra, eta)), env)
  jaba(m, data = rd, method = "map")
}

test_that("rounding an unknown is refused with the name of the function", {
  for (f in c("as.integer(theta[person])", "floor(theta[person])", "signif(theta[person], 1)", "theta[person] %% 1",
    "theta[person] %/% 1")) {
    fn <- if (grepl("%", f)) strsplit(f, " ")[[1]][2] else sub("\\(.*", "()", f)
    e <- tryCatch(rd_fit(f), error = conditionMessage)
    expect_match(e, fn, fixed = TRUE)
    expect_match(e, "compares unknowns|jumps")
    expect_match(e, "cond_gibbs", fixed = TRUE)
  }
})

test_that("the engine itself refuses to record a rounded or compared unknown", {
  fns <- jaba.rtmb:::vec_fun
  for (f in c("floor", "ceiling", "trunc", "round", "signif", "as.integer", "sign", "step")) {
    expect_error(RTMB::MakeTape(\(x) sum(x * fns[[f]](x)), c(0.3, 1.2)), "compares unknowns")
    expect_equal(as.numeric(fns[[f]](1.26)), as.numeric(if (f == "step") 1 else get(f)(1.26)))
  }
  for (f in c("%%", "%/%")) {
    expect_error(RTMB::MakeTape(\(x) sum(x * fns[[f]](x, 1)), c(0.3, 1.2)), "compares unknowns")
    expect_equal(fns[[f]](5, 3), get(f)(5, 3))
  }
})

test_that("the same functions on data still work", {
  expect_s3_class(rd_fit("theta[person] + 0.1 * as.integer(x) + 0.2 * (item %% 2)"), "jaba_fit")
})

test_that("own functions that cut, round or compare are refused; smooth ones are fitted", {
  cut3 <- function(x) c(0, 1, 2)[findInterval(x, c(-1, 1)) + 1]
  frac <- function(x) x - x %% 1
  outer_fun <- function(x) frac(x) + 1
  soft <- function(x) exp(x) / (1 + exp(x))
  half <- function(x, i) ifelse(i > 2, x, x / 2)
  no_code <- function(expr) {
    out <- character()
    e <- withCallingHandlers(tryCatch(expr, error = conditionMessage), message = \(m) out <<- c(out, conditionMessage(m)))
    expect_no_match(paste(out, collapse = ""), "generated code")
    e
  }
  expect_match(no_code(rd_fit("cut3(theta[person])")), "findInterval()", fixed = TRUE)
  expect_match(no_code(rd_fit("frac(theta[person])")), "%%", fixed = TRUE)
  expect_match(no_code(rd_fit("outer_fun(theta[person])")), "%%", fixed = TRUE)
  expect_s3_class(suppressMessages(rd_fit("soft(theta[person])")), "jaba_fit")
  expect_s3_class(suppressMessages(rd_fit("half(theta[person], item)")), "jaba_fit")
})

test_that("an index with the name of a function is not taken for a function", {
  it <- function(x) it2(x) + 1
  it2 <- function(x) it(x %% 1)
  m <- jaba.ir::jaba_model({
    b ~ normal(0, 1, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[it], observed = TRUE)
  })
  decls <- list(list(code = quote(y ~ dbern(theta[person] - b[it]))))
  expect_length(jaba.rtmb:::own_functions(decls, environment()), 0)
  # 互相呼叫的函數只換一次
  decls <- list(list(code = quote(y ~ dbern(it(theta[person])))))
  expect_named(jaba.rtmb:::own_functions(decls, environment()), "it")
  d <- c(rd[setdiff(names(rd), "item")], list(it = rd$item))
  expect_s3_class(jaba(m, data = d, method = "map"), "jaba_fit")
})

test_that("a guarded log() of the data gives no NaN warning", {
  expect_no_warning(rd_fit("theta[person] + g * ifelse(x > 0, log(x), 0)", "g ~ normal(0, 1);"), message = "NaNs produced")
})

test_that("advice names what the user can write", {
  src <- unlist(lapply(c("jaba_ml", "adaptive_ml", "grid_fallback", "check_sr_range", "report_sr_resolution", "nan_message"),
    \(f) {
      f <- body(getFromNamespace(f, "jaba.rtmb"))
      txt <- \(e) if (is.character(e)) e else if (is.call(e) || is.pairlist(e)) unlist(lapply(as.list(e), \(x) if (!missing(x)) txt(x)))
      txt(f)
    }))
  expect_no_match(paste(src, collapse = " "), "sr_adaptive to|sr_adaptive =|`sr_grid`|latent = list")
})

test_that("the lookup of own functions leaves T() of a truncated prior alone", {
  env <- new.env()
  makeActiveBinding("T", \() stop("T used instead of TRUE"), env)
  decls <- list(list(code = quote(s ~ T(dnorm(0, sd = 1), 0, ))))
  expect_length(jaba.rtmb:::own_functions(decls, env), 0)
})

test_that("fitted(), predict() and simulate() see a function defined next to the model", {
  soft <- function(x) log1p(exp(x))
  set.seed(1)
  d <- list(x = rnorm(60), y = rnorm(60), g = rep(1:12, 5), G = 12L)
  m <- jaba.ir::jaba_model({
    b ~ normal(0, 1)
    s ~ half_normal(1)
    u ~ normal(0, 1, dim = G) |> laplace()
    y ~ normal(soft(b * x) + u[g], s, observed = TRUE)
  })
  f <- jaba(m, data = d, method = "map")
  expect_equal(predict(f, latent = "population"), soft(jaba_values(f)$b * d$x))
  expect_length(fitted(f), 60)
  expect_length(simulate(f, 1, seed = 1)[[1]]$y, 60)
})
