# model_structure() 第一階段（doc2 §2、§6 階段 5）：對幾種代表性模式逐一比對手寫的期望
# （2PL、三層隨機截距、人 × 題目交叉、每人兩個因素、潛在類別）

structure_data <- function() {
  set.seed(1)
  n <- 60
  n_item <- 5
  list(y = stats::rbinom(n * n_item, 1, 0.5), person = rep(seq_len(n), times = n_item),
    item = rep(seq_len(n_item), each = n), n = n, J = n_item, school = rep(1:6, each = 10), n_school = 6,
    z = stats::rnorm(6), k01 = c(0, 1))
}

structure_of <- function(m, ...) {
  dat <- structure_data()
  model_structure(suppressMessages(jaba(m, data = dat[intersect(names(dat), all.names(m$expr))], ...)))
}

test_that("2PL: one sr level of persons, items in the outer layer", {
  st <- structure_of(jaba_model({
    a ~ lognormal(0, 1, dim = J)
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = n) |> quadrature()
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
  }))
  p <- st$params
  expect_equal(p$layer[match(c("a", "b", "theta"), p$name)], c("outer", "outer", "sr"))
  expect_equal(p$role[p$name == "y"], "obs")
  expect_equal(nrow(st$levels), 1)
  expect_equal(st$levels$n_units, 60)
  expect_equal(st$levels$n_obs_min, 5)
  expect_equal(st$identification$scale, "fixed")
  # q = 10：速率級 ⌊12 / 3⌋ = 4，m / n^5 = 60 / 3125
  expect_equal(st$asymptotics$rate, 4)
  expect_equal(st$asymptotics$ratio, 60 / 5^5)
  # 保守的 m / n^r = 60 / 625 = 0.096，未超過 0.1：不印提醒
  expect_equal(st$asymptotics$ratio_beta, 60 / 5^4)
  out <- paste(capture.output(print(st)), collapse = "\n")
  expect_match(out, "m / n_min^r = 0.096", fixed = TRUE)
  expect_no_match(out, "rule of thumb", fixed = TRUE)
  st$asymptotics$ratio_beta <- 0.2
  expect_match(paste(capture.output(print(st)), collapse = "\n"), "rule of thumb", fixed = TRUE)
})

test_that("three-level model: students nested in schools", {
  st <- structure_of(jaba_model({
    b ~ normal(0, 5, dim = J)
    gamma ~ normal(0, 5)
    tau ~ half_normal(2)
    sw ~ half_normal(2)
    u ~ normal(gamma * z, tau, dim = n_school) |> laplace()
    theta ~ normal(u[school], sw, dim = n) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  }))
  lv <- st$levels
  expect_equal(lv$vars, c("theta", "u"))
  expect_equal(lv$level, c(1, 2))
  expect_equal(lv$integration, c("sr", "laplace"))
  expect_equal(lv$n_units, c(60, 6))
  expect_equal(lv$n_obs_min, c(5, 50))
  expect_equal(lv$relation, c("nested", "top"))
  expect_equal(lv$parent[1], "u")
  id <- st$identification
  expect_equal(id$location[id$name == "theta"], "latent")
  expect_equal(id$scale[id$name == "theta"], "free")
  expect_equal(id$location[id$name == "u"], "free")
  expect_equal(st$params$n_support[st$params$name == "u"], 300)
})

test_that("persons crossed with items: two level-1 groups, flagged as crossed", {
  st <- structure_of(jaba_model({
    mu ~ normal(0, 5)
    sb ~ half_normal(2)
    s ~ half_normal(2)
    b ~ normal(0, sb, dim = J) |> laplace()
    theta ~ normal(0, s, dim = n) |> quadrature()
    y ~ bernoulli(logit = mu + theta[person] - b[item], observed = TRUE)
  }))
  lv <- st$levels
  expect_equal(sort(lv$n_units), c(5, 60))
  expect_true(all(lv$level == 1))
  expect_true(all(lv$relation == "crossed"))
})

test_that("two factors per person form one two-dimensional unit", {
  st <- structure_of(jaba_model({
    b ~ normal(0, 2, dim = J)
    w ~ normal(0, 1, dim = J)
    z1 ~ normal(0, 1, dim = n) |> quadrature()
    z2 ~ normal(0, 1, dim = n) |> quadrature()
    y ~ bernoulli(logit = z1[person] + w[item] * z2[person] - b[item], observed = TRUE)
  }))
  expect_equal(st$levels$vars, "z1,z2")
  expect_equal(st$levels$dim, 2)
  expect_equal(st$levels$n_units, 60)
})

test_that("latent classes are an enumerated level", {
  st <- structure_of(jaba_model({
    b ~ normal(0, 2, dim = J)
    g0 ~ normal(0, 2)
    cls ~ categorical(logit = k01 * g0, dim = n) |> enumerate()
    y ~ bernoulli(logit = 2 * cls[person] - 3 - b[item], observed = TRUE)
  }))
  expect_equal(st$levels$integration, "marginalize")
  expect_equal(st$levels$n_units, 60)
  expect_true(is.na(st$asymptotics$m))
})
