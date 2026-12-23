test_that("jaba integrates jaba.ir 0.6.0 ir_graph_plan, positive ordered() inits, and dcatlogit auto-layering", {
  set.seed(404)
  N <- 40L
  J <- 4L
  person <- rep(seq_len(N), times = J)
  item <- rep(seq_len(J), each = N)
  y <- rbinom(N * J, 1L, 0.5)
  dat <- list(N = N, J = J, person = person, item = item, y = y)

  m <- jaba_model({
    a ~ gamma(2, 2, dim = J) |> ordered()
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
  })
  mod <- jaba(m, dat)
  expect_s3_class(mod, "jaba_model")
  expect_s3_class(mod$graph_plan, "jaba_ir_graph_plan")
  expect_identical(mod$graph_plan$elim_tree$kind, "independent_1d")
  expect_true(mod$graph_plan$nz_pattern["a", "b"])
  a_init <- as.numeric(mod$ir$values$a)
  expect_true(all(a_init > 0))
  expect_true(all(diff(a_init) > 0))

  # dcatlogit discrete unknown auto-detected as marginalize
  m_lca <- jaba_model({
    g0 ~ normal(0, 2)
    b ~ normal(0, 2, dim = J)
    z ~ categorical(logit = k01 * g0, dim = N)
    y ~ bernoulli(logit = 2 * z[person] - 3 - b[item], observed = TRUE)
  })
  mod_lca <- jaba(m_lca, c(dat, list(k01 = c(0, 1))))
  expect_identical(mod_lca$layers$marginalize, "z")
  expect_identical(mod_lca$graph_plan$elim_tree$kind, "discrete_1d")
})
