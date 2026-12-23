test_that("model_structure Phase 2 computes tree, GRC predictors, B_matrix, linear_gaussian, and graph viz", {
  set.seed(42)
  # 1. Linear-Gaussian hierarchical model: school -> student -> y
  dat_lg <- list(
    y = rnorm(12),
    stu = rep(1:6, each = 2L),
    sch_of = rep(1:2, each = 3L),
    N_sch = 2L, N_stu = 6L
  )
  m_lg <- jaba(jaba_model({
    sd_sch ~ half_normal(1)
    sd_stu ~ half_normal(1)
    sd_y ~ half_normal(1)
    u_sch ~ normal(0, sd_sch, dim = N_sch) |> laplace()
    u_stu ~ normal(u_sch[sch_of], sd_stu, dim = N_stu) |> quadrature(points = 5)
    y ~ normal(u_stu[stu], sd_y, observed = TRUE)
  }), dat_lg)
  st_lg <- jaba.rtmb:::model_structure(m_lg)
  expect_true(st_lg$linear_gaussian)
  expect_true(st_lg$tree$is_tree)
  expect_equal(st_lg$tree$n_levels, 2L)
  expect_true(nrow(st_lg$predictors) == 1L && st_lg$predictors$affine[1L] && st_lg$predictors$loading_fixed[1L])
  expect_true(nrow(st_lg$B_matrix) == 1L && st_lg$B_matrix$from[1L] == "u_sch" && st_lg$B_matrix$to[1L] == "u_stu")

  # 2. Non-Gaussian 2PL IRT: linear_gaussian = FALSE, free loading detected
  dat_irt <- list(y = rbinom(12, 1, 0.5), p = rep(1:4, each = 3L), it = rep(1:3, times = 4L))
  m_irt <- jaba(jaba_model({
    theta ~ normal(0, 1, dim = 4) |> quadrature(points = 5)
    a ~ lognormal(0, 0.5, dim = 3)
    b ~ normal(0, 2, dim = 3)
    y ~ bernoulli(logit = a[it] * theta[p] - b[it], observed = TRUE)
  }), dat_irt)
  st_irt <- jaba.rtmb:::model_structure(m_irt)
  expect_false(st_irt$linear_gaussian)
  expect_true(nrow(st_irt$predictors) == 1L && st_irt$predictors$affine[1L] && !st_irt$predictors$loading_fixed[1L])
  expect_identical(st_irt$predictors$link[1L], "ilogit")

  # 3. Graph visualization wrappers on jaba_model
  mm <- jaba_mermaid(m_irt, view = "plan")
  expect_true(grepl("flowchart TD", mm) && grepl("n_theta", mm))
  dt <- jaba_dot(m_lg, view = "moral")
  expect_true(grepl("digraph jaba_ir", dt))
  tf <- tempfile(fileext = ".png")
  on.exit(unlink(tf), add = TRUE)
  grDevices::png(tf, width = 480, height = 360)
  on.exit(grDevices::dev.off(), add = TRUE)
  gd <- plot(m_irt)
  expect_true(is.list(gd) && nrow(gd$nodes) >= 4L)
})
