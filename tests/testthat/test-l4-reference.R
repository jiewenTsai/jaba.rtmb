reference <- readRDS(test_path("testdata", "reference.rds"))

test_that("2PL ML matches mirt (LSAT7)", {
  # 差異來源：mirt 用 141 點等距求積（含端點），jaba 用 140 個中點；EM 的收斂門檻
  ref <- reference$lsat7_2pl
  fit <- jaba_ml(make_2pl(lsat7_y()))
  expect_equal(fit$convergence, 0)
  # 絕對差（README 記錄約 4e-7）；相對容差 1e-6 在 |logLik| 約 2659 時等於 2.7e-3，太鬆
  expect_lt(abs(-fit$nll - ref$loglik), 1e-5)
  vals <- jaba_values(fit)
  expect_equal(vals$a, ref$a, tolerance = 1e-4)
  expect_equal(vals$b, ref$b, tolerance = 1e-4)
})

test_that("blavaan2bugs CFA matches lavaan (HolzingerSwineford1939)", {
  skip_if_not_installed("blavaan")
  skip_if_not_installed("runjags")
  skip_on_cran()
  ref <- reference$hs_cfa
  spec <- blavaan2bugs(ref$model, data = lavaan::HolzingerSwineford1939, fun = "bcfa")
  fit <- jaba_ml(jaba(spec))
  # eta 用 Laplace：線性高斯模型下 Laplace 是精確的，差異只來自最佳化門檻
  expect_equal(-fit$nll, ref$loglik, tolerance = 1e-8)
  both <- merge(coef(fit), ref$est, by = c("lhs", "op", "rhs"), suffixes = c("_jaba", "_lavaan"))
  expect_equal(nrow(both), nrow(ref$est))
  expect_lt(max(abs(both$est_jaba - both$est_lavaan)), 1e-4)
})
