# 平滑曲線。curve_sd 是 log 尺度上的眾數，比 jaba 與 jaba.torch 的大；曲線很接近

test_that("smooth_curve() works on a fit with laplace() weights", {
  for (case in list(list(FALSE, c(0.3042, -0.4657)), list(TRUE, c(0.1066, 0.2455)))) {
    d <- smooth_data1(case[[1]])
    f <- jaba(smooth_m1, smooth_only_data(d), method = "map")
    expect_equal(unlist(jaba_values(f)[c("curve_sd", "slope")], use.names = FALSE), case[[2]], tolerance = 0.01)
    before <- f$model$obj$env$last.par.best
    cv <- smooth_curve(f, d$basis, at = c(7, 10, 13))
    expect_identical(f$model$obj$env$last.par.best, before)
    truth <- if (case[[1]]) 0.3 * (cv$x - d$basis$centre) / 3.5 else
      smooth_wave(cv$x) - mean(smooth_wave(d$basis$centre + d$basis$scale * d$line))
    expect_true(all(abs(cv$curve - truth) < 3 * cv$se))
    expect_true(all(cv$se > 0.02 & cv$se < 0.12))
  }
})

test_that("a curve on the ability: quadrature and Laplace in one model", {
  d <- smooth_data2()
  f <- jaba(smooth_m2, smooth_only_data(d), method = "map")
  expect_equal(unlist(jaba_values(f)[c("curve_sd", "slope")], use.names = FALSE), c(0.4473, -0.4683), tolerance = 0.01)
  expect_no_warning(cv <- smooth_curve(f, d$basis))
  expect_equal(nrow(cv), 101)
  expect_true(all(is.finite(cv$se)))
})
