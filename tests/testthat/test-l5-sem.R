# 慢（約 2–3 分）：PoliticalDemocracy SEM，殘差共變走兩階段起點；JABA_TEST_LEVEL >= 5 才跑
test_that("blavaan2bugs SEM with residual covariances matches lavaan", {
  skip_if(test_level() < 5)
  skip_if_not_installed("blavaan")
  skip_if_not_installed("runjags")
  skip_on_cran()
  model <- "
    ind60 =~ x1 + x2 + x3
    dem60 =~ y1 + a*y2 + b*y3 + c*y4
    dem65 =~ y5 + a*y6 + b*y7 + c*y8
    dem60 ~ ind60
    dem65 ~ ind60 + dem60
    y1 ~~ y5
    y2 ~~ y4 + y6
    y3 ~~ y7
    y4 ~~ y8
    y6 ~~ y8
  "
  pdem <- lavaan::PoliticalDemocracy
  fit <- jaba_ml(jaba(blavaan2bugs(model, data = pdem, fun = "bsem")))
  fit_lav <- lavaan::sem(model, data = pdem, meanstructure = TRUE)
  expect_equal(-fit$nll, as.numeric(lavaan::fitMeasures(fit_lav, "logl")), tolerance = 1e-8)
  pe <- lavaan::parameterEstimates(fit_lav)
  both <- merge(coef(fit), pe[, c("lhs", "op", "rhs", "est")], by = c("lhs", "op", "rhs"))
  expect_lt(max(abs(both$est.x - both$est.y)), 1e-2)
})
