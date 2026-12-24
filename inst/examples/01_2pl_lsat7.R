# 2PL：θ 用適應性求積積掉，題目參數 ML；對照 mirt
library(jaba.rtmb)
y <- as.matrix(mirt::expand.table(mirt::LSAT7))
dat <- list(y = as.vector(y), person = rep(seq_len(nrow(y)), ncol(y)), item = rep(seq_len(ncol(y)), each = nrow(y)),
  n_person = nrow(y), n_item = ncol(y))
model <- jaba_model({
  a ~ lognormal(0, 1, dim = n_item)
  b ~ normal(0, 2, dim = n_item)
  theta ~ normal(0, 1, dim = n_person) |> quadrature()
  y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
})
mod <- jaba(model, data = dat)
mod
fit <- jaba_ml(mod)
fit
jaba_values(fit)
