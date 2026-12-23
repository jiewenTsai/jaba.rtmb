# 潛在類別：cls ~ categorical(p) |> enumerate() 精確加總；每個類別、每題一個 logit
library(jaba.rtmb)
set.seed(1)
n <- 500
lp_true <- rbind(c(-2, -2, -1, -2), c(0, 1, 0, 0), c(2, 2, 1, 2))
cls_true <- sample(1:3, n, TRUE, c(0.5, 0.3, 0.2))
y <- matrix(rbinom(n * 4, 1, plogis(lp_true[cls_true, ])), n)
dat <- list(y = as.vector(y), person = rep(seq_len(n), 4), item = rep(1:4, each = n), n = n, n_item = 4,
  n_class = 3)
model <- jaba_model({
  p ~ dirichlet(rep(1, n_class))
  lp ~ normal(0, 10, dim = c(n_class, n_item))
  cls ~ categorical(p, dim = n) |> enumerate()
  y ~ bernoulli(logit = lp[cls[person], item], observed = TRUE)
})
# 起始值把類別排開（類別標籤可互換，起始值決定順序）
fit <- jaba(model, data = dat, inits = list(lp = lp_true * 0.5), method = "ml")
fit
head(post_class(fit))
