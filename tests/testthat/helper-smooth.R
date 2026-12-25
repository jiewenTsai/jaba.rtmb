# 平滑曲線的模型與資料（test-smooth-*.R 用）
smooth_wave <- function(age) 0.8 * sin((age - 6) / 12 * 1.5 * pi)

# 曲線在反應上
smooth_m1 <- jaba.ir::jaba_model({
  level ~ normal(0, 5)
  slope ~ normal(0, 1)
  curve_sd ~ gamma(2, 2)
  sigma ~ half_normal(1)
  w ~ normal(0, curve_sd, dim = K) |> laplace()
  curve <- level + slope * line + wiggle %*% w
  y ~ normal(curve, sigma, observed = TRUE)
})

# 能力隨年齡的曲線，2PL
smooth_m2 <- jaba.ir::jaba_model({
  a ~ lognormal(0, 0.5, dim = J)
  d ~ normal(0, 2, dim = J)
  slope ~ normal(0, 1)
  curve_sd ~ gamma(2, 2)
  w ~ normal(0, curve_sd, dim = K) |> laplace()
  curve <- slope * line + wiggle %*% w
  theta ~ normal(curve, 1, dim = N) |> quadrature()
  y ~ bernoulli(logit = a[item] * theta[person] + d[item], observed = TRUE)
})

smooth_data1 <- function(line = FALSE, n = 300) {
  set.seed(1)
  age <- runif(n, 6, 18)
  y <- 1 + (if (line) 0.3 * (age - 12) / 3.5 else smooth_wave(age)) + rnorm(n, 0, 0.5)
  b <- jaba.ir::smooth_basis(age)
  list(y = y, line = b$line, wiggle = b$wiggle, K = b$K, basis = b)
}

smooth_data2 <- function(line = FALSE, N = 500, J = 10) {
  set.seed(1)
  age <- round(runif(N, 6, 18), 1)
  th <- (if (line) 0.5 * (age - 12) / 3.5 else smooth_wave(age)) + rnorm(N)
  a <- runif(J, 0.8, 1.8)
  d <- rnorm(J)
  person <- rep(1:N, J)
  item <- rep(1:J, each = N)
  y <- rbinom(N * J, 1, plogis(a[item] * th[person] + d[item]))
  b <- jaba.ir::smooth_basis(age)
  list(y = y, person = person, item = item, N = N, J = J, line = b$line, wiggle = b$wiggle, K = b$K, basis = b)
}

# A：每組一條曲線
smooth_mA <- jaba.ir::jaba_model({
  level ~ normal(0, 5, dim = G)
  slope ~ normal(0, 1, dim = G)
  curve_sd ~ gamma(2, 2, dim = G)
  sigma ~ half_normal(1)
  w ~ normal(0, curve_sd[curve_id], dim = K) |> laplace()
  y ~ normal(level[group] + slope[group] * line + wiggle %*% w, sigma, observed = TRUE)
})
smooth_dataA <- function(n = 400) {
  set.seed(4)
  age <- runif(n, 6, 18)
  group <- rep(1:2, length.out = n)
  y <- c(0, 0.6)[group] + ifelse(group == 1, smooth_wave(age), 0.05 * (age - 12)) + rnorm(n, 0, 0.5)
  b <- jaba.ir::smooth_basis(age, by = group)
  list(y = y, group = group, G = 2, line = b$line, wiggle = b$wiggle, K = b$K, curve_id = b$curve_id, basis = b)
}

# B：曲線在 logit 上，沒有潛在變數
smooth_mB <- jaba.ir::jaba_model({
  level ~ normal(0, 5)
  slope ~ normal(0, 2)
  curve_sd ~ gamma(2, 2)
  w ~ normal(0, curve_sd, dim = K) |> laplace()
  y ~ bernoulli(logit = level + slope * line + wiggle %*% w, observed = TRUE)
})
smooth_dataB <- function(n = 600) {
  set.seed(5)
  x <- runif(n)
  y <- rbinom(n, 1, plogis(0.3 + 1.5 * sin(2 * pi * x)))
  b <- jaba.ir::smooth_basis(x)
  list(y = y, line = b$line, wiggle = b$wiggle, K = b$K, basis = b)
}

# C：速度隨年齡的曲線（殘差的標準差要估），加上題目位置的曲線
smooth_mC <- jaba.ir::jaba_model({
  xi ~ normal(4, 1, dim = J)
  sigma ~ half_normal(1)
  speed_sd ~ gamma(2, 2)
  slope ~ normal(0, 1)
  curve_sd ~ gamma(2, 2)
  w ~ normal(0, curve_sd, dim = K) |> laplace()
  p_slope ~ normal(0, 1)
  p_sd ~ gamma(2, 2)
  v ~ normal(0, p_sd, dim = PK) |> laplace()
  pos <- p_slope * p_line + p_wiggle %*% v
  speed ~ normal(slope * line + wiggle %*% w, speed_sd, dim = N) |> quadrature()
  log_time ~ normal(xi[item] - speed[person] + pos[position], sigma, observed = TRUE)
})
smooth_dataC <- function(N = 150, J = 8) {
  set.seed(6)
  age <- round(runif(N, 6, 18), 1)
  speed <- 0.4 * sin((age - 6) / 12 * 1.5 * pi) + rnorm(N, 0, 0.3)
  ord <- t(replicate(N, sample(J)))
  person <- rep(1:N, J)
  position <- rep(1:J, each = N)
  item <- as.vector(ord)
  log_time <- rnorm(J, 4, 0.3)[item] - speed[person] + 0.4 * exp(-position / 3) + rnorm(N * J, 0, 0.4)
  b <- jaba.ir::smooth_basis(age, k = 12)
  p <- jaba.ir::smooth_basis(1:J, k = 8)
  list(log_time = log_time, person = person, item = item, position = position, N = N, J = J, line = b$line,
    wiggle = b$wiggle, K = b$K, p_line = p$line, p_wiggle = p$wiggle, PK = p$K, basis = b, p_basis = p)
}

smooth_only_data <- function(d) d[setdiff(names(d), c("basis", "p_basis"))]
