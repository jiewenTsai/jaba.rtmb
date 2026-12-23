# jaba 快速上手

用 `jaba_model({ ... })` 寫模式，再用 `jaba()` 一行估計。
jaba 把潛在變數（每人的能力、每組的隨機效果、潛在類別）直接積分掉，不必跑 MCMC。所以通常比 JAGS 快很多，結果和 lm()、lmer()、mirt 相同。

模式的寫法是向量化的，和 PyMC、Stan 類似。沒有 `for` 迴圈，敘述的先後順序也不重要。資料用長格式，一列是一筆觀測。

英文版在 [quickstart.md](quickstart.md)。

## 0. 五個名詞

| 名詞 | 意思 |
|---|---|
| 參數 | 要估計的未知數，例如迴歸係數、題目難度、變異數。每個只有一個值（或一組固定數量的值） |
| 潛在變數 | 每個人（或每一組）各有一個、沒有觀測到的量，例如 IRT 的能力 θ、多層次模式的隨機截距、潛在類別。人數越多，它就越多 |
| 積分掉 | 不去估計每個人的潛在變數，而是對它所有可能的值取平均，只留下參數。lmer() 和 mirt 也是這樣做 |
| ML（最大概似法） | 找出讓資料出現機率最大的參數值。`lm()`、`lmer(REML = FALSE)`、`mirt()` 都是 ML |
| 先驗 | 參數的分配，寫成 `b0 ~ normal(0, 100)`。在 ML 之下只用到「範圍」，數值本身不用。例如 `half_normal` 讓標準差保持正的。換成貝氏估計（第 4 節）才會用到數值 |

## 1. 第一個例子：迴歸

```r
library(jaba.rtmb)

cars <- list(mpg = mtcars$mpg, wt = mtcars$wt, hp = mtcars$hp)

reg <- jaba_model({
  b0 ~ normal(0, 100)
  b1 ~ normal(0, 100)
  b2 ~ normal(0, 100)
  sigma ~ half_normal(100)
  mpg ~ normal(b0 + b1 * wt + b2 * hp, sigma, observed = TRUE)
})

fit <- jaba(reg, data = cars, method = "ml")
fit
summary(fit)
```

```
jaba ML fit: -logLik 74.326169, convergence 0, max |gradient| 6.3e-07, 0.00 s
  parameters (estimated):            b0, b1, b2, sigma
  summary() for estimates and standard errors
```

−logLik 74.326 和 `logLik(lm(mpg ~ wt + hp, mtcars))` 相同。
`convergence` 是 0、`max |gradient|` 很小（小於 0.001），就表示估計成功。不是的話，`fit` 會印出提醒。

四個規則：

1. `mpg` 在 `data` 裡，所以是觀測值，那一行要寫 `observed = TRUE`（沒寫會停下來。這樣 `data` 裡的名字打錯時，觀測值不會悄悄變成未知數）。`b0`、`b1`、`b2`、`sigma` 不在 `data` 裡，所以是未知數。每個未知數都要有自己的一行 `~`。既不在 `data` 也沒有宣告的名字，會停下來並說「`b0` is used before it is defined」。
2. 所有東西放同一個 list：資料、共變數、`n_subj` 這類大小。和 `mpg` 一樣長的向量，會一列一列對應。
3. 不必給起始值。估不出來時再給：`jaba(reg, data = cars, method = "ml", inits = list(b0 = 20))`。
4. `normal(mu, sigma)` 的第二個數是標準差，和 PyMC、Stan 一樣。BUGS 的 `dnorm` 第二個數是精確度，這裡不是。

## 2. 有潛在變數的模式

潛在變數是每人或每組各有一個值的未知數。用 `dim =` 宣告它有幾個，再用管線說要怎麼積分掉：

| 管線 | 積分方法 |
|---|---|
| `\|> quadrature()` | 每人或每組各自的適應求積（每個維度 10 點） |
| `\|> laplace()` | Laplace 近似（交叉設計、每人維度很多時） |
| `\|> enumerate()` | 對離散未知數的每個值精確加總（潛在類別） |

### 隨機截距和隨機斜率（對照 lmer）

對照 `lmer(Reaction ~ Days + (1 | Subject) + (0 + Days | Subject), REML = FALSE)`：

```r
ss <- lme4::sleepstudy
sleep <- list(rt = ss$Reaction, days = ss$Days, subj = as.integer(ss$Subject), n_subj = 18)

sleep_model <- jaba_model({
  b0 ~ normal(0, 1000)
  b1 ~ normal(0, 1000)
  sigma ~ half_normal(100)
  tau0 ~ half_normal(100)
  tau1 ~ half_normal(100)
  u0 ~ normal(0, tau0, dim = n_subj) |> quadrature()
  u1 ~ normal(0, tau1, dim = n_subj) |> quadrature()
  rt ~ normal(b0 + u0[subj] + (b1 + u1[subj]) * days, sigma, observed = TRUE)
})

fit <- jaba(sleep_model, data = sleep, method = "ml")
fit
```

```
jaba ML fit: -logLik 876.001628, convergence 0, max |gradient| 0.00014, 1.22 s
  parameters (estimated):            b0, b1, sigma, tau0, tau1
  integrated out (quadrature, 10 pts): u0, u1
  summary() for estimates and standard errors
```

`u0` 每個受試者一個（`dim = n_subj`），`u0[subj]` 取出每一列所屬受試者的值。結果和 lmer 相同（−876.002）。

### 類別自變數與 Poisson：對照 glmer

對照 `glmer(TICKS ~ 0 + YEAR + (1 | BROOD), family = poisson)`。
類別自變數最簡單的寫法是每個水準一個截距，寫成 `b[year]`。因子直接放進 list，jaba 會用它的代碼 1、2、3：

```r
gt <- lme4::grouseticks
brood <- droplevels(gt$BROOD)
ticks <- list(ticks = gt$TICKS, year = gt$YEAR, brood = brood, n_brood = nlevels(brood))

ticks_model <- jaba_model({
  b ~ normal(0, 10, dim = 3)
  tau ~ half_normal(10)
  u ~ normal(0, tau, dim = n_brood) |> quadrature()
  ticks ~ poisson(log = b[year] + u[brood], observed = TRUE)
})

fit <- jaba(ticks_model, data = ticks, method = "ml")
```

想要「截距加對比」（像 `TICKS ~ YEAR`），就用 `|> fix()` 把第一個水準固定成 0：

```r
  b0 ~ normal(0, 10)
  d ~ normal(0, 10, dim = 3) |> fix(c(0, NA, NA))
  ticks ~ poisson(log = b0 + d[year] + u[brood], observed = TRUE)
```

glmer 的預設（`nAGQ = 1`）是 Laplace 近似。jaba 每組用 10 個求積點，比較準，所以對數概似會差零點幾（這裡 jaba −1014.89，glmer −1015.29）。
估計值和 `glmer(..., nAGQ = 10)` 相同（tau 都是 1.2754）。但 glmer 在 `nAGQ > 1` 時印出的對數概似少了一個常數（印出 −549.39），不能拿來比。

### IRT：Rasch 與 2PL

作答資料用長格式：`y`、`person`、`item` 三欄，一列是一筆作答。

```r
y_wide <- as.matrix(mirt::expand.table(mirt::LSAT7))   # 1000 人、5 題
n_person <- nrow(y_wide)
n_item <- ncol(y_wide)
lsat7 <- list(
  y = as.vector(y_wide),
  person = rep(seq_len(n_person), times = n_item),
  item = rep(seq_len(n_item), each = n_person),
  n_person = n_person,
  n_item = n_item
)

# Rasch：鑑別度都是 1，估題目難度 b 和能力的標準差 s_theta
rasch <- jaba_model({
  b ~ normal(0, 2, dim = n_item)
  s_theta ~ half_normal(2)
  theta ~ normal(0, s_theta, dim = n_person) |> quadrature()
  y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
})
fit <- jaba(rasch, data = lsat7, method = "ml")
```

−logLik 2664.901，和 `mirt(..., "Rasch")` 相同。

2PL 要估每題的鑑別度，所以能力的標準差要固定成 1，不然鑑別度和標準差分不開。鑑別度是正的，所以模式寫成 `exp(log_a)`：

```r
twopl <- jaba_model({
  log_a ~ normal(0, 1, dim = n_item)
  b ~ normal(0, 2, dim = n_item)
  theta ~ normal(0, 1, dim = n_person) |> quadrature()
  y ~ bernoulli(logit = exp(log_a[item]) * (theta[person] - b[item]), observed = TRUE)
})
fit <- jaba(twopl, data = lsat7, method = "ml")
```

−logLik 2658.806（mirt 是 2658.805）。

沒有寫管線的話，`theta` 會被當成 1000 個參數一個一個估。jaba 會警告 `theta` 有 1000 個元素、會被逐一估計。
不確定時，看 `fit` 印出的清單：每人一個的量應該在 `integrated out` 或 `summed over classes` 底下，不應該在 `parameters`。

### 潛在類別分析（LCA）

```r
lca <- jaba_model({
  pi ~ dirichlet(c(1, 1))                        # 各類別的比例，加起來是 1
  p ~ uniform(0, 1, dim = c(2, n_item))          # 第 k 類答對第 j 題的機率
  z ~ categorical(pi, dim = n_person) |> enumerate()
  y ~ bernoulli(p = p[z[person], item], observed = TRUE)
})
fit <- jaba(lca, data = lsat7, method = "ml", inits = list(p = matrix(c(0.3, 0.7), 2, n_item)))
post_class(fit)   # 每個人屬於各類別的機率（1000 x 2）
```

`z` 是離散的，`enumerate()` 會對兩個類別精確加總。
`p` 的起始值讓兩類一開始就不同。兩類起始值完全一樣的話，估計會停在「兩類相同」。
類別的編號是任意的，要看 `p` 才知道哪一類是哪一類。

`summary(fit)` 裡的 `alr(pi)` 是 log(pi[1] / pi[2])，是估計時用的沒有限制的尺度。比例本身用 `jaba_values(fit)$pi` 看（這裡是 0.318 和 0.682）。

類別多或某一類很小時，常有機率估到 0 或 1。這時 `fit` 會提醒梯度沒有接近 0，`summary()` 會列出 SE 是 NA 的參數。其他參數的 SE 照樣可以用。減少類別數或改用貝氏估計（第 4 節）通常就沒有這個問題。

## 3. 看結果

| 函數 | 給什麼 |
|---|---|
| `fit` | −logLik、收斂情形、每個未知數怎麼處理 |
| `summary(fit)` | 估計值（`est`）和標準誤（`se`）。先驗是 `lognormal` 的參數在對數尺度上估計，顯示成 `log(a[1])`。`est_orig`、`se_orig` 是原尺度 |
| `jaba_values(fit)` | 所有參數的原尺度值，形狀和模式裡一樣（`p` 是 2 x 5 矩陣） |
| `logLik(fit)`、`AIC(fit)` | 比較模式 |
| `jaba_fit_indices(fit, n = 人數)` | AIC、BIC、樣本數調整的 BIC |
| `post_class(fit)` | 潛在類別模式：每個人屬於各類別的機率 |
| `jaba_casewise(fit)$eap` | 每個人潛在變數的估計（EAP）。`$post_sd` 是它的後驗標準差 |

## 4. 貝氏估計

ML 給每個參數一個最好的值和一個標準誤。貝氏估計給每個參數一整個後驗分配。
這時先驗的數值會用到，所以要寫你相信的先驗（`normal(0, 1000)` 表示「幾乎沒有意見」）。模式不用改，換 `method` 就好：

| `method` | 怎麼算 | 什麼時候用 |
|---|---|---|
| `"bayes"`（`jaba_elgm()`） | 求積：在後驗眾數附近放點，不抽樣 | 預設的選擇，快，而且每次結果一樣 |
| `"mcmc"`（`jaba_mcmc()`） | 抽樣：4 條鏈的隨機漫步 Metropolis，只抽參數 | 檢查 `"bayes"` 的結果，或後驗很偏斜時 |
| `"stan"` | tmbstan 的 NUTS | 用比較好的抽樣器做同樣的檢查 |

ELGM 是方法的名稱（extended latent Gaussian model，Stringer 等人 2023）。輸出標題是 `ELGM, AGHQ (k = 3)`，AGHQ 是放點的方式。
和 JAGS 不同，潛在變數仍然是積分掉的。估計的設定寫在 `method` 後面，例如 `jaba(model, data = dat, method = "mcmc", iter = 20000)`。

sleepstudy 只放隨機截距：

```r
sleep_ri <- jaba_model({
  b0 ~ normal(0, 1000)
  b1 ~ normal(0, 1000)
  sigma ~ half_normal(100)
  tau ~ half_normal(100)
  u ~ normal(0, tau, dim = n_subj) |> quadrature()
  rt ~ normal(b0 + u[subj] + b1 * days, sigma, observed = TRUE)
})
fit_b <- jaba(sleep_ri, data = sleep, method = "bayes")
fit_b
```

```
jaba ELGM, AGHQ (k = 3)
  parameters (posterior):            b0, b1, sigma, tau
  integrated out (quadrature, 10 pts, re-centred at each value): u
  log evidence log p(y) -914.3606 (includes the priors)
  0.23 s
   par   mean      sd   q025   q500   q975
    b0 251.38 10.0695 231.64 251.38 271.11
    b1  10.47  0.8053   8.89  10.47  12.05
 sigma  31.23  1.7378  27.96  31.18  34.77
   tau  39.65  7.2243  27.27  39.03  55.58
```

`mean`、`sd` 是後驗平均和後驗標準差。`q025` 到 `q975` 是 95% 可信區間。`log evidence` 用來比較貝氏模式，越大越好。輸出後面還有檢查：離眾數多遠，以及格點和重要性抽樣的比較。

- 先驗是 `lognormal` 的參數（例如鑑別度 `a`）在對數尺度上估計，顯示成 `log(a[1])`。另一張表給原尺度的值，報告時用那張表。`log(a[1])` 平均的 `exp()` 不是 `a[1]` 的後驗平均。
- 參數很多時（超過 6 個，例如 5 題 2PL 有 10 個）：完整格點會有 3^10 = 59,049 個點。jaba 會改用稀疏格點（幾百個點），印出訊息，並用 SIR 抽樣補上分位數。
- MCMC 的收斂：`ess`（4 條鏈合計的有效樣本數）至少 400，`rhat` 小於 1.01。不到時輸出會提醒。這時增加 `iter`：`jaba(sleep_ri, data = sleep, method = "mcmc", iter = 20000)`。軌跡圖：`plot(fit$draws[fit$chain == 1, 1], type = "l")`。

### 同一個模式用好幾種方法估計

每次 `jaba(model, data = , method = )` 都會重建模式（大模式要幾秒）。不給 `method` 時，`jaba()` 只建模式不估計（印出的最後一行是 `not fitted yet`）：

```r
mod <- jaba(sleep_ri, data = sleep)
fit_ml <- jaba_ml(mod)
fit_b <- jaba_elgm(mod)   # 會加上先驗重建一次（它會說）
```

## 5. 自己選積分方法（進階，可以跳過）

每人一個的未知數，人或組彼此獨立、每人只有少數幾個維度時，先選 `quadrature()`。
交叉設計、每人維度很多，或每個效果的資訊很多（隨機題目、組、評分者）時，用 `laplace()`。
離散的未知數用 `enumerate()` 精確加總。
`grid(nodes = )`、`vi()`、`cut()`、`fix()` 和完整的分配清單，見 [README](../README.md#writing-a-model)。

## 其他寫法

`jaba_rtmb()` 包住手寫的 RTMB 目標函數。BUGS 程式（`quote({ ... })`，有 `for` 迴圈和 `dnorm(mu, sd = )`）由另一個套件 [jabaBugs](https://github.com/jiewenTsai/jabaBugs) 讀，jaba 不讀。估計方法和檢查的說明在 [details.md](details.md)。
