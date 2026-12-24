# VerbAgg：人 × 題交叉的 Rasch（LLTM + 隨機題目殘差 + 性別 DIF），用 jaba 重寫
# RTMB 版：logit P = x_i'β + γ g_p + σ_θ z_p − b_i + δ_i g_p
#   z_p（SR）、b_i、δ_i（Laplace）；外層 β（5）、γ、log σ_θ、log σ_b、log σ_DIF
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
library(tidyverse)
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "irt_extra/x01_verbagg_crossed")
out_dir <- "~/.claude/jobs/0338e0c6/tmp/books/irt_extra"

# 資料：和 load_verbagg() 一樣
raw <- lme4::VerbAgg
person_id <- as.integer(raw$id)
item_id <- as.integer(raw$item)
item_tab <- raw[!duplicated(item_id), c("item", "btype", "situ", "mode")]
item_tab <- item_tab[order(as.integer(item_tab$item)), ]
x_item <- unname(model.matrix(~ btype + situ + mode, data = item_tab))
gender_tab <- raw[!duplicated(person_id), c("id", "Gender")]
gender_tab <- gender_tab[order(as.integer(gender_tab$id)), ]
dat <- list(
  y = as.integer(raw$r2 == "Y"),
  person = person_id,
  item = item_id,
  x = x_item,
  g = ifelse(gender_tab$Gender == "M", 0.5, -0.5),
  N = nrow(raw),
  P = length(unique(person_id)),
  I = nrow(item_tab),
  B = ncol(x_item)
)

# BUGS 模式（先驗照 RTMB 版的 ELGM：β、γ ~ N(0, 5)，σ_θ ~ 半常態(0, 2)，σ_b、σ_DIF ~ 半常態(0, 1)）
# 註：T(..., 0, ) 的上界留空會讓 jaba 出錯（argument "a" is missing），所以寫 Inf
code <- quote({
  for (n in 1:N) {
    y[n] ~ dbern(ilogit(fi[item[n]] + gamma * g[person[n]] + sigma_theta * z[person[n]] -
      b[item[n]] + delta[item[n]] * g[person[n]]))
  }
  for (p in 1:P) {
    z[p] ~ dnorm(0, sd = 1)
  }
  for (i in 1:I) {
    fi[i] <- inprod(x[i, 1:B], beta[1:B])
    b[i] ~ dnorm(0, sd = sigma_b)
    delta[i] ~ dnorm(0, sd = sigma_dif)
  }
  for (k in 1:B) {
    beta[k] ~ dnorm(0, sd = 5)
  }
  gamma ~ dnorm(0, sd = 5)
  sigma_theta ~ T(dnorm(0, sd = 2), 0, Inf)
  sigma_b ~ T(dnorm(0, sd = 1), 0, Inf)
  sigma_dif ~ T(dnorm(0, sd = 1), 0, Inf)
})

rtmb_est <- read_csv(file.path(ex_dir, "report/estimates.csv"), show_col_types = FALSE)
rtmb_fit <- read_csv(file.path(ex_dir, "report/fit.csv"), show_col_types = FALSE)
beta_names <- c("beta[(Intercept)]", "beta[btypescold]", "beta[btypeshout]", "beta[situself]", "beta[modedo]")

tab_of <- function(fit) {
  sm <- summary(fit)
  print(sm)
  tibble(par = sm$par, est = sm$est, se = sm$se) |>
    mutate(
      is_log = str_detect(par, "^log\\("),
      base = str_replace(par, "^log\\((.*)\\)$", "\\1"),
      need_log = !is_log & str_detect(base, "^sigma"),
      jaba_ml = if_else(need_log, log(est), est),
      jaba_se = if_else(need_log, se / est, se),
      parameter = case_when(
        str_detect(base, "^beta\\[") ~ beta_names[as.integer(str_extract(base, "[0-9]+"))],
        str_detect(base, "^sigma") ~ paste0("log_", base),
        TRUE ~ base
      )
    ) |>
    select(parameter, jaba_ml, jaba_se)
}
compare <- function(fit, method, label) {
  ref <- rtmb_est |>
    filter(method == !!method) |>
    select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd)
  nll_ref <- rtmb_fit$nll[rtmb_fit$method == method]
  tab_of(fit) |>
    left_join(ref, by = "parameter") |>
    mutate(diff = jaba_ml - rtmb_ml, diff_in_se = diff / rtmb_se) |>
    bind_rows(tibble(parameter = "-logLik", jaba_ml = fit$nll, rtmb_ml = nll_ref, diff = fit$nll - nll_ref)) |>
    mutate(variant = label)
}

# (1) 簡易介面：latent = "z"（z 的分配完全已知，要自己寫）；b、δ 自動認成潛在變數
t0 <- proc.time()[["elapsed"]]
mod <- jaba(code, dat, latent = "z")
print(mod)
fit_auto <- jaba_ml(mod)
sec_auto <- proc.time()[["elapsed"]] - t0
print(fit_auto)
cmp_auto_lap <- compare(fit_auto, "all-Laplace", "auto vs RTMB all-Laplace")
cmp_auto_le <- compare(fit_auto, "LE-MML", "auto vs RTMB LE-MML")
glmer_ref <- rtmb_est |>
  filter(method == "glmer nAGQ=1") |>
  select(parameter, glmer = estimate)
cmp_auto_lap <- cmp_auto_lap |>
  left_join(glmer_ref, by = "parameter") |>
  mutate(diff_vs_glmer = jaba_ml - glmer)

out <- bind_rows(cmp_auto_lap, cmp_auto_le) |>
  mutate(book_value = NA_real_, book_sd = NA_real_, diff_in_book_sd = NA_real_) |>
  select(parameter, variant, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, everything())
print(as.data.frame(out), digits = 7)
cat("ML seconds (auto, incl. build):", sec_auto, "\n")
write_csv(out, file.path(out_dir, "x01_verbagg_crossed.csv"))

# (2) 指定分層，對 RTMB 的 LE-MML：z 用 SR、b 與 δ 用 Laplace
#     交叉設計下每個 SR 單位碰到 48 個 random 元素，記憶體可能很大；jaba() 建模時會估計並警告
t0 <- proc.time()[["elapsed"]]
fit_sr <- tryCatch(jaba_ml(code, dat, latent = list(sr = "z", random = c("b", "delta"))),
  error = function(e) {
    cat("SR + Laplace error:", conditionMessage(e), "\n")
    NULL
  })
sec_sr <- proc.time()[["elapsed"]] - t0
cat("SR + Laplace seconds:", sec_sr, "\n")
if (!is.null(fit_sr)) {
  print(fit_sr)
  cmp_sr <- compare(fit_sr, "LE-MML", "SR(z) + Laplace(b, delta) vs RTMB LE-MML")
  print(as.data.frame(cmp_sr), digits = 7)
  out <- bind_rows(cmp_sr |> mutate(book_value = NA_real_, book_sd = NA_real_, diff_in_book_sd = NA_real_), out)
  write_csv(out, file.path(out_dir, "x01_verbagg_crossed.csv"))
}
cat("ELGM: 略過（jaba 的外層有 9 個參數 > 6；RTMB 版的 ML 要 68 秒）\n")
