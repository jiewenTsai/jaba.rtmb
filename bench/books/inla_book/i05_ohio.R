# Wang, Ryan & Faraway §5：Ohio 兒童喘鳴，二元反應加每名兒童的 iid 隨機截距
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(dplyr))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "inla_book/i05_ohio")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/inla_book/i05_ohio.csv"

raw <- faraway::ohio
dat <- list(y = raw$resp, age = raw$age, smoke = raw$smoke, child = raw$id + 1, N = nrow(raw),
  C = length(unique(raw$id)))

# 書（INLA 預設）：截距平坦，斜率 N(0, 精確度 0.001)，iid 精確度 ~ Gamma(1, 5e-5)
code <- quote({
  for (i in 1:N) {
    y[i] ~ dbern(p[i])
    logit(p[i]) <- b0 + b_age * age[i] + b_smoke * smoke[i] + u[child[i]]
  }
  for (c in 1:C) {
    u[c] ~ dnorm(0, tau)
  }
  b0 ~ dflat()
  b_age ~ dnorm(0, 0.001)
  b_smoke ~ dnorm(0, 0.001)
  tau ~ dgamma(1, 5e-5)
})

t0 <- proc.time()[["elapsed"]]
fit <- jaba_ml(code, dat)
sec_ml <- proc.time()[["elapsed"]] - t0
print(fit)
print(summary(fit))
cat(sprintf("ML wall time %.2f s\n", sec_ml))

rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
rtmb_fit <- read.csv(file.path(ex_dir, "report/fit.csv"))
nll_rtmb <- rtmb_fit |> filter(method == "LE-MML (SR)") |> pull(nll)
cat(sprintf("-logLik: jaba %.6f, RTMB LE-MML %.6f, diff %.2e\n", fit$nll, nll_rtmb, fit$nll - nll_rtmb))

vals <- jaba_values(fit)
jaba_est <- c(beta0 = vals$b0, beta_age = vals$b_age, beta_smoke = vals$b_smoke, log_sigma = -0.5 * log(vals$tau))

book_all <- read.csv(file.path(ex_dir, "report/table_book.csv")) |>
  select(parameter, book_value, book_sd = book_sd_or_se, book_location) |>
  mutate(parameter = recode(parameter, sigma = "log_sigma"))
book_ml <- book_all |> filter(grepl("glmer", book_location)) |> select(-book_location)

res <- tibble(parameter = names(jaba_est), jaba_ml = unname(jaba_est)) |>
  left_join(rtmb |> filter(method == "LE-MML (SR)") |> select(parameter, rtmb_ml = estimate), by = "parameter") |>
  mutate(diff = jaba_ml - rtmb_ml) |>
  left_join(book_ml, by = "parameter") |>
  mutate(
    book_diff_abs = ifelse(parameter == "log_sigma", exp(jaba_ml), jaba_ml) - book_value,
    diff_in_book_sd = book_diff_abs / book_sd
  )

# ELGM：外層 4 個參數。
# (a) 書的寫法（中心化 u ~ N(0, tau)）：貝氏時 jaba 把 u 放 Laplace 層。
t0 <- proc.time()[["elapsed"]]
fit_b <- jaba_elgm(code, dat)
cat(sprintf("ELGM (centered) k = 3 wall time %.2f s\n", proc.time()[["elapsed"]] - t0))
print(fit_b)
describe_layers(fit_b$model)

# (b) 非中心化 u = sigma * z，z ~ N(0, 1)：分配已知，要寫 latent = "z"；貝氏時 z 用固定格點 SR（和 RTMB 版一樣）
code_nc <- quote({
  for (i in 1:N) {
    y[i] ~ dbern(p[i])
    logit(p[i]) <- b0 + b_age * age[i] + b_smoke * smoke[i] + sigma * z[child[i]]
  }
  for (c in 1:C) {
    z[c] ~ dnorm(0, 1)
  }
  sigma <- 1 / sqrt(tau)
  b0 ~ dflat()
  b_age ~ dnorm(0, 0.001)
  b_smoke ~ dnorm(0, 0.001)
  tau ~ dgamma(1, 5e-5)
})
t0 <- proc.time()[["elapsed"]]
fit_nc <- jaba_ml(code_nc, dat, latent = "z")
cat(sprintf("non-centered ML: -logLik %.6f (diff to centered %.2e), %.2f s\n", fit_nc$nll, fit_nc$nll - fit$nll,
  proc.time()[["elapsed"]] - t0))
t0 <- proc.time()[["elapsed"]]
fit_bnc <- jaba_elgm(code_nc, dat, latent = "z")
cat(sprintf("ELGM (non-centered) k = 3 wall time %.2f s\n", proc.time()[["elapsed"]] - t0))
print(fit_bnc)
describe_layers(fit_bnc$model)

elgm_row <- function(fb, label) {
  pick <- which(fb$summary$par == "log(tau)")
  s1 <- jaba_moment(fb, \(p) exp(-0.5 * p[pick]))
  s2 <- jaba_moment(fb, \(p) exp(-p[pick]))
  ls1 <- jaba_moment(fb, \(p) -0.5 * p[pick])
  ls2 <- jaba_moment(fb, \(p) 0.25 * p[pick]^2)
  sm <- fb$summary
  tibble(elgm = label, parameter = c("beta0", "beta_age", "beta_smoke", "log_sigma", "sigma"),
    mean = c(sm$mean[sm$par == "b0"], sm$mean[sm$par == "b_age"], sm$mean[sm$par == "b_smoke"], ls1, s1),
    sd = c(sm$sd[sm$par == "b0"], sm$sd[sm$par == "b_age"], sm$sd[sm$par == "b_smoke"], sqrt(ls2 - ls1^2),
      sqrt(s2 - s1^2)))
}
elgm <- bind_rows(elgm_row(fit_b, "centered (Laplace u)"), elgm_row(fit_bnc, "non-centered (SR z)")) |>
  left_join(rtmb |> filter(method == "ELGM") |> select(parameter, rtmb_elgm_mean = estimate, rtmb_elgm_sd = se_or_sd),
    by = "parameter")
print(as.data.frame(elgm))
book_b <- book_all |> filter(!grepl("glmer", book_location)) |> mutate(parameter = recode(parameter, log_sigma = "sigma"))
print(as.data.frame(elgm |> inner_join(book_b, by = "parameter", relationship = "many-to-many") |>
  mutate(diff_in_book_sd = (mean - book_value) / book_sd) |> select(elgm, parameter, mean, book_value, book_sd,
  diff_in_book_sd, book_location)))

nc <- elgm |> filter(elgm == "non-centered (SR z)", parameter != "sigma")
res <- res |> left_join(nc |> select(parameter, jaba_elgm_nc_mean = mean, jaba_elgm_nc_sd = sd, rtmb_elgm_mean,
  rtmb_elgm_sd), by = "parameter") |>
  left_join(elgm |> filter(elgm == "centered (Laplace u)", parameter != "sigma") |>
    select(parameter, jaba_elgm_c_mean = mean, jaba_elgm_c_sd = sd), by = "parameter") |>
  select(parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, everything())
print(as.data.frame(res))
write.csv(res, out_csv, row.names = FALSE)
