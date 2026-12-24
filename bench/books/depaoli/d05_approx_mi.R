# Depaoli (2021) §5.5：HS1939 兩校的近似測量不變性，jaba 版
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "depaoli/d05_approx_mi")
out_csv <- "~/.claude/jobs/0338e0c6/tmp/books/depaoli/d05_approx_mi.csv"

# 資料：和 model.R 的 load_hs() 一樣（第 1 組 Pasteur）
raw <- lavaan::HolzingerSwineford1939
group <- ifelse(raw$school == "Pasteur", 1L, 2L)
y <- unname(as.matrix(raw[, paste0("x", 1:9)]))

# BUGS 模式：λ_jg = λ̄_j + s_g d_j、ν_jg = ν̄_j + s_g e_j（s = +1, −1）
# 因素分數解析積掉：y_i | g ~ MVN(ν_g + Λ_g κ_g, Λ_g Φ Λ_g' + Θ)，Φ 對角 1；κ_1 = 0
# （第一種寫法把因素分數 eta[i, 1:3] ~ dmnorm(kappa, Phi) 當潛在變數，jaba_ml 第一步就 NaN，
#  見 d05_approx_mi_factorscores.log；改成和 RTMB 一樣的解析寫法）
code_body <- quote({
  for (i in 1:N) {
    y[i, 1:J] ~ dmnorm(mu[g[i], 1:J], cov = Sig[g[i], 1:J, 1:J])
  }
  for (j in 1:J) {
    for (h in 1:2) {
      lam[j, h] <- lam_bar[j] + s[h] * d[j]
      nu[j, h] <- nu_bar[j] + s[h] * e[j]
      mu[h, j] <- nu[j, h] + lam[j, h] * kappa[h, f[j]]
    }
    d[j] ~ dnorm(0, sd = sd_d)
    e[j] ~ dnorm(0, sd = sd_e)
    lam_bar[j] ~ dnorm(0, sd = 10)
    nu_bar[j] ~ dnorm(0, sd = 10)
    theta[j] ~ dunif(0, 10)
  }
  for (h in 1:2) {
    for (j in 1:J) {
      for (k in 1:J) {
        Sig[h, j, k] <- lam[j, h] * lam[k, h] * Phi[f[j], f[k]] + I9[j, k] * theta[j]^2
      }
    }
  }
  for (k in 1:3) {
    kappa[1, k] <- 0
    kappa[2, k] ~ dnorm(0, sd = 10)
    Phi[k, k] <- 1
  }
  Phi[1, 2] <- rho[1]
  Phi[2, 1] <- rho[1]
  Phi[1, 3] <- rho[2]
  Phi[3, 1] <- rho[2]
  Phi[2, 3] <- rho[3]
  Phi[3, 2] <- rho[3]
  for (k in 1:3) {
    rho[k] ~ dunif(-1, 1)
  }
})
code_fixed <- eval(substitute(quote(B), list(B = code_body)))
# σ 估計版：再加 σ_d、σ_e ~ half-normal(0, 0.25)（RTMB ELGM 的先驗）
body_est <- code_body
body_est[[length(body_est) + 1]] <- quote(sd_d ~ T(dnorm(0, sd = 0.25), 0, Inf))
body_est[[length(body_est) + 1]] <- quote(sd_e ~ T(dnorm(0, sd = 0.25), 0, Inf))
code_est <- eval(substitute(quote(B), list(B = body_est)))

base <- list(y = y, g = group, N = nrow(y), J = 9, f = rep(1:3, each = 3), s = c(1, -1), I9 = diag(9))
# 起始值：先驗抽的 ρ、θ 會讓 Σ 不正定，給和 RTMB start_par 一樣的值
inits <- list(nu_bar = colMeans(y), lam_bar = sqrt(apply(y, 2, var)) * 0.7,
  theta = sqrt(apply(y, 2, var)) * 0.7, rho = c(0.4, 0.3, 0.2), kappa = rbind(NA, c(0, 0, 0)))

# (a) 書的設定：DIFF ~ N(0, 0.05) ⇔ σ_d = σ_e = sqrt(0.05 / 4)，當資料給；d、e 分配已知，寫進 latent
dat_fixed <- c(base, list(sd_d = sqrt(0.0125), sd_e = sqrt(0.0125)))
t0 <- proc.time()[["elapsed"]]
fit_a <- jaba_ml(code_fixed, dat_fixed, latent = c("d", "e"), inits = inits)
sec_a <- proc.time()[["elapsed"]] - t0
print(fit_a)
sm_a <- summary(fit_a)
print(sm_a)
cat("fixed sd seconds (build + fit):", sec_a, "\n")

# (b) σ_d、σ_e 估計
t0 <- proc.time()[["elapsed"]]
fit_b <- jaba_ml(code_est, base, inits = c(inits, list(sd_d = 0.1, sd_e = 0.1)))
sec_b <- proc.time()[["elapsed"]] - t0
print(fit_b)
sm_b <- summary(fit_b)
print(sm_b |> filter(grepl("kappa|sd_", par)))
cat("estimated sd seconds (build + fit):", sec_b, "\n")

inner_mode <- function(fit) {
  obj <- fit$model$obj
  obj$fn(fit$par)
  obj$env$parList(fit$par, obj$env$last.par)
}
mode_a <- inner_mode(fit_a)
va <- jaba_values(fit_a)
vb <- jaba_values(fit_b)

est_rtmb <- read.csv(file.path(ex_dir, "report/estimates.csv"))
fit_rtmb <- read.csv(file.path(ex_dir, "report/fit.csv"))
book <- read.csv(file.path(ex_dir, "report/table_book.csv"))
devs <- read.csv(file.path(ex_dir, "report/table_deviations.csv"))
fac <- c("visual", "textual", "speed")
rtmb_kappa <- function(m) est_rtmb |> filter(method == m) |> filter(parameter %in% fac) |> pull(estimate)

tab_a <- tibble(
  parameter = c(paste0("kappa_", fac, " (Approximate)"), paste0("lambda_avg_x", 1:9), paste0("nu_avg_x", 1:9),
    paste0("dev_lambda_group1_x", 1:9), paste0("dev_nu_group1_x", 1:9)),
  jaba_ml = c(va$kappa[2, ], va$lam_bar, va$nu_bar, mode_a$d, mode_a$e)
) |>
  left_join(book |> select(parameter, book_value, book_sd = book_sd_or_se, rtmb_book = rtmb_value), by = "parameter") |>
  mutate(rtmb_ml = rtmb_book, setting = "sd fixed sqrt(0.0125)")
tab_a$rtmb_ml[1:3] <- rtmb_kappa("LE-MML (sd fixed = sqrt(0.0125))")
tab_a$rtmb_ml[grepl("dev_lambda", tab_a$parameter)] <- devs$lemml_fixed_mode[devs$type == "loading"]
tab_a$rtmb_ml[grepl("dev_nu", tab_a$parameter)] <- devs$lemml_fixed_mode[devs$type != "loading"]
tab_b <- tibble(setting = "sd estimated",
  parameter = c(paste0("kappa_", fac), "log_sd_d", "log_sd_e"),
  jaba_ml = c(vb$kappa[2, ], log(vb$sd_d), log(vb$sd_e)),
  rtmb_ml = c(rtmb_kappa("LE-MML (sd estimated)"),
    est_rtmb$estimate[est_rtmb$method == "LE-MML (sd estimated)" & grepl("log_sd", est_rtmb$parameter)]))
out <- bind_rows(tab_a, tab_b,
  tibble(setting = "sd fixed sqrt(0.0125)", parameter = "-logLik", jaba_ml = -as.numeric(logLik(fit_a)),
    rtmb_ml = fit_rtmb$nll[fit_rtmb$method == "LE-MML (sd fixed)"]),
  tibble(setting = "sd estimated", parameter = "-logLik", jaba_ml = -as.numeric(logLik(fit_b)),
    rtmb_ml = fit_rtmb$nll[fit_rtmb$method == "LE-MML (sd estimated)"])) |>
  mutate(diff = jaba_ml - rtmb_ml, diff_in_book_sd = (jaba_ml - book_value) / book_sd) |>
  select(setting, parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd)
print(out, n = Inf, width = Inf)
write.csv(out, out_csv, row.names = FALSE)
cat("ELGM: skipped (fixed: 36, estimated: 38 outer parameters > 6)\n")
