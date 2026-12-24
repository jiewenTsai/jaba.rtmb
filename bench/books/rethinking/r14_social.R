# Statistical Rethinking 2e §14.4, m14.7：社會關係模式（KosterLeckie 送禮），用 jaba 的簡易介面重寫
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
suppressMessages(library(tidyverse))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
ex_dir <- file.path(book_dir, "rethinking", "r14_social")
out_dir <- "~/.claude/jobs/0338e0c6/tmp/books/rethinking"

env <- new.env()
load(file.path(book_dir, "data", "rethinking_KosterLeckie.rda"), envir = env)
kl <- env$kl_dyads
dat <- list(
  yAB = kl$giftsAB,
  yBA = kl$giftsBA,
  hA = kl$hidA,
  hB = kl$hidB,
  n_dyad = nrow(kl),
  n_house = max(kl$hidB),
  zero = c(0, 0)
)

# 書上的 m14.7（中心化的 MVN 寫法）。
# 2 × 2 的 LKJ(eta) 就是 (rho + 1) / 2 ~ Beta(eta, eta)：用 dbeta 寫，和書上的先驗完全相同
code <- quote({
  for (h in 1:n_house) {
    gr[h, 1:2] ~ dmnorm(zero[1:2], cov = S_gr[1:2, 1:2])
  }
  for (d in 1:n_dyad) {
    dd[d, 1:2] ~ dmnorm(zero[1:2], cov = S_d[1:2, 1:2])
    yAB[d] ~ dpois(exp(a + gr[hA[d], 1] + gr[hB[d], 2] + dd[d, 1]))
    yBA[d] ~ dpois(exp(a + gr[hB[d], 1] + gr[hA[d], 2] + dd[d, 2]))
  }
  S_gr[1, 1] <- sigma_g^2
  S_gr[2, 2] <- sigma_r^2
  S_gr[1, 2] <- rho_gr * sigma_g * sigma_r
  S_gr[2, 1] <- rho_gr * sigma_g * sigma_r
  S_d[1, 1] <- sigma_d^2
  S_d[2, 2] <- sigma_d^2
  S_d[1, 2] <- rho_d * sigma_d^2
  S_d[2, 1] <- rho_d * sigma_d^2
  rho_gr <- 2 * r01_gr - 1
  rho_d <- 2 * r01_d - 1
  r01_gr ~ dbeta(4, 4)
  r01_d ~ dbeta(8, 8)
  a ~ dnorm(0, sd = 1)
  sigma_g ~ dexp(1)
  sigma_r ~ dexp(1)
  sigma_d ~ dexp(1)
})

t0 <- proc.time()[["elapsed"]]
mod <- jaba(code, dat)
sec_build <- proc.time()[["elapsed"]] - t0
print(mod)
cat("build seconds:", sec_build, "\n")
t1 <- proc.time()[["elapsed"]]
fit <- jaba_ml(mod)
sec_ml <- proc.time()[["elapsed"]] - t1
print(fit)
sm <- summary(fit)
print(sm)
cat("ML seconds:", sec_ml, "\n")

vals <- jaba_values(fit)
pick <- function(lab, col = "est") sm[[col]][sm$par == lab]
# delta 法：rho = 2 r01 - 1；w = atanh(rho) = 0.5 logit(r01)
r01_se <- c(gr = pick("r01_gr", "se"), d = pick("r01_d", "se"))
rho_hat <- c(gr = 2 * vals$r01_gr - 1, d = 2 * vals$r01_d - 1)
jaba_tab <- tibble(
  parameter = c("a", "log_sigma_g", "log_sigma_r", "w_gr", "log_sigma_d", "w_d",
    "sigma_g", "sigma_r", "rho_gr", "sigma_d", "rho_d", "nll"),
  jaba_ml = c(vals$a, log(vals$sigma_g), log(vals$sigma_r), atanh(rho_hat[["gr"]]), log(vals$sigma_d),
    atanh(rho_hat[["d"]]), vals$sigma_g, vals$sigma_r, rho_hat[["gr"]], vals$sigma_d, rho_hat[["d"]], fit$nll),
  jaba_se = c(pick("a", "se"), pick("log(sigma_g)", "se"), pick("log(sigma_r)", "se"),
    r01_se[["gr"]] * 2 / (1 - rho_hat[["gr"]]^2), pick("log(sigma_d)", "se"),
    r01_se[["d"]] * 2 / (1 - rho_hat[["d"]]^2),
    pick("log(sigma_g)", "se_orig"), pick("log(sigma_r)", "se_orig"), 2 * r01_se[["gr"]],
    pick("log(sigma_d)", "se_orig"), 2 * r01_se[["d"]], NA)
)

rtmb <- read_csv(file.path(ex_dir, "report", "estimates.csv"), show_col_types = FALSE)
rtmb_fit <- read_csv(file.path(ex_dir, "report", "fit.csv"), show_col_types = FALSE)
book <- read_csv(file.path(ex_dir, "report", "table_book.csv"), show_col_types = FALSE) |>
  distinct(parameter, .keep_all = TRUE) |>
  select(parameter, book_value, book_sd = book_sd_or_se)
rtmb_ml <- rtmb |>
  filter(method == "LE-MML (all Laplace)") |>
  select(parameter, rtmb_ml = estimate, rtmb_se = se_or_sd) |>
  bind_rows(tibble(parameter = "nll", rtmb_ml = rtmb_fit$nll[rtmb_fit$method == "LE-MML (all Laplace)"], rtmb_se = NA))
res <- jaba_tab |>
  left_join(rtmb_ml, by = "parameter") |>
  left_join(book, by = "parameter") |>
  mutate(diff = jaba_ml - rtmb_ml, diff_in_book_sd = (jaba_ml - book_value) / book_sd, jaba_ml_sec = sec_ml) |>
  select(parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd, jaba_se, rtmb_se, jaba_ml_sec)
print(as.data.frame(res), digits = 6)
write_csv(res, file.path(out_dir, "r14_social.csv"))

# 貝氏：外層正好 6 個（a、3 個 sigma、2 個 rho），ML 少於 30 秒時跑 jaba_elgm()（k = 3，3^6 = 729 點）
if (sec_ml + sec_build < 30) {
  t2 <- proc.time()[["elapsed"]]
  fit_b <- jaba_elgm(mod)
  sec_elgm <- proc.time()[["elapsed"]] - t2
  print(fit_b)
  str(fit_b$model$layers[c("fixed", "random", "sr")])
  eb <- fit_b$summary
  eo <- fit_b$summary_orig
  mean_of <- function(lab) eb$mean[eb$par == lab]
  sd_of <- function(lab) eb$sd[eb$par == lab]
  # rho = 2 r01 - 1 的後驗平均、SD：線性，直接換
  elgm_tab <- tibble(
    parameter = c("a", "sigma_g", "sigma_r", "rho_gr", "sigma_d", "rho_d"),
    jaba_elgm_mean = c(mean_of("a"), eo$mean[match(c("sigma_g", "sigma_r"), eo$par)], 2 * mean_of("r01_gr") - 1,
      eo$mean[eo$par == "sigma_d"], 2 * mean_of("r01_d") - 1),
    jaba_elgm_sd = c(sd_of("a"), eo$sd[match(c("sigma_g", "sigma_r"), eo$par)], 2 * sd_of("r01_gr"),
      eo$sd[eo$par == "sigma_d"], 2 * sd_of("r01_d"))
  ) |>
    left_join(rtmb |> filter(method == "ELGM") |> select(parameter, rtmb_elgm_mean = estimate, rtmb_elgm_sd = se_or_sd),
      by = "parameter") |>
    left_join(book, by = "parameter") |>
    mutate(
      diff_in_post_sd = (jaba_elgm_mean - rtmb_elgm_mean) / rtmb_elgm_sd,
      elgm_diff_in_book_sd = (jaba_elgm_mean - book_value) / book_sd,
      jaba_elgm_sec = sec_elgm
    )
  print(as.data.frame(elgm_tab), digits = 6)
  cat("ELGM log p(y): jaba", fit_b$log_ml, " RTMB", rtmb_fit$log_ml[rtmb_fit$method == "ELGM"], "\n")
  res_out <- res |> left_join(elgm_tab |> select(-book_value, -book_sd), by = "parameter")
  write_csv(res_out, file.path(out_dir, "r14_social.csv"))
} else {
  cat("ELGM: skipped (ML took", sec_ml + sec_build, "seconds)\n")
}
