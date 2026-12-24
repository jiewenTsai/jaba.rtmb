# 修正前（v1）與修正後的比較：每個例子的「對 RTMB ML 的最大差」與 -logLik 列的差
suppressMessages(library(tidyverse))
root <- "~/.claude/jobs/0338e0c6/tmp/books"
files <- list.files(root, pattern = "\\.csv$", recursive = TRUE)
files <- files[!startsWith(files, "v1/") & !grepl("_sr|_q15|summary", files)]
summarise_csv <- function(path) {
  if (!file.exists(path)) return(tibble(n = NA, max_abs_diff = NA, nll_diff = NA))
  d <- suppressMessages(read_csv(path, show_col_types = FALSE))
  if (!"diff" %in% names(d)) return(tibble(n = nrow(d), max_abs_diff = NA, nll_diff = NA))
  is_nll <- grepl("logLik|^ll$|^nll|-ll", d$parameter, ignore.case = TRUE)
  tibble(n = nrow(d), max_abs_diff = suppressWarnings(max(abs(d$diff[!is_nll]), na.rm = TRUE)),
    nll_diff = if (any(is_nll)) paste(signif(d$diff[is_nll], 3), collapse = " / ") else NA_character_)
}
out <- map_dfr(files, \(f) {
  new <- summarise_csv(file.path(root, f))
  old <- summarise_csv(file.path(root, "v1", f))
  tibble(example = sub("\\.csv$", "", f), old_max_diff = old$max_abs_diff, new_max_diff = new$max_abs_diff,
    old_nll_diff = as.character(old$nll_diff), new_nll_diff = as.character(new$nll_diff))
})
print(out, n = 50, width = 200)
write_csv(out, file.path(root, "compare_v1_v2.csv"))
