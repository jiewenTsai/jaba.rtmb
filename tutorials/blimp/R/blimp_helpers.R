# Blimp 手冊例子改寫成 jaba 的共用函數
# 資料與 Blimp 腳本、輸出都在 blimp-examples（https://github.com/blimp-stats/blimp-examples）的本機複本，
# 路徑由環境變數 BLIMP_EXAMPLES 指定。資料沒有授權條款，不放進 jaba 的 repo

blimp_dir <- function() {
  path <- Sys.getenv("BLIMP_EXAMPLES", "~/.claude/jobs/0338e0c6/tmp/blimp_src/blimp-examples")
  if (!dir.exists(path)) stop("set BLIMP_EXAMPLES to a clone of github.com/blimp-stats/blimp-examples")
  path
}

# 例子資料夾：ex = "6.4" 找 "Ex6.4 - ..."
blimp_folder <- function(ex) {
  dirs <- list.files(blimp_dir(), pattern = paste0("^Ex", gsub(".", "\\.", ex, fixed = TRUE), " - "),
    full.names = TRUE)
  if (length(dirs) != 1) stop("no unique folder for example ", ex)
  dirs
}

# .imp 腳本的文字（第 k 個；有的資料夾有好幾個變體）
blimp_script <- function(ex, k = 1) {
  imp <- sort(list.files(blimp_folder(ex), pattern = "\\.imp$", full.names = TRUE))
  paste(readLines(imp[k], warn = FALSE), collapse = "\n")
}

blimp_scripts <- function(ex) sort(list.files(blimp_folder(ex), pattern = "\\.imp$"))

# 腳本裡一個指令的內容（到下一個分號為止）
script_field <- function(script, key) {
  m <- regmatches(script, regexpr(paste0("(?is)\\b", key, "\\s*:\\s*[^;]*;"), script, perl = TRUE))
  if (length(m) == 0) return(NA_character_)
  trimws(gsub("\\s+", " ", sub("(?is)^[^:]*:\\s*(.*);$", "\\1", m, perl = TRUE)))
}

# 讀資料：依 .imp 的 DATA、VARIABLES、MISSING。VARIABLES 的 a1:a3 會展開
read_blimp <- function(ex, k = 1) {
  script <- blimp_script(ex, k)
  file <- script_field(script, "DATA")
  vars <- strsplit(script_field(script, "VARIABLES"), " ")[[1]]
  vars <- unlist(lapply(vars, expand_colon))
  miss <- as.numeric(script_field(script, "MISSING"))
  path <- file.path(blimp_folder(ex), file)
  first <- readLines(path, n = 1)
  has_header <- grepl("[A-Za-z]", first)
  dat <- utils::read.table(path, header = has_header)
  if (!has_header) names(dat) <- vars[seq_len(ncol(dat))]
  if (!is.na(miss)) dat[dat == miss] <- NA
  dat
}

expand_colon <- function(v) {
  m <- regmatches(v, regexec("^([A-Za-z_.]*?)([0-9]+)(_?[A-Za-z]*):([A-Za-z_.]*?)([0-9]+)(_?[A-Za-z]*)$", v))[[1]]
  if (length(m) == 0) return(v)
  paste0(m[2], seq(as.integer(m[3]), as.integer(m[6])), m[4])
}

# .blimp-out 的估計表 → data frame（block、section、parameter、estimate、sd、q025、q975）。
# 只讀 "MODEL ESTIMATES" 區段（OUTCOME 與 PREDICTOR）。Estimate 是後驗中位數
parse_blimp_out <- function(ex, k = 1) {
  outs <- sort(list.files(blimp_folder(ex), pattern = "\\.blimp-out$", full.names = TRUE))
  if (length(outs) < k) return(NULL)
  lines <- readLines(outs[k], warn = FALSE)
  rows <- list()
  part <- NA_character_
  block <- NA_character_
  section <- NA_character_
  num <- "(-?[0-9]+\\.?[0-9]*(?:e[-+]?[0-9]+)?|---)"
  pat <- paste0("^\\s{0,2}(\\S.*?)\\s{2,}", num, "\\s+", num, "\\s+", num, "\\s+", num)
  for (ln in lines) {
    if (grepl("MODEL ESTIMATES:", ln)) part <- trimws(sub(":.*", "", ln))
    if (grepl("^(GENERATED PARAMETERS|WALD|MODEL FIT|VARIABLE ORDER|DATA INFORMATION)", ln)) {
      part <- if (grepl("^GENERATED", ln)) "GENERATED PARAMETERS" else NA_character_
    }
    if (is.na(part)) next
    # 區塊：Outcome Variable / Missing predictor / Complete predictor / Latent Variable，或 "xxx block:"
    hdr <- regmatches(ln, regexec("^(Outcome Variable|Missing predictor|Complete predictor|Latent Variable|Predictor|Missing outcome):\\s+(\\S.*?)\\s*$", ln))[[1]]
    if (length(hdr) > 0) {
      block <- hdr[3]
      section <- NA_character_
      next
    }
    if (grepl("^\\s*\\S.* block:\\s*$", ln)) block <- trimws(sub("block:.*", "", ln))
    if (grepl("^\\S[^:]*:\\s*$", ln) && !grepl("block:", ln)) section <- trimws(sub(":.*", "", ln))
    m <- regmatches(ln, regexec(pat, ln, perl = TRUE))[[1]]
    if (length(m) == 0) next
    rows[[length(rows) + 1]] <- data.frame(part = part, block = block, section = section,
      parameter = trimws(m[2]), estimate = suppressWarnings(as.numeric(m[3])),
      sd = suppressWarnings(as.numeric(m[4])), q025 = suppressWarnings(as.numeric(m[5])),
      q975 = suppressWarnings(as.numeric(m[6])))
  }
  do.call(rbind, rows)
}

# 對照表：jaba 的估計（命名向量）對 Blimp 的列。map 是 jaba 名稱 → Blimp 參數（可含 block，
# 寫成 "block::parameter"）。diff_sd = (jaba - Blimp) / Blimp 的後驗 SD
compare_blimp <- function(jaba_est, blimp, map) {
  out <- lapply(names(map), \(nm) {
    key <- map[[nm]]
    sel <- if (grepl("::", key, fixed = TRUE)) {
      parts <- strsplit(key, "::", fixed = TRUE)[[1]]
      which(blimp$block == parts[1] & blimp$parameter == parts[2])
    } else {
      which(blimp$parameter == key)
    }
    b <- if (length(sel) >= 1) blimp[sel[1], ] else NULL
    data.frame(parameter = nm, jaba = unname(jaba_est[nm]),
      blimp = if (is.null(b)) NA_real_ else b$estimate,
      blimp_sd = if (is.null(b)) NA_real_ else b$sd)
  })
  out <- do.call(rbind, out)
  out$diff_sd <- (out$jaba - out$blimp) / out$blimp_sd
  out
}
