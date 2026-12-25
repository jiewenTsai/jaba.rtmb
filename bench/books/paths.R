# bench/books 各腳本共用的路徑。從套件最上層執行：Rscript bench/books/<書>/<例子>.R
# - 環境變數 JABA_BOOKS：bayes_books_rtmb 資料夾（書的資料與 RTMB 版的結果，不在這個 repo 裡）
# - 環境變數 JABA_SRC：要載入的套件原始碼，預設是這個 repo（"."）
book_dir <- Sys.getenv("JABA_BOOKS")
if (!dir.exists(file.path(book_dir, "data")) || !nzchar(book_dir)) {
  stop("set the environment variable JABA_BOOKS to the folder bayes_books_rtmb (it has data/ and one folder per book)", call. = FALSE)
}
suppressMessages(devtools::load_all(Sys.getenv("JABA_SRC", "."), quiet = TRUE))
