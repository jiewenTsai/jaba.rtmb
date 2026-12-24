# 把六本書的例子寫成 jaba（給負責某幾個例子的代理）

## 背景

`bayes_books_rtmb/` 把六本貝氏教科書（BUGS Book、Depaoli 2021、Kaplan 2024、Kruschke DBDA2、Statistical Rethinking 2e、Wang–Ryan–Faraway 的 INLA 書）和 `irt_extra/`（論文中的 IRT 模式）的例子，手寫成 RTMB 目標函數，結果存在每個例子的 `report/`。

現在有了 jaba 套件：寫 BUGS 碼就能估計，不用手寫 RTMB。你的工作是把指定的例子**用 jaba 的簡易介面重寫**，並和兩個參照比較：

1. 同一例子 RTMB 版的 ML 估計（`report/estimates.csv` 裡的 `LE-MML`，或 README 說明的 ML 方法）：同樣的模式、同樣的分層時，應該只差數值誤差（積分方法不同時差一點）。
2. 書上的表格（`report/table_book.csv`）：書多半報後驗平均，和 ML 眾數本來就不同，記錄差多少個書上 SD 即可。

重點是**展示「這個模式在 jaba 裡怎麼寫」**，並找出 jaba 做不到或寫起來彆扭的地方。

## 路徑

- 書的例子：`~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb/<書>/<例子>/`（README.md、model.R、fit.R、report/）。資料在 `bayes_books_rtmb/data/`。**不要修改這個資料夾。**
- jaba 套件（不要修改）：`~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate`
- jaba 的說明：先讀 `tutorials/quickstart-zh.md`（簡易介面），進階的分層引數看 `README.md`。`?jaba` 等說明可以用 `Rscript -e 'devtools::load_all("<套件路徑>", quiet = TRUE); ...'` 查，也可以讀 `R/` 的原始碼。
- 你的輸出：`~/.claude/jobs/0338e0c6/tmp/books/<書>/<例子>.R`，以及 `<例子>.log`（執行輸出）和 `<例子>.csv`。

## 執行 R（重要）

同一時間只能有一個 R 在跑（記憶體）。**一律用這個包裝執行**，它會排隊、限制 20 GB 記憶體、超過 20 分鐘就停：

```
~/.claude/jobs/0338e0c6/tmp/books/run_r.sh ~/.claude/jobs/0338e0c6/tmp/books/<書>/<例子>.R
```

輸出會寫到同名的 `.log`。不要直接呼叫 Rscript。

## 每個腳本的寫法

```r
suppressMessages(devtools::load_all("~/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba/.claude/worktrees/api-consolidate", quiet = TRUE))
book_dir <- "~/Documents/ClaudePlayUbuntu/lab20260928_session03/bayes_books_rtmb"
# 讀資料（和 model.R 一樣的前處理）
# BUGS 模式：quote({ ... })
# fit <- jaba_ml(code, dat, latent = ...)
# 比較：讀 report/estimates.csv 與 report/table_book.csv，對齊參數名稱
# 寫出 <例子>.csv：parameter, jaba_ml, rtmb_ml, diff, book_value, book_sd, diff_in_book_sd
```

- 用 jaba 的**簡易介面**：一個 data list、`latent =`（需要時）、不給 inits；先驗照書寫（書有寫就照抄，這樣日後換貝氏也一致）。只有在簡易介面做不到時才用 `fixed`／`sr`／`random` 這些進階引數，並在報告說明為什麼。
- 參數化要和 RTMB 版一致才能比（例如 RTMB 估 log σ，jaba 的 `summary()` 會給 `log(sigma)` 或原尺度 `est_orig`）。
- 書上的模式若在 RTMB 版有額外的辨識限制（某個參數固定為 0、切點的寫法），照 RTMB 版做。
- 貝氏：只在外層參數 6 個以下、而且 ML 擬合少於 30 秒時，順便跑 `jaba_elgm()`，和 RTMB 版的 ELGM 結果（`table_elgm_outer.csv` 或 estimates.csv 裡的 ELGM 列）比。否則跳過，報告寫「略過」。
- 程式風格：tidyverse、`<-`、一行一個敘述、不用 `;`。

## 回報（最後的回覆）

每個例子一段：

- 模式一句話、BUGS 碼的關鍵幾行
- jaba 的分層（`print(fit)` 的那幾行）
- 和 RTMB ML 的最大差（參數、對數概似）；和書的差（以書上 SD 為單位，最大的幾個）
- 時間
- 狀態：一致／有差（原因）／做不到（原因與錯誤訊息原文）
- jaba 的問題或不順手的地方（具體：哪個函數、什麼輸入、什麼訊息）

最後列出你發現的所有 jaba 問題（bug、錯誤訊息看不懂、缺的功能），依嚴重程度排序。不要修改 jaba 去繞過問題；做不到就記錄下來。
