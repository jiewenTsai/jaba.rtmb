# 六本書與論文的例子寫成 jaba（2026-12-04）

`bayes_books_rtmb/` 的 28 個例子（BUGS Book、Depaoli 2021、Kaplan 2024、Kruschke DBDA2、Statistical Rethinking 2e、Wang–Ryan–Faraway 的 INLA 書，以及 irt_extra 的論文 IRT 模式）用 jaba 的 BUGS 寫法重寫，和同一例子的 RTMB 手寫版（ML）及書上的表格比較。資料不在這裡：腳本從環境變數 `JABA_BOOKS` 指的資料夾（`bayes_books_rtmb`）讀，沒有設定時停下來說明（`paths.R`）。

- 每個例子：`<書>/<例子>.R`（腳本）與 `<例子>.csv`（`jaba_ml`、`rtmb_ml`、`diff`、`book_value`、`book_sd`、`diff_in_book_sd`；部分有 ELGM 欄位）。
- 寫法規範：`BRIEF.md`。執行：在套件最上層 `bench/books/run_r.sh bench/books/<書>/<例子>.R`（排隊、記憶體上限 20 GB）。
- `compare_v1_v2.R`：修正 jaba 前後的比較。

## 結果（jaba 修正後，簡易介面）

| 例子 | 對 RTMB ML | 備註 |
|---|---|---|
| bugs/b06_ordinal | 一致（參數差 5e−6） | 序位 logit + 捐贈者截距 |
| bugs/b10_salm | 一致（8e−8） | 修正前不給 inits 會失敗 |
| bugs/b10_seeds | 一致（3e−7） | ELGM k = 5 和 RTMB 一致 |
| bugs/b10_surgical | full11、full12 一致；tenth12 中心化寫法在變異成分邊界有差 | 非中心化寫法一致 |
| inla_book/i02_iid_binary | 可辨識的量一致 | σ 本身無法辨識 |
| inla_book/i05_nitrofen | 一致（6e−7） | |
| inla_book/i05_ohio | 一致（5e−4；修正前 0.017） | 自動加倍求積點 |
| inla_book/i05_ohio_ar1 | 進階引數＋起始值才一致 | 每人 4 維 AR(1)，簡易介面只能 Laplace |
| depaoli/d03_bsem_crossload | 一致（9e−7） | 解析 MVN 寫法 |
| depaoli/d05_approx_mi | 一致（3e−6） | |
| depaoli/d07_cfa_3level_cat | 一致：第 3 輪 −logLik 9785.0545，RTMB LE-MML 9785.06。原因是第 2 輪 L 有非對角項時，單位內元素順序反了（只進 2 題的 z2 排在進 8 題的 z1 前），SR 的磁帶超過 20 GB（bad_alloc，被當成 NaN）；改成依資料筆數排序後 8 GB。每輪 400–600 秒，整個腳本超過佇列的 20 分鐘，結果由逐輪執行取得。2026-12-05 在 dsl-elgm 上以 `dordlogit` 版（`d07_cfa_3level_cat_ord.R`）一次跑完：−logLik 9785.0545（RTMB 差 7e−4，參數差 ≤ 1.2e−5），剖析 0.2 秒，估計 1637 秒 | 全 Laplace 版和 RTMB all-Laplace 一致 |
| depaoli/d10_lgmm | 一致（5e−5） | 要給起始值 |
| kaplan/kp07_multilevel | 一致（2e−3，−logLik 1e−7） | |
| kaplan/kp07_pisa_grm_school | 一致（3e−6，−logLik 差 1.5e−5；修正前 +73） | 改用 `dordlogit`：節點 20.3 萬 → 5.8 萬，summary() 不再崩潰；求積點自動由 10 加到 20 |
| kaplan/kp08_cfa_grm | 常態 CFA 一致（2e−9）；二維 GRM 用 `dordlogit`：15 點 −logLik 38499.6369，RTMB 38499.6327（差 0.004；5、8、10 點的差 6.43、0.37、0.114） | `kp08_cfa_grm_ord.R`、`kp08_cfa_grm_ord15.R` |
| kaplan/kp08_lca | 一致（3e−6） | |
| kruschke/k09_baseball | 一致（7e−6；修正前 −ll 差 0.205） | θ 改由求積處理 |
| kruschke/k09_therapeutic_touch | 一致 | |
| kruschke/k17_hier_regression | 一致（修正前 t 版不給 inits 停在錯的解） | |
| kruschke/k23_ordinal | 一致（給有序切點 inits） | |
| kruschke/k24_poisson | 一致，等於 RTMB LE-MML（修正前等於全 Laplace） | |
| irt_extra/x01_verbagg_crossed | 一致（對全 Laplace／glmer） | θ 用 SR 的版本見腳本 |
| irt_extra/x02_2pl_item_sweep | 一致（求積誤差 1e−3 等級） | |
| irt_extra/x03_few_raters | 一致（修正前 T(…, 0, ) 出錯） | |
| rethinking/r12_trolley | −logLik 15694.465，等於 RTMB LE-MML（修正前 +1.3） | 改用 `dordlogit`（`r12_trolley_ord.R`）：估計＋summary 共 198 秒，不再崩潰 |
| rethinking/r13_chimpanzees | 一致；actor 改用求積，−ll 比 RTMB 全 Laplace 低 0.047 | |
| rethinking/r13_reedfrogs | 一致（ML、ELGM） | |
| rethinking/r14_social | dyad 效果改用二維求積，−ll 比 RTMB 全 Laplace 低 2.3 | RTMB 版認為 SR 不可行 |

## 待解決

1. ~~大型序位模式的記憶體~~（2026-12-04 解決）：加了 `dordlogit`。另外發現 summary() 的「崩潰」其實不是記憶體：jaba 匯入 RTMB，數值矩陣的 `eigen()` 被派到 RTMB 的 AD 版而 segfault；已改成 `base::eigen`。
2. ~~kp08 二維 GRM：需要 sr_adaptive = 15 驗證~~：15 點差 0.004，已驗證。
3. ~~d07 重新置中失敗~~：記憶體（元素順序），已修；完整腳本約 27 分鐘（`dordlogit` 版，2026-12-05 一次跑完）。
5. 2026-12-05 在 dsl-elgm（e7423be 之後）重跑 d03、d05、d10：jaba 的估計和先前的 csv 差 ≤ 4e−5，對 RTMB ≤ 1.3e−5。
4. 每單位 3 維以上的相關潛在變數（AR(1)）只能用 Laplace；簡易介面會提醒。
