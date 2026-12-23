# 測試裡的 BUGS 碼：jaba() 對使用者只收 jaba_model()，BUGS 碼交給 jabaBugs 套件。
# 讀取器留在套件內部，這個選項讓測試（和 bench/golden）照舊用 jaba(quote({ ... }), ...) 建模
options(jaba.rtmb.internal_bugs = TRUE)
