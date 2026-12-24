#!/bin/bash
# 排隊執行一個 R 腳本：同一時間只有一個（flock），記憶體上限 20 GB，最多 20 分鐘；輸出寫到同名 .log
script="$1"
log="${script%.R}.log"
exec flock ~/.claude/jobs/0338e0c6/tmp/books/r.lock bash -c 'ulimit -v 20000000; timeout 1200 Rscript "$1" > "$2" 2>&1; status=$?; echo "exit status $status" >> "$2"; tail -40 "$2"' _ "$script" "$log"
