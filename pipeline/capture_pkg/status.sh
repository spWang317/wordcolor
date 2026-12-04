#!/bin/zsh
# Progress: words done / left, failures, block pages, file check, disk use, last log lines.
cd "$(dirname "$0")"
S=$(./.venv/bin/python -c "from paths import shots_root; print(shots_root())")
total=$(grep -c . words.txt); done=$(./.venv/bin/python -c "from paths import shots_root, all_jsons; print(len(all_jsons(shots_root())))")
if [ -f run.pid ] && ps -p "$(cat run.pid)" -o command= 2>/dev/null | grep -q run.sh; then run=yes; else run=no; fi
echo "running: $run   (STOP file: $([ -f STOP ] && echo yes || echo no))"
echo "pictures folder: $S"
echo "done $done / $total  ($(( 100 * done / total ))%)"
echo "failed attempts: $( [ -f failed.txt ] && wc -l < failed.txt | tr -d ' ' || echo 0 )   block pages: $(grep -c 'BLOCK PAGE' capture_log.txt 2>/dev/null)   theme warnings: $(grep -c 'WARNING page theme' capture_log.txt 2>/dev/null)"
./.venv/bin/python verify.py
echo "pictures size: $(du -sh "$S" 2>/dev/null | cut -f1)   free disk there: $(df -h "$S" 2>/dev/null | tail -1 | awk '{print $4}')"
tail -3 capture_log.txt 2>/dev/null
echo "pace stage (0 = 22-67 s, 1 = 30-90 s, 2 = 45-135 s): $(cat "$S/pace_state.json" 2>/dev/null || echo "not started")"
