#!/bin/zsh
# Start or resume the capture. Keeps the Mac awake while running. Log: capture_log.txt
# If Google keeps blocking (6 block pages in a row), waits 3 hours and starts again. Stop: touch STOP (or Ctrl-C).
cd "$(dirname "$0")"
# already running? (a pid left by a power cut is ignored unless that process really is this script)
if [ -f run.pid ] && ps -p "$(cat run.pid)" -o command= 2>/dev/null | grep -q 'run.sh'; then echo "capture is already running (pid $(cat run.pid))"; exit 0; fi
if [ -f STOP ]; then echo "STOP file present — capture stays stopped. To start again: rm STOP; ./run.sh"; exit 0; fi
echo $$ > run.pid; trap 'rm -f run.pid' EXIT
R=$(./.venv/bin/python -c "from paths import shots_root; print(shots_root())")
while true; do
  # pictures folder not there yet (e.g. a disk mounted late): check every minute, nothing counts as a failure
  until [ -d "$R" ]; do echo "$(date '+%m-%d %H:%M') pictures folder missing: $R (checking again in 60 s)" | tee -a capture_log.txt; sleep 60; [ -f STOP ] && exit 0; done
  caffeinate -dimsu ./.venv/bin/python capture.py 2>&1 | tee -a capture_log.txt
  [ -f STOP ] && break
  left=$(./.venv/bin/python -c "
import pathlib, collections
from paths import shots_root, json_path
R=shots_root()
w=[x.strip() for x in open('words.txt') if x.strip()]
f=collections.Counter(pathlib.Path('failed.txt').read_text().split()) if pathlib.Path('failed.txt').exists() else {}
print(sum(not json_path(R,x).exists() and f.get(x,0)<3 for x in w))")
  [ "$left" = "0" ] && { echo "ALL DONE" | tee -a capture_log.txt; break; }
  echo "$(date '+%m-%d %H:%M') paused, restarting in 3 hours ($left words left)" | tee -a capture_log.txt
  caffeinate -dimsu sleep 10800                     # stay awake during the pause too
done
