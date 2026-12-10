#!/usr/bin/env bash
# Color2Vec segment tables (pre) from the captures, on the server (CPU only; the GPUs are not used). From ~/wordcolor-v2-llm/c2v:
#   bash run_server.sh setup        adds scikit-learn (same version as this study's image steps) to ~/wc-r352-venv
#   bash run_server.sh check        checks only: folders, files, versions, cores, load, disk — starts nothing
#   setsid nohup bash run_server.sh calib > calib.log 2>&1 &     bandwidth calibration, 200 words → out/calib.json (report h, then stop)
#   H=<h> setsid nohup bash run_server.sh pilot > pilot.log 2>&1 &   10 words → out/pilot.tgz (compared with the same words on the Mac)
#   H=<h> setsid nohup bash run_server.sh full  > full.log  2>&1 &   every capture → out/main; new sense queries (new_queries.txt) → out/sense; out/result.tgz
# A stopped run continues where it stopped (words already written are skipped). Stop: bash out/stop.txt
# WORKERS (default 32) leaves cores for the other jobs on the server.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); VENV=$HOME/wc-r352-venv; PY=$VENV/bin/python; OUT=$HERE/out; SHOTS=$HOME/wordcolor-v2-llm/shots
WORKERS=${WORKERS:-32}; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"; log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
need_h() {
  [ -n "${H:-}" ] || { echo "STOP: give the bandwidth, e.g. H=24 (the value chosen in out/calib.json)"; exit 1; }
  [ -f "$OUT/calib.json" ] || { echo "STOP: out/calib.json is missing — run calib first"; exit 1; }
  "$PY" -c "import json,sys; c=json.load(open('$OUT/calib.json'))['chosen']; sys.exit(0 if c is not None and float(c)==float('$H') else 1)" \
    || { echo "STOP: H=$H is not the value chosen in out/calib.json"; exit 1; }
}
pre_checks() {
  [ -x "$PY" ] || { echo "STOP: run 'bash run_server.sh setup' first"; exit 1; }
  for d in shots_mac1 shots_imac shots_sense; do [ -d "$SHOTS/$d" ] || { echo "STOP: $SHOTS/$d is missing"; exit 1; }; done
  ( cd "$HERE/work" && sha256sum -c ../expected_sha256.txt --quiet ) || { echo "STOP: a file differs from expected_sha256.txt"; exit 1; }
  "$PY" -c "import sys, sklearn, numpy, scipy, pandas, PIL; v=(sys.version_info[:2], sklearn.__version__, numpy.__version__, scipy.__version__, pandas.__version__, PIL.__version__); assert v==((3,12),'1.5.1','1.26.4','1.13.1','2.2.2','10.4.0'), v" \
    || { echo "STOP: package versions differ from the Mac's image steps"; exit 1; }
}
case "${1:-}" in
setup)
  [ -x "$PY" ] || { echo "STOP: ~/wc-r352-venv is missing (made by the Rathore bundle's setup)"; exit 1; }
  "$PY" -m pip install -q scikit-learn==1.5.1 joblib==1.4.2 threadpoolctl==3.5.0
  "$PY" -c "import sys, numpy, scipy, sklearn, pandas, PIL; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'sklearn', sklearn.__version__, 'pandas', pandas.__version__, 'PIL', PIL.__version__)"
  ;;
check)
  pre_checks
  echo "files and versions ok; $(nproc --all) cores, load $(cut -d' ' -f1-3 /proc/loadavg), $(df -BG --output=avail "$HERE" | tail -1 | tr -dc 0-9) GB free"
  echo "captures: $(find "$SHOTS/shots_mac1" "$SHOTS/shots_imac" -name '*.json' | wc -l) main json, $(find "$SHOTS/shots_sense" -name '*.json' | wc -l) sense json"
  pgrep -u "$USER" -fa 'color2vec.py|extract.py --roots' | cut -c1-120 || echo "no other wordcolor run"
  ;;
calib|pilot|full)
  pre_checks
  PGID=$(ps -o pgid= -p $$ | tr -d ' '); echo "kill -TERM -- -$PGID" > "$OUT/stop.txt"
  { "$PY" -m pip freeze; uname -m; } > "$OUT/pip_freeze_$1.txt"
  log "start $1, workers $WORKERS, $(nproc --all) cores, $(df -BG --output=avail "$HERE" | tail -1 | tr -dc 0-9) GB free"
  cd "$HERE/work/image"
  if [ "$1" = calib ]; then
    "$PY" color2vec.py calib --roots "$SHOTS/shots_mac1" "$SHOTS/shots_imac" --exclude "$HERE/words_pilot.txt" --out "$OUT/calib.json" --workers "$WORKERS"
    log "DONE calib -> $OUT/calib.json (send the file; the run stops here)"
  elif [ "$1" = pilot ]; then
    need_h
    "$PY" color2vec.py pre --roots "$SHOTS/shots_mac1" "$SHOTS/shots_imac" --bandwidth "$H" --out "$OUT/pilot" --words "$HERE/words_pilot.txt" --workers 10
    "$PY" color2vec.py summary --pre "$OUT/pilot"
    tar -czf "$OUT/pilot.tgz" -C "$OUT" pilot pip_freeze_pilot.txt; log "DONE pilot -> $OUT/pilot.tgz (send pilot.log too: it has the time)"
  else
    need_h
    "$PY" color2vec.py pre --roots "$SHOTS/shots_mac1" "$SHOTS/shots_imac" --bandwidth "$H" --out "$OUT/main" --workers "$WORKERS"
    "$PY" color2vec.py pre --roots "$SHOTS/shots_sense" --bandwidth "$H" --out "$OUT/sense" --words "$HERE/new_queries.txt" --workers "$WORKERS"
    "$PY" color2vec.py summary --pre "$OUT/main" > "$OUT/summary_main.json"
    tar -czf "$OUT/result.tgz" -C "$OUT" main sense calib.json pip_freeze_full.txt summary_main.json; log "DONE full -> $OUT/result.tgz ($(du -sh "$OUT/result.tgz" | cut -f1))"
  fi ;;
*) echo "usage: bash run_server.sh setup | check | calib | H=<h> pilot | H=<h> full"; exit 1 ;;
esac
