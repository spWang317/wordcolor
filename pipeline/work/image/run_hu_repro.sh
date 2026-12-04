#!/bin/bash
# Hu et al. (2023) reproduction check on the authors' data sets: 'authors' setting on GPU 0, 'paper' setting on GPU 1,
# then the report. Waits until the LLM chain (tmux wcnext -> paik) has finished. Run inside tmux from anywhere:
#   bash ~/wordcolor-v2-llm/work/image/run_hu_repro.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=~/wc-llm-venv/bin/python; PKG=../ext/hu2022/ColorConcept-Share; OUT=../runs/hu_repro
$PY -c "import wn, torch, skimage, scipy, PIL, pandas; assert torch.cuda.is_available(); print('packages ok', torch.__version__)"
[ -f $PKG/SHA256SUMS ] || { echo "authors' package missing: $PKG"; exit 1; }
while tmux has-session -t wcnext 2>/dev/null || tmux has-session -t paik 2>/dev/null; do sleep 300; done
mkdir -p $OUT
run() {
  CUDA_VISIBLE_DEVICES=$2 $PY hu2022_repro.py train --pkg $PKG --setting $1 --out $OUT --device cuda > $OUT/$1.log 2>&1
  CUDA_VISIBLE_DEVICES=$2 $PY hu2022_repro.py readout --pkg $PKG --setting $1 --out $OUT --device cuda >> $OUT/$1.log 2>&1
}
run authors 0 & A=$!
run paper 1 & B=$!
wait $A; wait $B
$PY hu2022_repro.py report --out $OUT
echo "hu repro done $(date '+%m-%d %H:%M')"
