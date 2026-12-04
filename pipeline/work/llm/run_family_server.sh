#!/usr/bin/env bash
# One model family, one pass. On the server, from work/llm:
#   nohup bash run_family_server.sh <qwen|olmo|llama> [all|paik|fit|rescore] > run_<family>.log 2>&1 &     (or inside tmux)
# PART fit: the D4 fit-half sense items only (sense_items_fit.csv / sense_all_items_fit.csv), same code and
#   settings, into new folders out_<f>/sense_fit, zhang_senses_fit, mukherjee_senses_fit (+ sense_fit_sample,
#   zhang_senses_fit_fc); run records in out_<f>/fit_meta/ (env, pins, snapshots), so nothing of the main pass is touched.
#   Same family lock, same GPU split. The model is downloaded again if step 5 of an earlier pass deleted it; when the
#   cache already holds the complete pinned snapshot, the download is skipped. Optional env: WC_GPU0 / WC_GPU1 (default
#   0 / 1, fit only), WC_KEEP_CACHE=1 (skip step 5's deletion, e.g. a main pass followed directly by the fit pass).
#   Before its own sense scoring the fit pass rescores the test half (out_<f>/sense) if it was scored
#   without the name option (see PART rescore); out_<f>/sense is then moved to sense_v1, the only main-pass folder touched.
# PART rescore: sense scoring only, with the name option, on one GPU (WC_GPU0, default 0). A sense folder
#   scored before (sense_probs.csv without the name_option column) is moved aside, never deleted:
#   out_<f>/sense → sense_v1, sense_sample → sense_sample_v1 (fit half: sense_fit → sense_fit_v1, sense_fit_sample →
#   sense_fit_sample_v1), then scored again into the original name. A folder already scored with the name option is
#   kept (so a rerun resumes). The fit half is done only if the fit pass has produced it. Same checks, family lock and
#   pins (compared with out_<f>/pins.json); run records in out_<f>/rescore_meta/; Zhang · Mukherjee are not touched.
#   The fit pass applies the same step to both halves first, so a fit pass started with this script also rescores the
#   test half of its family.
# Order (short steps first, so a setup problem shows before the long Zhang run):
#  0 checks: project venv, vLLM, oewn:2024, inputs present; family lock; environment record (out_<f>/env.json)
#  1 pin revisions (fails hard if one cannot be resolved) and download the instruct model into the PROJECT cache
#    $HF_HUB_CACHE = ~/wc-hf-cache (only *.json, *.safetensors, tokenizer files; never original/) — the shared
#    ~/.cache/huggingface of other projects is never read or deleted
#  2 GPU 0: sense scoring on 3 rows, then all rows; Zhang format checks (dictionary and sense items); Mukherjee format check
#  3 GPU 1 starts Zhang (dictionary, then sense items); GPU 0 does Mukherjee (dictionary, then sense items) and then joins
#    Zhang — the two processes claim repeats atomically, so each repeat is done once
#  4 Paik with the base model, only when countability.tsv exists (otherwise later: ... paik)
# PART paik: Paik only (step 4), after the main pass. Countability table from WC_COUNTABILITY (default countability.tsv
#   in work/llm; give a path outside llm/, e.g. ../runs/countability.tsv, so the all / fit passes never see it). Run
#   records in out_<f>/paik_meta/ (env, pins, snapshots); pins must equal out_<f>/pins.json (stop before any download);
#   GPU ${WC_GPU0:-0}; step 5 removes the base model's cache only. Exits at once if out_<f>/paik/paik.parquet.done exists.
#  5 only if every step succeeded: snapshot hashes written and checked against the pins, then this family's project
#    cache folders removed
set -euo pipefail
FAM=${1:?family}; PART=${2:-all}; OUT=out_$FAM; mkdir -p $OUT
case $PART in all|paik|fit|rescore) ;; *) echo "PART must be all, paik, fit or rescore"; exit 1;; esac
META=$OUT; [ "$PART" = fit ] && META=$OUT/fit_meta; [ "$PART" = rescore ] && META=$OUT/rescore_meta; [ "$PART" = paik ] && META=$OUT/paik_meta; mkdir -p $META   # run records; the main pass keeps writing to out_<f>/
CNT=${WC_COUNTABILITY:-countability.tsv}                                  # Paik's countability table (PART paik: outside llm/)
G0=${WC_GPU0:-0}; G1=${WC_GPU1:-1}                                        # used by the fit and rescore passes only
VENV=~/wc-llm-venv; PY=$VENV/bin/python
export HF_HUB_CACHE=$HOME/wc-hf-cache; mkdir -p "$HF_HUB_CACHE"
export WC_GPU_UTIL=${WC_GPU_UTIL:-0.85}
export VLLM_USE_FLASHINFER_SAMPLER=0   # PyTorch sampler as in the Qwen run: FlashInfer JIT needs nvcc/ninja, absent on the server
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

# 0 checks and lock
[ -x $PY ] || { echo "project venv missing: $VENV"; exit 1; }
$PY -c "import vllm" || { echo "vLLM not importable in $VENV"; exit 1; }
$PY -c "import wn; wn.Wordnet('oewn:2024')" || { echo "oewn:2024 missing: $PY -m pip install wn && $PY -c \"import wn; wn.download('oewn:2024')\""; exit 1; }
for f in ../lexicon/lexicon_words.csv ../lut/data/lut_merged.npz ../lut/frozen.py ../ext/gptcca/gpt-cca-main/data/UW71coordinates_long.csv sense_items.csv sense_all_items.csv; do
  [ -f $f ] || { echo "input missing: $f"; exit 1; }; done
[ "$PART" != fit ] || for f in sense_items_fit.csv sense_all_items_fit.csv; do [ -f $f ] || { echo "input missing: $f"; exit 1; }; done
if [ "$PART" = paik ]; then
  [ -f $OUT/paik/paik.parquet.done ] && { echo "Paik of $FAM already done ($OUT/paik/paik.parquet.done)"; exit 0; }
  for f in "$CNT" referent_words.txt $OUT/pins.json; do [ -f "$f" ] || { echo "input missing: $f"; exit 1; }; done
fi
mkdir .lock_$FAM 2>/dev/null || { echo "another run of $FAM is active (.lock_$FAM) — remove it only if nothing runs"; exit 1; }
trap 'rmdir .lock_'"$FAM"' 2>/dev/null' EXIT
if [ "$PART" = rescore ]; then
  $PY common.py env $META sense_items.csv sense_select.py > /dev/null
elif [ "$PART" = paik ]; then
  $PY common.py env $META referent_words.txt "$CNT" > /dev/null
elif [ "$PART" = fit ]; then
  $PY common.py env $META sense_items_fit.csv sense_all_items_fit.csv > /dev/null
  for d in zhang_senses_fit mukherjee_senses_fit; do [ -d $OUT/$d ] && $PY common.py clean-claims $OUT/$d; done
else
  $PY common.py env $OUT sense_items.csv sense_all_items.csv referent_words.txt "$CNT" > /dev/null
  for d in zhang zhang_senses mukherjee mukherjee_senses; do [ -d $OUT/$d ] && $PY common.py clean-claims $OUT/$d; done
fi

# 1 pins and download
$PY common.py pin $FAM > $META/pins.json
# the fit half (and a rescore) must use the main pass's revisions, or D4 mixes weights
[ "$PART" = fit ] || [ "$PART" = rescore ] || [ "$PART" = paik ] && { cmp -s $OUT/pins.json $META/pins.json || { echo "STOP: $PART pins differ from the main pass ($OUT/pins.json)"; diff $OUT/pins.json $META/pins.json; exit 1; }; }
INS=$($PY -c "import common as C; print(C.FAMILIES['$FAM']['instruct'])")
BASE=$($PY -c "import common as C; print(C.FAMILIES['$FAM']['base'])")
REV() { local r; r=$($PY -c "import json; print(json.load(open('$META/pins.json'))['$1'])"); [[ $r =~ ^[0-9a-f]{40}$ ]] || { echo "bad revision for $1: '$r'"; exit 1; }; echo $r; }
RI=$(REV "$INS"); RB=$(REV "$BASE")
CLI=$VENV/bin/huggingface-cli; [ -x $CLI ] || CLI=$VENV/bin/hf
GET() { $CLI download "$1" --revision "$2" --include "*.json" "*.safetensors" "tokenizer*" "*.model" "*.tiktoken" "*.txt" --exclude "original/*" > /dev/null; }
NEED() { $PY -c "
from huggingface_hub import HfApi; import shutil, os
i = HfApi().model_info('$1', revision='$2', files_metadata=True)
need = sum(s.size or 0 for s in i.siblings if s.rfilename.endswith('.safetensors') and not s.rfilename.startswith('original/')) / 2**30
free = shutil.disk_usage(os.environ['HF_HUB_CACHE']).free / 2**30
print(f'$1: {need:.1f} GB to download, {free:.1f} GB free'); raise SystemExit(0 if free > need + 15 else 1)" || { echo "not enough disk for $1"; exit 1; }; }
CACHED() { $PY -c "
import json, os, sys; from pathlib import Path
d = Path(os.environ['HF_HUB_CACHE']) / ('models--' + '$1'.replace('/', '--')); s = d / 'snapshots' / '$2'
idx = s / 'model.safetensors.index.json'
need = set(json.load(open(idx))['weight_map'].values()) if idx.exists() else {'model.safetensors'}
ok = s.is_dir() and all((s / f).exists() for f in need | {'config.json', 'tokenizer_config.json'}) and not list((d / 'blobs').glob('*.incomplete'))
sys.exit(0 if ok else 1)"; }
FETCH() { if CACHED "$1" "$2"; then log "$1@$2 already complete in the project cache — download skipped"; else NEED "$1" "$2"; log "download $1@$2"; GET "$1" "$2"; fi; }

S="$PY"; M="--model $INS --revision $RI"
# sense scoring with the name option into out_<f>/<name>: an old-format folder (no name_option column) and its
# sample are moved aside to *_v1 first, never deleted; a folder already scored with the name option is kept.
NEWFMT() { local h; [ -f "$1/sense_probs.csv" ] && IFS= read -r h < "$1/sense_probs.csv" && [[ ",${h%$'\r'}," == *",name_option,"* ]]; }
SENSE() {  # $1 items csv, $2 folder name (sense | sense_fit), $3 GPU
  local d=$OUT/$2 x
  for x in "$d" "${d}_sample"; do
    if [ -f "$x/sense_probs.csv" ] && ! NEWFMT "$x"; then
      [ -e "${x}_v1" ] && { echo "STOP: ${x}_v1 exists and $x is still without the name option — check by hand"; exit 1; }
      mv "$x" "${x}_v1"; log "moved aside (scored before): $x → ${x}_v1"
    fi
  done
  if NEWFMT "$d"; then log "$d already scored with the name option — kept"; return 0; fi
  log "sense scoring sample, $2 (3 rows)"; CUDA_VISIBLE_DEVICES=$3 $S sense_select.py score $M --items $1 --limit 3 --out ${d}_sample
  log "sense scoring, $2";                 CUDA_VISIBLE_DEVICES=$3 $S sense_select.py score $M --items $1 --out $d
  NEWFMT "$d" || { echo "STOP: $d was not written with the name option"; exit 1; }
}
if [ "$PART" = "all" ]; then
  NEED "$INS" "$RI"; log "download $INS@$RI"; GET "$INS" "$RI"
  # 2 short steps on GPU 0
  log "sense scoring sample (3 rows)"; CUDA_VISIBLE_DEVICES=0 $S sense_select.py score $M --items sense_items.csv --limit 3 --out $OUT/sense_sample
  log "sense scoring";                 CUDA_VISIBLE_DEVICES=0 $S sense_select.py score $M --items sense_items.csv --out $OUT/sense
  log "format checks"
  CUDA_VISIBLE_DEVICES=0 $S zhang.py $M --out $OUT/zhang_fc --format-check 20
  CUDA_VISIBLE_DEVICES=0 $S zhang.py $M --out $OUT/zhang_senses_fc --items sense_all_items.csv --format-check 20
  CUDA_VISIBLE_DEVICES=0 $S mukherjee.py $M --out $OUT/mukherjee_fc --format-check 50
  for f in $OUT/zhang_fc $OUT/zhang_senses_fc; do
    $PY -c "import json,sys; r=json.load(open('$f/format_check.json')); print('$f', {k: r[k] for k in ('valid_line_rate','fully_valid_answers','longest_fully_valid_tokens','cut','zero_numbered')}); sys.exit(0 if r['fully_valid_answers'] else 1)" \
      || { echo "STOP: no fully valid Zhang answer in $f"; exit 1; }; done
  $PY -c "import json,sys; r=json.load(open('$OUT/mukherjee_fc/format_check.json')); print('mukherjee', r['valid_rate'], r['longest_valid_tokens'], r['cut']); sys.exit(0 if r['longest_valid_tokens'] else 1)" \
    || { echo "STOP: no valid Mukherjee answer"; exit 1; }
  # 3 two GPUs
  log "GPU 1: Zhang (dictionary, then sense items)"
  ( CUDA_VISIBLE_DEVICES=1 $S zhang.py $M --out $OUT/zhang && CUDA_VISIBLE_DEVICES=1 $S zhang.py $M --out $OUT/zhang_senses --items sense_all_items.csv ) > $OUT/gpu1.log 2>&1 & G1=$!
  log "GPU 0: Mukherjee (dictionary, then sense items), then Zhang"
  ( CUDA_VISIBLE_DEVICES=0 $S mukherjee.py $M --out $OUT/mukherjee && CUDA_VISIBLE_DEVICES=0 $S mukherjee.py $M --out $OUT/mukherjee_senses --items sense_all_items.csv \
    && CUDA_VISIBLE_DEVICES=0 $S zhang.py $M --out $OUT/zhang && CUDA_VISIBLE_DEVICES=0 $S zhang.py $M --out $OUT/zhang_senses --items sense_all_items.csv ) > $OUT/gpu0.log 2>&1 & G0=$!
  OK=1; wait $G0 || OK=0; wait $G1 || OK=0
  [ $OK = 1 ] || { echo "a GPU process failed — see $OUT/gpu0.log, gpu1.log; caches kept, rerun the same command to resume"; exit 1; }
  # every unit finished?
  $PY - <<PY || { echo "unfinished units — rerun the same command to resume"; exit 1; }
from pathlib import Path; import common as C
bad = [str(f) for d in ["zhang", "zhang_senses"] for f in Path("$OUT", d).glob("rep_*.parquet") if not C.done(f)]
bad += [str(f) for d in ["mukherjee", "mukherjee_senses"] for f in Path("$OUT", d).glob("part_*.parquet") if not C.done(f)]
n = {d: len(list(Path("$OUT", d).glob("*.done"))) for d in ["zhang", "zhang_senses", "mukherjee", "mukherjee_senses"]}
print("finished units", n); raise SystemExit(1 if bad or n["zhang"] < 300 or n["zhang_senses"] < 300 else 0)
PY
fi

if [ "$PART" = "fit" ]; then
  # D4 fit-half sense items, the same steps and settings as the main pass's sense part
  FETCH "$INS" "$RI"
  SENSE sense_items.csv sense $G0                                          # test half again if scored without the name option
  SENSE sense_items_fit.csv sense_fit $G0
  log "format check, fit sense items"
  CUDA_VISIBLE_DEVICES=$G0 $S zhang.py $M --out $OUT/zhang_senses_fit_fc --items sense_all_items_fit.csv --format-check 20
  $PY -c "import json,sys; f='$OUT/zhang_senses_fit_fc'; r=json.load(open(f+'/format_check.json')); print(f, {k: r[k] for k in ('valid_line_rate','fully_valid_answers','longest_fully_valid_tokens','cut','zero_numbered')}); sys.exit(0 if r['fully_valid_answers'] else 1)" \
    || { echo "STOP: no fully valid Zhang answer in $OUT/zhang_senses_fit_fc"; exit 1; }
  log "GPU $G1: Zhang (fit sense items)"
  ( CUDA_VISIBLE_DEVICES=$G1 $S zhang.py $M --out $OUT/zhang_senses_fit --items sense_all_items_fit.csv ) > $OUT/gpu1_fit.log 2>&1 & G1P=$!
  log "GPU $G0: Mukherjee (fit sense items), then Zhang"
  ( CUDA_VISIBLE_DEVICES=$G0 $S mukherjee.py $M --out $OUT/mukherjee_senses_fit --items sense_all_items_fit.csv \
    && CUDA_VISIBLE_DEVICES=$G0 $S zhang.py $M --out $OUT/zhang_senses_fit --items sense_all_items_fit.csv ) > $OUT/gpu0_fit.log 2>&1 & G0P=$!
  OK=1; wait $G0P || OK=0; wait $G1P || OK=0
  [ $OK = 1 ] || { echo "a GPU process failed — see $OUT/gpu0_fit.log, gpu1_fit.log; caches kept, rerun the same command to resume"; exit 1; }
  $PY - <<PY || { echo "unfinished units — rerun the same command to resume"; exit 1; }
from pathlib import Path; import common as C
bad = [str(f) for f in Path("$OUT", "zhang_senses_fit").glob("rep_*.parquet") if not C.done(f)]
bad += [str(f) for f in Path("$OUT", "mukherjee_senses_fit").glob("part_*.parquet") if not C.done(f)]
n = {d: len(list(Path("$OUT", d).glob("*.done"))) for d in ["zhang_senses_fit", "mukherjee_senses_fit"]}
import math, pandas as pd; parts = math.ceil(len(pd.read_csv("sense_all_items_fit.csv", keep_default_na=False)) / 2000)   # mukherjee.PART
print("finished units", n, "expected Mukherjee parts", parts); raise SystemExit(1 if bad or n["zhang_senses_fit"] < 300 or n["mukherjee_senses_fit"] < parts else 0)
PY
fi

if [ "$PART" = "rescore" ]; then
  # sense scoring only (Zhang · Mukherjee values exist for every candidate sense and do not change)
  FETCH "$INS" "$RI"
  SENSE sense_items.csv sense $G0
  if [ -e $OUT/sense_fit ] || [ -e $OUT/sense_fit_v1 ]; then SENSE sense_items_fit.csv sense_fit $G0
  else log "no $OUT/sense_fit yet — the fit pass scores it with the name option"; fi
fi

# 4 Paik
if [ "$PART" = "fit" ] || [ "$PART" = "rescore" ]; then
  :                                                                        # no Paik in the fit or rescore pass
elif [ -f "$CNT" ] && [ -f referent_words.txt ]; then
  NEED "$BASE" "$RB"; log "download $BASE@$RB"; GET "$BASE" "$RB"
  CUDA_VISIBLE_DEVICES=${WC_GPU0:-0} $S paik.py --model "$BASE" --revision "$RB" --out $OUT/paik --words referent_words.txt --countability "$CNT"
else
  echo "Paik skipped: $CNT / referent_words.txt not here yet (base model not downloaded)"
fi

# 5 snapshots checked against the pins, then remove this family's project cache folders
$PY - <<PY > $META/snapshots.json || { echo "snapshot hashes do not match the pins — caches kept"; exit 1; }
import json, os
from pathlib import Path
pins = json.load(open("$META/pins.json")); out = {}
for repo, rev in pins.items():
    d = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + repo.replace("/", "--")) / "snapshots"
    snaps = sorted(p.name for p in d.iterdir()) if d.exists() else []
    out[repo] = snaps
    if snaps and snaps != [rev]: raise SystemExit(1)
print(json.dumps(out, indent=1))
PY
cat $META/snapshots.json
if [ "${WC_KEEP_CACHE:-0}" = 1 ]; then echo "WC_KEEP_CACHE=1: project cache of $FAM kept (run the fit pass next, then it is removed)"
else DEL=("$INS" "$BASE"); [ "$PART" = paik ] && DEL=("$BASE")     # PART paik: the base model only
  for R in "${DEL[@]}"; do rm -rf "$HF_HUB_CACHE/models--${R//\//--}"; done; fi
df -h ~ | tail -1; log "done $FAM"
