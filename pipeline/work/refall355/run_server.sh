#!/usr/bin/env bash
# Referent-mode GPU methods for the reference-set words outside the referent gate that have no referent value yet
# (words_new.txt), on the GPU server. From ~/wordcolor-v2-llm/refall355:
#   setsid nohup bash run_server.sh > run.log 2>&1 &          GPUs: WC_GPUS (default "0 1"; one number = one GPU)
#   paik      Paik et al. 2021 with the three base models                      → out/paik/<family>/paik/
#   gencolor  GenColor, 50 generated images per word (the words in two halves when two GPUs are given)
#                                                                              → out/gc<k>/gencolor/??/<word>.npz
# The method scripts are the dictionary run's (work/llm/paik.py, work/image/gencolor.py), called by the same runner
# as the module's new-word path. Models are downloaded one at a time and removed after use (only what the run
# downloaded). A run that was stopped continues from the words already done. At the end: out/result.tgz — copy
# that file back.   Stop: bash out/stop.txt
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WORK=$HOME/wordcolor-v2-llm/work; VENV=$HOME/wc-llm-venv; PY=$VENV/bin/python; OUT=$HERE/out
read -r -a GPUS <<< "${WC_GPUS:-0 1}"
export WORDCOLOR_LLM_DROP_FAILED=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export HF_HUB_CACHE=$HOME/wc-hf-cache WC_GPU_UTIL=${WC_GPU_UTIL:-0.85} VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
free() { echo "$(df -BG --output=avail "$HF_HUB_CACHE" | tail -1 | tr -dc 0-9) GB free"; }
mkdir -p "$OUT/paik"; PGID=$(ps -o pgid= -p $$ | tr -d ' ')
echo "kill -TERM -- -$PGID; sleep 15; kill -KILL -- -$PGID 2>/dev/null; pkill -TERM -u \$USER -f '[_]pipeline_ref_llm.py|[g]encolor.py'; sleep 15; pgrep -u \$USER -fa '[V]LLM::EngineCore|[_]pipeline_ref_llm|[g]encolor.py' || echo stopped" > "$OUT/stop.txt"
o=$(pgrep -u "$USER" -fa '[_]pipeline_llm.py|[_]pipeline_ref_llm.py|[l]lm_norms.py|[g]encolor.py' || true)
[ -z "$o" ] || { echo "STOP: another wordcolor run or a model process is still here — nothing was started"; echo "$o"; exit 1; }
log "start (to stop: bash $OUT/stop.txt), GPUs ${GPUS[*]}, $(free)"
bad=$(cd "$WORK" && sha256sum -c "$HERE/expected_sha256.txt" 2>&1 | grep -v ": OK$" || true)
[ -z "$bad" ] || { echo "STOP: these files under $WORK differ from the ones the dictionary was computed with on the Mac (copy them, then start again):"; echo "$bad"; exit 1; }
N=$(grep -c . "$HERE/words_new.txt"); [ "$(($(wc -l < "$HERE/countability.tsv") - 1))" -eq "$N" ] || { echo "STOP: countability.tsv and words_new.txt differ in length"; exit 1; }
cd "$WORK/llm"
$PY - <<'P' || { echo "STOP: the check of the packages and files failed (nothing was downloaded)"; exit 1; }
import sys, json, numpy, pandas, pyarrow, vllm, transformers, torch, diffusers, torchvision, huggingface_hub
import common as C, paik, to_q
pins = json.load(open("pins.json")); assert all(C.FAMILIES[f]["base"] in pins for f in ("qwen", "olmo", "llama"))
sys.path.insert(0, "../image"); import imgcore, gencolor
img = json.load(open("../design/spec/frozen.json")).get("image_method_revisions", {})
assert all(isinstance(img.get(r), str) and len(img[r]) == 40 for r in (gencolor.SD3, gencolor.GDINO, gencolor.SAM)), "frozen.json has no recorded versions of the GenColor models"
assert huggingface_hub.get_token(), "no Hugging Face login"
print("checks ok: packages, pinned versions, method scripts, Hugging Face login")
P
for g in "${GPUS[@]}"; do
  u=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc 0-9) || u=""
  [ -n "$u" ] && [ "$u" -lt 4000 ] || { echo "STOP: GPU $g has ${u:-no reading} MiB in use — nothing was started (free it, or name the free GPU: WC_GPUS=\"<n>\")"; exit 1; }
done
CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY common.py env "$OUT" "$HERE/run_server.sh" "$HERE/_pipeline_ref_llm.py" "$HERE/_pipeline_llm.py" "$HERE/countability.tsv" "$HERE/words_new.txt" common.py paik.py to_q.py pins.json ../image/gencolor.py ../image/imgcore.py ../design/spec/frozen.json ../lut/frozen.py ../lut/data/lut_merged.npz > /dev/null
R="$PY $HERE/_pipeline_ref_llm.py"; rm -f "$OUT/result.tgz" "$OUT/paik/paik_result.json"
log "paik ($N words, three base models)"; cp "$HERE/countability.tsv" "$OUT/paik/countability.tsv"
CUDA_VISIBLE_DEVICES=${GPUS[0]} $R paik "$WORK" "$OUT/paik" qwen,olmo,llama $(tr '\n' ' ' < "$HERE/words_new.txt") | grep -av --line-buffered "^@@RESULT@@" || true
log "paik finished, $(free)"
K=${#GPUS[@]}; split -n l/$K -d -a 1 "$HERE/words_new.txt" "$OUT/gc_words_"
export WORDCOLOR_LLM_KEEP_MODELS=1                                     # the halves share the image models; they are removed below
rm -f "$OUT"/gc*/gencolor.log                                            # an earlier run's log must not start the second half early
log "gencolor ($N words, $K GPU(s), 50 images per word)"; pids=()
for k in $(seq 0 $((K - 1))); do
  mkdir -p "$OUT/gc$k"
  ( CUDA_VISIBLE_DEVICES=${GPUS[$k]} $R gencolor "$WORK" "$OUT/gc$k" $(tr '\n' ' ' < "$OUT/gc_words_$k") > "$OUT/gc$k/gencolor_result.txt" 2> "$OUT/gc$k/gencolor_runner.log" || true ) &
  pids+=($!)
  if [ "$k" -eq 0 ] && [ "$K" -gt 1 ]; then                           # the first half downloads the models; the next starts when its images begin
    until [ -s "$OUT/gc0/gencolor.log" ] || ! kill -0 "${pids[0]}" 2>/dev/null; do sleep 20; done
    grep -a "downloading" "$OUT/gc0/gencolor_result.txt" | cut -c1-200 || true
  fi
done
while :; do
  alive=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done; [ $alive = 1 ] || break
  log "gencolor: $(find "$OUT"/gc*/gencolor -name '*.npz' 2>/dev/null | wc -l) of $N words"; sleep 600
done
unset WORDCOLOR_LLM_KEEP_MODELS
cd "$HERE" && $PY -c "
import _pipeline_ref_llm as R, _pipeline_llm as L
for r in R.GC_MODELS:
    if L.ours(r): print(f'{r}: {L.drop(r):.0f} GB removed from the cache')" || true
D=$(find "$OUT"/gc*/gencolor -name '*.npz' 2>/dev/null | wc -l); log "gencolor finished: $D of $N words, $(free)"
cd "$OUT"; tar czf result.tgz env.json paik/paik_result.json paik/countability.tsv paik/*/paik/paik.parquet paik/*/paik/paik_logprobs.parquet paik/*/paik/meta.json paik/*.log gc*/gencolor gc*/gencolor_result.txt gc*/gencolor.log gc_words_* 2>/dev/null || true
ok=1; [ -f paik/paik_result.json ] && ! grep -q '"error"' paik/paik_result.json || ok=0; [ "$D" -eq "$N" ] || ok=0
[ $ok = 1 ] && log "DONE -> $OUT/result.tgz ($(free))" || { log "FAILED in part — see $OUT/paik/*.log and $OUT/gc*/gencolor.log; what finished is in $OUT/result.tgz. Starting again continues from the words already done."; exit 1; }
