#!/usr/bin/env bash
# Read-only checks before the first family run P1–P9). Run on the server from work/llm, with the project
# venv: bash preflight_server.sh [family]   Writes preflight/ (versions, pip freeze, hub sizes, input hashes); changes nothing
# else except P9's small smoke run in ~/wc-smoke (project files only, removed at the end).
set -uo pipefail
FAM=${1:-qwen}; VENV=~/wc-llm-venv; PY=$VENV/bin/python
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HOME/wc-hf-cache}
export VLLM_USE_FLASHINFER_SAMPLER=0   # PyTorch sampler as in the Qwen run: FlashInfer JIT needs nvcc/ninja, absent on the server
mkdir -p preflight
echo "== P1 GPU · driver · other users"; nvidia-smi; nvidia-smi --query-compute-apps=pid,used_memory --format=csv
ps aux | grep -E "vllm|EngineCore" | grep -v grep || echo "(no vLLM process running)"; free -g; nproc
echo "== P2 disk and caches"; df -h ~; du -sh "$HF_HUB_CACHE" ~/.cache/vllm 2>/dev/null
env | grep -E "^HF_|TRANSFORMERS_CACHE|XDG_CACHE|VLLM" || true
echo "   project cache: $HF_HUB_CACHE (the shared ~/.cache/huggingface is not used and never deleted by these scripts)"
echo "== P3 venv and versions (recorded: preflight/versions.txt, preflight/pip_freeze.txt)"
$PY -c "import vllm, torch, transformers, huggingface_hub, pandas, pyarrow, scipy; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.version.cuda, '| transformers', transformers.__version__, '| hub', huggingface_hub.__version__)" | tee preflight/versions.txt
$PY -c "import torch; print('cuda available', torch.cuda.is_available, '| gpus', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count)])" | tee -a preflight/versions.txt
$PY -m pip freeze > preflight/pip_freeze.txt; grep -iE "^(vllm|torch|transformers)==" preflight/pip_freeze.txt
$PY -c "import wn; wn.Wordnet('oewn:2024'); print('oewn:2024 ok, wn', wn.__version__)" | tee -a preflight/versions.txt || echo "MISSING: $PY -m pip install wn && $PY -c \"import wn; wn.download('oewn:2024')\""
echo "== P4 hub access and download sizes (only the files we fetch: no original/ folder)"
$PY - <<'PY' | tee preflight/hub_sizes.txt
import json, common as C
from huggingface_hub import HfApi
for fam, roles in C.FAMILIES.items():
    for role, repo in roles.items():
        rev = C.KNOWN_PINS.get(repo)
        try:
            i = HfApi().model_info(repo, revision=rev, files_metadata=True)
            st = sum(s.size or 0 for s in i.siblings if s.rfilename.endswith(".safetensors") and not s.rfilename.startswith("original/")) / 2**30
            print(f"{fam:6} {role:8} {repo} {i.sha} safetensors {st:.1f} GB")
        except Exception as e: print(f"{fam:6} {role:8} {repo} NOT ACCESSIBLE: {type(e).__name__}")
PY
echo "== P5 inputs and hashes (preflight/input_hashes.txt)"
sha256sum ../lexicon/lexicon_words.csv ../lut/data/lut_merged.npz ../lut/frozen.py ../ext/gptcca/gpt-cca-main/data/UW71coordinates_long.csv \
  sense_items.csv sense_all_items.csv referent_words.txt 2>&1 | tee preflight/input_hashes.txt
echo "   expected: lexicon 2a9d5fad…, LUT 761dc88e…"
echo "== P6 double BOS check (Llama template) — first ids must not repeat 128000"
$PY - <<'PY'
from transformers import AutoTokenizer
import common as C
t = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", revision=C.KNOWN_PINS["meta-llama/Llama-3.1-8B-Instruct"])
s = t.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
print("with special tokens", t(s).input_ids[:3], "| as the code passes (add_special_tokens=False)", t(s, add_special_tokens=False).input_ids[:3])
PY
echo "== P7 what the run deletes at the end (preview only)"
for R in $($PY -c "import common as C; print(' '.join(C.FAMILIES['$FAM'].values()))"); do echo "   rm -rf $HF_HUB_CACHE/models--${R//\//--}"; done
echo "== P8 shell"; bash -n run_family_server.sh && echo "run_family_server.sh syntax OK"; tmux -V || echo "tmux missing: use nohup (README)"
echo "== P9 smoke (a few minutes, GPU 0, project cache): format checks + sense scoring path on this vLLM"
if [ "${SMOKE:-1}" = "1" ]; then
  INS=$($PY -c "import common as C; print(C.FAMILIES['$FAM']['instruct'])"); REV=$($PY common.py pin $FAM | $PY -c "import json,sys; print(json.load(sys.stdin)['$INS'])")
  mkdir -p ~/wc-smoke
  CUDA_VISIBLE_DEVICES=0 $PY zhang.py --model "$INS" --revision "$REV" --out ~/wc-smoke/z --format-check 2 \
   && CUDA_VISIBLE_DEVICES=0 $PY mukherjee.py --model "$INS" --revision "$REV" --out ~/wc-smoke/m --format-check 3 \
   && CUDA_VISIBLE_DEVICES=0 $PY sense_select.py score --model "$INS" --revision "$REV" --items sense_items.csv --limit 3 --out ~/wc-smoke/s \
   && echo "SMOKE OK" || echo "SMOKE FAILED — see the messages above"
  rm -rf ~/wc-smoke
fi
echo "== preflight done: check P1 (GPUs idle), P2 (free > model size + 15 GB), P3 versions, P4 sizes, P6, SMOKE OK"
