#!/usr/bin/env bash
# three open-weight instruct models (Qwen2.5-7B, OLMo-2-7B — fully open data, Qwen2.5-14B), all 36,807 words, same prompts as llm_norms.py. Run inside the env
# that has torch + transformers. Each run writes its own CSV; a crash only affects that model.
set -u
for M in Qwen/Qwen2.5-7B-Instruct allenai/OLMo-2-1124-7B-Instruct Qwen/Qwen2.5-14B-Instruct; do
  tag=$(echo "$M" | sed 's#.*/##')
  echo "== $M $(date)"
  python llm_norms.py --model "$M" --inp llm_input_all --out "llm_all_${tag}.csv" --batch 32 || echo "FAILED $M"
done
echo "== done $(date)"
