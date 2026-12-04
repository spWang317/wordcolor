#!/usr/bin/env bash
# frog and grape: dropped from the earlier word list by stray spaces in the Lancaster file ("FROG ", "GRAPE "); both
# questions (visual, physical), same prompts and models. Disk: Qwen 7B and 14B are cached, OLMo is not — run the Qwen
# models first, then remove 14B to make room for OLMo.
set -u
for M in Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct allenai/OLMo-2-1124-7B-Instruct; do
  tag=$(echo "$M" | sed 's#.*/##'); echo "== $M $(date)"; df -h ~ | tail -1
  python llm_norms.py --model "$M" --inp llm_input_add2 --out "llm_add2_${tag}.csv" --batch 32 || echo "FAILED $M"
done
echo "== done $(date)"
