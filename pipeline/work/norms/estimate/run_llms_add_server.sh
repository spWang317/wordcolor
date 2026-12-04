#!/usr/bin/env bash
# Physical-entity question for the 2,083 words that became nouns under the SUBTLEX-US rule (all_labels.csv) and were not
# asked before. Same prompts and models as run_llms_server.sh. Qwen2.5-14B was removed from the cache for disk space, so
# OLMo's cache is removed after its run to make room for 14B.
set -u
for M in Qwen/Qwen2.5-7B-Instruct allenai/OLMo-2-1124-7B-Instruct Qwen/Qwen2.5-14B-Instruct; do
  tag=$(echo "$M" | sed 's#.*/##')
  echo "== $M $(date)"; df -h ~ | tail -1
  python llm_norms.py --model "$M" --inp llm_input_add --out "llm_add_${tag}.csv" --batch 32 || echo "FAILED $M"
done
echo "== done $(date)"
