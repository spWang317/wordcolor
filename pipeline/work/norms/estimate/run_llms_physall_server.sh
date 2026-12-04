#!/usr/bin/env bash
# Physical-entity question for every dictionary word that has no physical answer yet (18,102 words, llm_input_physall):
# under the estimator target is "noun and physical", trained on all words whose label is known, so every
# dictionary word needs the answer. Same prompts, few-shot examples and models as run_llms_server.sh.
# Disk: Qwen 7B and OLMo are cached; OLMo's cache is removed after its run to make room for Qwen 14B.
set -u
for M in Qwen/Qwen2.5-7B-Instruct allenai/OLMo-2-1124-7B-Instruct Qwen/Qwen2.5-14B-Instruct; do
  tag=$(echo "$M" | sed 's#.*/##'); echo "== $M $(date)"; df -h ~ | tail -1
  python llm_norms.py --model "$M" --inp llm_input_physall --out "llm_physall_${tag}.csv" --batch 32 || echo "FAILED $M"
done
echo "== done $(date)"
