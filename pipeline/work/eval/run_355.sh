#!/usr/bin/env bash
# Scoring with the reference sets added by the inclusion rule, from work/, after the server result
# (refall355/result.tgz) is here:   bash eval/run_355.sh > run_355.log 2>&1
# Steps: new referent words into the raw outputs → referent method tables → main merge (the published tables must not
# change) → scoring inputs → score → reproduction checks. A stopped run starts again with the same command.
set -euo pipefail
PY_IMG=${PY_IMG:-python3}; A=archive/2026-12-09_pre-355; R=score_report_355; ST=run_355_state; mkdir -p $ST
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
step() {   # a step that starts again makes every later step start again too
  [ -f "$ST/$1.done" ] && { log "skip $1 (done before)"; return 1; }
  shift_later=0; for s in add tables merge inputs score reproduce; do [ $shift_later = 1 ] && rm -f "$ST/$s.done"; [ "$s" = "$1" ] && shift_later=1; done
  log "start $1"; return 0; }
done_() { touch "$ST/$1.done"; log "done $1"; }
{ echo "== start"; date; $PY_IMG --version; python3 --version; shasum -a 256 eval/run_355.sh eval/add_referent_words.py eval/compare_refall.py eval/build_inputs.py eval/rules.py eval/score.py eval/assemble_score_inputs.py eval/reproduce.py \
  merge/merge.py text/studies.py llm/to_q.py image/to_q.py image/gencolor.py llm/referent_words.txt runs_server/countability.tsv refall355/words_new.txt refall355/result.tgz; } >> run_355_env.txt
if step add; then
  rm -rf refall355/result; mkdir -p refall355/result; tar -xzf refall355/result.tgz -C refall355/result
  python3 eval/add_referent_words.py refall355/result refall355/words_new.txt $A/paik_raw
  done_ add; fi
if step tables; then
  mkdir -p $A/studies_ref $A/merged_main
  [ -f $A/studies_ref/img__gencolor.parquet ] || cp studies/ref/*.parquet $A/studies_ref/
  [ -f $A/merged_main/refall_main.parquet ] || cp merged_main/*.parquet merged_main/merge_log.json $A/merged_main/
  python3 text/studies.py --tables runs_server/ngram_full/tables --quasimodo ext/quasimodo/quasimodo43.tsv --vicomte ext/vicomte/color-dist.jsonl \
    --out studies --only grefenstette,ozbal_mi,quasimodo,vicomte
  for f in qwen olmo llama; do python3 llm/to_q.py --paik llm/out_$f/paik --tag $f --out studies; done
  $PY_IMG image/to_q.py --gencolor image/gencolor --gencolor-only --out studies
  python3 eval/compare_refall.py --tables $A/studies_ref studies/ref refall355/words_new.txt
  done_ tables; fi
if step merge; then
  python3 merge/merge.py studies merged_main --variants main,nobaseline,colourZ,studyweight,seeds
  python3 eval/compare_refall.py $A/merged_main merged_main refall355/words_new.txt
  done_ merge; fi
if step inputs; then
  [ -d $A/ref_inputs ] || { mv ref_inputs $A/ref_inputs; mv score_input $A/score_input; }
  rm -rf ref_inputs score_input
  python3 eval/build_inputs.py --all --out ref_inputs
  python3 eval/assemble_score_inputs.py --ref-inputs ref_inputs --merged-main merged_main --senses senses --out score_input
  done_ inputs; fi
if step score; then rm -rf $R; python3 eval/score.py score_input --out $R --boot 2000; done_ score; fi
if step reproduce; then python3 eval/reproduce.py --mode final --out $R/e2 \
  --mukherjee qwen=llm/out_qwen/mukherjee --mukherjee olmo=llm/out_olmo/mukherjee --mukherjee llama=llm/out_llama/mukherjee \
  --rathore-pre image/pre --rathore-bcp37 image/r352_result/rathore_bcp37.csv --hu-dir image/hu_lib \
  --ozbal-img studies/assoc/img__ozbal.parquet --ozbal-mi studies/_repro/txt__ozbal_mi_dictionary.parquet --ozbal-lsa studies/assoc/txt__ozbal_lsa.parquet \
  --wp studies/assoc/img__screenshot.parquet --vicomte studies/ref/txt__vicomte.parquet --vicomte-raw ext/vicomte/color-dist.jsonl \
  --paik qwen=llm/out_qwen --paik olmo=llm/out_olmo --paik llama=llm/out_llama
  done_ reproduce; fi
log "DONE -> $R"
