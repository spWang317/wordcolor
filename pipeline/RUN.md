# Reproducing the dictionary

This folder holds the code that produced the Combined Word–Colour Dictionary. It keeps the layout the code was run in:
`work/` and `capture_pkg/` side by side, every script reading its inputs by relative path. Run commands from `work/`
unless a line says otherwise. Materials that belong to other people are not here; `../MATERIALS.md` says where each
comes from and `work/ext/README.md` where the code expects it.

## 0. Three levels of reproduction

| level | what | needs | time | result |
|---|---|---|---|---|
| L1 | per-method values → the dictionary | the archive deposit; a laptop | minutes | identical to the released files, checked value by value |
| L2 | the paper's tables: merged variants → scoring inputs → scores | L1 + the human data you fetch yourself | about an hour | compared with `results/` through the input hashes it prints |
| L3 | every method from its materials | the materials, captured result pages, GPUs | days to weeks | the same procedure; not the same bytes (section 10) |

## 1. Environments
- **Merging and scoring** (L1, L2): Python 3.10 or later with numpy, pandas, pyarrow, scipy; scoring also needs `wn` with
  Open English WordNet 2024 (`python -m wn download oewn:2024`), openpyxl and pymupdf.
- **Image methods on a Mac**: additionally scikit-image, scikit-learn, Pillow, torch.
- **GPU server** (language models, Hu, Text2Colors, GenColor, the referent gate's language models): the versions that were
  run are in `environment/`. The server scripts (`llm/*_server.sh`, `image/run_hu_repro.sh`,
  `norms/estimate/run_llms*_server.sh`) use the folders `~/wc-llm-venv` (environment) and `~/wc-hf-cache` (model cache);
  if yours are elsewhere, change those folder names in the script you run.
- The module at the top of the repository is separate from all of this and is not needed here.

## 2. Layout and where materials go
`work/<step>/` holds each step's scripts; a step writes its outputs beside its scripts or into `work/studies/`
(per-method values), `work/merged_*/` (merged tables), `work/ref_inputs/` and `work/score_input/` (scoring inputs).
These output folders are not in the repository. Put the archive deposit's `studies/` at `work/studies/`.
`work/ext/README.md` lists, for each material, the exact path the code reads.

## 3. L1 — rebuild the dictionary and check it
```
python merge/rebuild_dictionary.py --studies studies --released <folder with values_assoc.parquet and values_ref.parquet>
```
It runs `merge/merge.py` on the per-method values and compares every shared column with the released tables. It ends
with `PASS: the rebuilt dictionary is the released dictionary.` or lists the columns that differ. Besides the two folders
it reads `norms/estimate/gate_words.txt` (the referent words) and `../capture_pkg/words.txt` (the order that defines the
baseline words). `hashes/studies_sha256.txt` lists the sha256 of every per-method file. The comparison is exact: it
passes with numpy 2.4.4 and pandas 3.0.3 (`environment/versions.md`); with numpy 1.26 and pandas 2.2 some rebuilt values
differ from the released ones in the last digits (largest difference 3.6e-15).

## 4. Word list and referent gate
```
python lexicon/build_lexicon.py                 # the 36,684 words (needs the norm files, see work/ext/README.md)
python lexicon/make_capture_order.py            # ../capture_pkg/words.txt: baseline words first, fixed seed
python norms/estimate/build_labels.py           # labels for the referent gate
python norms/estimate/search_embed.py           # embedding estimators (five sentence-embedding models)
bash   norms/estimate/run_llms_server.sh        # language-model ratings (GPU); the _add, _add2, _physall scripts likewise
python norms/estimate/search_combine.py         # the combined estimator
python norms/estimate/gate_alternatives.py      # gate_words.txt and the four alternative gates
python llm/make_referent_words.py --inputs <ref_inputs>   # llm/referent_words.txt: the gate words and the linked words of
                                                # the referent-mode reference sets (<ref_inputs> from section 9)
```
Check: the sha256 values under the gate keys of `design/spec/frozen.json`; the gate files here are the ones that were used.

## 5. Colour lookup table
`lut/data/lut_merged.npz` (the table every method is read through), `lut_xkcd.npz` and `lut_screenshot.npz` are in the
repository; `lut/frozen.py` refuses to run with a table whose sha256 is not the one in `design/spec/frozen.json`.
- The xkcd version from the survey dump: unpack `colorsurvey.tar.gz` (see MATERIALS) into `lut/ext/` and build the
  database with `sqlite3 lut/ext/xkcd.db < lut/ext/mainsurvey_sqldump.txt` (sha256 of the result with SQLite 3.39:
  `734b0198b2b7cc19…`; it holds 152,401 users, 3,408,036 answers and 183,428 names). Then `python lut/prepare_xkcd.py`
  and `python lut/build_lut_xkcd_all.py`; compare `lut_xkcd.npz`.
- The screenshot version was built from captured result pages of the colour names and cannot be rebuilt without them.
- The merged table: put the `w2c` table (see MATERIALS) at `pilot/ext/w2c.mat`. **Copy the `lut/` folder to a temporary
  place and run `python build_lut_ensemble.py --rebuild-frozen` there** — the script rewrites `lut_merged.npz` (without the
  option it refuses to) — then compare the new file's sha256 with `frozen.json`; if the bytes differ, compare the arrays
  (compression can differ between numpy versions). The `lut_w2c.npz` it also writes is what `WC_LUT=w2c` needs.
- `python lut/eval_lut.py --open mylonas` repeats the check against Mylonas et al. (2026); the `--open lindsey` check
  needs data available only from its authors.

## 6. The methods
Each script's docstring gives its stages and options. "Pre-table output" is what a method produces before the lookup
table turns it into shares of the 11 colours; the archive deposit holds these, so section 7 can start from them.

| group | method | script | materials (MATERIALS.md) | pre-table output |
|---|---|---|---|---|
| image | capture of result pages | `../capture_pkg/` (its README) | Google Images | one page image per word |
| image | pixel statistics for the page methods | `image/extract.py --roots <captures> --out pre` | captures | `image/pre/` |
| image | Lindner et al. | `image/lindner.py z …`, `palette …` | captures | `image/lindner/` |
| image | Lin et al. | `image/lin2013.py` (stages in the docstring) | captures, c3 | `image/pre_lin/`, `lin_values.parquet` |
| image | comp-syn | `image/compsyn_method.py` | captures, comp-syn | `image/pre_compsyn/` |
| image | Color2Vec | `image/color2vec.py calib`, `pre --bandwidth <h>`, `table --tf-out color2vec_tf.json` (stages in the docstring; tests `image/test_color2vec.py`) | captures, ISCC–NBS centroids (`ext/iscc_nbs/`) | `image/pre_color2vec/`, `color2vec_tf.json` |
| image | Rathore et al. | `image/rathore.py` | captures, Rathore repository, Parraga | in `image/pre/` |
| image | Özbal et al. (image), screenshot | `image/to_q.py` (section 7) | captures | in `image/pre/` |
| image | Hu et al. | `image/hu2022.py train`, `readout --shard i/n`, `table` | captures, Zhang et al. weights, U²-Net, ColorConcept-Share | `image/hu_pre/`, checkpoint |
| image | Text2Colors | `image/pat_check.py`, `image/text2colors_run.py train`, `generate`, `table` | PAT, GloVe 840B, Text2Colors code | `image/t2c_pre/`, trained generator |
| image, referent | GenColor | `image/gencolor.py --words <list> --out gencolor` | SD3 Medium, Grounding DINO, SAM | `image/gencolor/` |
| text | n-gram counts | `text/ngram_pass.py`, `text/build_tables.py` | Google Books Ngram | count tables |
| text | Setlur, Özbal (MI), Mohammad | `text/studies.py --tables <tables> --out studies` | count tables, Roget 1911 | — (writes `studies/`) |
| text, referent | Grefenstette-type patterns, Quasimodo, ViComTe | `text/studies.py` (the same run) | count tables, Quasimodo, ViComTe | — |
| text | Özbal (LSA) | `text/lsa_bnc.py` | BNC | — |
| text | Havasi et al. | `text/havasi.py` | ConceptNet 5.7, NodeBox lists, xkcd names | `runs_server/havasi_out/` |
| text | Word2Color | `text/word2color.py` | CLIP, meodai colour names | run folder |
| text | countability (for Paik) | `text/countability.py --tables <tables> --out <countability.tsv>` | count tables | `countability.tsv` |
| language model | Zhang et al., Mukherjee et al., Paik et al. | `bash llm/run_family_server.sh <qwen|olmo|llama> [paik]` (`zhang.py`, `mukherjee.py`, `paik.py`) | the six models; `llm/pins.json` fixes their revisions | `llm/out_<family>/` |

The capture step and the image search terms: the pages were captured for non-commercial research; Google's terms of
service apply to them, and the captured images are not published.

## 7. Lookup-table step and merging
```
python image/to_q.py --pre image/pre --lindner … --gencolor … --compsyn … --lin … --out studies
python image/color2vec.py table --pre image/pre_color2vec --out studies/assoc/img__color2vec.parquet --tf-out image/color2vec_tf.json
python image/hu2022.py table … ;  python image/text2colors_run.py table --pre image/t2c_pre --out studies/assoc/img__text2colors.parquet
python text/havasi.py q --out <havasi out> --qout studies ;  python text/word2color.py q --out <run folder> --qout studies
for f in qwen olmo llama; do python llm/to_q.py --zhang llm/out_$f/zhang --mukherjee llm/out_$f/mukherjee --tag $f --out studies; done
python merge/merge.py studies <merged_main> --variants main,nobaseline,colourZ,studyweight,seeds
```
Lookup-table alternatives: the same table steps with `WC_LUT=xkcd` or `w2c` into a `studies_lut_<alt>` folder (the
methods that do not read the table are copied from `studies/`), then `merge.py`; the deposit's `studies_lut_*` folders
hold the result. `hashes/merged_sha256.txt` lists the sha256 of every merged table that was scored.

## 8. Senses
The sense analysis uses the sense labels of the NRC lexicon, which is not redistributed.
```
python ext/splits/split_sutton_nrc.py                       # nrc_split.csv, sutton_split.csv (check: ext/splits/split_log.md)
python llm/sense_select.py build --out llm/sense_items.csv  # and: build --half fit --out llm/sense_items_fit.csv
python llm/restore_sense_choices.py --noclue <deposit>/sense_choices_noclue_test.csv --items llm/sense_items.csv --out llm/sense/sense_choices.csv
python eval/assemble_d4.py --main-studies studies --llm-d4 <studies_d4_llm> --out <studies_d4>
python merge/merge.py <studies_d4> <merged_d4>
python eval/build_senses.py --values <merged_d4>/values_main_assoc.parquet --main-values <merged_main>/values_main_assoc.parquet --out <senses>
```
Check: the sha256 of the rebuilt files in `PROVENANCE.md`.

## 9. L2 — scoring
```
python pilot/make_keha_counts.py                            # pilot/keha_counts.csv from the OSF file you fetched
python eval/build_inputs.py --all --out <ref_inputs>
python eval/assemble_score_inputs.py --ref-inputs <ref_inputs> --merged-main <merged_main> --senses <senses> --out <score_input>
python eval/score.py <score_input> --out <report> --boot 2000
python eval/reproduce.py --mode final --out <report>/e2 …      # the inputs of each check: eval/run_355.sh, last step
python eval/floor_check.py <score_input> --out <report>/floor --check <report>/report_numbers.json --boot 2000
python eval/u_coverage.py --values <merged_main> --out <report>
python eval/cross_mode.py <score_input> --out <report>/cross_mode --check <report>/report_numbers.json --boot 2000
python eval/value_facts.py --studies studies --values <merged_main> --out <report>/value_facts
```
`results/report.md` is the report behind the paper. Its third line lists the sha256 of every input file: if your
`<report>/report.md` lists the same hashes, your human-data inputs are the ones that were scored, without anyone having
to publish them. The first line names the sha256 of `score.py` itself; the scoring code here is that file, byte for byte.
The other reports name the sha256 of the script that wrote them in the same way:
- `results/e2/reproduce.md` — `reproduce.py`, the reproduction checks;
- `results/floor/report.md` — `floor_check.py`, the word-independent baseline;
- `results/u_coverage.md` — `u_coverage.py`, where U and S are present;
- `results/cross_mode/report.md` — `cross_mode.py`, the association value and the referent value of the same words
  scored against the same data sets;
- `results/value_facts/report.md` — `value_facts.py`, facts about the released values that need no human data.

`eval/run_355.sh` is the order in which the referent values of the reference-set words outside the gate were added
(`eval/add_referent_words.py`, checked by `eval/compare_refall.py`: the published tables unchanged) and the scoring was
run.

## 10. What cannot be rerun, or will not give the same bytes
- **Result pages** are those of 2026; a new capture gives other pages. The capture time of each word is in the deposit.
- **The screenshot lookup table** (section 5).
- **Materials available only from their authors**: the images and colour library of Hu et al. (the read-out step of the
  Hu method and its reproduction check), the gold data of Özbal et al. (one scoring line and its reproduction check), the
  naming data of Lindsey & Brown (one lookup-table check).
- **GPU steps** are not bit-reproducible: sampled language-model answers, training of the Hu and Word2Color models, image
  generation. **Text2Colors** was trained without a fixed seed; the deposit holds the trained generator.
- **Versions that were not recorded**: the language-model revision used by the referent gate's estimator, the commit
  of the NodeBox lists, and the numpy and pandas versions of the merging run (L1 passes
  with the versions in `environment/`).

Every step after the deposited pre-table outputs reproduces the released values exactly; the steps before them depend
on pages captured in 2026, on GPU sampling and on materials available only from their authors, and are documented for
rerunning rather than for identical output.

## 11. Tests
The tests are plain scripts: run `python <file>` in the script's own folder.
- With the repository alone: `merge/test_merge.py`, `eval/test_prescoring.py`, `eval/test_reproduce.py`,
  `eval/test_gates.py`, `eval/test_floor_check.py`, `eval/test_cross_mode.py`, `eval/test_value_facts.py`, `text/test_word2color.py`, `image/test_sense_images.py`.
- With one material in place: `text/test_text.py` (Roget 1911), `llm/test_format.py` (gpt-cca), `eval/test_senses.py`
  (`llm/sense_items.csv`, rebuilt from NRC), `image/test_text2colors.py` (the Text2Colors code), `image/test_hu2022.py`
  (scikit-image and the Hu materials).
- With fixtures that are not published: `image/test_image.py`, `image/test_compsyn_lin.py` (captured pages),
  `text/test_havasi.py` (survey rows).

## 12. Provenance
`PROVENANCE.md` lists every file with the sha256 of the file that was run and of the file published here, and how the
few changed files were checked. `design/spec/frozen.json` records the fixed values: table hashes, model revisions, seeds.
Seeds: capture order, estimator, Zhang partition and the fit/test halves 20261019; the CoDa halves 20261018; the xkcd
halves 20261016; Word2Color 20261020; the 20 baseline re-draws use seeds 1–20.
