# Where the materials go

The scripts read other people's materials from fixed paths under `work/`. Fetch each from the source named in
`../../../MATERIALS.md` and put it at the path below. Everything in this folder except the few scripts and small files
that are our own is ignored by git.

| material | path the code reads (under `work/`) |
|---|---|
| NRC Word–Colour Association Lexicon v0.92 | `ext/nrc/NRC-color-lexicon-senselevel-v0.92.txt` |
| SWOW-EN (2018) | `ext/swow/SWOW-EN18/SWOW-EN.R100.20180827.csv` |
| Jonauskaite et al. colour–emotion survey, OSF 2w6gh | `ext/jonauskaite2020/osf_2w6gh/x/DATA.csv` (then `ext/jonauskaite2020/parse_jonauskaite.py`; the 2020 release at `ext/jonauskaite2020/raw/888_ColourEmotion_30countries_Data_Wide_v1.0.csv` is optional: only the overlap count in `samples.json` reads it) |
| Sutton & Altarriba (2016) | the article PDF at `../references/pdf/sutton2016_color_emotion_words_BRM.pdf` (from `work/`), read by `ext/sutton2016/parse_sutton.py`, which writes `sutton_long.csv` and `sutton_11.csv` |
| Goodhew & Kidd (2017) | the article PDF, given to `ext/goodhew_kidd2017/extract_table5.py <pdf>`, which writes `ext/goodhew_kidd2017/table5_nonsyn.csv` |
| Memory Colors (Norlund et al., 2021) | `ext/memory_colors_norlund2021/memory_colors.jsonl` |
| Nadler et al. (2025), Study I | `ext/nadler2025_color_metaphor/color_word_survey_loop_data.csv` |
| USF free association norms (Nelson et al.) | `ext/usf_norms/Cue_Target_Pairs.*` (the eight files of letter ranges) |
| ColorConceptBench | `ext/colorconceptbench/UW71lab.csv`, `ext/colorconceptbench/uw71/<category>/<concept>_uw71_distribution.json` |
| ImageNetVC, colour subset | `ext/imagenetvc/color.csv` |
| McRae et al. (2005) feature norms | `ext/mcrae2005/x/McRae-BRM-InPress/CONCS_FEATS_concstats_brm.txt` |
| Buchanan et al. (2019) feature norms (with the Vinson & Vigliocco rows) | `ext/buchanan2019/final_words_2017.xlsx` |
| Binder et al. (2016) | `ext/binder2016/r/WordSet1_Ratings.xlsx` |
| Keha et al. (2026), OSF project | `pilot/ext/keha/osf_full/twqys-osfstorage-archive/` (then `pilot/make_keha_counts.py`) |
| gpt-cca | `ext/gptcca/gpt-cca-main/` (the repository) |
| CoDa | `ext/coda/default_{train,validation,test}.jsonl`, `ext/coda/raw_repo/annotations.jsonl` (the halves: `ext/coda/coda_split.csv`) |
| Mylonas et al. (2026) | `ext/mylonas2026/SCF/data/processed_combined_data.csv` |
| Özbal et al. (2011) gold data (from the authors) | `ext/ozbal2011/GoldStandard.txt` |
| Lindsey & Brown (2014) naming data (from the authors) | `ext/lindsey2014/bcNamesEnglish51SubjForDistribution.xlsx` |
| British National Corpus, XML Edition | `ext/bnc/BNC_XML/` |
| Roget's Thesaurus 1911 (Project Gutenberg #10681) | `ext/roget1911/pg10681.txt` |
| NodeBox colour word lists | `ext/nodebox/context/` |
| ConceptNet 5.7 assertions | the path given to `text/havasi.py` (its docstring) |
| xkcd colour survey dump (`colorsurvey.tar.gz`) | `lut/ext/mainsurvey_sqldump.txt`, then `sqlite3 lut/ext/xkcd.db < lut/ext/mainsurvey_sqldump.txt` |
| w2c table (van de Weijer et al.) | `pilot/ext/w2c.mat` |
| c3 | `ext/c3/c3_data.json` |
| comp-syn | `ext/compsyn/comp-syn/` |
| Parraga colour categorisation | `ext/parraga/ColourCategorisation/` |
| Rathore et al. repository | `ext/rathore/repo/` |
| ColorConcept-Share (Hu et al., from the authors) | `ext/hu2022/ColorConcept-Share/` |
| Text2Colors code | `ext/text2colors/Text2Colors/` |
| PAT | the pickle files in the Text2Colors run folder (`image/pat_check.py` checks them against `ext/text2colors/pat_original/SHA256.txt`) |
| SUBTLEX-US | `ext/subtlexus/SUBTLEX-US frequency list with PoS and Zipf information.xlsx` |
| Concreteness ratings, Lancaster Sensorimotor Norms | `norms/` (file names in `lexicon/build_lexicon.py`) |
