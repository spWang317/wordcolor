# Where the materials go

The scripts read other people's materials from fixed paths under `work/`. Fetch each from the source named in
`../../../MATERIALS.md` and put it at the path below. Everything in this folder except the few scripts and small files
that are our own is ignored by git.

| material | path the code reads (under `work/`) |
|---|---|
| NRC Word–Colour Association Lexicon v0.92 | `ext/nrc/NRC-color-lexicon-senselevel-v0.92.txt` |
| SWOW-EN (2018) | `ext/swow/SWOW-EN18/SWOW-EN.R100.20180827.csv` |
| Jonauskaite et al. (2020) | `ext/jonauskaite2020/raw/888_ColourEmotion_30countries_Data_Wide_v1.0.csv` (then `ext/jonauskaite2020/parse_jonauskaite.py`) |
| Sutton & Altarriba (2016) | the article PDF beside `ext/sutton2016/parse_sutton.py`, which writes `sutton_long.csv` and `sutton_11.csv` |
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
