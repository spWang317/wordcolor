"""Input hygiene check over every raw source the pipeline reads. Run before each build; any FAIL stops the build.
Checks, per word column: stray spaces, case variants that collide after lower-casing, duplicates after normalising,
characters outside letters / apostrophe / hyphen / space, empty names; per value column: missing values and range.
Also: every script that needs the dictionary must read lexicon/lexicon_words.csv (no script rebuilds it).
Prints counts and the first few offending names only (names, not reference values). Output: check_inputs.md"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
W = Path(__file__).resolve().parents[1]; V2 = W.parent; rows, fails = [], 0

def words(name, s, allow_multi=True):
    global fails
    raw = pd.Series(s); empty_na = int(raw.isna().sum()); s = raw.fillna("").map(str); st = s.str.strip()
    spaces = s[s != st]; low = st.str.lower()
    clash = low[low.duplicated(keep=False) & ~st.duplicated(keep=False)]           # same word, different case
    dup = low[low.duplicated()]
    pat = r"[A-Za-z][A-Za-z'\- ]*" if allow_multi else r"[A-Za-z][A-Za-z'\-]*"
    odd = st[~st.str.fullmatch(pat) & (st != "")]
    empty = int((st == "").sum())
    r = dict(source=name, n=len(s), stray_spaces=len(spaces), case_clash=clash.nunique(), duplicates=int(dup.nunique()),
             odd_chars=len(odd), empty=empty, examples="; ".join(list(spaces.head(3)) + list(odd.head(3))))
    rows.append(r)
def values(name, x, lo=None, hi=None):
    global fails
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    bad = int(((x < lo) if lo is not None else False).sum() + ((x > hi) if hi is not None else False).sum())
    rows.append(dict(source=name, n=len(x), missing=int(x.isna().sum()), out_of_range=bad, range=f"[{x.min():.3g}, {x.max():.3g}]"))

lan = pd.read_csv(W / "norms/lancaster_sensorimotor_39707.csv", keep_default_na=False, na_values=[""]); words("Lancaster Word", lan.Word); values("Lancaster Visual.mean", lan["Visual.mean"], 0, 5)
bry = pd.read_excel(W / "norms/brysbaert2014_concreteness_ESM1.xlsx", keep_default_na=False, na_values=[""]); words("Brysbaert Word", bry.Word); values("Brysbaert Conc.M", bry["Conc.M"], 1, 5)
sub = pd.read_excel(W / "ext/subtlexus/SUBTLEX-US frequency list with PoS and Zipf information.xlsx", keep_default_na=False, na_values=[""], usecols=["Word", "Zipf-value"])
words("SUBTLEX-US Word", sub.Word); values("SUBTLEX-US Zipf", sub["Zipf-value"], 0, 8)
lex = pd.read_csv(W / "lexicon/lexicon_words.csv", keep_default_na=False).word; words("dictionary", lex, allow_multi=False)
k = pd.read_csv(W / "pilot/keha_counts.csv"); words("Keha counts word", k.word)
rows.append(dict(source="Keha half labels", n=len(k), values=str(sorted(k.half.unique()))))
osf = W / "pilot/ext/keha/osf_full/twqys-osfstorage-archive"
words("Keha dataexp1 word", pd.read_csv(osf / "Experiment 1/dataexp1.csv").word)
for e in ["2", "3"]: words(f"Keha data_vs_non_data{e} word", pd.read_csv(osf / f"Experiment {e}/data_vs_non_data{e}.csv").word)
supp = pd.concat(pd.read_excel(osf / "Supplementary/Supplementary Sheets E - Exps 2_3 All 10 Lists.xlsx", sheet_name=None).values())
words("Keha Supplementary E word (unique)", pd.Series(supp.word.unique()))
coda = [json.loads(l) for f in ["default_train", "default_validation", "default_test"] for l in open(W / f"ext/coda/{f}.jsonl")]
words("CoDa ngram (unique)", pd.Series(sorted({r["ngram"] for r in coda})))
sut = pd.read_csv(W / "ext/sutton2016/sutton_11.csv"); words("Sutton word", sut.word)
syn = pd.read_csv(W / "lut/data/synonyms_A1.csv"); words("xkcd synonym name", syn.name)
g = pd.read_csv(W / "ext/gptcca/gpt-cca-main/data/uw71_all_concept_ratings.csv", index_col=0); words("gpt-cca concept", pd.Series(g.index))
sw = pd.read_csv(W / "ext/swow/SWOW-EN18/SWOW-EN.R100.20180827.csv", usecols=["cue"]); words("SWOW cue (unique)", pd.Series(sw.cue.dropna().unique()))
nrc = [l.split("--")[0] for l in (W / "ext/nrc/NRC-color-lexicon-senselevel-v0.92.txt").read_text(errors="replace").splitlines() if "--" in l and "Colour=" in l]
words("NRC word (unique)", pd.Series(sorted(set(nrc))))

# scripts must read the frozen dictionary, not rebuild it
rebuild = []
for p in list((W).glob("*/*.py")) + list((W).glob("*/*/*.py")):
    if "archive" in p.parts or p.name in {"build_lexicon.py", "check_inputs.py"} or "pilot" in p.parts or "lut" in p.parts: continue
    t = p.read_text(errors="replace")
    if t.startswith('"""SUPERSEDED') or "FROZEN" in t[:200]: continue
    if "lancaster_sensorimotor" in t and "brysbaert2014" in t and "lexicon_words.csv" not in t: rebuild.append(str(p.relative_to(W)))
rows.append(dict(source="scripts rebuilding the dictionary instead of reading lexicon_words.csv", n=len(rebuild), examples="; ".join(rebuild)))

# every script that writes the gate labels must be build_labels.py (others are marked SUPERSEDED and exit)
writers = []
for p in list((W).glob("*/*.py")) + list((W).glob("*/*/*.py")):
    if "archive" in p.parts or p.name in {"build_labels.py", "check_inputs.py"}: continue
    t = p.read_text(errors="replace")
    if '"""SUPERSEDED' in t[:20] or "_wn30" in p.name: continue
    if "all_labels.csv" in t and ".to_csv(" in t and "all_labels" in t.split(".to_csv(")[0].split("\n")[-1]: writers.append(str(p.relative_to(W)))
rows.append(dict(source="scripts other than build_labels.py writing all_labels.csv", n=len(writers), examples="; ".join(writers)))
# words that pandas' default reader would turn into missing values ("null", "nan", "none", ...)
DEFAULT_NA = {"", "#n/a", "#n/a n/a", "#na", "-1.#ind", "-1.#qnan", "-nan", "1.#ind", "1.#qnan", "<na>", "n/a", "na", "null", "nan", "none"}
trap = sorted(set(lex.str.lower()) & DEFAULT_NA)
rows.append(dict(source="dictionary words that a default pandas reader turns into missing (read with keep_default_na=False)", n=len(trap), examples="; ".join(trap)))
R = pd.DataFrame(rows)
cols = [c for c in ["source", "n", "stray_spaces", "case_clash", "duplicates", "odd_chars", "empty", "missing", "out_of_range", "range", "values", "examples"] if c in R]
R = R[cols]
def md(df): return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)])
(Path(__file__).parent / "check_inputs.md").write_text("# Input hygiene check (generated by check_inputs.py)\n\n" + md(R) + "\n")
print(md(R))
dic = R[R.source == "dictionary"].iloc[0]
fail = [k for k in ("stray_spaces", "case_clash", "duplicates", "odd_chars", "empty") if dic.get(k, 0) and dic[k] > 0]
if rebuild: fail.append("scripts rebuilding the dictionary")
if writers: fail.append("other scripts writing all_labels.csv")
if fail: sys.exit(f"FAIL: {fail}")
print("PASS")
