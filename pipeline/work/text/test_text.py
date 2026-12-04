"""Local tests for the text group (no server, no downloads):
 1. synthetic Google-Books-format shards (1–5-grams, file:// URL) → ngram_pass.work → build_tables, with hand-checked
    expectations: pair counting at both ends, gray and grey kept apart, year range, per-year wc rows, many/much, end-pair distances,
    resume (.done skip), and the Setlur NPMI of one pair recomputed by hand;
 2. studies on those tables (grefenstette, setlur, ozbal_mi, mohammad) + Quasimodo / ViComTe parsers on small files
    + LSA on a tiny synthetic BNC; every output read back by merge.py's loader rules (sum 1 / all-zero / NaN);
 3. real data: the pilot 2-gram table (work/pilot/ngram_out, same token rule, 1920–2006 sums) → Grefenstette and Özbal MI over
    the whole dictionary (counts of value / no signal / no value reported);
 4. merge.py on the produced text tables (txt group only).
Run: python3 test_text.py"""
import gzip, json, math, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import ngram_pass as NP, build_tables as BT, studies as S, lsa_bnc as LSA   # noqa: E402
from text_common import C11, write_q, words_for                            # noqa: E402

tmp = Path(tempfile.mkdtemp(prefix="text_test_")); src = tmp / "src"; src.mkdir(); out = tmp / "pass"
def shard(n, lines, i=0, k=1):
    name = f"{n}-{i:05d}-of-{k:05d}"
    with gzip.open(src / f"{name}.gz", "wt") as f: f.write("\n".join(lines) + "\n")
    return name
yr = lambda *ys: "\t".join(f"{y},{m},1" for y, m in ys)
names = {
 1: [shard(1, [f"apple\t{yr((1950, 1000), (1900, 50))}", f"Red\t{yr((1950, 5000))}", f"gray\t{yr((1950, 300))}", f"grey\t{yr((1950, 200))}",
               f"idea\t{yr((1950, 800))}", f"none\t{yr((1950, 70))}", f"apple_NOUN\t{yr((1950, 9))}", f"zzzq\t{yr((2010, 5))}"])],
 2: [shard(2, [f"apple red\t{yr((1950, 40), (2010, 99))}", f"red apple\t{yr((1950, 60))}", f"Gray apple\t{yr((1950, 10))}",
               f"red green\t{yr((1950, 7))}", f"gold apple\t{yr((1950, 20))}", f"striped apple\t{yr((1950, 50))}", f"many apples\t{yr((1950, 30))}", f"much apple\t{yr((1950, 5))}",
               f"much water\t{yr((1950, 50))}", f"apple pie\t{yr((1950, 500))}", f"none red\t{yr((1960, 3))}"])],
 3: [shard(3, [f"red , apple\t{yr((1950, 4))}", f"apple is grey\t{yr((1950, 6))}"])],
 4: [shard(4, [f"red and green apple\t{yr((1950, 2))}"])],
 5: [shard(5, [f"apple of the dark red\t{yr((1950, 3))}"])]}
TOTALS = " \t" + "\t".join(f"{y},{2000000 if y == 1960 else 1000000},10,10" for y in [1900] + list(range(1920, 2007)) + [2010]) + "\n"   # 1920–2006 + two outside
(src / "totalcounts-1").write_text(TOTALS)
for n, ns in names.items(): (src / f"eng-{n}-ngrams_exports.html").write_text(" ".join(f'<a href="{x}.gz">{x}.gz</a>' for x in ns))
base = src.as_uri() + "/"; (out / "parts").mkdir(parents=True)
for n in (2, 1, 3, 4, 5):
    wcf = str(NP.wc_word_set(out)) if n == 1 else None
    for nm in NP.shard_names(n, base): assert NP.work((n, nm, str(out), base, wcf))[1] == "ok"
assert NP.work((2, names[2][0], str(out), base, None))[1] == "skip"            # resume
import urllib.request; urllib.request.urlretrieve(base + "totalcounts-1", out / "totalcounts-1.txt")
BT.main(out); T = out / "tables"
P = pd.read_parquet(T / "pairs.parquet").set_index(["word", "colour", "order", "distance"]).n
assert P[("apple", "red", "wc", 1)] == 40                                   # 2010 outside the range
assert P[("apple", "red", "cw", 1)] == 60 and P[("apple", "gray", "cw", 1)] == 10   # case merged, spelling kept
assert P[("red", "green", "wc", 1)] == 7 and P[("green", "red", "cw", 1)] == 7       # both ends
assert P[("apple", "red", "cw", 2)] == 4 and P[("apple", "grey", "wc", 2)] == 6       # 3-gram end pairs, distance 2
assert P[("apple", "red", "cw", 3)] == 2 and P[("apple", "red", "wc", 4)] == 3
U = pd.read_parquet(T / "unigrams.parquet").set_index("word").n
assert U["apple"] == 1000 and U["grey"] == 200 and U["gray"] == 300 and U["red"] == 5000 and "apple_noun" not in U and "zzzq" not in U
mm = pd.read_parquet(T / "manymuch.parquet").set_index(["quant", "word"]).n
assert mm[("many", "apples")] == 30 and mm[("much", "water")] == 50
print("1. shards → tables: all expectations hold")

# 1b. partial build (--orders 1,2) vs full build: every table and row the four 1/2-gram users read is identical
src2 = tmp / "src2"; src2.mkdir(); out2 = tmp / "pass2"; (out2 / "parts").mkdir(parents=True)
def shard2(n, lines, i, k):
    name = f"{n}-{i:05d}-of-{k:05d}"
    with gzip.open(src2 / f"{name}.gz", "wt") as f: f.write("\n".join(lines) + "\n")
    return name
L = {  # two shards per order; 3/4/5-grams also start with many/much and end in colours, to show they never reach Q / WY / U
 1: [[f"apple\t{yr((1950, 1000), (1960, 400))}", f"red\t{yr((1950, 5000), (1960, 4000))}", f"gray\t{yr((1950, 300))}", f"grey\t{yr((1960, 200))}"],
     [f"idea\t{yr((1950, 800))}", f"water\t{yr((1950, 900), (1960, 100))}", f"apples\t{yr((1950, 90))}", f"Apple\t{yr((1960, 10))}"]],
 2: [[f"apple red\t{yr((1950, 40), (1960, 30))}", f"red apple\t{yr((1950, 60))}", f"gray apple\t{yr((1960, 10))}", f"many apples\t{yr((1950, 30))}"],
     [f"water grey\t{yr((1950, 5))}", f"much water\t{yr((1950, 50))}", f"Apple red\t{yr((1960, 2))}", f"red green\t{yr((1950, 7))}"]],
 3: [[f"red , apple\t{yr((1950, 4))}", f"much of red\t{yr((1950, 8))}"], [f"apple is grey\t{yr((1950, 6))}", f"apple red red\t{yr((1950, 9))}"]],
 4: [[f"red and green apple\t{yr((1950, 2))}"], [f"many of the red\t{yr((1960, 11))}"]],
 5: [[f"apple of the dark red\t{yr((1950, 3))}"], [f"water in the grey sea\t{yr((1950, 1))}", f"red is a red apple\t{yr((1950, 5))}"]]}
for n, shards in L.items():
    ns = [shard2(n, ls, i, len(shards)) for i, ls in enumerate(shards)]
    (src2 / f"eng-{n}-ngrams_exports.html").write_text(" ".join(f'<a href="{x}.gz">{x}.gz</a>' for x in ns))
(src2 / "totalcounts-1").write_text(TOTALS)
base2 = src2.as_uri() + "/"
for n in (2, 1, 3, 4, 5):
    wcf = str(NP.wc_word_set(out2)) if n == 1 else None
    for nm in NP.shard_names(n, base2): assert NP.work((n, nm, str(out2), base2, wcf))[1] == "ok"
urllib.request.urlretrieve(base2 + "totalcounts-1", out2 / "totalcounts-1.txt")
parts2 = out2 / "parts"; d3 = parts2 / "3-00001-of-00002.done"; d3.rename(d3.with_suffix(".hold"))   # a 3-gram shard still running
(parts2 / "4-00001-of-00002.tmp").write_text("half-written\n")
def exits(f):
    try: f()
    except SystemExit as e: return str(e)
    return None
d2 = parts2 / "2-00000-of-00002.done"; d2.rename(d2.with_suffix(".hold"))
assert "order 2" in exits(lambda: BT.main(out2, [1, 2]))                     # a missing 2-gram .done stops the partial build
d2.with_suffix(".hold").rename(d2)
BT.main(out2, [1, 2]); TP = tmp / "tables_partial"; shutil.copytree(out2 / "tables", TP)
assert json.loads((TP / "tables_meta.json").read_text())["orders"] == [1, 2]
assert "order 3" in exits(lambda: BT.main(out2))                             # the full build needs every shard of 1–5
assert json.loads((out2 / "tables/tables_meta.json").read_text())["orders"] == [1, 2]   # a refused build leaves tables + meta
tc = out2 / "totalcounts-1.txt"; good = tc.read_text(); tc.write_text(good[:len(good) // 2])
assert "expected one row per year" in exits(lambda: BT.main(out2, [1, 2])); tc.write_text(good)   # truncated totals refused
_tp = pd.DataFrame.to_parquet; calls = []
def _boom(self, *a, **k):
    calls.append(1)
    if len(calls) == 3: raise RuntimeError("simulated crash while writing")
    return _tp(self, *a, **k)
pd.DataFrame.to_parquet = _boom
try: BT.main(out2, [1, 2])
except RuntimeError: pass
finally: pd.DataFrame.to_parquet = _tp
assert not (out2 / "tables/tables_meta.json").exists()                       # crash while writing → no stale meta
assert "grefenstette needs" in exits(lambda: S.grefenstette(out2 / "tables"))  # … and the studies refuse those tables
BT.main(out2, [2]); T2 = tmp / "tables_2only"; shutil.copytree(out2 / "tables", T2)
for f in (S.grefenstette, S.setlur, S.ozbal_mi): assert f"{f.__name__} needs" in exits(lambda: f(T2))   # no 1-grams → refused
import countability as CB
assert "countability needs" in exits(lambda: CB.main(T2, tmp / "c.tsv"))
d3.with_suffix(".hold").rename(d3)
BT.main(out2); TF = out2 / "tables"
assert json.loads((TF / "tables_meta.json").read_text())["orders"] == [1, 2, 3, 4, 5]
def same(a, b, keys):
    a = a.sort_values(keys).reset_index(drop=True); b = b.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=True); return len(a)
rd = lambda T, t: pd.read_parquet(T / f"{t}.parquet")
nrows = {t: same(rd(TP, t), rd(TF, t), k) for t, k in dict(unigrams=["word"], unigrams_year=["word", "year"], wc_year=["word", "colour", "year"],
                                                            manymuch=["quant", "word"], totals=["year"]).items()}
pp, pf = rd(TP, "pairs"), rd(TF, "pairs")
nrows["pairs[d=1]"] = same(pp[pp.distance == 1], pf[pf.distance == 1], ["word", "colour", "order", "distance"])
assert (pp.distance == 1).all() and set(pf.distance) == {1, 2, 3, 4}
assert len(pp) == (pf.distance == 1).sum() and min(nrows.values()) > 0
assert ("much", "red") not in set(zip(rd(TF, "manymuch").quant, rd(TF, "manymuch").word))   # "much of red" (3-gram) → pairs only
PF = pf.set_index(["word", "colour", "order", "distance"]).n
assert PF[("much", "red", "wc", 2)] == 8 and PF[("many", "red", "wc", 3)] == 11 and PF[("apple", "red", "cw", 4)] == 5
# the studies that read only 1/2-gram tables give identical q on both builds; Mohammad refuses the partial build
for f in (S.grefenstette, S.setlur, S.ozbal_mi):
    wp, qp, ip = f(TP); wf, qf_, if_ = f(TF)
    assert wp == wf and np.array_equal(qp, qf_, equal_nan=True) and ip == if_, f.__name__
msg = exits(lambda: S.mohammad(TP)); assert msg and "mohammad needs" in msg, msg
S.mohammad(TF)
assert nrows["totals"] == 87
# the CLI log is append-only and records the tables each entry came from
so = tmp / "cli_studies"
for only, tabs_ in (("setlur", TP), ("ozbal_mi", TP), ("setlur", TF)):
    r = subprocess.run([sys.executable, str(HERE / "studies.py"), "--tables", str(tabs_), "--out", str(so), "--only", only], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
r = subprocess.run([sys.executable, str(HERE / "studies.py"), "--tables", str(TP), "--out", str(so), "--only", "ozbal_mi,mohammad"], capture_output=True, text=True)
assert r.returncode != 0 and "mohammad needs" in r.stderr + r.stdout
lg = json.loads((so / "text_studies_log.json").read_text())
assert [(e["study"], e["source"]["orders"]) for e in lg] == [("setlur", [1, 2]), ("ozbal_mi", [1, 2]), ("setlur", [1, 2, 3, 4, 5])], lg
mp = json.loads((TP / "tables_meta.json").read_text())
assert lg[0]["source"]["done_records_sha256"] == mp["done_records_sha256"] and len(lg[0]["source"]["tables_meta_sha256"]) == 64
print("1b. --orders 1,2 vs full build: identical", nrows, "| pairs d≥2 only in the full build | an unfinished 3-gram shard is ignored by",
      "the partial build and stops the full one | Grefenstette, Setlur, Özbal MI identical | Mohammad refuses the partial tables |",
      "truncated totals, a crash while writing (no meta left) and a build without order 1 are refused | studies log append-only with sources")

# hand-check Setlur for apple–red in 1950: p(w,c)=40/1e6, p(w)=1000/1e6, p(c)=5000/1e6
pj, pw, pc = 40 / 1e6, 1000 / 1e6, 5000 / 1e6; npmi = math.log(pj / (pw * pc)) / -math.log(pj)
res = tmp / "q"; gate = tmp / "gate.txt"; gate.write_text("apple\nred\n")
w, q, info = S.setlur(T); i = w.index("apple")
assert (q[i] > 0).sum() == (1 if npmi >= 0.5 else 0), (npmi, q[i])
print(f"2a. Setlur apple–red NPMI by hand {npmi:.3f}; table row {np.round(q[i], 3).tolist()}; 'idea' (in corpus, no pair) →",
      "no signal" if (q[w.index("idea")] == 0).all() else q[w.index("idea")], "; 'zebra' (absent) →", "no value" if np.isnan(q[w.index("zebra")]).all() else "?")
write_q(res, "ref", "grefenstette", *S.grefenstette(T)[:2])
write_q(res, "assoc", "setlur", w, q); write_q(res, "assoc", "ozbal_mi", *S.ozbal_mi(T)[:2]); write_q(res, "assoc", "mohammad", *S.mohammad(T)[:2])
# spelling per study: Grefenstette counts "Gray apple" (gray is in his list) as grey; Özbal MI ("grey" only) does not
wc_, qc, _ = S.grefenstette(T); wo_, qo, _ = S.ozbal_mi(T); g = C11.index("grey")
assert qc[wc_.index("apple")][g] > 0 and qo[wo_.index("apple")][g] == 0
print("2a'. grey spelling per study: Grefenstette counts gray, Özbal MI does not")
# extended list: "gold apple" adds gold's colour-word shares; "striped apple" adds nothing; the old colours' rows are untouched
from text_common import colour11 as _c11
row = qc[wc_.index("apple")]; raw = 60 * _c11("red") + 10 * _c11("gray") + 20 * _c11("gold"); raw = raw / raw.sum()
assert np.allclose(row, raw), (row, raw)
assert P[("apple", "red", "cw", 1)] == 60
print("2a''. Grefenstette extended list: gold → its colour-word shares, striped → nothing")

# Quasimodo (v4.3-like header) and ViComTe (list form)
qf = tmp / "quasimodo.tsv"
qf.write_text("subject\tpredicate\tobject\tmodality\tis_negative\tscore\tsentences source\ttypicality\tsaliency\n"
              "apple\thas_color\tred\t\t0\t0.9\tx\t0.6\t0.3\napple\thas_color\tgreen\t\t0\t0.5\tx\t0.2\t0.3\napple\thas_color\tblue\t\t1\t0.5\tx\t0.9\t0.3\n"
              "apple\thas_color\tsilver\t\t0\t0.5\tx\t0.2\t0.3\nwater\tbe\twet\t\t0\t0.5\tx\t0.2\t0.3\n")
w, q, info = S.quasimodo(qf); a, wa = q[w.index("apple")], q[w.index("water")] if "water" in w else None
from text_common import colour11
exp = 0.6 * colour11("red") + 0.2 * colour11("green") + 0.2 * colour11("silver"); exp = exp / exp.sum()
assert np.allclose(a, exp), (a, exp)                                              # τ (typicality) weights; the negative blue row dropped
print("2b. Quasimodo:", info, "apple", np.round(a, 3).tolist(), "| water (subject, no hasColor) →", None if wa is None else ("no value" if np.isnan(wa).all() else wa))
assert wa is None or np.isnan(wa).all()
write_q(res, "ref", "quasimodo", w, q)
vf = tmp / "vicomte.jsonl"; vf.write_text(json.dumps({"apple": [0, 0, 0, 0, 3, 0, 0, 0, 6, 1, 0, 0]}))          # released format: one {subject: [12]} object
w, q, _ = S.vicomte(vf); write_q(res, "ref", "vicomte", w, q); print("2c. ViComTe apple", np.round(q[w.index("apple")], 3).tolist())

# LSA on a tiny synthetic BNC
bnc = tmp / "bnc"; bnc.mkdir()
docs = ["red apple red cherry", "green grass green leaf", "blue sky blue sea", "black night black coal", "white snow white milk",
        "yellow sun yellow banana", "orange orange fruit", "pink rose pink", "purple grape plum", "brown earth wood", "gray stone grey ash", "idea thought idea"]
for k, d in enumerate(docs):
    (bnc / f"t{k}.xml").write_text("<bncDoc><text>" + "".join(f"<w>{t} </w>" for t in d.split()) + "</text></bncDoc>")
vocab, Tm, li = LSA.build(bnc, 400, 1); wds = words_for("assoc"); ql = LSA.scores(vocab, Tm, wds)
write_q(res, "assoc", "ozbal_lsa", wds, ql, li); print("2d. LSA tiny:", li, "apple top =", C11[int(np.nanargmax(ql[wds.index("apple")]))])

# 3. real data: the pilot 2-gram table → Grefenstette and Özbal MI on the whole dictionary
pilot = HERE.parents[0] / "pilot/ngram_out"
if (pilot / "colour_bigrams.tsv").exists():
    RT = tmp / "real_tables"; RT.mkdir()
    u = pd.read_csv(pilot / "unigrams.tsv", sep="\t", header=None, names=["word", "all", "n"], keep_default_na=False)
    u[["word", "n"]].to_parquet(RT / "unigrams.parquet", index=False)
    b = pd.read_csv(pilot / "colour_bigrams.tsv", sep="\t", header=None, names=["word", "colour", "order", "all", "n"], keep_default_na=False)
    b.assign(distance=1)[["word", "colour", "order", "distance", "n"]].to_parquet(RT / "pairs.parquet", index=False)
    (RT / "tables_meta.json").write_text(json.dumps(dict(orders=[1, 2], note="pilot 1-gram + 2-gram tables (10-16)")))
    rr = tmp / "real_q"
    w, q, i = S.grefenstette(RT); write_q(rr, "ref", "grefenstette", w, q, i)
    w, q, _ = S.ozbal_mi(RT); write_q(rr, "assoc", "ozbal_mi", w, q)
    print("3. real pilot 2-gram table: done (lines above)")

# 4. merge.py on the synthetic text outputs (txt group only)
r = subprocess.run([sys.executable, str(HERE.parents[0] / "merge/merge.py"), str(res), str(tmp / "merged"), "--gate", str(gate)], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]
v = pd.read_parquet(tmp / "merged/values_main_assoc.parquet").set_index("word")
print("4. merge.py on text tables OK; apple merged:", np.round(v.loc["apple", [f"m_{c}" for c in C11]].to_numpy(float), 3).tolist())
print("TEXT TEST PASSED —", tmp)
