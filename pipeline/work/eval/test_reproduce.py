"""Test of reproduce.py on FAKE inputs only (no real human values or real scores are read or printed).
Every check has a known answer: a method that equals the human data must score the perfect value, a reversed one the worst,
the Hu metrics must match hand-computed cases, the Ozbal scorer must reproduce chance and tie handling, pilot mode must hide
every value. Run: python3 test_reproduce.py [scratch folder]   → prints REPRODUCE TEST PASSED"""
import json, sys, tempfile, shutil
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import reproduce as R
from rules import C11

tmp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp()); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
rng = np.random.default_rng(3)
FRUIT12 = ["avocado", "blueberry", "cantaloupe", "grapefruit", "honeydew", "lemon", "lime", "mango", "orange", "raspberry", "strawberry", "watermelon"]
REC6 = ["Compost", "Glass", "Metal", "Paper", "Plastic", "Trash"]
F5, V5 = ["apple", "banana", "cherry", "grape", "peach"], ["carrot", "celery", "corn", "eggplant", "mushroom"]
CONCEPTS71 = F5 + V5 + [f"cc{i}" for i in range(60)]                          # 70 fake concepts

# ---------- fake human data in the real formats ----------
def lab(n): return pd.DataFrame({"L": rng.uniform(20, 90, n), "a": rng.uniform(-60, 60, n), "b": rng.uniform(-60, 60, n)})
H = tmp / "human"; H.mkdir()
u71 = lab(71).assign(color_index=np.arange(71)).sample(frac=1, random_state=1); u71.to_csv(H / "uw71.csv", index=False)
uw58 = lab(58); uw58.to_csv(H / "uw58.csv", index=False); bcp = lab(37); bcp.to_csv(H / "bcp37.csv", index=False)
g71 = pd.DataFrame(rng.uniform(0, 1, (70, 71)), index=[c.capitalize() for c in CONCEPTS71], columns=[str(k) for k in range(71)]); g71.to_csv(H / "gptcca.csv")
def long(concepts, n, col):
    return pd.DataFrame([dict(Concept=c, **{col: k + 1, "True Rating": float(rng.uniform(0.02, 0.9))}) for c in concepts for k in range(n)])
long(FRUIT12, 58, "UW-58 Colors").to_csv(H / "fruit12.csv", index=False); long(REC6, 37, "BCP-37 colors").to_csv(H / "recycling.csv", index=False)
GOLD = [("tree", dict(green=9, brown=5, gray=2)), ("sky", dict(blue=8, white=3, gray=1)), ("snow", dict(white=7, blue=2)),
        ("tie", dict(red=4, blue=4, black=1)), ("coal", dict(black=9, brown=1)), ("mud", dict(brown=6, green=2, gray=1))]   # "tie" has no unique mode
(H / "gold.txt").write_text("\n".join(f"{n} 1 :: " + " ;".join(f"{c} {k}" for c, k in v.items()) + " ;" for n, v in GOLD) + "\n")
human = [f"{k}={H / f}" for k, f in dict(gptcca="gptcca.csv", uw71="uw71.csv", fruit12="fruit12.csv", uw58="uw58.csv", recycling="recycling.csv",
                                         bcp37="bcp37.csv", ozbal="gold.txt").items()]
words = sorted({c.lower() for c in CONCEPTS71 + FRUIT12 + REC6} | {n for n, _ in GOLD}); pd.DataFrame({"word": words}).to_csv(tmp / "lex.csv", index=False)
lex = R.load_lexicon(tmp / "lex.csv"); links = []; link = R.linker(lex, links)

# ---------- Mukherjee: ours = human → r = 1 for every concept; reversed → -1; constant concept → not scored ----------
G = pd.read_csv(H / "gptcca.csv", index_col=0); G.index = [x.lower() for x in G.index]
def write_model(d, f):
    d.mkdir(parents=True); df = pd.DataFrame([f(w, G.loc[w].to_numpy(float)) for w in G.index], columns=[f"s{k:02d}" for k in range(71)])
    df.insert(0, "item", list(G.index)); df.to_parquet(d / "part_0000.parquet"); (d / "part_0000.parquet.done").write_text("{}")
write_model(tmp / "m_same", lambda w, h: h)
def noisy(w, h):
    x = -h.copy() if w == "cc0" else h.copy()
    if w == "cc1": x[:] = 0.5                                                         # no variance
    if w == "cc2": x[:30] = np.nan                                                     # 30 invalid patches, the rest still correlates
    return x
write_model(tmp / "m_odd", noisy)
Hh = R.human_uw71(H / "gptcca.csv")
M = R.mukherjee({"same": R.load_mukherjee(tmp / "m_same"), "odd": R.load_mukherjee(tmp / "m_odd")}, Hh, link)
assert M[0]["n_scored"] == 70 and abs(M[0]["mean_r"] - 1) < 1e-9, M[0]
assert M[1]["n_no_variance"] == 1 and M[1]["n_scored"] == 69, M[1]
assert abs(M[1]["per_concept"]["cc0"] + 1) < 1e-9 and abs(M[1]["per_concept"]["cc2"] - 1) < 1e-9
assert abs(M[1]["mean_r"] - (68 - 1) / 69) < 1e-9                                      # 68 concepts r = 1, cc0 r = -1, cc1 dropped
print("Mukherjee ok: r = 1, reversed -1, no-variance concept counted not scored, invalid patches left out")

# ---------- Rathore: build tiles whose â equals the human rating exactly (features chosen so) → pooled r = 1 ----------
w0, w1, w2, w3 = (0.13629966, 0.13731228, 0.12712168, 0.31100729)
F = R.human_matrix(H / "fruit12.csv", "Concept", "UW-58 Colors"); pre = tmp / "pre"
for c in FRUIT12:
    if c == "lime": continue                                                           # a concept with no capture: linked but no value
    y = F.loc[c].to_numpy(float); T = 3; z = dict(sec_i1=np.zeros((T, 58)), sec_i6=np.zeros((T, 58)), cat_i1=np.tile((y - w0) / w3, (T, 1)))
    z["cat_i1"][2, :] = np.nan                                                          # a tile with no valid feature is dropped from the mean
    p = pre / c[:2] / f"{c}.npz"; p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, **z)
est = lambda a, b, c: w0 + w1 * np.asarray(a) + w2 * np.asarray(b) + w3 * np.asarray(c)
ra = R.rathore(pre, H / "fruit12.csv", link, estimate=est)
assert ra["n_linked"] == 12 and ra["n_with_values"] == 11 and ra["n_items"] == 11 * 58, ra
assert abs(ra["pooled_r"] - 1) < 1e-9 and abs(ra["mean_per_fruit_r"] - 1) < 1e-9, ra
print("Rathore ok: tile mean of the estimate, pooled r = 1 on 11 x 58, a concept without captures not scored")
sys.path.insert(0, str(R.W / "image")); real_est = R.rathore_estimate()
a1 = np.random.default_rng(0).uniform(size=(2, 58)); assert np.allclose(real_est(a1, a1, a1), est(a1, a1, a1)), "weights in rathore.py differ from the test's copy"

# ---------- Hu: hand-computed cases ----------
D2 = np.array([[0., 3.], [3., 0.]])
assert abs(R.emd(np.array([1., 0.]), np.array([0., 1.]), D2) - 3.0) < 1e-9
assert abs(R.emd(np.array([.5, .5]), np.array([.5, .5]), D2)) < 1e-9
assert abs(R.emd(np.array([.75, .25]), np.array([.25, .75]), D2) - 1.5) < 1e-9                      # moves 0.5 mass over distance 3
m = R.hu_metrics(np.array([2., 0., 2.]), np.array([.5, 0., .5]), np.zeros((3, 3)))                  # same distribution, other scale
assert m["TV"] < 1e-12 and m["ED"] < 1e-12 and m["EMD"] < 1e-12
m = R.hu_metrics(np.array([1., 0., 0., 0.]), np.array([.25] * 4), np.ones((4, 4)) - np.eye(4))
assert abs(m["TV"] - 0.75) < 1e-12 and abs(m["ED"] - np.log(4)) < 1e-12 and abs(m["EMD"] - 0.75) < 1e-9 and np.isnan(m["Corr"])   # r is flat: Corr undefined (NaN, left out of the mean)
print("Hu metrics ok: EMD / TV / ED hand cases, scale invariance")
hudir = tmp / "hu"; hudir.mkdir()
def hu_file(lib, N, names, ratings):
    df = pd.DataFrame([dict(word=w.lower(), **{f"p{k:02d}": v for k, v in enumerate(ratings(n))}) for w, n in zip(names, names)])
    df.to_parquet(hudir / f"hu_{lib}.parquet")
f12 = R.human_matrix(H / "fruit12.csv", "Concept", "UW-58 Colors"); u = R.human_uw71(H / "gptcca.csv"); rc = R.human_matrix(H / "recycling.csv", "Concept", "BCP-37 colors")
hu_file("uw58", 58, FRUIT12, lambda n: f12.loc[n].to_numpy(float) * 7)                   # p̂ = human (other scale)
hu_file("uw71", 71, F5 + V5, lambda n: u.loc[n.lower()].to_numpy(float))
hu_file("bcp37", 37, REC6, lambda n: rc.loc[n.lower()].to_numpy(float)[::-1] + 0.0)       # reversed order → worse than perfect
class A: pass
a = A(); a.lexicon = str(tmp / "lex.csv"); a.human = dict(x.split("=", 1) for x in human); a.mukherjee = [("same", str(tmp / "m_same")), ("odd", str(tmp / "m_odd"))]
a.rathore_pre = str(pre); a.hu_dir = str(hudir); a.ozbal_img = a.ozbal_mi = a.ozbal_lsa = None
P = R.HUMAN | {k: Path(v) for k, v in a.human.items()}
Hs = {h["dataset"]: h for h in R.hu(hudir, P, link)}
for ds in ("Fruit12", "Fruit5", "Vegetable5"):
    h = Hs[ds]; assert h["n_scored"] == h["n_concepts"] and abs(h["Corr"] - 1) < 1e-9 and h["TV"] < 1e-9 and h["EMD"] < 1e-6 and h["ED"] < 1e-9, (ds, h)
assert Hs["Recycling6"]["n_scored"] == 6 and Hs["Recycling6"]["Corr"] < 0.99 and Hs["Recycling6"]["TV"] > 0, Hs["Recycling6"]
print("Hu ok: p̂ = human gives Corr 1, TV 0, EMD 0, ED 0 on UW-58 / UW-71; a reversed library is worse")

# ---------- Ozbal ----------
gold = R.parse_gold(H / "gold.txt"); assert len(gold) == 6 and gold[0][1]["grey"] == 2
def Q_of(f):
    return pd.DataFrame([dict(word=n, **dict(zip(C11, f(v)))) for n, v in gold]).set_index("word")
share = lambda v: np.array([v[c] for c in C11]) / sum(v.values())
r = R.ozbal_scores(Q_of(share), gold, link)
assert r["n_items"] == 6 and r["n_strict"] == 5 and r["n_linked_strict"] == 5, r                      # "tie" has no unique mode → left out
assert r["best"]["precision"] == 1 and r["oot"]["precision"] == 1 and r["best"]["attempted"] == 5
rev = R.ozbal_scores(Q_of(lambda v: 1 - share(v)), gold, link); assert rev["best"]["precision"] == 0, rev
# tie handling: uniform system → best = 1/11 (credit shared among the 11 tied answers), oot = 3/11
uni = R.ozbal_scores(Q_of(lambda v: np.full(11, 1 / 11)), gold, link)
assert abs(uni["best"]["precision"] - 1 / 11) < 1e-12 and abs(uni["oot"]["precision"] - 3 / 11) < 1e-12, uni
assert R.system_answers(np.array([5, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0.]), 3) == {0: 1.0, 1: 2 / 3, 2: 2 / 3, 3: 2 / 3}
assert R.system_answers(np.zeros(11), 3) is None and R.system_answers(np.full(11, np.nan), 1) is None
# no value / no signal rows are not attempted: precision over attempted, recall over all strict items
Qh = Q_of(share); Qh.loc["sky", C11] = np.nan; Qh.loc["mud", C11] = 0.0
ph = R.ozbal_scores(Qh, gold, link); assert ph["best"]["attempted"] == 3 and ph["best"]["precision"] == 1 and abs(ph["best"]["recall"] - 3 / 5) < 1e-12, ph
# formula (1): top answer red-herring colour with no votes → 0 credit; the modal colour → share of votes
one = R.ozbal_scores(Q_of(lambda v: np.eye(11)[np.argmax(share(v))]), gold, link); assert abs(one["best"]["formula1_precision"] - np.mean([9 / 16, 8 / 12, 7 / 9, 9 / 10, 6 / 9])) < 1e-12, one
# chance by simulation on many random systems = 1/11 and 3/11
g2 = [(f"w{i}", {**dict.fromkeys(C11, 0.0), "red": 5.0, "blue": 1.0}) for i in range(2000)]; lex2 = {n for n, _ in g2}; l2 = R.linker(lex2, [])
Qr = pd.DataFrame(rng.dirichlet(np.ones(11), 2000), columns=C11); Qr.insert(0, "word", [n for n, _ in g2]); sim = R.ozbal_scores(Qr.set_index("word"), g2, l2)
assert abs(sim["best"]["precision"] - 1 / 11) < 0.02 and abs(sim["oot"]["precision"] - 3 / 11) < 0.03, sim
print("Ozbal ok: strict unique-mode items, best / oot credit, tie sharing, not-attempted rows, chance 1/11 and 3/11")

# ---------- end to end, both modes ----------
for q in ("img", "mi", "lsa"): Q_of(share).reset_index().to_parquet(tmp / f"ozbal_{q}.parquet")
args = ["--lexicon", str(tmp / "lex.csv"), "--mukherjee", f"same={tmp/'m_same'}", "--rathore-pre", str(pre), "--hu-dir", str(hudir),
        "--ozbal-img", str(tmp / "ozbal_img.parquet"), "--ozbal-mi", str(tmp / "ozbal_mi.parquet"), "--ozbal-lsa", str(tmp / "ozbal_lsa.parquet")] + sum([["--human", x] for x in human], [])
import io, contextlib
for mode in ("pilot", "final"):
    with contextlib.redirect_stdout(io.StringIO()): R.main(["--out", str(tmp / mode), "--mode", mode] + args)
    md = (tmp / mode / "reproduce.md").read_text(); js = json.loads((tmp / mode / "reproduce_numbers.json").read_text())
    if mode == "pilot":
        assert R.HIDDEN in md and "1.000" not in md and "100.00" not in md, "pilot mode shows a value"
        assert "mean_r" not in js["mukherjee"][0] and "per_concept" not in json.dumps(js["hu"]) and "per_concept" not in json.dumps(js["mukherjee"])
        assert "precision" not in json.dumps(js["ozbal"]) and "pooled_r" not in json.dumps(js["rathore"]) and "mean_r\": 1" not in json.dumps(js["mukherjee"]), "pilot JSON leaks values"
        assert js["ozbal"]["Image"]["n_linked_strict"] == 5 and js["mukherjee"][0]["n_scored"] == 70
    else:
        assert "1.000" in md and "100.00" in md and abs(js["rathore"]["pooled_r"] - 1) < 1e-9 and abs(js["mukherjee"][0]["mean_r"] - 1) < 1e-9
        assert js["ozbal"]["Image"]["best"]["precision"] == 1 and js["hu"][0]["Corr"] > 0.999999
print("end-to-end ok: pilot hides every value in md and json; final writes them")
with contextlib.redirect_stdout(io.StringIO()): R.main(["--out", str(tmp / "empty"), "--lexicon", str(tmp / "lex.csv")] + sum([["--human", x] for x in human], []))   # no method inputs: counts only
assert "no model input" in (tmp / "empty/reproduce.md").read_text()
print("REPRODUCE TEST PASSED")
