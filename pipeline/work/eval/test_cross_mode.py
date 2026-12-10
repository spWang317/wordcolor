"""Synthetic check of cross_mode.py (no real values are read): builds fake inputs with fake_inputs.py, scores them with
score.py, then runs cross_mode.py against that report and checks that
  - the built-in checks pass on the matching report; a report with a changed merged value or a changed Stroop row, or
    an input file that differs from the one the report was made from, makes the script stop;
  - the output meta holds no absolute path (the report is recorded by file name and hash) and score.py's generator is
    left as it was;
  - only words with a distribution in both tables are compared, and n_both ≤ n_scored;
  - each data set's two scores equal a direct recomputation with score.py's measures on the same words;
  - direction: d = referent − association equals the difference of the two means; when the referent table is replaced
    by random distributions (planted: no word information), the association value wins with an interval that excludes
    0 on every set with 30 or more words (JSD d > 0, top d < 0); when the two tables are identical, every d is 0;
  - the Stroop rows are computed on the words with both values, and the last row is the difference of the correlations;
  - two runs give identical numbers.
Run: python3 test_cross_mode.py [<scratch dir>]  → CROSS MODE TEST PASSED"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import score as S, cross_mode as CM
from scipy.stats import spearmanr
C11 = S.C11

tmp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="cross_mode_test_"))
if tmp.exists(): shutil.rmtree(tmp)
inp, rep = tmp / "in", tmp / "report"
r = subprocess.run([sys.executable, str(HERE / "fake_inputs.py"), str(inp)], capture_output=True, text=True); assert r.returncode == 0, r.stderr
r = subprocess.run([sys.executable, str(HERE / "score.py"), str(inp), "--out", str(rep), "--boot", "20"], capture_output=True, text=True); assert r.returncode == 0, r.stderr
report = rep / "report_numbers.json"

def load_parts(out):
    J = json.loads((out / "report_numbers.json").read_text()); k = [h for h in J if h != "meta"]
    return J, J[k[0]], J[k[1]]

# 1. runs and passes the own-mode check
out = CM.run(inp, tmp / "cm", report, 200)
J, rows, srows = load_parts(out)
D = S.load(inp); T = CM.tables(D); both = CM.both_words(T)
assert J["meta"]["sets_checked"] == len(D["dist"]) + len(D["top"])
assert J["meta"]["words_with_both"] == len(both) > 0
def strings(x):
    if isinstance(x, dict): return [s for v in x.values() for s in strings(v)]
    if isinstance(x, list): return [s for v in x for s in strings(v)]
    return [x] if isinstance(x, str) else []
assert not [v for v in strings(J["meta"]) if v.startswith("/")], "absolute path in meta"
assert J["meta"]["checked_against"].startswith("report_numbers.json sha256 ")

# 2–3. only words with both; scores equal a direct recomputation
for r_ in rows:
    kind = r_["kind"]; mode, words, hs, H = CM.scored_rows(D, r_["ref"], kind)
    sel = np.array([w in both for w in words]); assert r_["n_both"] == sel.sum() <= r_["n_scored"], r_["ref"]
    if sel.sum() == 0: continue
    w = words[sel]; hh = [hs[i] for i in np.flatnonzero(sel)]
    for m in ("assoc", "ref"):
        X = T[m].reindex(w).to_numpy(float); assert np.isfinite(X).all()
        assert abs(S.top_match(X, hh).mean() - r_[f"top_{m}"]) < 1e-12, (r_["ref"], m)
        if kind == "dist": assert abs(S.jsd(X, H[sel]).mean() - r_[f"jsd_{m}"]) < 1e-12, (r_["ref"], m)
    # 4a. direction of d
    assert abs(r_["d_top"] - (r_["top_ref"] - r_["top_assoc"])) < 1e-9, r_["ref"]
    if kind == "dist": assert abs(r_["d_jsd"] - (r_["jsd_ref"] - r_["jsd_assoc"])) < 1e-9, r_["ref"]
    assert r_["d_top_lo"] <= r_["d_top"] <= r_["d_top_hi"]

# 4b. planted: the referent value is replaced by random distributions (no word information) → the association value
#     wins with an interval that excludes 0 on every set with enough words (JSD d > 0, top d < 0)
plant = tmp / "plant"; shutil.copytree(inp, plant)
Vr = pd.read_parquet(plant / "values_main_ref.parquet").set_index("word"); ok = Vr[S.mcols("m_")].notna().all(axis=1)
Vr.loc[ok, S.mcols("m_")] = np.random.default_rng(1).dirichlet(np.ones(11), ok.sum())
Vr.reset_index().to_parquet(plant / "values_main_ref.parquet")
_, prow, _ = load_parts(CM.run(plant, tmp / "cm_plant", None, 200))
big = [r_ for r_ in prow if r_["n_both"] >= 30]
assert big, "no planted set large enough"
for r_ in big:
    assert r_["d_top_hi"] < 0, r_
    if r_["kind"] == "dist": assert r_["d_jsd_lo"] > 0, r_

# 4c. identical tables → every d is 0
same = tmp / "same"; shutil.copytree(inp, same)
Va = pd.read_parquet(same / "values_main_assoc.parquet").set_index("word"); Vr = pd.read_parquet(same / "values_main_ref.parquet").set_index("word")
common = Vr.index.intersection(Va.index); Vr.loc[common, S.mcols("m_")] = Va.loc[common, S.mcols("m_")].to_numpy()
Vr.reset_index().to_parquet(same / "values_main_ref.parquet")
_, srow0, st0 = load_parts(CM.run(same, tmp / "cm_same", None, 100))
for r_ in srow0:
    if r_["n_both"]:
        assert r_["d_top"] == 0 and r_["d_top_lo"] == 0 and r_["d_top_hi"] == 0, r_
        if r_["kind"] == "dist": assert abs(r_["d_jsd"]) < 1e-15, r_
if st0: assert abs(st0[-1]["rho"]) < 1e-12

# 5. Stroop: rows on words with both; last row = difference of the two correlations
if srows:
    St = D["stroop"].set_index("word"); y = St[["effect_exp2", "effect_exp3"]].mean(axis=1)
    wb = [w for w in St.index if w in both and np.isfinite(y[w])]
    assert srows[0]["n"] == srows[1]["n"] == len(wb)
    a = [T["assoc"].loc[w, St.loc[w, "congruent_colour"]] for w in wb]; rr = [T["ref"].loc[w, St.loc[w, "congruent_colour"]] for w in wb]
    assert abs(srows[0]["rho"] - spearmanr(a, y[wb])[0]) < 1e-12 and abs(srows[1]["rho"] - spearmanr(rr, y[wb])[0]) < 1e-12
    assert abs(srows[-1]["rho"] - (srows[1]["rho"] - srows[0]["rho"])) < 1e-12

# 1b. changed report values make the check stop
R = json.loads(report.read_text()); k1 = [h for h in R if h.startswith("B1")][0]
for x in R[k1]:
    if x["value"] == "merged": x["top"] = float(x["top"]) + 0.01; break
(tmp / "bad").mkdir(); shutil.copy(rep / "report.md", tmp / "bad" / "report.md"); bad = tmp / "bad" / "report_numbers.json"; bad.write_text(json.dumps(R))
try: CM.run(inp, tmp / "cm_bad", bad, 10); raise AssertionError("changed B1 not caught")
except SystemExit as e: assert "own-mode check failed" in str(e)
R = json.loads(report.read_text()); k3 = [h for h in R if h.startswith("D3")][0]
for x in R[k3]:
    if x.get("predictor") == "ours": x["rho"] = float(x["rho"]) + 0.01
bad.write_text(json.dumps(R))
try: CM.run(inp, tmp / "cm_bad2", bad, 10); raise AssertionError("changed D3 not caught")
except SystemExit as e: assert "stroop" in str(e)

# 1c. an input that differs from the one the report was made from makes the check stop
alt = tmp / "alt"; shutil.copytree(inp, alt)
Vr = pd.read_parquet(alt / "values_main_ref.parquet"); Vr.loc[0, "S"] = float(Vr.loc[0, "S"]) + 1; Vr.to_parquet(alt / "values_main_ref.parquet")
try: CM.run(alt, tmp / "cm_alt", report, 10); raise AssertionError("changed input not caught")
except SystemExit as e: assert "input check failed" in str(e) and "values_main_ref" in str(e)
# 1d. the score.py generator is left as it was
before = S.RNG; CM.run(inp, tmp / "cm_rng", report, 10); assert S.RNG is before

# 6. two runs identical
out2 = CM.run(inp, tmp / "cm2", report, 200)
assert (out / "report_numbers.json").read_text() == (out2 / "report_numbers.json").read_text(), "runs differ"
print("CROSS MODE TEST PASSED")
