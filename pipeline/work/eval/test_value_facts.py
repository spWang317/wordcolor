"""Synthetic check of value_facts.py (no real values are read). Builds small per-method files for both modes, with one
model whose output is nearly constant across words except one planted word (a long tail after division by m0), makes
the released tables and three seed tables with merge.py's merge(), runs value_facts.py and checks that
  - the rebuild check passes, and a released table with one changed value, or a seed table without a value where the
    main table has one, makes the script stop;
  - the unit parts add up to the group values and the unit shares of a word sum to 1;
  - the planted word is the top S word, its model's share is >= 0.5 and is counted under that model;
  - largest sums, words > 10, gap counts and seed-table changes equal a direct recomputation;
  - no value in the output starts with "/" (no local paths) and no word of the input appears in the output;
  - two runs give identical output.
Run: python3 test_value_facts.py [<scratch dir>]  → VALUE FACTS TEST PASSED"""
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import value_facts as VF
MG = VF.MG; C11 = VF.C11

tmp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="value_facts_test_"))
if tmp.exists(): shutil.rmtree(tmp)
studies, values = tmp / "studies", tmp / "values"
rng = np.random.default_rng(7)
words = [f"tw{i:03d}" for i in range(240)]; PLANT = "tw005"
MG.baseline_order = lambda mode, ws: [w for w in words if w in ws]          # synthetic capture order
gate = tmp / "gate.txt"; tmp.mkdir(parents=True); gate.write_text("\n".join(words[:150])); MG.GATE = gate

def write(mode, name, Q, ws):
    (studies / mode).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(Q, columns=C11).assign(word=ws).to_parquet(studies / mode / f"{name}.parquet")
def dist(n, a=1.0): return rng.dirichlet(np.full(11, a), n)

for mode, ws in (("assoc", words), ("ref", words[:150])):
    n = len(ws)
    write(mode, "img__a", dist(n), ws); write(mode, "img__b", dist(n), ws)
    Q = dist(n); Q[rng.random(n) < 0.3] = 0.0; write(mode, "txt__c", Q, ws)                     # no signal in 30%
    keep = rng.random(n) < 0.6; write(mode, "txt__d", dist(int(keep.sum())), [w for w, k in zip(ws, keep) if k])   # no value in 40%
    write(mode, "llm__m__x", dist(n), ws)
    base = np.full(11, 1 / 11); Q = base + rng.normal(0, 1e-4, (n, 11)); Q = np.clip(Q, 1e-6, None); Q /= Q.sum(1, keepdims=True)
    Q[ws.index(PLANT)] = np.eye(11)[0]; write(mode, "llm__m__y", Q, ws)                         # nearly constant, one spike
    write(mode, "llm__z__x", dist(n), ws)

values.mkdir()
for mode in ("assoc", "ref"):
    df, _ = MG.merge(studies, mode, "main")
    if mode == "ref": df = df[df.word.isin(set(gate.read_text().split()))]
    df.to_parquet(values / f"values_main_{mode}.parquet")
    for k in (1, 2, 3):
        d2, _ = MG.merge(studies, mode, "main", seed=k)
        if mode == "ref": d2 = d2[d2.word.isin(set(gate.read_text().split()))]
        d2.to_parquet(values / f"values_seed{k}_{mode}.parquet")

out = VF.run(studies, values, tmp / "out"); J = json.loads((out / "report_numbers.json").read_text())

for mode in ("assoc", "ref"):
    V = pd.read_parquet(values / f"values_main_{mode}.parquet").set_index("word"); R = J[mode]
    T, c, G = VF.unit_parts(studies, mode, V)
    tot = sum(G.values()); assert np.allclose(sum(c.values()), tot)
    assert np.allclose(sum(c[n] for n in c) / tot, 1.0)
    # planted spike
    assert V.S.idxmax() == PLANT, mode
    sh = c["llm__m__y"] / tot; assert sh[V.index.get_loc(PLANT)] >= 0.5
    assert R["one_unit_share_at_least_0_5"]["by_unit"].get("llm__m__y", 0) >= 1
    assert R["top_S"]["20"]["by_unit"].get("llm__m__y", 0) >= 1
    assert R["largest_unit"]["unit"] == "llm__m__y" and R["largest_unit"]["max_sum"] > 10
    for u in R["units"]:
        assert abs(u["max_sum"] - round(float(np.nanmax(T[u["unit"]])), 3)) < 1e-9 and u["words_over_10"] == int(np.nansum(T[u["unit"]] > 10))
    # gap and seed tables
    M = V[VF.mcols("m_")].to_numpy(float); s = np.sort(M, 1); gap = s[:, -1] - s[:, -2]
    assert R["gap"]["under_0.02"]["words"] == int((gap < 0.02).sum()) and R["gap"]["under_0.01"]["words"] == int((gap < 0.01).sum())
    ch = np.zeros(len(M), bool)
    for k in (1, 2, 3):
        X = pd.read_parquet(values / f"values_seed{k}_{mode}.parquet").set_index("word").reindex(V.index)[VF.mcols("m_")].to_numpy(float)
        ch |= X.argmax(1) != M.argmax(1)
    assert R["first_colour_changes_all"]["words"] == int(ch.sum()) and R["seed_tables"] == 3
    assert sum(b["words"] for b in R["first_colour_changes_by_gap"]) == len(M)

# no local paths, no words
def strings(x):
    if isinstance(x, dict): return [s for k, v in x.items() for s in [k] + strings(v)]
    if isinstance(x, list): return [s for v in x for s in strings(v)]
    return [x] if isinstance(x, str) else []
assert not [s for s in strings(J) if s.startswith("/")], "local path in output"
txt = (out / "report.md").read_text() + (out / "report_numbers.json").read_text()
assert not [w for w in words if w in txt], "a word is listed in the output"

# changed released value → stop
bad = tmp / "values_bad"; shutil.copytree(values, bad)
V = pd.read_parquet(bad / "values_main_assoc.parquet"); V.loc[3, "m_red"] += 1e-6; V.to_parquet(bad / "values_main_assoc.parquet")
try: VF.run(studies, bad, tmp / "out_bad"); raise AssertionError("changed released value not caught")
except SystemExit as e: assert "differs" in str(e)

# a seed table without a value where the main table has one → stop
bad2 = tmp / "values_bad2"; shutil.copytree(values, bad2)
V = pd.read_parquet(bad2 / "values_seed2_assoc.parquet"); V.loc[4, VF.mcols("m_")] = np.nan; V.to_parquet(bad2 / "values_seed2_assoc.parquet")
try: VF.run(studies, bad2, tmp / "out_bad2"); raise AssertionError("missing seed value not caught")
except SystemExit as e: assert "none here" in str(e)

# two runs identical
out2 = VF.run(studies, values, tmp / "out2")
assert (out / "report_numbers.json").read_text() == (out2 / "report_numbers.json").read_text()
assert (out / "report.md").read_text() == (out2 / "report.md").read_text()
print("VALUE FACTS TEST PASSED")
