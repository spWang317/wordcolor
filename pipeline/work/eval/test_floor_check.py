"""Synthetic check of floor_check.py (no real values are read): builds fake inputs with fake_inputs.py, adds fake
word norms, scores them with score.py, then runs floor_check.py against that report and checks that
  - the word-independent distribution of each mode sums to 1 and is the mean of that mode's dictionary values;
  - every scored word receives the same distribution (the per-word JSD of the floor equals JSD(floor, reference));
  - the dictionary's own scores match the merged rows of the score.py report (the built-in check passes), and a
    report with a changed merged value makes the script stop;
  - the bins cover the same words as the whole-set rows and match the score.py B2 bins (keys and word counts);
  - each difference has the stated direction (word-independent − dictionary);
  - two runs give identical numbers.
Run: python3 test_floor_check.py [<scratch dir>]  → FLOOR CHECK TEST PASSED"""
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import score as S, floor_check as FC
C11 = S.C11

tmp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/floor_check_test")
if tmp.exists(): shutil.rmtree(tmp)
inp, rep, out = tmp / "in", tmp / "report", tmp / "floor"
r = subprocess.run([sys.executable, str(HERE / "fake_inputs.py"), str(inp)], capture_output=True, text=True); assert r.returncode == 0, r.stderr
V = pd.read_parquet(inp / "values_main_assoc.parquet")
rng = np.random.default_rng(3)
pd.DataFrame({"word": V.word, "concreteness": rng.uniform(1, 5, len(V)), "zipf": rng.uniform(1, 7, len(V))}).to_parquet(inp / "norms.parquet")
r = subprocess.run([sys.executable, str(HERE / "score.py"), str(inp), "--out", str(rep), "--boot", "20"], capture_output=True, text=True); assert r.returncode == 0, r.stderr

FC.run(inp, out, rep / "report_numbers.json", 50)
J = json.loads((out / "report_numbers.json").read_text()); parts = list(J)

# 1. floor = mean of the dictionary values, sum 1
D = S.load(inp)
for row in J[parts[0]]:
    f = np.array([row[c] for c in C11]); assert abs(f.sum() - 1) < 1e-3, row
    Vm = D["values"]["main"][row["mode"]]; ref = Vm[S.mcols("m_")].dropna().mean(axis=0).to_numpy(); ref = ref / ref.sum()
    assert np.allclose(f, ref, atol=1e-4) and row["words_in_table"] == len(Vm[S.mcols("m_")].dropna())

# 2. the same distribution for every word
floors, sets = FC.scored_sets(D)
for name, s in sets.items():
    if s["kind"] != "dist": continue
    R = D["dist"][name].set_index("word").loc[s["words"], C11].to_numpy(float)
    F = np.repeat(floors[s["mode"]][0][None], len(R), 0)
    assert np.allclose(s["jsd_floor"], S.jsd(F, R)), name
    assert np.allclose(F, F[0]), name

# 3. merged check passes on the matching report, stops on a changed one
rows = {r_["ref"]: r_ for r_ in J[parts[1]]}
assert set(rows) == set(sets) and all(rows[n]["n"] == len(s["words"]) for n, s in sets.items())
R = json.loads((rep / "report_numbers.json").read_text()); k = [h for h in R if h.startswith("B1")][0]
for x in R[k]:
    if x["value"] == "merged": x["top"] = float(x["top"]) + 0.01; break
bad = tmp / "bad.json"; bad.write_text(json.dumps(R))
try:
    FC.run(inp, tmp / "floor_bad", bad, 10); raise AssertionError("changed report was not caught")
except SystemExit as e:
    assert "merged check failed" in str(e)

# 4. bins: each tertile set of a variable covers the words that have norms
for name, s in sets.items():
    b = [x for x in J[parts[2]] if x["ref"] == name and x["by"] == "conc_bin"]
    assert sum(x["n"] for x in b) == rows[name]["n"], name                     # fake norms cover every word
assert all(np.isfinite(x["entropy_dictionary"]) for x in J[parts[3]])
# 5. sign: d = word-independent − dictionary, equal to the difference of the two means
for r_ in J[parts[1]] + J[parts[2]]:
    assert abs(r_["d_top"] - (r_["top_floor"] - r_["top_dict"])) < 1e-9, r_
    if np.isfinite(r_.get("d_jsd", np.nan)): assert abs(r_["d_jsd"] - (r_["jsd_floor"] - r_["jsd_dict"])) < 1e-9, r_

# 6. bins: same keys and word counts as the score.py B2 bins
B2 = [x for x in R[[h for h in R if h.startswith("B2 bins")][0]]]
key = lambda x: (x["ref"], x["by"], str(x["bin"]), int(x["n"]))
assert sorted(map(key, B2)) == sorted(map(key, J[parts[2]])), "bins differ from score.py B2"

# 7. two runs give the same numbers
FC.run(inp, tmp / "floor2", rep / "report_numbers.json", 50)
assert (out / "report_numbers.json").read_text() == (tmp / "floor2" / "report_numbers.json").read_text(), "runs differ"
print("FLOOR CHECK TEST PASSED")
