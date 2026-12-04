"""Synthetic checks of merge.py and score.py edge cases (no real values are read):
 1. merge.py, "value, no signal": a word whose participating groups are all-zero rows has no
    distribution (m_* NaN), n_groups = groups with a value, an S, no U; a word with signal in only one of two groups has a
    distribution, n_groups 2 and no U; a word absent everywhere is not a row. merge_log unit names = file stems; a unit
    with fewer than 1,000 words with signal keeps all of them as its baseline and logs the bootstrap error.
 2. score.py D1: every word without U is dropped and counted (dropped_no_U), not only one-group words; with fewer than
    three words left the row stays (n, counts; estimate NaN).
 3. score.py C1: rows for "no value" and "value without signal".
Run: python3 test_prescoring.py [<scratch dir>]  → PRESCORING TEST PASSED"""
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; W = HERE.parent; sys.path.insert(0, str(HERE))
import score as SC
C11 = SC.C11
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/prescoring_test")
if out.exists(): shutil.rmtree(out)
(out / "st/assoc").mkdir(parents=True)
rng = np.random.default_rng(5)
order = (W.parent / "capture_pkg/words.txt").read_text().split()
base = order[:1100]; zero1, zero2, half = order[1100:1103]                  # special words after the baseline
def tab(ws, zero=()):
    P = rng.dirichlet(np.full(11, 0.5), len(ws)); P[[i for i, w in enumerate(ws) if w in zero]] = 0
    return pd.DataFrame(P, columns=C11).assign(word=ws)[["word"] + C11]
# txt: two studies; zero1 only here (all-zero) → n_groups 1; zero2 all-zero in both groups; half has signal only in txt
tab(base + [zero1, zero2, half], zero={zero1, zero2}).to_parquet(out / "st/assoc/txt__a.parquet")
tab(base[:30] + [zero2], zero={zero2}).to_parquet(out / "st/assoc/txt__sparse.parquet")   # 30 words with signal → B on 30
for tag in ["qwen", "olmo"]:                                                          # half: no signal in either LLM unit
    tab(base + [zero2, half], zero={zero2, half}).to_parquet(out / f"st/assoc/llm__z__{tag}.parquet")
r = subprocess.run([sys.executable, str(W / "merge/merge.py"), str(out / "st"), str(out / "m")], capture_output=True, text=True)
assert r.returncode == 0, r.stderr
V = pd.read_parquet(out / "m/values_main_assoc.parquet").set_index("word"); mc = [f"m_{c}" for c in C11]
assert V.loc[zero1, mc].isna().all() and V.loc[zero1, "n_groups"] == 1 and np.isfinite(V.loc[zero1, "S"]) and np.isnan(V.loc[zero1, "U"])
assert V.loc[zero2, mc].isna().all() and V.loc[zero2, "n_groups"] == 2 and np.isfinite(V.loc[zero2, "S"]) and np.isnan(V.loc[zero2, "U"])
assert V.loc[half, mc].notna().all() and V.loc[half, "n_groups"] == 2 and np.isnan(V.loc[half, "U"])
assert V.loc[base, "U"].notna().all() and np.allclose(V.loc[base, mc].sum(axis=1), 1)
assert V.loc[zero1, "S"] < V.loc[base, "S"].median()                                    # no signal = low S
L = json.loads((out / "m/merge_log.json").read_text())["main_assoc"]
assert set(L) == {"txt__a", "txt__sparse", "llm__z__qwen", "llm__z__olmo", "_S"}, list(L)
assert L["txt__sparse"]["n_base"] == 30 and L["txt__sparse"]["B_boot_se_max"] > 0 and L["txt__a"]["n_base"] == 1000

# D1: words without U (zero1: one group; half: two groups, one with signal) are dropped and counted
perword = {"keha": pd.DataFrame({"jsd": rng.random(len(V))}, index=V.index).assign(mode="assoc")}
D = {"values": {"main": {"assoc": V}}, "colour_words": set()}
d1 = SC.d1(D, perword, 30).iloc[0]
assert d1.dropped_no_U == 3 and d1.of_which_one_group == 1 and d1.n == len(V) - 3, d1        # zero1, zero2, half; one-group = zero1
# fewer than 3 words with U: the row stays with n and the counts, estimate NaN (A11 / C11)
Vs = V.loc[[zero1, zero2, half] + base[:2]]
d1s = SC.d1({"values": {"main": {"assoc": Vs}}, "colour_words": set()}, {"keha": perword["keha"].loc[Vs.index]}, 30).iloc[0]
assert d1s.n == 2 and d1s.dropped_no_U == 3 and d1s.of_which_one_group == 1 and np.isnan(d1s.partial_rho), d1s
# C1: no value / value without signal
c1 = SC.c1({"values": {"main": {"assoc": V}}, "norms": None, "input_log": {}}).set_index("value").words
assert c1["no value (no participating group)"] == 0
assert c1["value without signal (every participating group r~ = 0: S only, no distribution)"] == 2
print("PRESCORING TEST PASSED")
