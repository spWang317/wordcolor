"""Smoke test of merge.py on synthetic study tables. Run: python3 test_merge.py [scratch dir]
1 baseline words: the first 1,000 words of the order that have a distribution; a unit with few signal words gets all of them
2 r~ = max(q − B, 0) / m0 with m0 the mean Σr over the same words; no-signal rows take r~ = 0, no-value rows stay NaN
3 referent mode: the published table holds gate words only; refall_main.parquet holds every computed word
4 merged shares sum to 1; n_groups counts groups with a value; S and U present; nobaseline variant has no S / U"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; W = HERE.parent; sys.path.insert(0, str(HERE)); import merge as M
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp()); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(3); C11 = M.C11
order = (W.parent / "capture_pkg/words.txt").read_text().split()[:3000]
def table(words, signal_share=1.0, seed=0):
    r = np.random.default_rng(seed); q = r.dirichlet(np.ones(11) * 0.4, len(words)); q[r.random(len(words)) > signal_share] = 0
    return pd.DataFrame(q, columns=C11).assign(word=words)[["word"] + C11]
for mode in ("assoc", "ref"): (OUT / "studies" / mode).mkdir(parents=True, exist_ok=True)
gate = order[::2][:1200]; (OUT / "gate.txt").write_text("\n".join(gate) + "\n")
table(order[:2500]).to_parquet(OUT / "studies/assoc/img__a.parquet")
table(order[:2500], 0.02, 1).to_parquet(OUT / "studies/assoc/txt__b.parquet")              # ~50 signal words only
table(order[:1800], seed=2).to_parquet(OUT / "studies/assoc/llm__c__m1.parquet"); table(order[300:2100], seed=3).to_parquet(OUT / "studies/assoc/llm__c__m2.parquet")
ref_words = sorted(set(gate) | set(order[1::2][:300]))                                        # gate words + 300 outside the gate
table(ref_words, seed=4).to_parquet(OUT / "studies/ref/img__a.parquet"); table(ref_words, seed=5).to_parquet(OUT / "studies/ref/txt__d.parquet")
r = subprocess.run([sys.executable, str(HERE / "merge.py"), str(OUT / "studies"), str(OUT / "merged"), "--variants", "main,nobaseline", "--gate", str(OUT / "gate.txt")], capture_output=True, text=True)
assert r.returncode == 0, r.stderr
log = json.loads((OUT / "merged/merge_log.json").read_text())
# 1
assert log["main_assoc"]["img__a"]["n_base"] == 1000 and log["main_assoc"]["txt__b"]["n_base"] < 100
qb = pd.read_parquet(OUT / "studies/assoc/txt__b.parquet").set_index("word"); nsig = int((qb.sum(1) > 0).sum()); assert log["main_assoc"]["txt__b"]["n_base"] == nsig
print("1 ok: baseline = words with a distribution;", nsig, "signal words for txt__b")
# 2
M.GATE = OUT / "gate.txt"; qa = pd.read_parquet(OUT / "studies/assoc/img__a.parquet").set_index("word")[C11].astype(float)
bw = M.baseline_words(qa, M.baseline_order("assoc", set(qa.index))); B = qa.loc[bw].to_numpy().mean(0); Q = qa.loc[bw].to_numpy()
m0 = (Q - B).clip(min=0).sum(1).mean(); rt, lg = M.unit_residual(qa, M.baseline_order("assoc", set(qa.index)), "main")
w0 = qa.index[0]; assert np.allclose(rt.loc[w0].to_numpy(), np.clip(qa.loc[w0].to_numpy() - B, 0, None) / m0) and abs(lg["m0"] - m0) < 1e-9
rb, _ = M.unit_residual(qb, M.baseline_order("assoc", set(qb.index)), "main"); z = qb.index[(qb.sum(1) == 0)][0]; assert (rb.loc[z] == 0).all()
print("2 ok: r~ formula; no-signal row = zeros")
# 3
Vr = pd.read_parquet(OUT / "merged/values_main_ref.parquet"); RA = pd.read_parquet(OUT / "merged/refall_main.parquet")
assert set(Vr.word) <= set(gate) and len(Vr) == len(set(ref_words) & set(gate)) and len(RA) == len(ref_words) and log["main_ref"]["n_outside_gate"] == 300
assert not (OUT / "merged/refall_nobaseline.parquet").exists()
print("3 ok: published referent table = gate words;", len(RA) - len(Vr), "words outside the gate kept in refall")
# 4
Va = pd.read_parquet(OUT / "merged/values_main_assoc.parquet").set_index("word"); m = Va[[f"m_{c}" for c in C11]]
has = m.notna().all(axis=1); assert np.allclose(m[has].sum(1), 1) and (Va.n_groups[has] >= 1).all() and Va.S[has].notna().all()
assert (Va.loc[order[:300], "n_groups"] == 3).all() and (Va.loc[order[2100:2500], "n_groups"] == 2).all()
Vn = pd.read_parquet(OUT / "merged/values_nobaseline_assoc.parquet"); assert Vn.S.isna().all() and Vn.U.isna().all()
print("4 ok: merged shares, n_groups, S / U, nobaseline variant"); print("all ok; scratch", OUT)
