"""Check on fake inputs (no real data): referent-mode reference sets are scored on the words inside the referent gate,
and the gate-alternative row of the published gate repeats the main agreement row of the same set.
    python3 test_gates.py <scratch folder>"""
import sys, json, subprocess, shutil
from pathlib import Path
import pandas as pd
HERE = Path(__file__).parent; tmp = Path(sys.argv[1])
if tmp.exists(): shutil.rmtree(tmp)
for cmd in [[str(HERE / "fake_inputs.py"), str(tmp)], [str(HERE / "score.py"), str(tmp), "--out", str(tmp / "out"), "--boot", "20"]]:
    r = subprocess.run([sys.executable] + cmd, capture_output=True, text=True)
    if r.returncode != 0: print(r.stderr[-3000:]); sys.exit(f"{Path(cmd[0]).name} failed")
N = json.loads((tmp / "out/report_numbers.json").read_text())
b1 = pd.DataFrame(next(v for k, v in N.items() if k.startswith("B1 agreement"))); g = pd.DataFrame(next(v for k, v in N.items() if k.startswith("E1 referent-gate")))
d1 = pd.DataFrame(next(v for k, v in N.items() if k.startswith("D1"))); d2 = pd.DataFrame(next(v for k, v in N.items() if k.startswith("D2")))
gate = set((tmp / "gates/gate_words.txt").read_text().split()); n = 0
for p in sorted(tmp.glob("ref_*_*.parquet")):
    kind, name = p.stem.split("_", 2)[1:]; R = pd.read_parquet(p)
    if kind not in ("dist", "top") or R["mode"].iloc[0] != "ref": continue
    m = b1[(b1.ref == name) & (b1.value == "merged")].iloc[0]; e = g[(g.ref == name) & (g.gate == "gate_words")].iloc[0]
    inside = int(R.word.isin(gate).sum())
    assert e.ref_in_gate == inside and m["of"] == len(R), (name, e.ref_in_gate, inside)
    assert m.n == e.ref_scored <= inside and abs(m.top - e.top) < 1e-12, (name, m.n, e.ref_scored)
    if kind == "dist": assert abs(m.jsd - e.jsd) < 1e-12, name
    wider = g[(g.ref == name) & (g.gate == "gate_alt_th33")].iloc[0]; assert wider.ref_scored >= e.ref_scored, name
    n += 1
assert n >= 7, n
for name in ["memcol", "nadler", "goodhew", "usf", "ccb", "imagenetvc", "featnorms_mcrae"]: assert name in set(d1.ref), name
for name in ["usf", "binder", "featnorms_mcrae", "nadler", "goodhew", "ccb"]: assert name in set(d2.ref), name
assert not b1.value.astype(str).str.startswith("human half").groupby(b1.ref).any().reindex(["ccb", "goodhew"]).any()   # no respondent rows → no human scale
assert b1.value.astype(str).str.startswith("human half").groupby(b1.ref).any()["nadler"]
print(f"ok: {n} referent-mode sets scored inside the gate; gate rows repeat the main rows; U and S checks include the new sets")
