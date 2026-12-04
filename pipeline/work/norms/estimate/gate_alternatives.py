"""Alternatives of the referent gate for the sensitivity analysis (Table 4, referent-gate row). Each alternative is the
published gate with one part changed, written as gate_alt_<name>.txt beside gate_words.txt:
  th33, th40   the visual-score threshold at 3.3 or 4.0 instead of 3.5
  nophys       the physical-entity condition ③ dropped: visual ≥ 3.5 and noun (noun from the labels; a word whose noun
               status is unknown passes when its joint estimate P(①∧③) passes, the only estimate that covers it)
  estimates    the estimator in place of the labels for every dictionary word: the joint route's out-of-sample (5-fold)
               prediction for words that were in its training set, its plain prediction for the rest (never trained on,
               so already out of sample); visual ≥ its cut-off and P(①∧③) ≥ its cut-off
Prints counts only. Usage: python3 gate_alternatives.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from labels_io import E, read_labels, gate, true, known

d = read_labels(); est = pd.read_csv(E / "estimates_all.csv", keep_default_na=False, na_values=[""])
oos = pd.read_csv(E / "estimates_out_of_sample.csv", keep_default_na=False, na_values=[""]).set_index("word").reindex(d.word)
meta = json.loads((E / "estimator_meta.json").read_text())
base = gate(d, est, meta).set_index("word").gate
published = set((E / "gate_words.txt").read_text().split()); assert published == set(base.index[base]), "gate_words.txt differs from the gate rule"
V = d["Visual.mean"].to_numpy(); TH = 3.5
e = est.set_index("word").reindex(d.word); pj = e["pj_est"].to_numpy(float); cut_pj = meta["routes"]["pj"]["cut_p"]

alts = {}
joint = gate(d.assign(**{"Visual.mean": 5.0}), est, meta).set_index("word").gate.to_numpy()   # ①∧③ alone (labels or estimate)
for th in (3.3, 4.0): alts[f"th{int(th * 10)}"] = (V >= th) & joint
noun = true(d.noun) | (~known(d.noun) & (pj >= cut_pj))
alts["nophys"] = (V >= TH) & noun
vj = oos["vj_oos"].to_numpy(float); pj_o = oos["pj_oos"].to_numpy(float)                 # out-of-sample where trained on,
vj = np.where(np.isfinite(vj), vj, e["vj_est"].to_numpy(float)); pj_o = np.where(np.isfinite(pj_o), pj_o, pj)   # else the plain estimate
alts["estimates"] = (vj >= meta["routes"]["pj"]["cut_v"]) & (pj_o >= cut_pj)
for name, m in alts.items():
    words = sorted(d.word[m]); (E / f"gate_alt_{name}.txt").write_text("\n".join(words) + "\n")
    print(f"gate_alt_{name}: {len(words):,} words (published gate {int(base.sum()):,}; overlap {len(set(words) & published):,})")
