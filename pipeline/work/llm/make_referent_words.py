"""referent_words.txt for Paik: the referent gate words (work/norms/estimate/gate_words.txt) ∪ every CoDa object
name of all three splits linked to the dictionary with the shared rule eval/rules.link(…, "coda") — the same reading
as build_inputs.py (CoDa words are computed in referent mode for E1 whatever the gate says, and not published).
Prints counts only. Usage: python3 make_referent_words.py [--out referent_words.txt]"""
import json, sys
from pathlib import Path
import pandas as pd
import common as C

sys.path.insert(0, str(C.W / "eval")); from rules import link
lex = set(C.lexicon())
gate = [w for w in (C.W / "norms/estimate/gate_words.txt").read_text().split("\n") if w]
names = {json.loads(l)["ngram"] for f in ["default_train", "default_validation", "default_test"] for l in open(C.W / f"ext/coda/{f}.jsonl")}
coda = {w for w in (link(n, "coda", lex) for n in sorted(names)) if w}
out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else C.HERE / "referent_words.txt"
words = sorted(set(gate) | coda)
C.write_atomic(out, "\n".join(words) + "\n")
print(f"gate words {len(gate):,} + CoDa linked {len(coda):,} (outside the gate {len(coda - set(gate)):,}) = {len(words):,} → {out}")
