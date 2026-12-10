"""referent_words.txt for the referent-mode methods: the referent gate words (work/norms/estimate/gate_words.txt) ∪
every word of a referent-mode reference set linked to the dictionary (CoDa and the others; read from
<inputs>/ref_mode_words.json, written by eval/build_inputs.py --all with the shared rule eval/rules.link). Words of
the reference sets outside the gate are computed in referent mode for the gate alternatives, and not published.
Prints counts only. Usage: python3 make_referent_words.py --inputs <score input folder> [--out referent_words.txt]"""
import json, sys
from pathlib import Path
import common as C

inp = Path(sys.argv[sys.argv.index("--inputs") + 1])
gate = [w for w in (C.W / "norms/estimate/gate_words.txt").read_text().split("\n") if w]
sets = json.loads((inp / "ref_mode_words.json").read_text()); lex = set(C.lexicon()); G = set(gate)
ref = set().union(*map(set, sets.values())); assert ref <= lex
out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else C.HERE / "referent_words.txt"
words = sorted(G | ref)
C.write_atomic(out, "\n".join(words) + "\n")
print(f"gate words {len(gate):,} + reference-set words outside the gate {len(ref - G):,} = {len(words):,} → {out}")
for k, v in sorted(sets.items()): print(f"  {k}: linked {len(v):,}, outside the gate {len(set(v) - G):,}")
