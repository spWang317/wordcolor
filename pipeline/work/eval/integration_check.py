"""Integration check: real reference inputs (pilot mode) + random per-study tables for every dictionary word →
merge.py (baseline, m0, groups, U, S, alternatives) → score.py. Catches mismatches between build_inputs.py,
merge.py and score.py (column names, half labels, modes, word linking, the no-baseline path) before any real value
exists. The numbers in the report are meaningless (random values; the pilot run hides scores anyway).
Exit code is non-zero if any step fails. Output: <out>/report.md"""
import sys, shutil, subprocess
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; W = HERE.parent
inp = HERE / "inputs_pilot"; tmp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/wc_integration")
if tmp.exists(): shutil.rmtree(tmp)
shutil.copytree(inp, tmp)
C11 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
STUDIES = {"assoc": {"img": ["screenshot", "rathore", "ozbal_img", "lindner"], "txt": ["grefenstette", "setlur", "ozbal_mi", "ozbal_lsa", "mohammad"],
                     "llm": ["zhang__qwen", "zhang__olmo", "zhang__llama", "mukherjee__qwen", "mukherjee__olmo", "mukherjee__llama"]},
           "ref": {"img": ["screenshot", "gencolor"], "txt": ["grefenstette", "quasimodo", "vicomte"], "llm": ["paik__qwen", "paik__olmo", "paik__llama"]}}
words = pd.read_csv(W / "lexicon/lexicon_words.csv", keep_default_na=False).word
sys.path.insert(0, str(W / "norms/estimate")); from labels_io import read_labels, true
L = read_labels(); gate = sorted(L.word[true(L.joint) & (L["Visual.mean"] >= 3.5).to_numpy()])          # gate words known from data
(tmp / "gate_words_test.txt").write_text("\n".join(gate))
coda = pd.read_parquet(tmp / "ref_dist_coda.parquet").word                     # referent values also for every CoDa word
rng = np.random.default_rng(1); study = tmp / "studies"
for mode, groups in STUDIES.items():
    W_ = words.to_numpy() if mode == "assoc" else np.array(sorted(set(gate) | set(coda))); (study / mode).mkdir(parents=True)
    for g, ss in groups.items():
        for s in ss:
            P = rng.dirichlet(np.ones(11) * 0.5, len(W_)); P[rng.random(len(W_)) < 0.01] = 0          # "computed, no colour signal"
            df = pd.DataFrame(P, columns=C11); df.insert(0, "word", W_); df.loc[rng.random(len(W_)) < (0.3 if s in ("setlur", "mohammad", "quasimodo") else 0.05), C11] = np.nan
            df.to_parquet(study / mode / f"{g}__{s}.parquet")
r = subprocess.run([sys.executable, str(W / "merge/merge.py"), str(study), str(tmp), "--variants", "main,nobaseline,colourZ,studyweight",
                    "--gate", str(tmp / "gate_words_test.txt")], capture_output=True, text=True)
if r.returncode != 0: print(r.stderr[-3000:]); sys.exit(f"merge.py failed (exit {r.returncode})")
r = subprocess.run([sys.executable, str(HERE / "score.py"), str(tmp), "--out", str(tmp / "out"), "--boot", "20"], capture_output=True, text=True)
print(r.stdout[-400:]); print("\n".join(l for l in r.stderr.splitlines() if "Warning" not in l and "warn" not in l)[-3000:])
if r.returncode != 0: sys.exit(f"score.py failed (exit {r.returncode})")
