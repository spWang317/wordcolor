"""Assemble the score.py input folder (FINAL_SCORING.md step 5):
  --ref-inputs  build_inputs.py output (--all for the scoring run): ref_*, stroop, norms, colour_words, input_log, name_links
  --merged-main the MAIN merge folder (merge.py on the main studies folder): every values_*.parquet
  --senses      the folder build_senses.py wrote: senses.parquet (+ senses_log.json)
Never the D4 merge's values: its values_main_assoc.parquet has the same name and would replace the dictionary — refused
(a values file with "word|synset" rows stops the script), as are values files inside --ref-inputs.
--allow-pilot permits a pilot-mode build_inputs folder (code checks only). Usage:
  python3 assemble_score_inputs.py --ref-inputs inputs_all --merged-main <merged_main> --senses <senses dir> --out <score input>"""
import argparse, json, shutil
from pathlib import Path
import pandas as pd

def assemble(ref_inputs, merged_main, senses, out, allow_pilot=False):
    R, M, S, O = map(Path, (ref_inputs, merged_main, senses, out))
    if O.exists() and any(O.iterdir()): raise SystemExit(f"{O} is not empty")
    assert not list(R.glob("values_*.parquet")), f"{R} holds values files — values come only from the main merge"
    mode = json.loads((R / "input_log.json").read_text()).get("mode")
    assert mode == "all" or allow_pilot, f"{R} was built in mode {mode!r}; the scoring run needs build_inputs.py --all"
    vals = sorted(M.glob("values_*.parquet")); assert vals, f"{M} has no values files"
    for v in vals:
        w = pd.read_parquet(v, columns=["word"]).word
        assert not w.str.contains("|", regex=False).any(), f"{v.name} has sense rows — that is the D4 merge, not the main merge"
    assert (S / "senses.parquet").exists(), f"{S} has no senses.parquet"
    ra = M / "refall_main.parquet"                                                   # every computed referent word (gate alternatives)
    if not ra.exists(): raise SystemExit(f"{ra} missing — the main merge writes it")
    G = Path(__file__).resolve().parents[1] / "norms/estimate"
    gates = [G / "gate_words.txt"] + sorted(G.glob("gate_alt_*.txt"))
    if len(gates) < 5: raise SystemExit("gate files missing — run norms/estimate/gate_alternatives.py first")
    vr = [f for f in vals if f.name == "values_main_ref.parquet"]
    if vr:
        extra = set(pd.read_parquet(vr[0]).word) - set((G / "gate_words.txt").read_text().split())
        if extra: raise SystemExit(f"values_main_ref has {len(extra)} words outside gate_words.txt — merge used another gate")
    O.mkdir(parents=True, exist_ok=True); copied = []                               # every refusal above happens before a file is copied
    for f in sorted(R.iterdir()):
        if f.is_file(): shutil.copy2(f, O / f.name); copied.append(f.name)
    for f in vals: shutil.copy2(f, O / f.name); copied.append(f.name)
    shutil.copy2(ra, O / ra.name); copied.append(ra.name)
    (O / "gates").mkdir(exist_ok=True)
    for f in gates: shutil.copy2(f, O / "gates" / f.name); copied.append(f"gates/{f.name}")
    for n in ["senses.parquet", "senses_log.json"]:
        if (S / n).exists(): shutil.copy2(S / n, O / n); copied.append(n)
    return copied

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ["--ref-inputs", "--merged-main", "--senses", "--out"]: ap.add_argument(k, required=True)
    ap.add_argument("--allow-pilot", action="store_true"); a = ap.parse_args()
    c = assemble(a.ref_inputs, a.merged_main, a.senses, a.out, a.allow_pilot); print(f"{len(c)} files → {a.out}")
