"""Raw LLM outputs → per-model 11-colour tables q in merge.py's input layout.
  Zhang:     each valid RGB answer → frozen LUT shares; the word's q = mean over its valid answers (0 valid → no value).
  Mukherjee: patch rule over the valid patches: Σ clip(score, 0) × LUT shares of the patch, then sum 1; 0 valid patches
             → no value; valid patches all scoring 0 → "no signal" (a row of zeros, r~ = 0 in merge.py).
  Paik:      the shares as they are.
Only finished units (with their .done marker) are read; a missing unit stops the conversion.
Also writes counts.parquet per run: every item that was asked (from the raw files), with valid / invalid answers or
patches — items with zero valid answers included.
D4: with --zhang-senses / --mukherjee-senses and --chosen sense_choices.csv, the chosen
"word|synset" rows are appended to the SAME per-model file as the dictionary rows, so that merge.py gives them the same
baseline B · m0 as the dictionary (a separate file would be a unit without baseline words, i.e. no value). Write this
to a D4-only folder (--out), never to the main studies folder.
D4 uses every NRC word whose coloured senses differ, computed in two passes (test, then fit, the same code
and settings): --zhang-senses / --mukherjee-senses / --chosen take one or more folders / files (e.g. the test and the fit
pass), which are concatenated; the passes have disjoint words, so an id may not appear twice.
A choice "name" (the name option) has no sense value: no sense row is appended, the word keeps its
dictionary row (the module shows it with a "name" flag), and the number of such choices is printed.
Usage: python3 to_q.py --zhang <dir> --mukherjee <dir> --paik <dir> --tag <qwen|olmo|llama> --out <studies folder>
       python3 to_q.py --zhang <dir> --mukherjee <dir> --zhang-senses <dir> [<dir> …] --mukherjee-senses <dir> [<dir> …]
                       --chosen <csv> [<csv> …] --tag <t> --out <D4 folder>"""
import argparse, gzip, json
from pathlib import Path
import numpy as np, pandas as pd
import common as C
from sense_select import NAME_CHOICE

def finished(d, pattern):
    files = sorted(Path(d).glob(pattern))
    missing = [f.name for f in files if not C.done(f)]
    if not files or missing: raise SystemExit(f"{d}: unfinished units {missing[:5]} (or none) — finish the run first")
    return files

def asked_items(d, pattern):
    items = set()
    for f in sorted(Path(d).glob(pattern)):
        with gzip.open(f, "rt") as g:
            for line in g:
                r = json.loads(line); items.update(r["items"] if "items" in r else [r["item"]])
    return items

def zhang_q(d):
    files = finished(d, "rep_*.parquet")
    A = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    S = pd.DataFrame(C.lut(A[["r", "g", "b"]].to_numpy()), columns=C.C11); S["item"] = A["item"].to_numpy()
    q = S.groupby("item")[C.C11].mean()
    reps = len(files); asked = sorted(asked_items(d, "rep_*.raw.jsonl.gz"))
    n = A.groupby("item").size().reindex(asked, fill_value=0)
    counts = pd.DataFrame({"n_valid": n, "n_invalid": reps - n}, index=pd.Index(asked, name="word"))
    return q.reset_index().rename(columns={"item": "word"}), counts

def mukherjee_q(d):
    M = pd.concat([pd.read_parquet(p) for p in finished(d, "part_*.parquet")], ignore_index=True)
    _, rgb = C.uw71(); PL = C.lut(rgb)                                              # 71 × 11
    S = M[[f"s{k:02d}" for k in range(71)]].to_numpy(float); ok = np.isfinite(S)
    q = C.patch_rule(np.where(ok, S, 0.0), PL)                                     # shared rule; all valid scores 0 → zeros (no signal)
    q[ok.sum(1) == 0] = np.nan                                                      # no valid patch → no value
    out = pd.DataFrame(q, columns=C.C11); out.insert(0, "word", M["item"].to_numpy())
    return out, pd.DataFrame({"n_valid_patches": ok.sum(1), "n_invalid_patches": 71 - ok.sum(1)}, index=pd.Index(M["item"].to_numpy(), name="word"))

def paik_q(d):
    finished(d, "paik.parquet")
    P = pd.read_parquet(Path(d) / "paik.parquet"); return P.rename(columns={"item": "word"})[["word"] + C.C11]

def write(o, mode, study, tag, q):
    (o / mode).mkdir(parents=True, exist_ok=True)
    q = q.dropna(subset=C.C11)                                                      # no value = absent row
    C.parquet_atomic(q.reset_index(drop=True), o / mode / f"llm__{study}__{tag}.parquet")
    print(f"{study} {tag}: {len(q):,} rows with a value → {o / mode}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zhang"); ap.add_argument("--mukherjee"); ap.add_argument("--paik"); ap.add_argument("--tag", required=True)
    ap.add_argument("--zhang-senses", nargs="+"); ap.add_argument("--mukherjee-senses", nargs="+"); ap.add_argument("--chosen", nargs="+")
    ap.add_argument("--out", required=True); a = ap.parse_args()
    o = Path(a.out); senses = bool(a.zhang_senses or a.mukherjee_senses)
    if senses and not a.chosen: raise SystemExit("--chosen sense_choices.csv is needed with the sense runs")
    chosen = set()
    if a.chosen:
        ch = pd.concat([pd.read_csv(f, keep_default_na=False) for f in a.chosen], ignore_index=True)
        assert not ch.duplicated(["word", "clue"]).any(), "the --chosen files overlap (the same word and clue twice)"
        chosen = {f"{w}|{s}" for w, s in zip(ch.word, ch.chosen) if s and s != NAME_CHOICE}
        n_name = int((ch.chosen == NAME_CHOICE).sum())
        print(f"choices {len(ch):,}: a WordNet sense {int(((ch.chosen != '') & (ch.chosen != NAME_CHOICE)).sum()):,}, "
              f"name option (no sense value) {n_name:,}, no WordNet senses {int((ch.chosen == '').sum()):,}")
    for study, d, dsen, f, mode in [("zhang", a.zhang, a.zhang_senses, zhang_q, "assoc"),
                                    ("mukherjee", a.mukherjee, a.mukherjee_senses, mukherjee_q, "assoc"),
                                    ("paik", a.paik, None, paik_q, "ref")]:
        if not d: continue
        res = f(d); q, cnt = res if isinstance(res, tuple) else (res, None)
        if cnt is not None and not senses: C.parquet_atomic(cnt.reset_index(), Path(d) / "counts.parquet")
        if dsen:                                                                    # D4: chosen sense rows in the same file
            parts = []
            for d1 in dsen:
                qs1, cs1 = f(d1); C.parquet_atomic(cs1.reset_index(), Path(d1) / "counts.parquet"); parts.append(qs1)
            qs = pd.concat(parts, ignore_index=True)
            assert not qs.word.duplicated().any(), "the sense folders overlap (the same word|synset twice)"
            qs = qs[qs.word.isin(chosen)]
            q = pd.concat([q, qs], ignore_index=True)
            print(f"{study} {a.tag}: + {len(qs):,} chosen sense rows (of {len(chosen):,} chosen; without a value: {len(chosen) - len(qs):,})")
        write(o, mode, study, a.tag, q)
