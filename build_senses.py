"""Sense values computed when the dictionary was built → <data>/senses_assoc.parquet (association mode).
One row per "word|synset": for each method that was run for the sense, its r~ (baseline removed, on the method's scale;
NaN = the method has no value for the sense), and `img_run` (the image methods were run for this sense).
  language-model methods: every WordNet candidate sense of the words of the sense-selection check (llm/out_*/zhang_senses*, mukherjee_senses*)
  image methods:          the senses chosen in that check (studies_d4_img)
The same steps as a word computed by wordcolor.extra: the pipeline's to_q functions, then B · m0 of each unit.

    <python with the pipeline's packages> build_senses.py            (from work/module)"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; W = HERE.parent; sys.path.insert(0, str(HERE))
from wordcolor import extra as X, data as D
from wordcolor.core import COLOURS as C
os.chdir(W / "llm"); sys.path.insert(0, str(W / "llm"))
import to_q as T

def main():
    res = {}
    for fam in X.LLM_FAMILIES:
        res[fam] = {}
        for study, f in (("zhang", T.zhang_q), ("mukherjee", T.mukherjee_q)):
            q = pd.concat([f(W / "llm" / f"out_{fam}" / f"{study}_senses{p}")[0] for p in ("", "_fit")], ignore_index=True)
            assert not q.word.duplicated().any(); q = q.set_index("word")[C]
            res[fam][study] = {w: (None if not np.isfinite(v).all() else v) for w, v in zip(q.index, q.to_numpy(float))}
    ids = sorted(set().union(*[set(pd.read_csv(W / "llm" / n, dtype=str, keep_default_na=False).id) for n in ("sense_all_items.csv", "sense_all_items_fit.csv")]))
    for fam in res:
        for s in res[fam]: res[fam][s] = {i: res[fam][s].get(i) for i in ids}
    llm = X.llm_studies(res, ids); cols = {}
    for s in X.LLM_STUDIES:
        A = np.array([np.full(11, np.nan) if llm[s][i] is None else llm[s][i] for i in ids]); cols.update({f"r_{s}_{c}": A[:, k] for k, c in enumerate(C)})
    out = pd.DataFrame(cols, index=pd.Index(ids, name="id")); out["img_run"] = False
    for f in sorted((W / "studies_d4_img" / "assoc").glob("img__*.parquet")):
        s = f.stem.split("__")[1]; q = pd.read_parquet(f); q = q[q.word.str.contains("|", regex=False)].set_index("word")
        new = [i for i in q.index if i not in out.index]; assert not new, f"{s}: senses without language-model rows, e.g. {new[:3]}"
        full = pd.read_csv(W / "image" / "sense_img" / "sense_ids.csv", keep_default_na=False).id          # the senses the image methods were run for
        out.loc[full, "img_run"] = True
        u = D.meta()["modes"]["assoc"]["units"][f"img__{s}"]; R = np.clip(q[C].to_numpy(float) - np.asarray(u["B"]), 0, None) / u["m0"]
        for k, c in enumerate(C): out[f"r_{s}_{c}"] = pd.Series(R[:, k], index=q.index).reindex(out.index)
    out = out.reset_index(); out.insert(1, "word", out.id.str.split("|").str[0]); out.insert(2, "synset", out.id.str.split("|").str[1])
    out.to_parquet(D.data_dir() / "senses_assoc.parquet", index=False)
    import hashlib; mf = D.data_dir() / "MANIFEST.sha256"; h = hashlib.sha256((D.data_dir() / "senses_assoc.parquet").read_bytes()).hexdigest()
    mf.write_text("".join(l + "\n" for l in mf.read_text().splitlines() if not l.endswith("  senses_assoc.parquet")) + f"{h}  senses_assoc.parquet\n")
    print(f"{len(out):,} senses of {out.word.nunique():,} words; image methods run for {int(out.img_run.sum()):,}; "
          f"with a language-model value {int(out[[f'r_zhang_{c}' for c in C]].notna().all(1).sum()):,}")

if __name__ == "__main__": main()
