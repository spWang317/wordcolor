"""Assemble the D4 studies folder (FINAL_SCORING.md step 2).
The sense rows ("word|synset") must sit in the SAME per-unit file as that unit's dictionary rows, so merge.py gives them
the dictionary's B · m0 (llm/to_q.py docstring). This script builds <out>/assoc/ from:
  --main-studies  the main studies folder: its assoc img__* and txt__* tables are copied unchanged (dictionary rows);
  --llm-d4        the folder llm/to_q.py wrote with --zhang-senses / --mukherjee-senses / --chosen (one run per tag):
                  assoc/llm__<study>__<tag>.parquet = dictionary rows + chosen sense rows;
  --img-senses    optional, when image sense values exist: a folder of assoc/img__<study>.parquet holding only sense
                  rows (word = "word|synset", 11 shares; NaN = no value, zeros = no signal — the image to_q rules); they are
                  appended to the copied main table of the same name (the same rule as llm/to_q.py).
Checks (all fail with the file name):
  - every main assoc llm unit has a D4 file and vice versa; the dictionary rows of each D4 llm file equal the main file
    exactly (same words, same values);
  - the model tags of a study have the same number of sense rows (otherwise a sense value would average fewer
    models than its word value) — tags listed in --tags (default qwen,olmo,llama);
  - image sense files: only "|" ids, a main table of the same name exists, no id twice.
Never writes into the main studies folder. Usage:
  python3 assemble_d4.py --main-studies ../studies --llm-d4 ../studies_d4_llm --out ../studies_d4 [--img-senses <dir>] [--tags qwen,olmo,llama]"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd

C11 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
is_sense = lambda s: s.str.contains("|", regex=False)

def assemble(main_studies, llm_d4, out, img_senses=None, tags=("qwen", "olmo", "llama")):
    ms, ld, o = Path(main_studies) / "assoc", Path(llm_d4) / "assoc", Path(out) / "assoc"
    assert o.resolve() != ms.resolve(), "the D4 folder must not be the main studies folder"
    if o.exists() and any(o.iterdir()): raise SystemExit(f"{o} is not empty")
    o.mkdir(parents=True, exist_ok=True); log = dict(copied=[], llm=[], img_senses={}, sense_rows={})
    for f in sorted(ms.glob("*.parquet")):                                        # img / txt: dictionary rows unchanged
        if f.name.startswith(("img__", "txt__")): shutil.copy2(f, o / f.name); log["copied"].append(f.name)
    main_llm = {f.name for f in ms.glob("llm__*.parquet")}; d4_llm = {f.name for f in ld.glob("llm__*.parquet")}
    assert main_llm == d4_llm, f"LLM units differ: only main {sorted(main_llm - d4_llm)}, only D4 {sorted(d4_llm - main_llm)}"
    for name in sorted(d4_llm):
        q = pd.read_parquet(ld / name); m = pd.read_parquet(ms / name)
        d = q[~is_sense(q.word)].set_index("word").sort_index(); mm = m.set_index("word").sort_index()
        assert d.index.equals(mm.index), f"{name}: dictionary words differ from the main file"
        assert np.array_equal(d[C11].to_numpy(float), mm[C11].to_numpy(float), equal_nan=True), f"{name}: dictionary values differ from the main file"
        assert not q.word.duplicated().any(), f"{name}: an id twice"
        shutil.copy2(ld / name, o / name); log["llm"].append(name); log["sense_rows"][name] = int(is_sense(q.word).sum())
    by_study = {}
    for name, n in log["sense_rows"].items():
        _, study, tag = Path(name).stem.split("__"); by_study.setdefault(study, {})[tag] = n
    for study, per in by_study.items():
        assert set(per) == set(tags), f"llm {study}: tags {sorted(per)} ≠ {sorted(tags)}"
        assert len(set(per.values())) == 1, f"llm {study}: sense rows differ between model tags {per}"
    if img_senses:
        for f in sorted((Path(img_senses) / "assoc").glob("img__*.parquet")):
            s = pd.read_parquet(f)[["word"] + C11]
            assert is_sense(s.word).all(), f"{f.name}: image sense files hold sense rows only"
            assert (o / f.name).exists(), f"{f.name}: no main image table of that name to append to"
            base = pd.read_parquet(o / f.name)
            assert not is_sense(base.word).any(), f"{f.name}: the main table already has sense rows"
            both = pd.concat([base, s], ignore_index=True); assert not both.word.duplicated().any(), f"{f.name}: an id twice"
            both.to_parquet(o / f.name); log["img_senses"][f.name] = len(s)
    (Path(out) / "assemble_d4_log.json").write_text(json.dumps(log, indent=1))            # outside the mode folder
    return log

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-studies", required=True); ap.add_argument("--llm-d4", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--img-senses"); ap.add_argument("--tags", default="qwen,olmo,llama"); a = ap.parse_args()
    print(json.dumps(assemble(a.main_studies, a.llm_d4, a.out, a.img_senses, tuple(a.tags.split(","))), indent=1))
