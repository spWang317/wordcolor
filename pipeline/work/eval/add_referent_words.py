"""Adds the server's referent-mode outputs for new referent words (work/refall355/out/result.tgz, unpacked) to the
dictionary run's raw outputs, without touching what is there:
  GenColor  <result>/gc*/gencolor/??/<word>.npz → image/gencolor/??/<word>.npz (a file already there stops the script)
  Paik      <result>/paik/<family>/paik/{paik,paik_logprobs}.parquet rows appended to llm/out_<family>/paik/ (the files
            before the addition are copied to <backup> first; the model and revision must be the dictionary run's)
A second run finds everything added and changes nothing. Prints counts only.
    python3 add_referent_words.py <result folder> <words_new.txt> <backup folder>"""
import sys, json, shutil
from pathlib import Path
import pandas as pd
W = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(W / "llm")); import common as C
res, words, bak = Path(sys.argv[1]), Path(sys.argv[2]).read_text().split(), Path(sys.argv[3])
new = set(words); assert len(new) == len(words)
src = {f.stem: f for f in sorted(res.glob("gc*/gencolor/??/*.npz"))}
assert set(src) == new, f"GenColor files: {len(set(src) & new)} of {len(new)} words (missing e.g. {sorted(new - set(src))[:5]})"
added = 0
for w, f in src.items():
    dst = W / "image/gencolor" / f.parent.name / f.name
    if dst.exists():
        assert dst.read_bytes() == f.read_bytes(), f"{dst} exists with other content"; continue
    dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst); added += 1
print(f"GenColor: {added} files added, {len(src) - added} already there; image/gencolor now holds {len(list((W / 'image/gencolor').glob('??/*.npz'))):,} words")
for fam in ["qwen", "olmo", "llama"]:
    d = W / f"llm/out_{fam}/paik"; s = res / "paik" / fam / "paik"
    assert json.loads((d / "meta.json").read_text())["revision"] == json.loads((s / "meta.json").read_text())["revision"], f"{fam}: another model revision"
    assert json.loads((d / "meta.json").read_text())["templates"] == json.loads((s / "meta.json").read_text())["templates"], f"{fam}: other templates"
    for name in ["paik.parquet", "paik_logprobs.parquet"]:
        old = pd.read_parquet(d / name); add = pd.read_parquet(s / name)
        assert set(add["item"]) == new and list(add.columns) == list(old.columns), (fam, name)
        if new <= set(old["item"]):
            assert old.set_index("item").loc[add["item"]].reset_index().equals(add.reset_index(drop=True)), (fam, name, "rows differ"); continue
        assert not (new & set(old["item"])), (fam, name)
        (bak / fam).mkdir(parents=True, exist_ok=True)
        if not (bak / fam / name).exists(): shutil.copy2(d / name, bak / fam / name)
        C.parquet_atomic(pd.concat([old, add], ignore_index=True), d / name)
    n = len(pd.read_parquet(d / "paik.parquet")); C.mark_done(d / "paik.parquet", dict(words=n)); print(f"Paik {fam}: {n:,} words")
