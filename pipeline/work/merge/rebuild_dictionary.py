"""Rebuild the dictionary from the per-method values and check it against the released files.

    python rebuild_dictionary.py --studies <folder with assoc/ and ref/> --released <folder with values_assoc.parquet, values_ref.parquet>

Runs the merging code (merge.py, unchanged) on the per-method distributions, then compares every column the rebuilt
table shares with the released table — the 11 colour shares, S, U, the number of groups, the group values and the group
Z — word by word. The check passes only if they are identical (missing values in the same places, numbers equal to the
last bit after the float32/float64 storage of each file is taken into account). Takes a few minutes on a laptop; needs
numpy, pandas and pyarrow."""
import argparse, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent

def compare(new, old, mode):
    new = new.set_index("word"); old = old.set_index("word")
    if list(new.index) != list(old.index): return [f"{mode}: the words or their order differ ({len(new)} rebuilt, {len(old)} released)"]
    bad = []; cols = [c for c in old.columns if c in new.columns]
    for c in cols:
        a, b = new[c].to_numpy(), old[c].to_numpy()
        if a.dtype.kind in "fiu" and b.dtype.kind in "fiu":
            a = a.astype(float); b = b.astype(float)
            same = np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)].astype(old[c].dtype), b[~np.isnan(b)].astype(old[c].dtype))
            if not same: bad.append(f"{mode}: column {c} differs (largest difference {np.nanmax(np.abs(a - b)):.3g})")
        elif not (pd.Series(a).fillna("").astype(str).to_numpy() == pd.Series(b).fillna("").astype(str).to_numpy()).all(): bad.append(f"{mode}: column {c} differs")
    print(f"{mode}: {len(new):,} words, {len(cols)} columns compared" + ("" if bad else " — identical"))
    return bad

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--studies", required=True, help="per-method values: <folder>/assoc/*.parquet and <folder>/ref/*.parquet")
    ap.add_argument("--released", required=True, help="the released dictionary files (values_assoc.parquet, values_ref.parquet)")
    ap.add_argument("--keep", help="keep the rebuilt tables in this folder")
    a = ap.parse_args(); bad = []
    with tempfile.TemporaryDirectory() as t:
        out = Path(a.keep) if a.keep else Path(t)
        subprocess.run([sys.executable, str(HERE / "merge.py"), a.studies, str(out), "--variants", "main"], check=True)
        for mode in ("assoc", "ref"):
            bad += compare(pd.read_parquet(out / f"values_main_{mode}.parquet"), pd.read_parquet(Path(a.released) / f"values_{mode}.parquet"), mode)
    for b in bad: print("DIFFERENT —", b)
    print("PASS: the rebuilt dictionary is the released dictionary." if not bad else "FAIL")
    sys.exit(1 if bad else 0)

if __name__ == "__main__": main()
