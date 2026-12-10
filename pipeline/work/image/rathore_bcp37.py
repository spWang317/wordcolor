"""Rathore et al. 2020, Exp. 3 (six recycling concepts × the 37 BCP-37 colours) on this study's input, for the
reproduction check: the authors' fixed weights (rathore.WEIGHTS — the same as their Exp3_testConcepts notebook), the
colour coordinates and Parraga categories that notebook reads (TestScripts/Lab_test.csv — the gamut-adjusted BCP-37 —
and TestScripts/Category_test.csv), the same picture rule as the dictionary (imgcore.rathore_input) and the same
features (rathore.features with these targets). Per word: tile mean of â over tiles whose features are all finite,
not clipped (as reproduce.py scores the fruit experiment).
Output: <out> (.csv, or .parquet), word + a01..a37. Prints counts only.
Usage: python3 rathore_bcp37.py --roots <pictures root> [<root2>] --out rathore_bcp37.csv"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import imgcore as I, rathore as R

WORDS = ["compost", "glass", "metal", "paper", "plastic", "trash"]
TS = I.W / "ext/rathore/repo/TestScripts"

def main(roots, out):
    lab = np.loadtxt(TS / "Lab_test.csv", delimiter=","); cat = np.loadtxt(TS / "Category_test.csv", delimiter=",").astype(int)
    assert lab.shape == (37, 3) and cat.shape == (37,), (lab.shape, cat.shape)
    T = R.targets_from_lab(lab); cats = R.categorise_parraga()
    d = I.captures(roots); d = d[d.word.isin(WORDS)]
    missing = sorted(set(WORDS) - set(d.word))
    if missing: raise SystemExit(f"STOP: no capture for {missing}")
    rows = []
    for r in d.to_dict("records"):
        info, im = I.load(r); est = []
        for c in I.tiles(info, im):
            rc = I.rathore_input(c)
            if rc is None: continue
            f = R.features(rc, cats, targets=T, category=cat); est.append(R.estimate(f["sec_i1"], f["sec_i6"], f["cat_i1"]))
        E = np.array(est).reshape(-1, 37); good = np.isfinite(E).all(1)
        print(f"{r['word']}: tiles with features {int(good.sum())} of {len(E)}", flush=True)
        if not good.any(): raise SystemExit(f"STOP: {r['word']} has no tile with features")
        rows.append(dict(word=r["word"], **{f"a{j + 1:02d}": float(v) for j, v in enumerate(E[good].mean(0))}))
    df = pd.DataFrame(rows); out = Path(out); tmp = out.with_name(out.name + ".tmp")
    (df.to_csv(tmp, index=False, float_format="%.17g") if out.suffix == ".csv" else df.to_parquet(tmp, index=False)); tmp.replace(out); print("wrote", out)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--roots", nargs="+", required=True); a.add_argument("--out", default="rathore_bcp37.csv")
    x = a.parse_args(); main(x.roots, x.out)
