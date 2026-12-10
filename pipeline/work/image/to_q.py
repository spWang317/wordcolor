"""Image-group outputs → q tables in the merge.py layout (<studies>/<mode>/img__<study>.parquet: word + 11 shares).
Rules: NaN row = no value (the method could not compute: no tile pixels, no mask, no valid
Rathore tile); a row of zeros = no signal (Rathore: every estimate ≤ 0; GenColor: no group of three images). Counts go to
<studies>/_counts/ (outside the mode folders, which merge.py reads whole) (tiles, exact duplicate tiles, images with a mask).
  association: screenshot (all tiles pooled = area weighting, v1) · ozbal (per tile: pixels → nearest of the 125 palette
               colours (original) → each palette colour read by the frozen LUT (in place of the unpublished 125 → 11 table)
               → tile shares; tile mean) ·
               rathore (tile mean of â_j → clip 0 → patch rule over UW-58) · lindner (palettes.parquet palette_hsv →
               lindner.palette_shares)
  referent   : gencolor (gencolor.word_q: the original palette — gencolor.palette — read by the frozen LUT, weighted by
               the palette shares; masks but no group of three images → no signal; no mask → no value).
Referent rows: the words GenColor was run for (the referent words, work/llm/referent_words.txt).
  also: comp-syn (pre_compsyn npz → compsyn_method.shares), Lin 2013 (lin2013.py p-stage parquet, p_c columns → lin2013.shares);
  Hu 2022 and Text2Colors write their own tables (hu2022.py table, text2colors_run.py table) into <studies>/assoc/.
Every table step of these studies runs here, from stored pre-LUT outputs, with the table selected by WC_LUT (work/lut/frozen.py):
a lookup-table alternative is this script re-run with WC_LUT set; nothing upstream is repeated.
Usage: python3 to_q.py --pre pre [--lindner lindner] [--gencolor gencolor]
                       [--compsyn pre_compsyn] [--lin lin_p.parquet] --out ../studies"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import imgcore as I, rathore as R, gencolor as G

def table(rows, idx):
    d = pd.DataFrame(np.array(rows, float).reshape(-1, 11), columns=I.C11); d.insert(0, "word", idx); return d

def from_pre(pre):
    A = {k: ([], []) for k in ("screenshot", "ozbal", "rathore")}; counts = []
    uw_lut = I.lut(R.uw58_rgb() * 255); L125 = I.lut125()                           # real coordinates, as uw58.json and rathore.py
    for f in sorted(Path(pre).glob("??/*.npz")):
        z = np.load(f); w = json.loads(str(z["meta"]))["word"]; n = z["tile_n"]; ok = n > 0
        A["screenshot"][0].append(I.shares_from_splat(z["pool_i"], z["pool_w"])); A["screenshot"][1].append(w)
        h = z["tile_q125"].astype(float); oq = (h @ L125)[ok] / h[ok].sum(1, keepdims=True)
        A["ozbal"][0].append(oq.mean(0) if ok.any() else np.full(11, np.nan)); A["ozbal"][1].append(w)
        est = R.estimate(z["sec_i1"], z["sec_i6"], z["cat_i1"]); good = np.isfinite(est).all(1)
        if good.any(): rq = I.patch_rule(np.clip(est[good].mean(0), 0, None), uw_lut)
        else: rq = np.full(11, np.nan)
        A["rathore"][0].append(rq); A["rathore"][1].append(w)
        dup = len(z["tile_hash"]) - len(set(z["tile_hash"].tolist()))
        counts.append(dict(word=w, tiles=len(n), tiles_with_pixels=int(ok.sum()), exact_duplicate_tiles=dup,
                           rathore_tiles=int(good.sum())))
    return A, counts

def main(pre, out, lindner=None, gencolor=None, compsyn=None, lin=None):
    out = Path(out)
    if pre is not None:                                                             # --gencolor-only: the page methods' tables stay as they are
        A, counts = from_pre(pre)
        for s, (rows, idx) in A.items(): I.parquet_atomic(table(rows, idx), out / "assoc" / f"img__{s}.parquet")
        I.parquet_atomic(pd.DataFrame(counts), out / "_counts" / "assoc_img_screenshot.parquet")   # outside the mode folders: merge.py reads every parquet there
    if compsyn:
        import compsyn_method as CS
        rows, idx = [], []
        for f in sorted(Path(compsyn).glob("??/*.npz")):
            z = np.load(f); rows.append(CS.shares(z["mean_dist"])); idx.append(json.loads(str(z["meta"]))["word"])
        I.parquet_atomic(table(rows, idx), out / "assoc" / "img__compsyn.parquet")
    if lin:
        import lin2013 as LN
        L = pd.read_parquet(lin); P = L[[f"p_c{i}" for i in range(len(LN.TABLEAU20))]].to_numpy(float)
        I.parquet_atomic(table([LN.shares(p) for p in P], L.word.tolist()), out / "assoc" / "img__lin2013.parquet")
    if lindner:
        import lindner as LD
        L = pd.read_parquet(Path(lindner) / "palettes.parquet")
        I.parquet_atomic(table([LD.palette_shares(json.loads(h)) for h in L.palette_hsv], L.word.tolist()), out / "assoc" / "img__lindner.parquet")
    if gencolor:
        rows, idx, cnt = [], [], []
        for f in sorted(Path(gencolor).glob("??/*.npz")):
            z = np.load(f); w = json.loads(str(z["meta"]))["word"]
            q, state, info = G.word_q(z)                                          # no mask → no value; masks but no group → no signal
            rows.append(q); idx.append(w); cnt.append(dict(word=w, state=state, **info))
        I.parquet_atomic(table(rows, idx), out / "ref" / "img__gencolor.parquet")
        I.parquet_atomic(pd.DataFrame(cnt), out / "_counts" / "ref_img_gencolor.parquet")

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--pre", default="pre"); a.add_argument("--lindner")
    a.add_argument("--gencolor"); a.add_argument("--compsyn"); a.add_argument("--lin")
    a.add_argument("--gencolor-only", action="store_true", help="write the GenColor table only (after words were added to the referent list)")
    a.add_argument("--out", required=True); x = a.parse_args()
    if x.gencolor_only:
        assert x.gencolor and not (x.lindner or x.compsyn or x.lin), "--gencolor-only takes --gencolor and --out"; x.pre = None
    main(x.pre, x.out, x.lindner, x.gencolor, x.compsyn, x.lin); print("wrote", x.out)
