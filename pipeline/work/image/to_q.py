"""Image-group outputs → q tables in the merge.py layout (<studies>/<mode>/img__<study>.parquet: word + 11 shares).
Rules: NaN row = no value (the method could not compute: no tile pixels, no photo tile, no
mask, no valid Rathore tile); a row of zeros = no signal (Rathore: every estimate ≤ 0). Counts go to
<studies>/_counts/ (outside the mode folders, which merge.py reads whole) (tiles, photo tiles, exact duplicate tiles, images with a mask).
  association: screenshot (all tiles pooled = area weighting, v1) · ozbal (per tile: pixels → nearest of the 125 palette
               colours (original) → each palette colour read by the frozen LUT (in place of the unpublished 125 → 11 table)
               → tile shares; tile mean) ·
               rathore (tile mean of â_j → clip 0 → patch rule over UW-58) · lindner (palettes.parquet palette_hsv →
               lindner.palette_shares)
  referent   : screenshot (photo tiles only — clip_tiles.KEEP — pooled; per-tile shares recomputed from the captures in --roots,
               imgcore.tile_shares, the same capture as the pre file) · gencolor (the original palette — gencolor.palette —
               read by the frozen LUT, weighted by the palette shares)
Referent rows only for the referent words (gate words ∪ CoDa words linked to the dictionary, work/llm/referent_words.txt).
  also: comp-syn (pre_compsyn npz → compsyn_method.shares), Lin 2013 (lin2013.py p-stage parquet, p_c columns → lin2013.shares);
  Hu 2022 and Text2Colors write their own tables (hu2022.py table, text2colors_run.py table) into <studies>/assoc/.
Every table step of these studies runs here, from stored pre-LUT outputs, with the table selected by WC_LUT (work/lut/frozen.py):
a lookup-table alternative is this script re-run with WC_LUT set; nothing upstream is repeated.
Usage: python3 to_q.py --pre pre [--clip clip --roots <pictures root> …] [--lindner lindner] [--gencolor gencolor]
                       [--compsyn pre_compsyn] [--lin lin_p.parquet] --out ../studies"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import imgcore as I, rathore as R, clip_tiles as CT, gencolor as G

def table(rows, idx):
    d = pd.DataFrame(np.array(rows, float).reshape(-1, 11), columns=I.C11); d.insert(0, "word", idx); return d

def from_pre(pre, clip_dir, ref_words, roots=None):
    A = {k: ([], []) for k in ("screenshot", "ozbal", "rathore")}; Rf = ([], []); counts = {k: [] for k in ("assoc", "ref")}
    uw_lut = I.lut(R.uw58_rgb() * 255); L125 = I.lut125()                           # real coordinates, as uw58.json and rathore.py
    if clip_dir is not None and not roots: raise SystemExit("--clip needs --roots: the referent value is read from the captures")
    caps = {r["word"]: r for r in I.captures(roots).to_dict("records")} if clip_dir is not None else None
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
        counts["assoc"].append(dict(word=w, tiles=len(n), tiles_with_pixels=int(ok.sum()), exact_duplicate_tiles=dup,
                                    rathore_tiles=int(good.sum())))
        if w in ref_words and clip_dir is not None:
            c = I.out_path(clip_dir, w)
            if not c.exists(): continue                                                 # not classified yet: skipped, not "no value"
            lab = np.load(c)["label"]; obj = np.isin(lab, CT.KEEP) & ok
            if obj.any():
                row, m = caps[w], json.loads(str(z["meta"]))
                assert (Path(row["image"]).name, row["captured_at"]) == (Path(m["image"]).name, m["captured_at"]), f"{w}: capture differs from the pre file"
                cr = I.tiles(*I.load(row)); assert len(cr) == len(n), f"{w}: tile count differs from the pre file"
                tq = np.array([I.tile_shares(cr[t])[0] if obj[t] else np.full(11, np.nan) for t in range(len(cr))])
                v = (n[obj, None] * tq[obj]).sum(0) / n[obj].sum()
            else: v = np.full(11, np.nan)
            Rf[0].append(v); Rf[1].append(w); counts["ref"].append(dict(word=w, tiles=len(n), photo_tiles=int(obj.sum())))
    return A, Rf, counts

def main(pre, out, clip_dir=None, lindner=None, gencolor=None, ref_file=None, compsyn=None, lin=None, roots=None):
    out = Path(out); ref_words = set(Path(ref_file).read_text().split()) if ref_file else set()
    A, Rf, counts = from_pre(pre, clip_dir, ref_words, roots)
    for s, (rows, idx) in A.items(): I.parquet_atomic(table(rows, idx), out / "assoc" / f"img__{s}.parquet")
    I.parquet_atomic(pd.DataFrame(counts["assoc"]), out / "_counts" / "assoc_img_screenshot.parquet")   # outside the mode folders: merge.py reads every parquet there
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
    if clip_dir is not None:
        I.parquet_atomic(table(*Rf), out / "ref" / "img__screenshot.parquet")
        I.parquet_atomic(pd.DataFrame(counts["ref"]), out / "_counts" / "ref_img_screenshot.parquet")
    if gencolor:
        rows, idx, cnt = [], [], []
        for f in sorted(Path(gencolor).glob("??/*.npz")):
            z = np.load(f); w = json.loads(str(z["meta"]))["word"]
            cols, wts, info = G.palette(z["img_t"], z["img_b"], z["img_n"])
            rows.append(G.palette_shares(cols, wts)); idx.append(w)
            cnt.append(dict(word=w, images=len(z["image_px"]), images_with_mask=int((z["image_px"] > 0).sum()), **info))
        I.parquet_atomic(table(rows, idx), out / "ref" / "img__gencolor.parquet")
        I.parquet_atomic(pd.DataFrame(cnt), out / "_counts" / "ref_img_gencolor.parquet")

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--pre", default="pre"); a.add_argument("--clip"); a.add_argument("--lindner")
    a.add_argument("--gencolor"); a.add_argument("--compsyn"); a.add_argument("--lin"); a.add_argument("--referent-words", default=str(I.W / "llm/referent_words.txt"))
    a.add_argument("--roots", nargs="+", help="pictures roots, as for extract.py (needed with --clip)")
    a.add_argument("--out", required=True); x = a.parse_args()
    main(x.pre, x.out, x.clip, x.lindner, x.gencolor, x.referent_words, x.compsyn, x.lin, x.roots); print("wrote", x.out)
