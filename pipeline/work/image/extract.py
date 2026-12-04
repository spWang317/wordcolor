"""Per-word pre-LUT outputs of the Google-screenshot studies. CPU; resumable — rerun at any
time while the capture is still going: words already extracted are skipped, new captures are added.
For every captured word (earliest capture when several pictures roots have it) writes <out>/<2 hex>/<word>.npz:
  tile_n      (T,)     pixels per tile after background removal (shared tile rule, imgcore.tile_pixels)
  tile_q      (T,11)   table shares per tile (imgcore.tile_shares; NaN when a tile has no pixel left) — a record of the table
                       of this run; to_q.py recomputes the referent value from the captures with the table of its own run
  tile_q125   (T,125)  pixel counts over Özbal's 125-colour palette per tile (pre-LUT output of Özbal's image method)
  pool_i, pool_w       pooled splat histogram of all tiles on the LUT grid (pre-LUT output of the screenshot study)
  hsv_t, hsv_b, hsv_v  per-tile HSV 16³ shares, sparse (tile, bin, share) — Lindner 2013 input
  sec_i1, sec_i6, cat_i1 (T,58) Rathore 2020 features on the overlay-corrected tile (no background removal: the
                       authors' fixed 100×100 grid); i6_pixels (T,)
  tile_hash   (T,)     md5 of each raw tile (exact duplicates are counted, not merged)
  meta        json: word, image, captured_at, machine, order
Usage: python3 extract.py --roots <pictures root> [<root2>] --out pre [--workers 8]
Run order: Parraga categoriser in work/ext/parraga first (rathore.categorise_parraga), then extract — the run stops
at once if it is missing (no substitute is used)."""
import argparse, hashlib, json, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import imgcore as I, rathore as R

def hsv16(px):
    """corrected, background-free pixels (n×3, 0–255) → sparse HSV 16³ shares (Lindner 2013 p.2: 16 equal bins per axis)."""
    if len(px) == 0: return np.zeros(0, np.int32), np.zeros(0, np.float32)
    from matplotlib.colors import rgb_to_hsv
    hsv = rgb_to_hsv(px.reshape(-1, 1, 3) / 255.0).reshape(-1, 3)
    b = np.minimum((hsv * 16).astype(int), 15); key = (b[:, 0] * 16 + b[:, 1]) * 16 + b[:, 2]
    u, n = np.unique(key, return_counts=True); return u.astype(np.int32), (n / n.sum()).astype(np.float32)

_CATS = []
def one(args):
    row, out = args
    p = I.out_path(out, row["word"])
    if p.exists(): return row["word"], "skip"
    try:
        info, im = I.load(row)
    except Exception as e:
        return row["word"], f"error {e}"
    cats = _CATS[0] if _CATS else _CATS.append(R.categorise_parraga()) or _CATS[0]   # loaded once per process
    crops = I.tiles(info, im); n, q, q125, ht, hb, hv, f1, f6, fc, i6, hashes = [], [], [], [], [], [], [], [], [], [], []
    pool_px = []
    for t, c in enumerate(crops):
        px = I.tile_pixels(c); n.append(len(px)); pool_px.append(px)
        q.append(I.tile_shares(c)[0]); q125.append(I.q125(px))
        b, v = hsv16(px); ht.append(np.full(len(b), t, np.int32)); hb.append(b); hv.append(v)
        f = R.features(I.undo_overlay(c), cats); f1.append(f["sec_i1"]); f6.append(f["sec_i6"]); fc.append(f["cat_i1"]); i6.append(f["i6_pixels"])
        hashes.append(hashlib.md5(np.ascontiguousarray(c).tobytes()).hexdigest())
    pi, pw = I.splat(np.concatenate(pool_px) if pool_px else np.zeros((0, 3), np.int32))
    meta = dict(word=row["word"], image=row["image"], captured_at=row["captured_at"], machine=row["machine"], order=row["order"],
                n_tiles=len(crops))
    I.save_npz_atomic(p, tile_n=np.array(n, np.int64), tile_q=np.array(q, float).reshape(-1, 11),
                      tile_q125=np.array(q125, np.int64).reshape(-1, 125), pool_i=pi, pool_w=pw,
                      hsv_t=np.concatenate(ht) if ht else np.zeros(0, np.int32), hsv_b=np.concatenate(hb) if hb else np.zeros(0, np.int32),
                      hsv_v=np.concatenate(hv) if hv else np.zeros(0, np.float32),
                      sec_i1=np.array(f1).reshape(-1, 58), sec_i6=np.array(f6).reshape(-1, 58), cat_i1=np.array(fc).reshape(-1, 58),
                      i6_pixels=np.array(i6, np.int64), tile_hash=np.array(hashes), meta=np.array(json.dumps(meta)))
    return row["word"], "ok"

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--roots", nargs="+", required=True); a.add_argument("--out", default="pre")
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--limit", type=int, default=0); x = a.parse_args()
    d = I.captures(x.roots)
    if x.limit: d = d.head(x.limit)
    R.categorise_parraga()                                                      # fail now, before any worker starts
    jobs = [(r, x.out) for r in d.to_dict("records")]
    print(f"{len(jobs)} captured words; extracting into {x.out}", flush=True)
    res = map(one, jobs) if x.workers == 1 else get_context("spawn").Pool(x.workers).imap_unordered(one, jobs, chunksize=4)
    k = {"ok": 0, "skip": 0, "error": 0}
    for i, (w, s) in enumerate(res, 1):
        k[s.split()[0]] += 1
        if s.startswith("error"): print(w, s, flush=True)
        if i % 500 == 0: print(f"{i}/{len(jobs)} {k}", flush=True)
    print("done", k)
