"""Per-word pre-LUT outputs of the Google-screenshot studies. CPU; resumable — rerun at any
time while the capture is still going: words already extracted are skipped, new captures are added.
For every captured word (earliest capture when several pictures roots have it) writes <out>/<2 hex>/<word>.npz:
  tile_n      (T,)     pixels per tile after background removal (shared tile rule, imgcore.tile_pixels)
  tile_q      (T,11)   table shares per tile (imgcore.tile_shares; NaN when a tile has no pixel left) — a record of the table
                       of this run; to_q.py recomputes the referent value from the captures with the table of its own run
  tile_q125   (T,125)  pixel counts over Özbal's 125-colour palette per tile (pre-LUT output of Özbal's image method)
  pool_i, pool_w       pooled splat histogram of all tiles on the LUT grid (pre-LUT output of the screenshot study)
  hsv_t, hsv_b, hsv_v  per-tile HSV 16³ shares, sparse (tile, bin, share) — Lindner 2013 input
  sec_i1, sec_i6, cat_i1 (T,58) Rathore 2020 features on imgcore.rathore_input(tile) (cut to the bounding box of the
                       non-background pixels, overlay undone); NaN for a tile with no picture pixel; i6_pixels (T,)
  tile_hash   (T,)     md5 of each raw tile (exact duplicates are counted, not merged)
  meta        json: word, image, captured_at, machine, order
Usage: python3 extract.py --roots <pictures root> [<root2>] --out pre [--workers 8]
       python3 extract.py --roots … --out pre --only-rathore --keep-old <folder> [--workers 8] [--limit N]
         rewrites only sec_i1 · sec_i6 · cat_i1 · i6_pixels of existing files with the rule above (every other array is
         copied unchanged; each tile's md5 must equal the stored tile_hash); the old four arrays go to <folder>; tiles whose
         box is the whole tile must give the old features exactly. Report: <out>/../rathore_recrop_report.json
       python3 extract.py --roots … --rathore-out <folder> [--workers N]
         the same new Rathore arrays computed from the captures alone (another computer; resumable), then
         merge_rathore.py --new <folder> --pre pre --keep-old <folder> on the computer that holds pre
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
def rathore_tile(c, cats):
    rc = I.rathore_input(c)
    if rc is None: return dict(sec_i1=np.full(58, np.nan), sec_i6=np.full(58, np.nan), cat_i1=np.full(58, np.nan), i6_pixels=np.array(0))
    return R.features(rc, cats)

def recrop(args):
    """--only-rathore: one existing file → new Rathore arrays; returns (word, status, stats)."""
    row, out, keep = args
    p = I.out_path(out, row["word"])
    if not p.exists(): return row["word"], "error no file", {}
    try:
        info, im = I.load(row)
    except Exception as e:
        return row["word"], f"error {e}", {}
    cats = _CATS[0] if _CATS else _CATS.append(R.categorise_parraga()) or _CATS[0]
    z = dict(np.load(p)); crops = I.tiles(info, im)
    hashes = [hashlib.md5(np.ascontiguousarray(c).tobytes()).hexdigest() for c in crops]
    if len(crops) != len(z["tile_hash"]) or list(z["tile_hash"]) != hashes: return row["word"], "error tile_hash", {}
    new = {k: [] for k in ("sec_i1", "sec_i6", "cat_i1", "i6_pixels")}; full_same = full_diff = cut = empty = 0
    for t, c in enumerate(crops):
        f = rathore_tile(c, cats)
        for k in new: new[k].append(f[k])
        if I.rathore_input(c) is None: empty += 1
        elif I.rathore_box_is_full(c):
            same = all(np.array_equal(np.asarray(f[k]), np.asarray(z[k][t]), equal_nan=True) for k in ("sec_i1", "sec_i6", "cat_i1", "i6_pixels"))
            full_same += same; full_diff += (not same)
        else: cut += 1
    if full_diff: return row["word"], "error whole-box tile changed (not written)", dict(full_diff=full_diff)
    kp = I.out_path(keep, row["word"])
    if not kp.exists(): I.save_npz_atomic(kp, **{k: z[k] for k in ("sec_i1", "sec_i6", "cat_i1", "i6_pixels")})
    z.update(sec_i1=np.array(new["sec_i1"]).reshape(-1, 58), sec_i6=np.array(new["sec_i6"]).reshape(-1, 58),
             cat_i1=np.array(new["cat_i1"]).reshape(-1, 58), i6_pixels=np.array(new["i6_pixels"], np.int64))
    I.save_npz_atomic(p, **z)
    return row["word"], "ok", dict(tiles=len(crops), full_same=full_same, full_diff=full_diff, cut=cut, empty=empty)

def rathore_only(args):
    """--rathore-out: one captured word → <dir>/<2 hex>/<word>.npz with the new Rathore arrays, the tile md5s and, per
    tile, whether the picture box is the whole tile (box_full) — computed from the capture alone (no pre file needed),
    so it can run on another computer; merge_rathore.py puts the arrays into pre. Words already written are skipped."""
    row, out = args
    p = I.out_path(out, row["word"])
    if p.exists(): return row["word"], "skip", {}
    try:
        info, im = I.load(row)
    except Exception as e:
        return row["word"], f"error {e}", {}
    cats = _CATS[0] if _CATS else _CATS.append(R.categorise_parraga()) or _CATS[0]
    crops = I.tiles(info, im); new = {k: [] for k in ("sec_i1", "sec_i6", "cat_i1", "i6_pixels")}; full, hashes = [], []
    for c in crops:
        f = rathore_tile(c, cats)
        for k in new: new[k].append(f[k])
        full.append(I.rathore_input(c) is not None and I.rathore_box_is_full(c)); hashes.append(hashlib.md5(np.ascontiguousarray(c).tobytes()).hexdigest())
    I.save_npz_atomic(p, sec_i1=np.array(new["sec_i1"]).reshape(-1, 58), sec_i6=np.array(new["sec_i6"]).reshape(-1, 58),
                      cat_i1=np.array(new["cat_i1"]).reshape(-1, 58), i6_pixels=np.array(new["i6_pixels"], np.int64),
                      box_full=np.array(full, bool), tile_hash=np.array(hashes), meta=np.array(json.dumps(dict(word=row["word"], image=row["image"]))))
    return row["word"], "ok", dict(tiles=len(crops))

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
        f = rathore_tile(c, cats); f1.append(f["sec_i1"]); f6.append(f["sec_i6"]); fc.append(f["cat_i1"]); i6.append(f["i6_pixels"])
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
    a.add_argument("--limit", type=int, default=0); a.add_argument("--only-rathore", action="store_true"); a.add_argument("--keep-old")
    a.add_argument("--words", help="file with one word per line: only these words (e.g. a timing sample)")
    a.add_argument("--rathore-out", help="compute only the new Rathore arrays from the captures into this folder (no pre needed)"); x = a.parse_args()
    d = I.captures(x.roots)
    if x.words: d = d[d.word.isin({w.strip() for w in open(x.words) if w.strip()})]
    if x.limit: d = d.head(x.limit)
    R.categorise_parraga()                                                      # fail now, before any worker starts
    if x.rathore_out:
        import time
        jobs = [(r, x.rathore_out) for r in d.to_dict("records")]; t0 = time.time()
        print(f"{len(jobs)} captured words; Rathore arrays into {x.rathore_out}", flush=True)
        res = map(rathore_only, jobs) if x.workers == 1 else get_context("spawn").Pool(x.workers).imap_unordered(rathore_only, jobs, chunksize=4)
        k = {"ok": 0, "skip": 0, "error": 0}
        for i, (w, s, _) in enumerate(res, 1):
            k[s.split()[0]] += 1
            if s.startswith("error"): print(w, s, flush=True)
            if i % 500 == 0: print(f"{i}/{len(jobs)} {k} {time.time() - t0:.0f}s", flush=True)
        print("done", k, f"{time.time() - t0:.0f}s"); raise SystemExit(1 if k["error"] else 0)
    if x.only_rathore:
        import time
        if not x.keep_old: raise SystemExit("--only-rathore needs --keep-old <folder> for the old arrays")
        jobs = [(r, x.out, x.keep_old) for r in d.to_dict("records")]; t0 = time.time()
        print(f"{len(jobs)} words; rewriting the Rathore arrays in {x.out}", flush=True)
        res = map(recrop, jobs) if x.workers == 1 else get_context("spawn").Pool(x.workers).imap_unordered(recrop, jobs, chunksize=4)
        tot = dict(words_ok=0, errors=0, tiles=0, full_same=0, full_diff=0, cut=0, empty=0); bad = []
        for i, (w, s, st) in enumerate(res, 1):
            if s == "ok":
                tot["words_ok"] += 1
                for k, v in st.items(): tot[k] += v
                if st.get("full_diff"): bad.append(w)
            else: tot["errors"] += 1; print(w, s, flush=True)
            if i % 500 == 0: print(f"{i}/{len(jobs)} {tot} {time.time() - t0:.0f}s", flush=True)
        tot.update(seconds=round(time.time() - t0, 1), workers=x.workers, words_with_full_box_difference=bad[:50])
        rep = Path(x.out).resolve().parent / f"rathore_recrop_report_{Path(x.out).name}.json"; rep.write_text(json.dumps(tot, indent=1))
        print("done", tot, "→", rep)
        if tot["full_diff"] or tot["errors"]: raise SystemExit("STOP: a whole-box tile changed or a file failed — see the report")
        raise SystemExit(0)
    jobs = [(r, x.out) for r in d.to_dict("records")]
    print(f"{len(jobs)} captured words; extracting into {x.out}", flush=True)
    res = map(one, jobs) if x.workers == 1 else get_context("spawn").Pool(x.workers).imap_unordered(one, jobs, chunksize=4)
    k = {"ok": 0, "skip": 0, "error": 0}
    for i, (w, s) in enumerate(res, 1):
        k[s.split()[0]] += 1
        if s.startswith("error"): print(w, s, flush=True)
        if i % 500 == 0: print(f"{i}/{len(jobs)} {k}", flush=True)
    print("done", k)
