"""Put the Rathore arrays computed by `extract.py --rathore-out` into the pre files, in two passes.
Pass 1 checks every word and writes nothing: a new file exists, the tile md5s equal the stored tile_hash, and every tile
whose picture box is the whole tile (box_full) carries exactly the old features — old = the kept copy in --keep-old when
one exists (a repeated run), else the pre file. Pass 2 runs only when pass 1 found nothing: the old four arrays go to
--keep-old, the new ones into pre, every other array is written back unchanged. Report (both passes):
<pre>/../rathore_merge_report_<pre name>.json
Usage: python3 merge_rathore.py --new <folder> --pre pre --keep-old <folder> [--words <file>] [--check-only] [--category-float]
  --words: only these words (e.g. the queries that have their own capture, when pre also holds copies)"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import imgcore as I

K = ("sec_i1", "sec_i6", "cat_i1", "i6_pixels")

SAME = ("sec_i1", "sec_i6", "i6_pixels")   # Rathore's sector features: must be identical on whole-box tiles

def check(f, new, keep, category_float=False):
    """→ (word, problem or None, counts). With category_float, a whole-box tile may differ in cat_i1 only (the category path rounds
    the overlay-undone pixels back to 8 bits, and a value exactly at .5 rounds differently on different machines);
    the sector features must still be identical, and such tiles are counted in the report."""
    z = np.load(f); w = json.loads(str(z["meta"]))["word"]; nf = I.out_path(new, w)
    if not nf.exists(): return w, "no new Rathore file", {}
    n = np.load(nf); kp = I.out_path(keep, w); old = np.load(kp) if kp.exists() else z
    if list(n["tile_hash"]) != list(z["tile_hash"]): return w, "tile md5s differ from pre", {}
    cat_float = 0
    for t in np.flatnonzero(n["box_full"]):
        if all(np.array_equal(np.asarray(n[k][t]), np.asarray(old[k][t]), equal_nan=True) for k in K): continue
        if category_float and all(np.array_equal(np.asarray(n[k][t]), np.asarray(old[k][t]), equal_nan=True) for k in SAME):
            cat_float += 1; continue
        return w, f"whole-box tile {t} changed", {}
    empty = int(np.isnan(n["sec_i1"]).all(1).sum()) if len(n["sec_i1"]) else 0
    return w, None, dict(tiles=len(n["tile_hash"]), full_same=int(n["box_full"].sum()), empty=empty, cat_float=cat_float)

def main(new, pre, keep, words=None, check_only=False, category_float=False):
    files = sorted(Path(pre).glob("??/*.npz"))
    if words is not None:
        files = [f for f in files if json.loads(str(np.load(f)["meta"]))["word"] in words]
        missing = sorted(words - {json.loads(str(np.load(f)["meta"]))["word"] for f in files})
        if missing: raise SystemExit(f"STOP: {len(missing)} listed words have no pre file, e.g. {missing[:5]}")
    tot = dict(words=0, tiles=0, full_same=0, empty=0, cat_float=0); problems = []
    for i, f in enumerate(files, 1):
        w, prob, st = check(f, new, keep, category_float)
        if prob: problems.append(f"{w}: {prob}")
        else:
            tot["words"] += 1
            for k, v in st.items(): tot[k] += v
        if i % 5000 == 0: print(f"checked {i}/{len(files)}, problems {len(problems)}", flush=True)
    tot["cut"] = tot["tiles"] - tot["full_same"] - tot["empty"]
    rep = Path(pre).resolve().parent / f"rathore_merge_report_{Path(pre).name}.json"
    out = dict(pass1=dict(files=len(files), problems=len(problems), first_problems=problems[:50], **tot), written=0)
    if problems or check_only:
        rep.write_text(json.dumps(out, indent=1)); print(json.dumps(out["pass1"])[:600], "→", rep)
        raise SystemExit(f"STOP: {len(problems)} problems — nothing was written" if problems else 0)
    for f in files:
        z = dict(np.load(f)); w = json.loads(str(z["meta"]))["word"]; n = np.load(I.out_path(new, w)); kp = I.out_path(keep, w)
        if not kp.exists(): I.save_npz_atomic(kp, **{k: z[k] for k in K})
        z.update({k: n[k] for k in K}); I.save_npz_atomic(f, **z); out["written"] += 1
    rep.write_text(json.dumps(out, indent=1)); print("done", json.dumps(out)[:600], "→", rep)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--new", required=True); a.add_argument("--pre", required=True); a.add_argument("--keep-old", required=True)
    a.add_argument("--words"); a.add_argument("--check-only", action="store_true")
    a.add_argument("--category-float", action="store_true", help="whole-box tiles may differ in cat_i1 only (counted as cat_float)"); x = a.parse_args()
    ws = {w.strip() for w in open(x.words) if w.strip()} if x.words else None
    main(x.new, x.pre, x.keep_old, ws, x.check_only, x.category_float)
