"""The reference a new capture is ranked against in the Lindner method: every dictionary tile's HSV-bin shares, kept as,
for each of the 4,096 bins, the sorted non-zero shares over all dictionary tiles (image/pre). With it the z of a query
is the one image/sense_images.query_z computes from image/pre itself.
Writes <out>/lindner_ref_values.npy (float32, sorted within each bin), lindner_ref_cuts.npy (4,097 offsets), lindner_ref.json (tiles).

    <python with numpy> build_lindner_ref.py [<out folder>, default <data>/full/lindner_ref]"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; PRE = HERE.parent / "image" / "pre"; NB = 4096; PASSES = 8

def main(out):
    out.mkdir(parents=True, exist_ok=True); files = sorted(PRE.glob("??/*.npz")); Nc = 0; count = np.zeros(NB, np.int64)
    for f in files:
        z = np.load(f); ok = z["tile_n"] > 0; Nc += int(ok.sum()); t = z["hsv_t"]
        if len(t): count += np.bincount(z["hsv_b"][ok[t]], minlength=NB)
    cuts = np.concatenate([[0], np.cumsum(count)]); V = np.lib.format.open_memmap(out / "lindner_ref_values.npy", "w+", np.float32, (int(cuts[-1]),)); per = NB // PASSES
    for ps in range(PASSES):
        lo, hi = ps * per, (ps + 1) * per; bs, vs = [], []
        for f in files:
            z = np.load(f); ok = z["tile_n"] > 0; t, b, v = z["hsv_t"], z["hsv_b"], z["hsv_v"]
            m = (b >= lo) & (b < hi) & (ok[t] if len(t) else np.zeros(0, bool)); bs.append(b[m].astype(np.int16)); vs.append(v[m])
        b, v = np.concatenate(bs), np.concatenate(vs); o = np.lexsort((v, b)); V[cuts[lo]:cuts[hi]] = v[o]; print(f"pass {ps + 1}/{PASSES}", flush=True)
    V.flush(); np.save(out / "lindner_ref_cuts.npy", cuts)
    (out / "lindner_ref.json").write_text(json.dumps(dict(tiles=Nc, words=len(files), entries=int(cuts[-1]), bins=NB)))
    print(f"{len(files):,} words, {Nc:,} tiles, {int(cuts[-1]):,} entries → {out}")

if __name__ == "__main__":
    sys.path.insert(0, str(HERE)); from wordcolor import data as D
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else D.data_dir() / "full" / "lindner_ref")
