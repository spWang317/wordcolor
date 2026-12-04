"""The Lindner method for captures outside the dictionary: each capture's HSV-bin shares are ranked against all dictionary
tiles — the z of the pipeline's image/sense_images.query_z — read from the reference file (build_lindner_ref.py) instead
of the dictionary's stored tile data. The palette search is the pipeline's own (lindner.best_palette).
Writes <out>/palettes.parquet in the layout of image/lindner.py (a capture without a tile has no row).

    python _pipeline_lindner.py <pipeline work folder> <reference folder> <pre folder> <out folder> <word> [<word> ...]"""
import json, sys
from pathlib import Path
import numpy as np

def query_z(ref, files):
    ref = Path(ref); cuts = np.load(ref / "lindner_ref_cuts.npy"); V = np.load(ref / "lindner_ref_values.npy", mmap_mode="r")
    Nc = json.loads((ref / "lindner_ref.json").read_text())["tiles"]; NB = len(cuts) - 1; n0 = Nc - np.diff(cuts).astype(float)
    Z = np.zeros((len(files), NB), np.float32); Nq = np.zeros(len(files))
    for i, f in enumerate(files):
        z = np.load(f); ok = z["tile_n"] > 0; nq = float(ok.sum()); Nq[i] = nq; N = Nc + nq
        t, b, v = z["hsv_t"], z["hsv_b"], z["hsv_v"]; m = ok[t] if len(t) else np.zeros(0, bool); b, v = b[m].astype(np.int64), v[m]
        T = nq * (nq + 1) / 2 + nq * n0 / 2                                   # a bin where the capture has no entry
        for bb in np.unique(b):
            x = v[b == bb]; vs = np.asarray(V[cuts[bb]:cuts[bb + 1]])
            left, right = np.searchsorted(vs, x, "left"), np.searchsorted(vs, x, "right")
            T[bb] = nq * (nq + 1) / 2 + (nq - len(x)) * n0[bb] / 2 + float(np.sum(n0[bb] + left + (right - left) / 2))
        sd = np.sqrt(nq * Nc * (N + 1) / 12); Z[i] = (T - nq * (N + 1) / 2) / (sd if sd > 0 else np.nan)
    return Z, Nq

def main():
    work, ref, pre, out, words = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:]
    sys.path.insert(0, str(work / "image")); import pandas as pd, imgcore as I, lindner as LD
    have = [(w, I.out_path(pre, w)) for w in words]; have = [(w, f) for w, f in have if f.exists()]; rows = []
    if have:
        Z, Nq = query_z(ref, [f for _, f in have])
        for (w, _), z, n in zip(have, Z, Nq):
            if n == 0: continue
            s, name, P = LD.best_palette(z); rows.append(dict(word=w, template=name, score=s, palette_hsv=json.dumps(P.tolist())))
    out.mkdir(parents=True, exist_ok=True); I.parquet_atomic(pd.DataFrame(rows, columns=["word", "template", "score", "palette_hsv"]), out / "palettes.parquet")

if __name__ == "__main__": main()
