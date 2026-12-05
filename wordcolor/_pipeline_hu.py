"""Hu et al. (2023) for words outside the dictionary: the pipeline's image/hu2022.py read-out and table steps, unchanged,
with the network the dictionary was built with, on the captured result page of each word. (The network was fine-tuned
on the dictionary's captures; for a word outside the dictionary it is applied as it is — the same way the dictionary's
sense values were computed from the pages of the sense queries.)

The read-out stores the ratings over three colour libraries; only UW-58 gives the 11-colour value, the other two are
kept for the reproduction check of the method. The file of one of them (BCP-37) is part of the authors' own package:
where that file is not present, that library is left out here (in memory; the pipeline file is not changed), which
does not touch the 11-colour value.

    python _pipeline_hu.py <pipeline work folder> <hu folder> <pictures root> <out folder> <word> [<word> ...]
<hu folder>: final.pt (the network), pts_in_hull.npy, u2net.pth, U-2-Net/ (the code of U^2-Net: model/u2net.py).
Prints JSON after @@RESULT@@: {word: [11 numbers] | null}."""
import json, sys
from pathlib import Path

def main():
    work, ref, shots, out, words = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:]
    sys.path.insert(0, str(work / "image")); import os; os.chdir(work / "image")
    import numpy as np, torch, hu2022 as H
    for k, f in list(H.LIB_FILES.items()):
        if k != H.MAIN_LIB and not (H.R.W / f).is_file(): del H.LIB_FILES[k]              # a library kept only for the reproduction check, when its file is not here
    names = [w.replace(" ", "_") for w in words]; idx = H.word_index([shots]); idx = idx[idx.word.isin(names)].reset_index(drop=True)
    pts = torch.from_numpy(np.load(ref / "pts_in_hull.npy").astype(np.float32)); device = "cuda" if torch.cuda.is_available() else "cpu"
    net = H.build_net(); s = torch.load(ref / "final.pt", map_location="cpu"); net.load_state_dict(s["net"] if "net" in s else s)
    H.readout(idx, net, H.U2Masker(ref / "U-2-Net", ref / "u2net.pth", device), pts, out / "hu_pre", device, (0, 1), log=lambda *a: None)
    T = H.table(out / "hu_pre", out / "hu.parquet").set_index("word")[H.I.C11].astype(float)
    res = {w: (None if n not in T.index or not np.isfinite(T.loc[n]).all() else [float(x) for x in T.loc[n]]) for w, n in zip(words, names)}
    sys.stdout.write("\n@@RESULT@@" + json.dumps(res))

if __name__ == "__main__": main()
