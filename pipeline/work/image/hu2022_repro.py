"""Reproduction check of hu2022.py on the authors' own data sets (complement to the E2 check).

The authors' package (work/ext/hu2022/ColorConcept-Share, provided by Bin Chen) holds the 1,400 images of Recycling6,
Fruit12, Fruit5 and Vegetable5, the foreground masks of the paper, the human ratings and the three colour libraries.
Our code is run on them in two settings, each with one fine-tuning per data set (as the paper; Fruit5 and Vegetable5
separately, as the authors' release):
  authors  the settings that produced the paper's numbers (authors' 2022 code): sums over pixels and images, a = b = 0
           factor 0.3 (fruits, vegetables) / 0.75 (recycling), 10-NN soft-encoding -> should give Table 1 (checks our run)
  paper    our setting for the dictionary: means, halving, 5-NN -> the difference to 'authors' is what the
           paper-over-code choice changes
Everything else is the same hu2022.py code. Masks = the authors' masks (the paper's), not our U^2-Net run, so that the
two settings differ only in the three choices above. Metrics = work/eval/reproduce.py hu_metrics (Table 1 definitions:
Pearson Corr, TV, EMD with the Euclidean Lab ground distance, entropy difference), human ratings row-normalised as the
authors' load_gt; colour libraries = the package's Lab files (the ones behind Table 1).

The images may not be passed on or published (data/images/TERMS.md); this script writes only ratings and metrics.
The masks are pickles: they are read with a restricted unpickler that admits numpy arrays and builtin containers only.

Usage (server, GPU):
  python3 hu2022_repro.py train   --pkg <ColorConcept-Share> --setting authors|paper --out repro [--datasets ...]
  python3 hu2022_repro.py readout --pkg <ColorConcept-Share> --setting authors|paper --out repro [--datasets ...]
  python3 hu2022_repro.py report  --out repro          # repro/report.md: both settings against Table 1
Training resumes (hu2022.train); a finished data set is skipped."""
import argparse, io, json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "eval"))
import hu2022 as H                                                       # reproduce.py (hu_metrics, PAPER) is imported where used: it needs wn

# [datasets.py]: concept order = row order of the human rating file; library; zero-ab factor of the paper's numbers
DATASETS = {
    "recycling6": (("Paper", "Plastic", "Glass", "Metal", "Compost", "Trash"), "bcp37", 0.75, "Recycling6"),
    "fruit12": (("mango", "watermelon", "honeydew", "cantaloupe", "grapefruit", "strawberry", "raspberry", "blueberry",
                 "avocado", "orange", "lime", "lemon"), "uw58", 0.3, "Fruit12"),
    "fruit5": (("peach", "cherry", "grape", "banana", "apple"), "uw71", 0.3, "Fruit5"),
    "vegetable5": (("corn", "carrot", "eggplant", "mushroom", "celery"), "uw71", 0.3, "Vegetable5"),
}
SETTINGS = {"authors": dict(agg="sum", knn=10, factor=None), "paper": dict(agg="mean", knn=H.KNN, factor=H.NEUTRAL_FACTOR)}

class _NumpyOnly(pickle.Unpickler):
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
          ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
          ("collections", "OrderedDict"), ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple")}
    def find_class(self, module, name):
        if (module, name) not in self.OK: raise pickle.UnpicklingError(f"refused {module}.{name}")
        return super().find_class(module, name)

def load_masks(path):
    return _NumpyOnly(io.BytesIO(Path(path).read_bytes())).load()

def items(pkg, ds):
    """[(concept index, k-th image of the concept, path)] in the order of data/splits/<ds>.txt [datasets.load_items]."""
    concepts = DATASETS[ds][0]; count = {c: 0 for c in concepts}; out = []
    for line in (pkg / "data" / "splits" / f"{ds}.txt").read_text().splitlines():
        if not line.strip(): continue
        rel = line.split()[0]; c = rel.split("/")[0]
        if c not in count: raise SystemExit(f"{ds}: unknown concept {c!r}")
        out.append((concepts.index(c), count[c], pkg / "data" / "images" / ds / rel)); count[c] += 1
    return out

def library_lab(pkg, lib): return np.loadtxt(pkg / "data" / "color_libraries" / f"{lib}_lab.csv", delimiter=",")

def train_one(pkg, ds, setting, out, device, iters, seed, log):
    d = out / setting / ds
    if (d / "final.pt").exists(): log(f"{setting}/{ds}: trained"); return
    res = pkg / "data" / "color_libraries"
    pts = torch.from_numpy(np.load(res / "pts_in_hull.npy").astype(np.float32)); wq = H.rebalance_weights(np.load(res / "prior_probs.npy"))
    net = H.build_net(pkg / "weights" / "eccv16_imagenet.pth")
    H.train(H.ImageStream([p for *_, p in items(pkg, ds)], seed), net, pts, wq, d, iters=iters, device=device, workers=8, log=log,
            knn=SETTINGS[setting]["knn"])

def readout_one(pkg, ds, setting, out, device, log):
    from reproduce import hu_metrics                                          # before the GPU work: fails early if `wn` is missing
    concepts, lib, paper_factor, _ = DATASETS[ds]; S = SETTINGS[setting]; d = out / setting / ds
    factor = paper_factor if S["factor"] is None else S["factor"]
    H.no_tf32(); net = H.build_net(); net.load_state_dict(torch.load(d / "final.pt", map_location="cpu")); net = net.to(device).eval()
    lab = library_lab(pkg, lib); omega = {lib: H.omega_table(np.load(pkg / "data" / "color_libraries" / "pts_in_hull.npy"), lab)}
    masks = load_masks(pkg / "data" / "masks" / f"{ds}_masks.pkl"); per = {c: [] for c in range(len(concepts))}
    from PIL import Image
    for ci, k, path in items(pkg, ds):
        m = np.asarray(masks[concepts[ci]][k], bool).reshape(H.OUT_SIZE, H.OUT_SIZE)
        with Image.open(path) as im: rgb = np.asarray(im.convert("RGB"))
        v, n = H.image_rating(rgb, m, net, omega, device)
        if v is not None: per[ci].append((v[lib], n))
    pred = np.array([H.concept_rating(per[c], H.neutral_mask(lab), S["agg"], factor) for c in range(len(concepts))])
    gt = np.loadtxt(pkg / "data" / "gt_ratings" / f"{ds}_{lib}.csv", delimiter=","); gt = gt / gt.sum(1, keepdims=True)
    D = np.linalg.norm(lab[:, None, :] - lab[None, :, :], axis=2)
    rows = [dict(concept=c, images=len(per[i]), **hu_metrics(pred[i], gt[i], D)) for i, c in enumerate(concepts)]
    pd.DataFrame(pred, index=list(concepts)).to_csv(d / "predicted.csv")
    m = pd.DataFrame(rows); m.to_csv(d / "metrics.csv", index=False)
    log(f"{setting}/{ds}: " + " ".join(f"{k} {m[k].mean():.3f}" for k in ("Corr", "TV", "EMD", "ED")))

def report(out):
    from reproduce import PAPER
    lines = ["# Hu 2022 reproduction check", "", "Mean over the concepts of each data set; paper = Table 1 'Our method' (p.6).", "",
             "| Data set | Setting | Corr | TV | EMD | ED |", "|---|---|---|---|---|---|"]
    for ds, (*_, name) in DATASETS.items():
        p = PAPER["hu"][name]; lines.append(f"| {name} | paper Table 1 | {p['Corr']:.3f} | {p['TV']:.3f} | {p['EMD']:.3f} | {p['ED']:.3f} |")
        for s in SETTINGS:
            f = out / s / ds / "metrics.csv"
            if not f.exists(): lines.append(f"| {name} | {s} | (not run) | | | |"); continue
            m = pd.read_csv(f); lines.append(f"| {name} | {s} | " + " | ".join(f"{m[k].mean():.3f}" for k in ("Corr", "TV", "EMD", "ED")) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "readout"):
        s = sub.add_parser(name); s.add_argument("--pkg", required=True); s.add_argument("--setting", choices=list(SETTINGS), required=True)
        s.add_argument("--out", required=True); s.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
        s.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    sub.choices["train"].add_argument("--iters", type=int, default=H.ITERS); sub.choices["train"].add_argument("--seed", type=int, default=0)
    sub.add_parser("report").add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out)
    if a.cmd == "report": report(out); sys.exit()
    pkg = Path(a.pkg)
    for ds in a.datasets:
        if a.cmd == "train": train_one(pkg, ds, a.setting, out, a.device, a.iters, a.seed, print)
        else: readout_one(pkg, ds, a.setting, out, a.device, print)
