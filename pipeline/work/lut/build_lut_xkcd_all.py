"""xkcd version of the 3D boundary table built from ALL kept xkcd sessions
(parts A1, A2, B1, B2 of prepare_xkcd.py together).
Target: p(c | colour) = share of English speakers who would pick basic colour c if asked to choose among the 11.
Responses used: basic name or modifier+basic → one vote for that colour; synonym (317) → one vote split over
the 11 colours by the normalised Bhattacharyya overlaps (sum 1). Other names are dropped.
Weights: sex-balanced over the whole sample (each sex carries half).
h: 5-fold cross-validation by participant (seed 20261018), candidates {1, 1.5, 2, 3, 4, 6};
metric = weighted log loss of held-out
responses (basic/modifier: that colour; synonym: its overlap shares as the target distribution; floor 1e-4).
Model and grid storage: 1-ΔE Lab voxels, Gaussian blur, adaptive widening to n_eff >= 20.
Outputs: data/lut_xkcd.npz, data/lut_xkcd_cv.csv, data/checkpoints_xkcd.md, data/build_xkcd_all_log.md."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.color import rgb2lab

HERE = Path(__file__).parent; D = HERE / "data"
BASIC = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
H_CAND = [1, 1.5, 2, 3, 4, 6]; MIN_N = 20; FLOOR = 1e-4; K = 5; SEED = 20261018
L0, A0, B0 = 0, -100, -120; SHAPE = (102, 211, 231)
log = []
def note(s): log.append(f"- {s}"); print(log[-1], flush=True)

parts = [pd.read_parquet(D / "A1.parquet"), pd.read_parquet(D / "A2.parquet"),
         pd.read_parquet(D / "sealed" / "B1.parquet"), pd.read_parquet(D / "sealed" / "B2.parquet")]
X = pd.concat(parts, ignore_index=True)
note(f"answers in kept sessions (all parts): {len(X):,}; participants: {X.user_id.nunique():,}")
syn = pd.read_csv(D / "synonyms_A1.csv"); syn = syn[syn.included]
SW = syn[[f"bc_{c}" for c in BASIC]].to_numpy(); SW = SW / SW.sum(1, keepdims=True)      # one vote split (sum 1)
SIDX = {n: i for i, n in enumerate(syn.name)}
is_basic = X.basic.notna().to_numpy(); is_syn = X.name.isin(SIDX).to_numpy() & ~is_basic
X = X[is_basic | is_syn].reset_index(drop=True); is_basic = X.basic.notna().to_numpy()
note(f"answers used: {len(X):,} (basic or modifier+basic {is_basic.sum():,}; synonym {(~is_basic).sum():,})")
for s in X.ychrom.unique(): X.loc[X.ychrom == s, "w"] = 0.5 / (X.ychrom == s).sum()     # sex-balanced over everything
T = np.zeros((len(X), 11)); T[np.where(is_basic)[0], X.basic[is_basic].map(BASIC.index).to_numpy()] = 1
T[~is_basic] = SW[X.name[~is_basic].map(SIDX).to_numpy()]                                  # target distribution per answer

def vox(df):
    return np.stack([np.clip(np.round(df.L - L0), 0, SHAPE[0] - 1), np.clip(np.round(df.A - A0), 0, SHAPE[1] - 1),
                     np.clip(np.round(df.B - B0), 0, SHAPE[2] - 1)], 1).astype(int)
def accumulate(idx):
    G = np.zeros((11,) + SHAPE, np.float32); C = np.zeros(SHAPE, np.float32); v = vox(X.iloc[idx]); w = X.w.to_numpy()[idx]
    for k in range(11): np.add.at(G[k], (v[:, 0], v[:, 1], v[:, 2]), T[idx, k] * w)
    np.add.at(C, (v[:, 0], v[:, 1], v[:, 2]), 1); return G, C
def model(G, C, h):
    return np.stack([gaussian_filter(G[k], h, mode="constant") for k in range(11)]), gaussian_filter(C, h, mode="constant") * (2 * np.pi * h * h) ** 1.5
def predict(G, C, h, lab):
    coords = np.stack([lab[:, 0] - L0, lab[:, 1] - A0, lab[:, 2] - B0])
    P = np.full((len(lab), 11), np.nan); N = np.zeros(len(lab)); Hs = np.zeros(len(lab)); todo = np.ones(len(lab), bool)
    for step in range(4):
        hh = h * 2 ** step; Gb, Ne = model(G, C, hh)
        n = map_coordinates(Ne, coords[:, todo], order=1, mode="nearest")
        g = np.stack([map_coordinates(Gb[k], coords[:, todo], order=1, mode="nearest") for k in range(11)], 1)
        ok = (n >= MIN_N) | (step == 3); idx = np.where(todo)[0][ok]
        P[idx] = g[ok] / np.maximum(g[ok].sum(1, keepdims=True), 1e-30); N[idx] = n[ok]; Hs[idx] = hh; todo[idx] = False
        if not todo.any(): break
    return P, N, Hs

# ---- h by 5-fold CV over participants ----
users = X.user_id.unique(); rng = np.random.default_rng(SEED); fold_of = dict(zip(users, rng.permutation(len(users)) % K))
fold = X.user_id.map(fold_of).to_numpy(); rows = []
for f in range(K):
    tr, te = np.where(fold != f)[0], np.where(fold == f)[0]; G, C = accumulate(tr)
    lab = X.iloc[te][["L", "A", "B"]].to_numpy(); w = X.w.to_numpy()[te]; w = w / w.sum()
    for h in H_CAND:
        P, _, _ = predict(G, C, h, lab)
        ll = -np.sum(w * np.sum(T[te] * np.log(np.clip(P, FLOOR, 1)), 1))
        rows.append(dict(fold=f, h=h, logloss=ll)); print(rows[-1], flush=True)
cv = pd.DataFrame(rows); cv.to_csv(D / "lut_xkcd_cv.csv", index=False)
mean = cv.groupby("h").logloss.agg(["mean", "std"]); h = float(mean["mean"].idxmin())
note("CV log loss by h (mean ± sd over 5 folds): " + "; ".join(f"h={k}: {r['mean']:.4f} ± {r['std']:.4f}" for k, r in mean.iterrows()))
note(f"chosen h = {h:g}")
import sys
if "--cv-only" in sys.argv:
    (D / "build_xkcd_all_cv_log.md").write_text("\n".join(log) + "\n"); sys.exit()

# ---- final table on everything ----
G, C = accumulate(np.arange(len(X)))
grid = np.unique(np.array(list(range(0, 256, 5)) + [255]))
R, Gg, Bb = np.meshgrid(grid, grid, grid, indexing="ij"); rgb = np.stack([R.ravel(), Gg.ravel(), Bb.ravel()], 1)
labg = rgb2lab((rgb / 255.0).reshape(-1, 1, 3)).reshape(-1, 3); P, N, Hs = predict(G, C, h, labg)
np.savez_compressed(D / "lut_xkcd.npz", grid=grid, probs=P.reshape(len(grid), len(grid), len(grid), 11).astype(np.float32),
                    n_eff=N.reshape((len(grid),) * 3).astype(np.float32), h_used=Hs.reshape((len(grid),) * 3).astype(np.float32),
                    colours=np.array(BASIC), h=h, synonyms=True)
note(f"grid points widened beyond h: {np.mean(Hs > h):.3%}; n_eff < {MIN_N} after widening: {np.mean(N < MIN_N):.3%}")

def lut(rgbs):
    l = rgb2lab((np.asarray(rgbs, float) / 255).reshape(-1, 1, 3)).reshape(-1, 3); return predict(G, C, h, l)[0]
ramp = lut([[v, v, v] for v in range(256)]); top = [BASIC[i] for i in ramp.argmax(1)]
changes = [(v, top[v - 1], top[v]) for v in range(1, 256) if top[v] != top[v - 1]]
corners = {(0, 0, 0): {"black"}, (255, 255, 255): {"white"}, (255, 0, 0): {"red"}, (0, 255, 0): {"green"}, (0, 0, 255): {"blue"},
           (255, 255, 0): {"yellow"}, (0, 255, 255): {"blue", "green"}, (255, 0, 255): {"purple", "pink"}}
cp = lut(list(corners)); out = ["# Checkpoints — xkcd LUT, all sessions + synonyms (generated by build_lut_xkcd_all.py)", "",
     f"h = {h}, synonyms = True", "", "## Grey ramp (v,v,v): expected black → grey → white with exactly two changes", ""]
out += [f"- change at v={v}: {a} → {b}" for v, a, b in changes]
ok_ramp = len(changes) == 2 and changes[0][1:] == ("black", "grey") and changes[1][1:] == ("grey", "white")
out += ["", f"**ramp pass: {ok_ramp}**", "", "## Corners", "", "| RGB | top | p(top) | expected | pass |", "|---|---|---|---|---|"]
allok = ok_ramp
for (c, exp), p in zip(corners.items(), cp):
    t = BASIC[int(p.argmax())]; allok &= t in exp; out.append(f"| {c} | {t} | {p.max():.2f} | {'/'.join(sorted(exp))} | {t in exp} |")
out += ["", f"**all checkpoints pass: {allok}**"]
(D / "checkpoints_xkcd.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
(D / "build_xkcd_all_log.md").write_text("# build_lut_xkcd_all log (generated)\n\n" + "\n".join(log) + "\n")
