"""Lin, Fortuna, Kulkarni, Stone & Heer 2013, "Selecting Semantically-Resonant Colors for Data Visualization" (EuroVis 32(3)),
word value p(c|v) of §3.1–3.2 (pp.3–4). CPU, resumable.

Stage 1 `hist` (needs no colour-name model): per word, per tile
  - pixels as in the shared rule (page background removed, 0.97 overlay undone) -> CIELAB (D65, skimage),
  - white/black solid-background rule (p.3): "75 % of the border within τ = 3 of white (black)" and "at least two connected
    components" (adjacent pixels belong together when their Lab distance ≤ τ) -> the background is removed,
  - tabulate pixel colours of all tiles of the word in 5×5×5 CIELAB bins -> stored pre-LUT (<out>/<2 hex>/<word>.npz:
    keys, counts; per-tile n_components, bg ('', 'white', 'black'), n_removed).
Stage 2 `p` (needs the colour-name model, see below): eq. (1) KDE over the 20 Tableau-20 candidates C (p.2: "by default our
  method selects colours from the Tableau 20 palette", Fig. 2; RGB values read from the PDF's Fig. 2 bitmap, equal to the
  published Tableau 20), bins ≥ wt = 20 from white (Lab Euclid, bin centres), σ = 0.2, dist = colour-name cosine distance
  [Heer & Stone 2012, eq. 7]; eq. (2) entropy; eq. (3) with the clipart term absent (our shared input is one query per word): p(c|v) ∝ max(sat(c), t)·p(c|v,Tr), t = 0.1 (wc and 1/H(C|v,Tr) are constants over c and cancel on
  normalising; H is stored for the record). Last step (shares): 11 shares = Σ_c p(c|v) · frozen.lut(c). No affinity / Hungarian step (it assigns
  colours across a set of categories, not a word value). The p stage writes p(c|v) (p_c0 … p_c19, the pre-LUT output) and
  q_ columns; to_q.py applies the table to p_c, so a lookup-table alternative does not repeat the KDE.
Fills where the paper is silent:
  1. the colour-name model: the paper cites Heer & Stone's model only; it is supplied as a NameModel (bin -> term-count row).
     c3 model: work/ext/c3/c3_data.json; see DOWNLOADS. Lab bin of a colour = the nearest multiple of 5 (c3_data.json's bin centres lie on multiples of 5); a histogram bin without a row in the model is skipped
     (its mass share is reported as `skipped`); a candidate without a row is an error.
  2. "remove these backgrounds": the components that contain a border pixel within τ of the background colour (white if both
     qualify and white's border share is ≥ black's) are removed; the border = outer ring of the tile's bounding box of
     non-page-background pixels (screenshot tiles can be letterboxed with page colour).
  3. sat(c): HSV saturation of the candidate's sRGB colour (the paper does not define it).
  4. bin position in KDE: the bin centre (multiple of 5) in Lab; T(b) = pixel count.
Colour-name model: work/ext/c3/c3_data.json (StanfordHCI/c3, BSD-3, LICENSE beside it), read by load_c3() exactly as c3.js
c3_init does: color = flat [L,a,b,…] bin centres (8,325 bins), terms (153), T = flat [index, count, …] with index = bin·W + term.
Distance = 1 − c3.color.cosine (raw counts, equal to Heer & Stone eq. 7). DOWNLOADS: none left.
Usage: python lin2013.py hist --roots <pictures root> --out pre_lin [--workers 4]
       python lin2013.py p --pre pre_lin --model work/ext/c3/c3_data.json --out lin_values.parquet"""
import argparse, json, sys, warnings
from multiprocessing import get_context
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import imgcore as I

TAU, BORDER_FRAC, BIN, WT, SIGMA, SAT_FLOOR = 3.0, 0.75, 5.0, 20.0, 0.2, 0.1
TABLEAU20 = np.array([(31, 119, 180), (174, 199, 232), (255, 127, 14), (255, 187, 120), (44, 160, 44), (152, 223, 138),
                      (214, 39, 40), (255, 152, 150), (148, 103, 189), (197, 176, 213), (140, 86, 75), (196, 156, 148),
                      (227, 119, 194), (247, 182, 210), (127, 127, 127), (199, 199, 199), (188, 189, 34), (219, 219, 141),
                      (23, 190, 207), (158, 218, 229)])          # Fig. 2 of the paper, order = tab20 (dark, light) pairs
KOFF = 32                                                         # packs a bin index triple into one int

def rgb2lab(rgb):
    """sRGB 0–255 (…×3, ≥ 2-d) -> CIELAB, D65 (skimage)."""
    from skimage.color import rgb2lab as f
    return f(np.asarray(rgb, float) / 255.0)

def pack(idx): idx = np.asarray(idx, int); return ((idx[..., 0] + KOFF) * 128 + idx[..., 1] + KOFF) * 128 + idx[..., 2] + KOFF
def unpack(k): k = np.asarray(k, int); return np.stack([k // 16384 - KOFF, (k // 128) % 128 - KOFF, k % 128 - KOFF], -1)
def bin_of(lab): return np.rint(np.asarray(lab, float) / BIN).astype(int)      # bin centres at multiples of 5, the grid of c3_data.json
def centre_of(idx): return np.asarray(idx, float) * BIN

def remove_background(lab, valid):
    """lab (H,W,3), valid (H,W) -> (keep mask (H,W), n_components, bg name, n_removed). Paper p.3, fills in module docstring."""
    ys, xs = np.nonzero(valid)
    if len(ys) == 0: return valid.copy(), 0, "", 0
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    lb, vd = lab[y0:y1, x0:x1], valid[y0:y1, x0:x1]; H, W = vd.shape
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nid = np.cumsum(vd.ravel()).reshape(H, W) - 1; n = int(vd.sum()); src, dst = [], []
    for dy, dx in ((0, 1), (1, 0)):
        m = vd[:H - dy, :W - dx] & vd[dy:, dx:] & (np.linalg.norm(lb[:H - dy, :W - dx] - lb[dy:, dx:], axis=-1) <= TAU)
        src.append(nid[:H - dy, :W - dx][m]); dst.append(nid[dy:, dx:][m])
    src, dst = np.concatenate(src), np.concatenate(dst)
    ncomp, comp = connected_components(coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n)), directed=False)
    border = np.zeros((H, W), bool); border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    bb = border[vd]; lab_v = lb[vd]
    if ncomp >= 2:
        share = {nm: float((np.linalg.norm(lab_v[bb] - ref, axis=-1) <= TAU).mean()) for nm, ref in (("white", (100., 0, 0)), ("black", (0., 0, 0)))}
        best = max(share, key=lambda k: (share[k], k == "white"))
        if share[best] >= BORDER_FRAC:
            ref = np.array((100., 0, 0) if best == "white" else (0., 0, 0))
            hit = bb & (np.linalg.norm(lab_v - ref, axis=-1) <= TAU)
            drop = np.isin(comp, np.unique(comp[hit]))
            keep = valid.copy(); sub = keep[y0:y1, x0:x1]; sub[vd] = ~drop
            return keep, int(ncomp), best, int(drop.sum())
    return valid.copy(), int(ncomp), "", 0

def tile_hist(crop):
    """one raw tile crop -> (keys, counts, n_components, bg, n_removed)."""
    valid = ~np.all(crop == I.PAGE_BG, axis=-1)
    if not valid.any(): return np.zeros(0, int), np.zeros(0, int), 0, "", 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); lab = rgb2lab(I.undo_overlay(crop))
    mask, ncomp, bg, removed = remove_background(lab, valid)
    k, c = np.unique(pack(bin_of(lab[mask])), return_counts=True)
    return k, c, int(ncomp), bg, removed

# ---------- colour-name model (Heer & Stone 2012) ----------
class NameModel:
    """T: rows = 5-unit CIELAB bins (idx triples `bins`), columns = colour terms, cells = counts (Heer & Stone §Color-Term
    Count Matrix). cosine distance D_c(a,b) = 1 − cos(T_a, T_b) (their eq. 7)."""
    def __init__(self, bins, T):
        from scipy.sparse import csr_matrix
        self.keys = pack(bins); T = csr_matrix(T, dtype=float); nrm = np.sqrt(np.asarray(T.multiply(T).sum(1)).ravel())
        assert (nrm > 0).all(), "model rows must be non-empty"
        from scipy.sparse import diags
        self.U = diags(1 / nrm) @ T; self.index = {int(k): i for i, k in enumerate(self.keys)}
        self.bins = np.asarray(bins, int)
    def rows(self, keys): return np.array([self.index.get(int(k), -1) for k in keys], int)
    def dist(self, ra, rb): return 1.0 - (self.U[ra] @ self.U[rb].T).toarray()
    def save(self, path): 
        from scipy.sparse import save_npz; np.savez(path, bins=self.bins); save_npz(str(path) + ".U.npz", self.U)
    @classmethod
    def load_c3(cls, path):
        """c3_data.json -> NameModel, as c3.js c3_init: json.color = flat Lab triples (bin centres), json.terms, json.T = flat
        [index, count] pairs with index = bin·W + term (W = number of terms)."""
        from scipy.sparse import coo_matrix
        j = json.loads(Path(path).read_text()); lab = np.array(j["color"], float).reshape(-1, 3); W = len(j["terms"])
        idx = np.array(j["T"][0::2], np.int64); cnt = np.array(j["T"][1::2], float)
        bins = np.rint(lab / BIN).astype(int); assert np.allclose(bins * BIN, lab), "c3 colour centres are not on the 5-unit grid"
        m = cls(bins, coo_matrix((cnt, (idx // W, idx % W)), shape=(len(lab), W)).tocsr()); m.terms = j["terms"]; return m
    @classmethod
    def load(cls, path):
        from scipy.sparse import load_npz
        m = cls.__new__(cls); m.bins = np.load(path)["bins"]; m.keys = pack(m.bins); m.U = load_npz(str(path) + ".U.npz").tocsr()
        m.index = {int(k): i for i, k in enumerate(m.keys)}; return m

def candidate_rows(model, cand=TABLEAU20):
    r = model.rows(pack(bin_of(rgb2lab(cand)))); assert (r >= 0).all(), "a Tableau-20 colour has no row in the name model"; return r

def hsv_saturation(rgb):
    from matplotlib.colors import rgb_to_hsv
    return rgb_to_hsv(np.asarray(rgb, float).reshape(-1, 1, 3) / 255.0)[:, 0, 1]

def kde(keys, counts, model, cand=TABLEAU20, cand_rows=None):
    """eq. (1) normalised over C -> (p (20,) or None, skipped share of the mass of far-from-white bins)."""
    if len(keys) == 0: return None, np.nan
    idx = unpack(keys); far = np.linalg.norm(centre_of(idx) - np.array([100., 0, 0]), axis=-1) >= WT
    keys, counts = keys[far], counts[far].astype(float)
    if len(keys) == 0: return None, np.nan
    r = model.rows(keys); ok = r >= 0; skipped = float(counts[~ok].sum() / counts.sum())
    if not ok.any(): return None, skipped
    cr = candidate_rows(model, cand) if cand_rows is None else cand_rows
    D = model.dist(r[ok], cr); s = (counts[ok][:, None] * np.exp(-0.5 * (D / SIGMA) ** 2)).sum(0)
    return (s / s.sum() if s.sum() > 0 else None), skipped

def word_value(keys, counts, model, cand=TABLEAU20):
    """-> dict p_cand (20,) over C, H entropy (eq. 2), skipped, shares (11,) ; all NaN when the word has no usable bin."""
    p, sk = kde(keys, counts, model, cand)
    if p is None: return dict(p=np.full(len(cand), np.nan), H=np.nan, skipped=sk, shares=np.full(11, np.nan))
    nz = p[p > 0]; H = float(-(nz * np.log(nz)).sum())
    f = np.maximum(hsv_saturation(cand), SAT_FLOOR) * p; f = f / f.sum()      # eq. (3) without the clipart term; constants cancel
    return dict(p=f, H=H, skipped=sk, shares=shares(f, cand))

def shares(p, cand=TABLEAU20):
    """p(c|v) over the candidates (… × 20) → 11 shares, Σ_c p(c|v) · table(c), table selected by WC_LUT; NaN p → NaN."""
    v = np.asarray(p, float) @ I.lut(cand); return v / v.sum(-1, keepdims=True)

def one(args):
    row, out = args
    p = I.out_path(out, row["word"])
    if p.exists(): return row["word"], "skip"
    try: info, im = I.load(row)
    except Exception as e: return row["word"], f"error {e}"
    ks, cs, nc, bg, rm = [], [], [], [], []
    for c in I.tiles(info, im):
        k, n, a, b, r = tile_hist(c); ks.append(k); cs.append(n); nc.append(a); bg.append(b); rm.append(r)
    allk = np.concatenate(ks) if ks else np.zeros(0, int); allc = np.concatenate(cs) if cs else np.zeros(0, int)
    keys, inv = np.unique(allk, return_inverse=True); counts = np.bincount(inv, weights=allc).astype(np.int64) if len(keys) else np.zeros(0, np.int64)
    meta = dict(word=row["word"], image=row["image"], captured_at=row["captured_at"], machine=row["machine"], n_tiles=len(ks))
    I.save_npz_atomic(p, keys=keys.astype(np.int32), counts=counts, tile_ncomp=np.array(nc), tile_bg=np.array(bg, dtype="U5"),
                      tile_removed=np.array(rm), meta=np.array(json.dumps(meta)))
    return row["word"], "ok"

def stage_p(pre, model_path, out):
    import pandas as pd
    model = NameModel.load_c3(model_path) if str(model_path).endswith(".json") else NameModel.load(model_path); rows = []
    for f in sorted(Path(pre).glob("??/*.npz")):
        z = np.load(f); w = json.loads(str(z["meta"]))["word"]; v = word_value(z["keys"].astype(int), z["counts"], model)
        rows.append({"word": w, "H": v["H"], "skipped": v["skipped"], **{f"p_c{i}": x for i, x in enumerate(v["p"])},
                     **{f"q_{c}": x for c, x in zip(I.C11, v["shares"])}})
    I.parquet_atomic(pd.DataFrame(rows), Path(out)); print(len(rows), "words ->", out)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("stage", choices=["hist", "p"]); a.add_argument("--roots", nargs="+"); a.add_argument("--out", default="pre_lin")
    a.add_argument("--workers", type=int, default=1); a.add_argument("--limit", type=int, default=0); a.add_argument("--pre"); a.add_argument("--model"); x = a.parse_args()
    if x.stage == "p": stage_p(x.pre, x.model, x.out); sys.exit()
    d = I.captures(x.roots); d = d.head(x.limit) if x.limit else d
    jobs = [(r, x.out) for r in d.to_dict("records")]; print(f"{len(jobs)} captured words -> {x.out}", flush=True)
    res = map(one, jobs) if x.workers == 1 else get_context("spawn").Pool(x.workers).imap_unordered(one, jobs, chunksize=4)
    k = {"ok": 0, "skip": 0, "error": 0}
    for i, (w, s) in enumerate(res, 1):
        k[s.split()[0]] += 1
        if s.startswith("error"): print(w, s, flush=True)
        if i % 500 == 0: print(f"{i}/{len(jobs)} {k}", flush=True)
    print("done", k)
