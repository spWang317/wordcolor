"""comp-syn (Guilbeault, Nadler, Chu, Lo Sardo, Kar & Desikan 2020, Cognition 202, p.3 §2.4) on the shared screenshot tiles.
CPU, resumable (same layout / flags as extract.py).

Published method (paper §2.4; authors' code work/ext/compsyn/comp-syn, MIT, imported by path, not copied):
  per image  : sRGB pixel -> JzAzBz (Safdar et al. 2017) -> density in "eight evenly segmented regions" of JzAzBz
               (authors' defaults analysis.py default_color_params: num_bins = 8, Jz 0–0.167, Az −0.1–0.11, Bz −0.156–0.115;
               color.bin_img uses int(num_bins ** (1/3)) = 2 bins per axis, i.e. 2×2×2 = 8 regions — NOT 8³ = 512),
  per word   : mean of the per-image distributions (images whose distribution is NaN are dropped, analysis.py).
  The authors' functions called here: compsyn.color.color_distribution (-> rgb_array_to_jzazbz_array, bin_img).

Our changes: input = our Google-screenshot tiles, per tile = one image (tile_pixels: page-background pixels removed,
0.97 overlay undone); last step: the word's mean distribution is turned into 11 shares by reading each region's centre colour
(JzAzBz -> sRGB) through frozen.lut, weighted by the region's mass (same treatment as Özbal's 125-colour palette).
Fills where the paper is silent / the authors' file is unavailable:
  1. jzazbz_array.npy (authors' 256³×3 sRGB -> JzAzBz table, Google Drive, not in the repo) is rebuilt from the published
     JzAzBz definition (Safdar et al. 2017, white = 100 cd/m²). Check: its gamut ranges reproduce the authors' bounds
     (Jz max 0.1672 vs 0.167; Az −0.0929..0.1090 vs −0.1..0.11; Bz −0.1563..0.1152 vs −0.156..0.115).
  2. no 300×300 anti-aliased resize (paper p.3: efficiency step, "details of compression … do not affect our results").
  3. region centres outside the sRGB gamut are clipped to [0,1] before the lookup.
Stored pre-LUT (<out>/<2 hex>/<word>.npz): tile_dist (T, nb) per-tile distribution (NaN = dropped), mean_dist (nb,), meta.

Inputs: no download required. Optional cross-check only — the authors' jzazbz_array.npy
(https://drive.google.com/file/d/1wspjIBzzvO-ZQbiQs3jgN4UETMxTVD2c/view, ~400 MB, licence = repo's MIT for code, array's
terms not stated) to confirm item 1 entry by entry.
Usage: python compsyn_method.py --roots <pictures root> [...] --out pre_compsyn [--workers 4] [--limit N]"""
import argparse, json, os, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import imgcore as I

COMPSYN = I.W / "ext/compsyn/comp-syn"
PARAMS = dict(num_bins=8, num_channels=3, Jz_min=0.0, Jz_max=0.167, Az_min=-0.1, Az_max=0.11, Bz_min=-0.156, Bz_max=0.115)  # analysis.py defaults
CACHE = HERE / "cache" / "jzazbz_array_safdar2017.npy"

# ---------- JzAzBz (Safdar et al. 2017) ----------
_M1 = np.array([[0.41478972, 0.579999, 0.0146480], [-0.2015100, 1.120649, 0.0531008], [-0.0166008, 0.264800, 0.6684799]])
_M2 = np.array([[0.5, 0.5, 0], [3.524000, -4.066708, 0.542708], [0.199076, 1.096799, -1.295875]])
_N, _P, _C1, _C2, _C3 = 2610 / 16384, 1.7 * 2523 / 32, 3424 / 4096, 2413 / 128, 2392 / 128
_B, _G, _D, _D0 = 1.15, 0.66, -0.56, 1.6295499532821566e-11
_SRGB = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
WHITE_NITS = 100.0

def srgb_to_jzazbz(rgb):
    """sRGB 0–255 (…×3) -> JzAzBz, D65 white at 100 cd/m²."""
    c = np.asarray(rgb, float) / 255; lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    X = lin @ _SRGB.T * WHITE_NITS
    xp = np.stack([_B * X[..., 0] - (_B - 1) * X[..., 2], _G * X[..., 1] - (_G - 1) * X[..., 0], X[..., 2]], -1)
    t = (np.maximum(xp @ _M1.T, 0) / 1e4) ** _N; lms = ((_C1 + _C2 * t) / (1 + _C3 * t)) ** _P
    i = lms @ _M2.T; jz = (1 + _D) * i[..., 0] / (1 + _D * i[..., 0]) - _D0
    return np.stack([jz, i[..., 1], i[..., 2]], -1)

def jzazbz_to_srgb(jab):
    """inverse of srgb_to_jzazbz, result in 0–1 sRGB, not clipped."""
    jab = np.asarray(jab, float); jz = jab[..., 0] + _D0; iz = jz / (1 + _D - _D * jz)
    lms_p = np.stack([iz, jab[..., 1], jab[..., 2]], -1) @ np.linalg.inv(_M2).T
    t = np.maximum(lms_p, 0) ** (1 / _P); lms = 1e4 * (np.maximum(t - _C1, 0) / (_C2 - _C3 * t)) ** (1 / _N)
    xp = lms @ np.linalg.inv(_M1).T; Z = xp[..., 2]; X = (xp[..., 0] + (_B - 1) * Z) / _B; Y = (xp[..., 1] + (_G - 1) * X) / _G
    lin = np.stack([X, Y, Z], -1) @ np.linalg.inv(_SRGB).T / WHITE_NITS
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.sign(lin) * np.abs(lin) ** (1 / 2.4) - 0.055)

def build_array(path=CACHE):
    """the authors' jzazbz_array.npy layout: array[r, g, b] -> (Jz, Az, Bz), float64 (256,256,256,3)."""
    path = Path(path)
    if path.exists(): return path
    g = np.arange(256); out = np.empty((256, 256, 256, 3))
    for r in range(256):
        grid = np.stack([np.full((256, 256), r), *np.meshgrid(g, g, indexing="ij")], -1)
        out[r] = srgb_to_jzazbz(grid)
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + f".part{os.getpid()}.npy"); np.save(tmp, out); os.replace(tmp, path)
    return path

_CS = []
def authors_color():
    """compsyn.color imported by path; its jzazbz array = our rebuilt table (env var COMPSYN_JZAZBZ_ARRAY)."""
    if not _CS:
        os.environ.setdefault("COMPSYN_JZAZBZ_ARRAY", str(build_array()))
        sys.path.insert(0, str(COMPSYN)); import compsyn.color as C; _CS.append(C)
    return _CS[0]

def tile_distribution(px):
    """pixels (n×3 int) of one tile -> authors' per-image distribution over num_bins regions (NaN if no valid pixel)."""
    if len(px) == 0: return np.full(PARAMS["num_bins"], np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = authors_color().color_distribution(img_rgb=px.reshape(-1, 1, 3), colorspace="jzazbz", **PARAMS)
    return np.asarray(d, float)

def word_distribution(tile_dist):
    """mean over images, NaN images dropped (analysis.compute_color_distributions)."""
    ok = ~np.isnan(tile_dist).any(1)
    return tile_dist[ok].mean(0) if ok.any() else np.full(tile_dist.shape[1], np.nan)

def region_centres(p=PARAMS):
    """JzAzBz centre of every region, in np.ravel order of histogramdd (Jz-major), per authors' int(num_bins**(1/3)) per axis."""
    k = int(p["num_bins"] ** (1.0 / p["num_channels"]))
    ax = [(np.linspace(lo, hi, k + 1)[:-1] + np.linspace(lo, hi, k + 1)[1:]) / 2 for lo, hi in
          ((p["Jz_min"], p["Jz_max"]), (p["Az_min"], p["Az_max"]), (p["Bz_min"], p["Bz_max"]))]
    return np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)

def centre_rgb():
    return np.clip(jzazbz_to_srgb(region_centres()), 0, 1) * 255

def shares(mean_dist):
    """11 shares = Σ_region mass · frozen.lut(region centre colour); mass = density (equal-volume regions) normalised."""
    if np.isnan(mean_dist).any() or mean_dist.sum() <= 0: return np.full(11, np.nan)
    w = mean_dist / mean_dist.sum(); v = w @ I.lut(centre_rgb()); return v / v.sum()

def one(args):
    row, out = args
    p = I.out_path(out, row["word"])
    if p.exists(): return row["word"], "skip"
    try: info, im = I.load(row)
    except Exception as e: return row["word"], f"error {e}"
    td = np.array([tile_distribution(I.tile_pixels(c)) for c in I.tiles(info, im)]).reshape(-1, PARAMS["num_bins"])
    meta = dict(word=row["word"], image=row["image"], captured_at=row["captured_at"], machine=row["machine"], n_tiles=len(td),
                n_used=int((~np.isnan(td).any(1)).sum()), params=PARAMS)
    I.save_npz_atomic(p, tile_dist=td, mean_dist=word_distribution(td), meta=np.array(json.dumps(meta)))
    return row["word"], "ok"

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--roots", nargs="+", required=True); a.add_argument("--out", default="pre_compsyn")
    a.add_argument("--workers", type=int, default=1); a.add_argument("--limit", type=int, default=0); x = a.parse_args()
    d = I.captures(x.roots); d = d.head(x.limit) if x.limit else d
    build_array(); jobs = [(r, x.out) for r in d.to_dict("records")]; print(f"{len(jobs)} captured words -> {x.out}", flush=True)
    res = map(one, jobs) if x.workers == 1 else get_context("spawn").Pool(x.workers).imap_unordered(one, jobs, chunksize=4)
    k = {"ok": 0, "skip": 0, "error": 0}
    for i, (w, s) in enumerate(res, 1):
        k[s.split()[0]] += 1
        if s.startswith("error"): print(w, s, flush=True)
        if i % 500 == 0: print(f"{i}/{len(jobs)} {k}", flush=True)
    print("done", k)
