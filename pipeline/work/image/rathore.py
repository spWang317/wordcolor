"""Rathore et al. 2020 (IEEE TVCG 26(1); arXiv 1908.00220) — Sector + Category model with the authors' fixed weights.
Definitions follow the authors' code, because the weights were fitted with it:
  per tile: resize to 100×100 (skimage `resize`, anti_aliasing=True, mode='reflect') → `rgb2lab`;
  region i1 = centre window lab[27:72, 27:72]; region i6 = figure region from active contour (MATLAB `activecontour`,
  500 iterations, start = whole image) — replaced by skimage `morphological_chan_vese`, 500 iterations, start = whole image
  inside a 1-pixel border (a Python Chan-Vese in place of MATLAB);
  sector feature (ΔL = 40, Δr = 40, Δh = 40°) for UW-58 colour j over a region = share of the region's pixels with
  (|L − L_j| ≤ 40 and |C − C_j| ≤ 40 and |θ − θ_j| ≤ 40°) or (|L − L_j| ≤ 40 and |C − C_j| ≤ 2.5), θ = degrees(atan2(b, a))
  without wrap-around (as the authors' code);
  category feature over i1 = share of pixels whose Parraga colour category equals UW-58 colour j's category
  (`Category.csv`, values below);
  estimate â_j = 0.13629966 + 0.13731228·sector(i1)_j + 0.12712168·sector(i6)_j + 0.31100729·category(i1)_j
  (`getWeightsAllFruits.ipynb`, features 54 · 179 · 180).
The picture given to the code is the tile cut to the bounding box of its non-page-background pixels, overlay undone
(imgcore.rathore_input): the page background is a by-product of cutting tiles out of the results page, and the original
study read whole pictures; the authors' processing itself is unchanged. A tile with no picture pixel has no features (NaN).
Other target colour sets (BCP-37 for the reproduction of Exp. 3) pass `targets` (CIELAB) and `category` (Parraga numbers).
UW-58 colours: gpt-cca repository `experiments/data/uw58.json` (MIT; Rathore's UW-58 set, sRGB 0–1)."""
import json, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent; W = HERE.parent
WEIGHTS = (0.13629966, 0.13731228, 0.12712168, 0.31100729)
# Category.csv of the authors' repository: Parraga category number (1–11) of each UW-58 colour, in UW-58 order
CATEGORY = np.array([2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 2, 2, 2, 3, 3, 4, 2, 2, 2, 2, 1, 2, 11, 9, 9, 9, 10, 8, 4, 4, 4, 4, 1, 1, 1, 1,
                     8, 8, 7, 8, 8, 6, 5, 5, 1, 1, 1, 1, 7, 7, 6, 6, 6, 5, 1, 1, 7, 6])
def uw58_rgb():
    t = (W / "ext/gptcca/gpt-cca-main/experiments/data/uw58.json").read_text()
    m = re.search(r"var\s+uw_58\s*=\s*(\{.*?\})\s*;", t, re.S); d = json.loads(m.group(1))
    return np.array([[d[str(k)]["r"], d[str(k)]["g"], d[str(k)]["b"]] for k in range(58)], float)   # 0–1

_T = {}
def targets_from_lab(lab):
    lab = np.asarray(lab, float); return dict(L=lab[:, 0], C=np.hypot(lab[:, 1], lab[:, 2]), H=np.degrees(np.arctan2(lab[:, 2], lab[:, 1])))
def _targets():
    if not _T:
        from skimage.color import rgb2lab
        _T.update(targets_from_lab(rgb2lab(uw58_rgb().reshape(-1, 1, 3)).reshape(-1, 3)))
    return _T

def sector(lab_px, T=None):
    """lab_px (n×3) → sector features (share of pixels within the tolerance of each target colour; UW-58 by default)."""
    T = _targets() if T is None else T
    if len(lab_px) == 0: return np.full(len(T["L"]), np.nan)
    L, C, H = lab_px[:, 0:1], np.hypot(lab_px[:, 1:2], lab_px[:, 2:3]), np.degrees(np.arctan2(lab_px[:, 2:3], lab_px[:, 1:2]))
    dL, dC, dH = np.abs(L - T["L"]), np.abs(C - T["C"]), np.abs(H - T["H"])
    hit = ((dL <= 40) & (dC <= 40) & (dH <= 40)) | ((dL <= 40) & (dC <= 2.5))
    return hit.mean(0)

def features(tile_rgb, categorise=None, targets=None, category=None):
    """one picture (uint8 h×w×3) → dict of vectors over the target colours (UW-58 by default): sec_i1, sec_i6, cat_i1
    (NaN when no categoriser is given). targets = targets_from_lab(Lab of the set), category = their Parraga numbers."""
    category = CATEGORY if category is None else np.asarray(category)
    from skimage.transform import resize
    from skimage.color import rgb2lab, rgb2gray
    from skimage.segmentation import morphological_chan_vese
    im = resize(tile_rgb, (100, 100), anti_aliasing=True, mode="reflect")            # float 0–1
    lab = rgb2lab(im)
    i1 = lab[27:72, 27:72].reshape(-1, 3)
    init = np.zeros((100, 100), np.int8); init[1:-1, 1:-1] = 1
    m = morphological_chan_vese(rgb2gray(im), num_iter=500, init_level_set=init).astype(bool)
    out = dict(sec_i1=sector(i1, targets), sec_i6=sector(lab[m], targets), i6_pixels=np.array(int(m.sum())))
    if categorise is None: out["cat_i1"] = np.full(len(category), np.nan)
    else:
        cat = categorise(im)[27:72, 27:72].reshape(-1)                                # Parraga numbers 1–11 per pixel
        out["cat_i1"] = (cat[:, None] == category[None, :]).mean(0)
    return out

def estimate(sec_i1, sec_i6, cat_i1):
    """â_j for one tile (58,) — NaN wherever a feature is NaN (e.g. an empty figure region)."""
    w0, w1, w2, w3 = WEIGHTS
    return w0 + w1 * np.asarray(sec_i1) + w2 * np.asarray(sec_i6) + w3 * np.asarray(cat_i1)

_BRAD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
_W65, _W50 = np.array([0.95047, 1.0, 1.08883]), np.array([0.96422, 1.0, 0.82521])
_SRGB = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_ADAPT = np.linalg.inv(_BRAD) @ np.diag((_BRAD @ _W50) / (_BRAD @ _W65)) @ _BRAD

def lab8_matlab(img_u8):
    """MATLAB applycform(uint8 image, makecform('srgb2lab')) as the authors ran it: sRGB → XYZ (D65) → Bradford to D50 →
    CIELAB (D50) → 8-bit encoding (L·255/100, a + 128, b + 128), rounded. Checked: with it the NICE categoriser reproduces
    the authors' Category.csv for all 58 UW-58 colours (OpenCV's D65 Lab, used by the repository's Python port: 55)."""
    c = np.asarray(img_u8, float) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    t = (c @ _SRGB.T @ _ADAPT.T) / _W50
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    L, a, b = 116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])
    return np.clip(np.round(np.stack([L * 255 / 100, a + 128, b + 128], -1)), 0, 255)

def categorise_parraga():
    """the Parraga & Akbarinia (2016) categoriser (NICE; github.com/ArashAkbarinia/ColourCategorisation, Apache-2.0) as the
    authors' getCategories.m calls it: imresize → rgb2belonging(uint8, 'lab') → belonging2naming (argmax over the 11
    ellipsoids, numbers 1–11 in the order G B Pp Pk R O Y Br Gr W Bl = the numbering of Category.csv; a pixel whose maximum
    belonging is 0 → -1). MATLAB is not free, so: the ellipsoids from the repository's lab_ellipsoid_params.mat
    (identical to the .mat bundled in Rathore's repository), the belonging function of the authors' Python port
    (all_ellipsoids_evaluate_belonging), and MATLAB's own sRGB → Lab conversion (lab8_matlab). The resized image is
    rounded to uint8 as MATLAB's imresize on a uint8 image returns. No substitute is used."""
    import importlib.util, scipy.io
    root = W / "ext/parraga/ColourCategorisation"
    if not (root / "python/rgb2belonging.py").exists():
        raise SystemExit(f"Parraga categoriser not found at {root} — download it first")
    spec = importlib.util.spec_from_file_location("parraga_rgb2belonging", root / "python/rgb2belonging.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    E = scipy.io.loadmat(root / "matlab/data/mats/lab_ellipsoid_params.mat")["ColourEllipsoids"]
    def categorise(im01):
        img = np.clip(np.round(np.asarray(im01) * 255), 0, 255)
        B = mod.all_ellipsoids_evaluate_belonging(lab8_matlab(img), E)
        num = B.argmax(-1) + 1; num[B.max(-1) == 0] = -1
        return num
    return categorise
