"""The one shared reader of the 3D colour-naming lookup table and the one shared patch rule (the same function at every
pipeline point — LLM answers, image methods, reference inputs).
- lut(rgb): RGB (0–255, any shape …×3) → 11 shares, trilinear on the table grid; the file is hash-checked against
  spec/frozen.json.
- patch_rule(scores, patch_lut): Σ clip(score, 0) × table shares of each patch, then sum 1. A row whose clipped scores are
  all 0 → a row of zeros ("no signal"); callers that need "no value" there (reference inputs) convert it themselves.
- node_probs(): the selected table's 11 shares at the 52³ grid nodes ((52³, 11), np.ravel order) — what a histogram stored on
  the grid (image/imgcore.splat) is read with. For the three table files these are the stored nodes, so reading a grid
  histogram equals per-pixel lookup; v1 has no grid, so its rule is evaluated at the nodes and read like a table (between
  nodes the one-hot shares are interpolated; per-colour calls of lut() stay one-hot).
Sensitivity runs (Table 4, lookup-table row) select another table with the environment variable WC_LUT before any import:
  WC_LUT=xkcd  the xkcd version alone        WC_LUT=w2c  the w2c version alone
  WC_LUT=v1    the v1 study's (PLOS ONE) one-dimensional classifier (hue angle / lightness thresholds, one-hot, no brown)
Unset or WC_LUT=main → the frozen main table."""
import hashlib, json, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
_SPEC = json.loads((HERE.parent / "design/spec/frozen.json").read_text())
VARIANT = os.environ.get("WC_LUT", "main")
_FILES = {"main": ("data/lut_merged.npz", _SPEC["lut_merged.npz_sha256"]),
          "xkcd": ("data/lut_xkcd.npz", _SPEC["lut_alternatives"]["lut_xkcd.npz_sha256"]),
          "w2c": ("data/lut_w2c.npz", _SPEC["lut_alternatives"]["lut_w2c.npz_sha256"])}
if VARIANT not in list(_FILES) + ["v1"]: raise SystemExit(f"WC_LUT={VARIANT!r}: use main, xkcd, w2c or v1")
PATH = HERE / _FILES.get(VARIANT, _FILES["main"])[0]
SHA = _FILES.get(VARIANT, _FILES["main"])[1]
_F = {}

def load():
    if not _F:
        from scipy.interpolate import RegularGridInterpolator
        assert hashlib.sha256(PATH.read_bytes()).hexdigest() == SHA, f"{PATH.name} is not the frozen file"
        z = np.load(PATH); g = z["grid"].astype(float)
        _F["z"] = z; _F["f"] = [RegularGridInterpolator((g, g, g), z["probs"][..., k]) for k in range(11)]
    return _F

def _v1(rgb):
    """One-hot 11 shares from the v1 study's thresholds: achromatic by lightness, chromatic by hue angle."""
    import sys; sys.path.insert(0, str(HERE))
    from v1_1d_constants import CHROMA_THRESHOLD, HUE_RANGES, LIGHT_RANGES, rgb_to_lch
    C11 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
    px = np.clip(np.rint(np.asarray(rgb, float)), 0, 255).reshape(-1, 3).astype(np.uint8)
    lch = rgb_to_lch(px); L, C, H = np.clip(lch[:, 0], 0, 100), lch[:, 1], lch[:, 2]   # L of pure white rounds just above 100
    out = np.zeros((len(px), 11))
    for c, (lo, hi) in LIGHT_RANGES.items():
        m = (C < CHROMA_THRESHOLD) & (L >= lo) & (L <= hi) & (out.sum(1) == 0); out[m, C11.index(c)] = 1
    for c, rs in HUE_RANGES.items():
        for lo, hi in rs:
            m = (C >= CHROMA_THRESHOLD) & (H >= lo) & (H <= hi) & (out.sum(1) == 0); out[m, C11.index(c)] = 1
    return out.reshape(np.asarray(rgb).shape[:-1] + (11,))

def lut(rgb):
    if VARIANT == "v1": return _v1(rgb)
    F = load(); rgb = np.asarray(rgb, float); return np.stack([f(rgb) for f in F["f"]], -1)

def node_probs():
    if "nodes" not in _F:
        if VARIANT == "v1":
            g = load()["z"]["grid"].astype(float); _F["nodes"] = _v1(np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)).reshape(-1, 11)
        else: _F["nodes"] = load()["z"]["probs"].reshape(-1, 11).astype(np.float64)
    return _F["nodes"]

def patch_rule(scores, patch_lut):
    s = np.clip(np.asarray(scores, float), 0, None); v = s @ patch_lut; tot = v.sum(-1, keepdims=True)
    return np.where(tot > 0, v / np.where(tot > 0, tot, 1), 0.0)
