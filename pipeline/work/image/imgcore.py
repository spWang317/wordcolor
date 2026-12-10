"""Shared pieces of the image group.

- captures(): every finished word of one or more pictures roots (capture_pkg layout: <root>/<2 hex>/<word>.json + image,
  or the flat pilot layout <root>/<word>.json + <word>.png). A word captured on two machines keeps the earlier
  `captured_at`.
- tile_pixels(): the screenshot pixel rule of the frozen LUT's screenshot version (work/lut/build_lut_screenshot.py
  `tile_pixels`): union of tile rectangles → drop pixels exactly equal to the page background
  (34, 36, 42) → undo Google's 3 % thumbnail overlay, clip(round(p / 0.97), 0, 255). test_image.py checks it against that
  function's source. Per tile here, because Özbal and the referent subset need tiles separately.
- splat(): pixels → sparse histogram on the frozen LUT's 52³ grid with trilinear weights. Because the LUT is read by
  trilinear interpolation on the same grid, Σ_pixels lut(pixel) == Σ_nodes weight · LUT[node] exactly, so the stored
  histogram is the pre-LUT output and gives the same 11 shares as per-pixel lookup. shares_from_splat() reads it with the
  table selected by WC_LUT (frozen.node_probs), so the lookup-table alternatives need no new pass over the pictures.
- tile_shares(): one tile's mean per-pixel table shares. The referent screenshot value needs tiles separately and no
  per-tile histogram is stored, so to_q.py recomputes it from the captures with this function (extract.py stores the
  same numbers as tile_q, with the table of the extraction run).
- lut(), patch_rule(): work/lut/frozen.py — the one shared LUT reader (hash-checked) and patch rule, also used by the
  LLM group and the reference inputs."""
import gzip, hashlib, importlib.util, json, os
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

HERE = Path(__file__).parent; W = HERE.parent; V2 = W.parent
_spec = importlib.util.spec_from_file_location("llm_common", W / "llm/common.py"); LC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LC)
C11 = LC.C11 if hasattr(LC, "C11") else ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
import sys as _sys; _sys.path.insert(0, str(W / "lut")); import frozen as FZ   # noqa: E402
lut = FZ.lut                                                   # rgb (0–255, …×3) → 11 shares, frozen LUT, trilinear
PAGE_BG = np.array([34, 36, 42]); OVERLAY = 0.97; VIEW = (1920, 937)
_Z = FZ.load()["z"]; GRID = _Z["grid"].astype(float); STEP = float(GRID[1] - GRID[0]); NG = len(GRID)
assert np.allclose(np.diff(GRID), STEP), "LUT grid is not uniform"

patch_rule = FZ.patch_rule                                     # the one shared patch rule (work/lut/frozen.py)

# ---------- captures ----------
def _iter_root(root):
    root = Path(root); js = list(root.glob("??/*.json")) or list(root.glob("*.json"))
    for j in js:
        if j.name in ("pace_state.json",): continue
        yield j

def captures(roots):
    """DataFrame word, json, image, captured_at, machine — one row per word (earliest capture when several roots have it)."""
    rows = []
    for r in roots:
        for j in _iter_root(r):
            try: info = json.loads(j.read_text())
            except Exception: continue
            img = j.parent / info.get("image", j.stem + ".png")
            if not img.exists() or "tiles" not in info: continue
            rows.append(dict(word=info.get("word", j.stem), json=str(j), image=str(img), captured_at=info.get("captured_at", ""),
                             machine=info.get("machine", ""), order=info.get("order", "")))
    d = pd.DataFrame(rows, columns=["word", "json", "image", "captured_at", "machine", "order"])
    return d.sort_values(["word", "captured_at"]).drop_duplicates("word", keep="first").reset_index(drop=True)

def load(row):
    info = json.loads(Path(row["json"]).read_text()); im = np.asarray(Image.open(row["image"]).convert("RGB"))
    if (im.shape[1], im.shape[0]) != VIEW: raise ValueError(f"{row['word']}: image size {im.shape[1]}x{im.shape[0]}")
    if info.get("dark_bg", "rgb(34, 36, 42)") != "rgb(34, 36, 42)": raise ValueError(f"{row['word']}: page theme {info.get('dark_bg')}")
    return info, im

def tiles(info, im):
    """tile crops in the json's order; overlapping rectangles are cut separately (each tile is one picture)."""
    out = []
    for x0, y0, x1, y1 in info["tiles"]:
        c = im[int(y0):int(y1), int(x0):int(x1)]
        if c.size: out.append(c)
    return out

def is_page_bg(a):
    """exact page-background test on raw (overlay not yet undone) pixels; a: (…, 3) → (…) bool. The one shared rule."""
    return np.all(np.asarray(a) == PAGE_BG, axis=-1)

def tile_pixels(crop):
    """one tile: drop exact page-background pixels, undo the 0.97 overlay (same steps as build_lut_screenshot.tile_pixels)."""
    px = crop.reshape(-1, 3).astype(np.int32)
    px = px[~is_page_bg(px)]
    return np.clip(np.round(px / OVERLAY), 0, 255).astype(np.int32)

def rathore_input(crop):
    """one raw tile → the picture Rathore's code receives: page background found on the raw tile (is_page_bg), the tile cut
    to the bounding box of its non-background pixels, then the overlay undone. Background is a by-product of cutting tiles
    out of the results page, not part of the picture (the original study read whole pictures). None when no pixel is left."""
    keep = ~is_page_bg(crop)
    if not keep.any(): return None
    r, c = np.flatnonzero(keep.any(1)), np.flatnonzero(keep.any(0))
    return undo_overlay(crop[r[0]:r[-1] + 1, c[0]:c[-1] + 1])

def rathore_box_is_full(crop):
    """True when every row and every column of the tile has a picture pixel — then the bounding box is the whole tile and
    rathore_input(crop) = undo_overlay(crop). (A tile can have a whole-tile box without this; it is then not counted here.)"""
    keep = ~is_page_bg(crop)
    return bool(keep.any(1).all() and keep.any(0).all())

def union_pixels(info, im):
    """all tiles as one pixel set, overlaps counted once — exactly build_lut_screenshot.tile_pixels (used by the test)."""
    m = np.zeros(im.shape[:2], bool)
    for x0, y0, x1, y1 in info["tiles"]: m[int(y0):int(y1), int(x0):int(x1)] = True
    px = im[m].astype(np.int32); px = px[~is_page_bg(px)]
    return np.clip(np.round(px / OVERLAY), 0, 255).astype(np.int32)

# ---------- pre-LUT storage: trilinear splat on the LUT grid ----------
def splat(px):
    """pixels (n×3, 0–255) → (node index int32, weight float32) sparse histogram on the 52³ LUT grid; weights sum to n."""
    if len(px) == 0: return np.zeros(0, np.int32), np.zeros(0, np.float32)
    key = (px[:, 0] << 16) | (px[:, 1] << 8) | px[:, 2]; u, n = np.unique(key, return_counts=True)
    rgb = np.stack([u >> 16, (u >> 8) & 255, u & 255], 1).astype(float)
    f = np.clip(rgb / STEP, 0, NG - 1); i0 = np.minimum(np.floor(f).astype(int), NG - 2); t = f - i0
    idx, wt = [], []
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = (np.where(dr, t[:, 0], 1 - t[:, 0]) * np.where(dg, t[:, 1], 1 - t[:, 1]) * np.where(db, t[:, 2], 1 - t[:, 2])) * n
                idx.append(((i0[:, 0] + dr) * NG + (i0[:, 1] + dg)) * NG + (i0[:, 2] + db)); wt.append(w)
    idx = np.concatenate(idx); wt = np.concatenate(wt); keep = wt > 0
    ui, inv = np.unique(idx[keep], return_inverse=True); ws = np.bincount(inv, weights=wt[keep])
    return ui.astype(np.int32), ws.astype(np.float32)

def shares_from_splat(idx, w, probs=None):
    """11 shares of a splat histogram under a LUT on the same grid (default: the table selected by WC_LUT, read at its grid nodes)."""
    if probs is None: probs = FZ.node_probs()
    if len(idx) == 0 or w.sum() == 0: return np.full(11, np.nan)
    v = (w.astype(np.float64)[:, None] * probs[idx]).sum(0); return v / v.sum()

# ---------- Özbal et al. 2011: the 125-colour palette ----------
Q125 = np.array([0, 64, 128, 191, 255])                       # Özbal p.5–6: every channel in {0, 64, 128, 191, 255}
def q125(px):
    """pixels (n×3, 0–255) → counts over the 125 palette colours (nearest palette colour; the grid is separable, so the
    Euclidean nearest colour is the per-channel nearest level). Index = (r·5 + g)·5 + b."""
    if len(px) == 0: return np.zeros(125, np.int64)
    k = np.abs(px[:, :, None] - Q125[None, None, :]).argmin(-1)
    return np.bincount((k[:, 0] * 5 + k[:, 1]) * 5 + k[:, 2], minlength=125)
def lut125():
    """the 125 palette colours read once by the frozen LUT (→ 11 colours; replaces Özbal's unpublished 125 → 11 table)."""
    g = np.stack(np.meshgrid(Q125, Q125, Q125, indexing="ij"), -1).reshape(-1, 3)
    return lut(g)

def tile_shares(crop):
    """one tile → mean per-pixel table shares of its pixels (shared tile rule); NaN when no pixel is left. (pixels n,)"""
    px = tile_pixels(crop); return (lut(px).mean(0) if len(px) else np.full(11, np.nan)), len(px)

def undo_overlay(crop):
    """Google's 3 % thumbnail overlay undone on a raw tile (same formula as tile_pixels, without background removal)."""
    return np.clip(np.round(crop.astype(np.int32) / OVERLAY), 0, 255).astype(np.uint8)

# ---------- small io helpers ----------
def shard(word): return hashlib.md5(word.encode()).hexdigest()[:2]
def out_path(base, word, suffix=".npz"): return Path(base) / shard(word) / f"{word}{suffix}"
def save_npz_atomic(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + f".part{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays); os.replace(tmp, path)
def parquet_atomic(df, path):
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + f".part{os.getpid()}")
    df.to_parquet(tmp, index=False); os.replace(tmp, path)
