"""Checks of comp-syn and Lin 2013 (CPU, pilot tiles + synthetic cases). Run: /opt/anaconda3/bin/python test_compsyn_lin.py [scratch dir]
1 JzAzBz: forward/inverse round trip; gamut ranges inside the authors' bounds; the authors' bin_img = 2 bins per axis
2 comp-syn: authors' color_distribution on synthetic pixels (pure colour -> one region, sums = density, NaN on empty); word mean
3 comp-syn shares: sum 1, red-ish pixels -> more red than blue; extraction of a pilot word is resumable
4 Lin background rule: white background with a red square removed; no background -> untouched; single component -> untouched;
  black background; border share < 75 % -> untouched
5 Lin KDE / eq. (3) with a SYNTHETIC name model (test only; not the Heer & Stone model): p sums 1, red histogram -> red candidates,
  saturation floor, bins near white ignored, no usable bin -> NaN
6 Lin extraction on pilot tiles + p stage end to end (synthetic model); the table step from the stored p_c equals the q_ columns"""
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import imgcore as I, compsyn_method as CM, lin2013 as L
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp()); OUT.mkdir(parents=True, exist_ok=True)
CM.CACHE = OUT / "jzazbz_array.npy"; PILOT = I.W / "pilot/shots_keha"

# 1
rgb = np.random.default_rng(0).integers(0, 256, (3000, 3)).astype(float)
assert np.abs(CM.jzazbz_to_srgb(CM.srgb_to_jzazbz(rgb)) * 255 - rgb).max() < 1e-6
cube = CM.srgb_to_jzazbz(np.stack(np.meshgrid(*[np.arange(0, 256, 15)] * 3, indexing="ij"), -1).reshape(-1, 3)); P = CM.PARAMS
assert cube[:, 0].max() <= P["Jz_max"] + 1e-3 and cube[:, 0].min() >= P["Jz_min"] - 1e-9
tol = 1e-3      # the authors' bounds are rounded: sRGB white (Jz 0.16717) and blue (Bz −0.15632) lie 2–3e-4 outside and are dropped by histogramdd
assert cube[:, 1].min() >= P["Az_min"] - tol and cube[:, 1].max() <= P["Az_max"] + tol and cube[:, 2].min() >= P["Bz_min"] - tol and cube[:, 2].max() <= P["Bz_max"] + tol
w = CM.tile_distribution(np.tile([255, 255, 255], (10, 1))); assert np.isnan(w).all()      # authors' behaviour: out-of-range pixels not counted, empty -> NaN
print("1 ok: JzAzBz round trip; sRGB gamut inside the authors' Jz/Az/Bz bounds (max Jz %.4f, Az %.4f..%.4f, Bz %.4f..%.4f)" % (
    cube[:, 0].max(), cube[:, 1].min(), cube[:, 1].max(), cube[:, 2].min(), cube[:, 2].max()))
import numpy as _np
assert int(P["num_bins"] ** (1.0 / 3)) == 2 and len(CM.region_centres()) == 8

# 2 authors' function on synthetic pixels; the table is built once (400 MB) in the scratch dir
red = np.tile([200, 20, 20], (50, 1)); blue = np.tile([20, 20, 200], (50, 1))
dr, db = CM.tile_distribution(red), CM.tile_distribution(blue)
assert (dr > 0).sum() == 1 and (db > 0).sum() == 1 and (dr.argmax() != db.argmax()), (dr, db)
assert abs(dr.sum() * (np.prod([(P[k + "_max"] - P[k + "_min"]) / 2 for k in ("Jz", "Az", "Bz")])) - 1) < 1e-9
assert np.isnan(CM.tile_distribution(np.zeros((0, 3), int))).all()
td = np.stack([dr, db, np.full(8, np.nan)]); wm = CM.word_distribution(td); assert np.allclose(wm, (dr + db) / 2)
print("2 ok: authors' color_distribution (2 bins per axis = 8 regions); density·volume = 1; empty tile NaN; word mean drops NaN tiles")

# 3
s = CM.shares(wm); assert abs(s.sum() - 1) < 1e-9
mix = CM.shares(CM.word_distribution(np.stack([CM.tile_distribution(np.tile([200, 20, 20], (80, 1)))])))
assert mix[I.C11.index("red")] > mix[I.C11.index("blue")]
pre = OUT / "pre_cs"; shutil.rmtree(pre, ignore_errors=True); row = I.captures([PILOT]).iloc[0]
assert CM.one((row, pre))[1] == "ok" and CM.one((row, pre))[1] == "skip"
z = np.load(I.out_path(pre, row["word"])); assert z["mean_dist"].shape == (8,) and abs(np.nansum(CM.shares(z["mean_dist"])) - 1) < 1e-9
print("3 ok: shares sum 1; red pixels -> red > blue; pilot word '%s' extracted, rerun skipped; mean_dist %s" % (row["word"], z["mean_dist"].round(1)))

# 4 Lin background rule on synthetic tiles
def img(bg, fg, h=60, w=80, box=(20, 40, 25, 55)):
    a = np.zeros((h, w, 3), np.uint8); a[:] = bg; y0, y1, x0, x1 = box; a[y0:y1, x0:x1] = fg; return a
k, c, nc, bg, rm = L.tile_hist(img((255, 255, 255), (200, 20, 20)))
assert bg == "white" and nc == 2 and rm == 60 * 80 - 20 * 30 and c.sum() == 20 * 30, (bg, nc, rm, c.sum())
k, c, nc, bg, rm = L.tile_hist(img((0, 0, 0), (200, 20, 20))); assert bg == "black" and c.sum() == 600
k, c, nc, bg, rm = L.tile_hist(np.full((40, 40, 3), 255, np.uint8) - 1); assert bg == "" and nc == 1 and c.sum() == 1600      # one component
k, c, nc, bg, rm = L.tile_hist(img((120, 130, 140), (200, 20, 20))); assert bg == "" and nc == 2 and c.sum() == 4800             # border not white/black
half = img((255, 255, 255), (200, 20, 20)); half[:, :55] = (90, 90, 200)                                                        # white share of border < 75 %
k, c, nc, bg, rm = L.tile_hist(half); assert bg == "" and c.sum() == 4800
pg = img((255, 255, 255), (200, 20, 20)); pg[:, :10] = I.PAGE_BG                                                                 # letterboxed: page colour excluded, border of the rest used
k, c, nc, bg, rm = L.tile_hist(pg); assert bg == "white" and c.sum() == 600
print("4 ok: white / black solid background removed; single component, grey border, < 75 % border, untouched; page-colour letterbox ignored")

# 5 Lin KDE with a synthetic name model: every in-gamut 5-unit Lab bin gets a term distribution (soft assignment to 8 anchors)
anch = {"red": (200, 20, 20), "green": (30, 160, 50), "blue": (30, 60, 200), "yellow": (240, 220, 40), "orange": (250, 130, 20),
        "purple": (140, 60, 170), "grey": (128, 128, 128), "brown": (130, 80, 40)}
alab = L.rgb2lab(np.array(list(anch.values()), float))
cube8 = np.stack(np.meshgrid(*[np.arange(0, 256, 3)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(float)
cube8 = np.concatenate([cube8, L.TABLEAU20.astype(float)])                    # model bins = every bin touched by the sRGB cube
ing = None; grid = (np.unique(L.pack(L.bin_of(L.rgb2lab(cube8))), return_counts=False)); grid = L.unpack(grid) * 5.0
Dm = np.linalg.norm(grid[:, None] - alab[None], axis=-1); Tm = np.exp(-Dm / 15.0); Tm /= Tm.sum(1, keepdims=True)
model = L.NameModel(L.bin_of(grid), Tm)
cr = L.candidate_rows(model)
def hist_of(rgbs):
    lab = L.rgb2lab(np.asarray(rgbs, float)); k, n = np.unique(L.pack(L.bin_of(lab)), return_counts=True); return k, n
k, n = hist_of(np.tile([200, 20, 20], (200, 1)))
v = L.word_value(k, n, model)
assert abs(v["p"].sum() - 1) < 1e-9 and abs(v["shares"].sum() - 1) < 1e-9
top = int(v["p"].argmax()); assert L.TABLEAU20[top][0] > 180 and L.TABLEAU20[top][1] < 120, L.TABLEAU20[top]
q = v["shares"]; assert q[I.C11.index("red")] > q[I.C11.index("blue")]
# saturation floor: a grey histogram -> grey candidates keep weight (floor 0.1, not 0)
kg, ng = hist_of(np.tile([120, 120, 120], (200, 1))); vg = L.word_value(kg, ng, model); g15 = 14
assert vg["p"][g15] > 0 and L.hsv_saturation(L.TABLEAU20)[g15] == 0
# entropy relation: the product with max(sat, t) is applied after normalisation; H equals −Σ p ln p of the KDE
p0, _ = L.kde(k, n, model); assert abs(v["H"] + (p0[p0 > 0] * np.log(p0[p0 > 0])).sum()) < 1e-12
# bins near white (< wt = 20) are ignored: a near-white histogram has no usable bin
kw, nw = hist_of(np.tile([250, 250, 250], (100, 1))); vw = L.word_value(kw, nw, model); assert np.isnan(vw["p"]).all()
# mass skipped when the model lacks a bin: add a histogram bin far outside the model
kx = np.concatenate([k, [L.pack(np.array([[50, 100, 100]]))[0]]]); nx = np.concatenate([n, [200]]); px, sk = L.kde(kx, nx, model); assert abs(sk - 0.5) < 1e-9 and np.allclose(px, p0)
# clipart term absent: p(c|v) ∝ max(sat,t)·p(c|v,Tr) — constant factors wc, 1/H cancel
want = np.maximum(L.hsv_saturation(L.TABLEAU20), L.SAT_FLOOR) * p0; assert np.allclose(v["p"], want / want.sum())
print("5 ok (synthetic name model, %d bins): p sums 1, red -> red candidate %s, grey keeps floor weight, near-white ignored, unknown-bin mass reported, eq.(3) reduces as derived" % (len(grid), tuple(L.TABLEAU20[top])))

# 5b the real Heer & Stone model through load_c3 (BSD-3, work/ext/c3)
C3 = I.W / "ext/c3/c3_data.json"; real = L.NameModel.load_c3(C3); j = json.loads(C3.read_text())
assert len(real.bins) == len(j["color"]) // 3 == 8325 and len(real.terms) == 153 == len(j["terms"]) and real.U.shape == (8325, 153)
assert (real.bins * 5 == np.array(j["color"]).reshape(-1, 3)).all() and real.U.nnz == len(j["T"]) // 2
assert np.allclose(np.asarray(real.U.multiply(real.U).sum(1)).ravel(), 1)                      # rows are unit vectors
cr_real = L.candidate_rows(real)                                                                 # all 20 Tableau colours have a row
def top_names(rgb, k=3):
    r = real.rows(L.pack(L.bin_of(L.rgb2lab(np.array([rgb], float)))))[0]; assert r >= 0
    return [real.terms[i] for i in np.argsort(-real.U[r].toarray().ravel())[:k]]
for rgb, ok in (((255, 0, 0), {"red"}), ((0, 0, 255), {"blue"}), ((0, 128, 0), {"green"}), ((255, 255, 0), {"yellow"}), ((128, 0, 128), {"purple"}), ((255, 165, 0), {"orange"})):
    nm = top_names(rgb); assert nm[0] in ok, (rgb, nm)
d_rb = real.dist(real.rows(L.pack(L.bin_of(L.rgb2lab(np.array([[255, 0, 0.]]))))), real.rows(L.pack(L.bin_of(L.rgb2lab(np.array([[0, 0, 255.]]))))))[0, 0]
d_rr = real.dist(cr_real[[6]], cr_real[[7]])[0, 0]                                               # Tableau red vs light red
assert d_rr < d_rb and abs(real.dist(cr_real[[0]], cr_real[[0]])[0, 0]) < 1e-9
print("5b ok (real c3 model): 8325 bins, 153 terms, T non-zeros %d as in the file; top names red/blue/green/yellow/purple/orange correct (%s); d(red, light red) %.2f < d(red, blue) %.2f" % (real.U.nnz, "/".join(top_names(c)[0] for c in ((255, 0, 0), (0, 0, 255), (0, 128, 0), (255, 255, 0), (128, 0, 128), (255, 165, 0))), d_rr, d_rb))

# 6 pilot extraction + p stage
pre = OUT / "pre_lin"; shutil.rmtree(pre, ignore_errors=True)
for r in I.captures([PILOT]).head(3).to_dict("records"): assert L.one((r, pre))[1] == "ok"
assert L.one((I.captures([PILOT]).iloc[0].to_dict(), pre))[1] == "skip"
mp = OUT / "name_model.npz"; model.save(mp); import pandas as pd
assert np.allclose(L.NameModel.load(mp).U.toarray()[:50], model.U.toarray()[:50])
L.stage_p(pre, C3, OUT / "lin_values.parquet"); d = pd.read_parquet(OUT / "lin_values.parquet")
assert len(d) == 3 and np.allclose(d[[f"q_{c}" for c in I.C11]].sum(1).dropna(), 1)
assert all((L.shares(r[[f"p_c{i}" for i in range(20)]].to_numpy(float)) == r[[f"q_{c}" for c in I.C11]].to_numpy(float)).all() for _, r in d.iterrows())   # to_q's table step from p_c
z = np.load(next(Path(pre).glob("??/*.npz"))); print("6 ok: 3 pilot words extracted; background removed in %d of %d tiles (first word); p stage + save/load of the model" % ((z["tile_bg"] != "").sum(), len(z["tile_bg"])))
pc = [f"p_c{i}" for i in range(20)]
for w, r in d.set_index("word").iterrows(): print("  ", w, "top candidate", tuple(L.TABLEAU20[int(np.argmax(r[pc].to_numpy(float)))]), "H %.2f skipped %.3f" % (r["H"], r["skipped"]))
assert d["skipped"].max() < 0.5
print("COMPSYN / LIN TEST PASSED —", OUT)
