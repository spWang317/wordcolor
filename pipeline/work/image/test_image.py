"""Local checks of the image group (CPU, pilot screenshots + synthetic data). Run: python3 test_image.py [scratch dir]
1 tile_pixels / union_pixels == the frozen LUT's screenshot rule (source of build_lut_screenshot.tile_pixels, executed)
2 splat histogram → shares == per-pixel trilinear LUT lookup
3 captures(): a word in two roots keeps the earlier captured_at; sharded and flat layouts both read
4 Lindner z == the rank-sum z computed directly with scipy for random bins
5 extract → (mock CLIP labels) → to_q → merge.py: layout accepted; no value / no signal rows as defined; the referent value
  recomputed from the captures equals the one from extract's stored tile_q
7 lookup-table alternatives: under WC_LUT=xkcd the stored splat histogram reads exactly as per-pixel lookup; under v1 it reads
  the v1 rule at the grid nodes; Lindner's table step from the stored full-precision palette equals the stage's own shares"""
import ast, json, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import imgcore as I, lindner as L, rathore as R, clip_tiles as CT
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp()); OUT.mkdir(parents=True, exist_ok=True)
PILOT = I.W / "pilot/shots_keha"

# 1 the frozen screenshot rule, from its source
src = (I.W / "lut/build_lut_screenshot.py").read_text(); tree = ast.parse(src)
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "tile_pixels")
ns = dict(np=np, json=json, Path=Path, Image=__import__("PIL.Image").Image, PAGE_BG=np.array([34, 36, 42]), OVERLAY=0.97)
exec(compile(ast.Module([fn], []), "build_lut_screenshot.tile_pixels", "exec"), ns)
caps = I.captures([PILOT]); row = caps.iloc[0]; info, im = I.load(row)
ref = ns["tile_pixels"](Path(row["json"]))
mine = I.union_pixels(info, im); per_tile = np.concatenate([I.tile_pixels(c) for c in I.tiles(info, im)])
assert np.array_equal(np.sort(ref.view("i4,i4,i4"), 0), np.sort(mine.view("i4,i4,i4"), 0)), "union rule differs from the LUT screenshot rule"
print("1 ok: tile pixels identical to build_lut_screenshot.tile_pixels;", "per-tile total", len(per_tile), "union", len(mine))

# 2 splat == per-pixel lookup
a = I.shares_from_splat(*I.splat(mine)); b = I.lut(mine).mean(0); b = b / b.sum()
assert np.abs(a - b).max() < 1e-9; print("2 ok: splat shares == per-pixel LUT (max diff %.1e)" % np.abs(a - b).max())

# 3 two roots
r1, r2 = OUT / "rootA", OUT / "rootB"
for r, stamp in [(r1, "2026-10-20T10:00:00+0900"), (r2, "2026-10-21T10:00:00+0900")]:
    shutil.rmtree(r, ignore_errors=True); (r / I.shard(row["word"])).mkdir(parents=True)
    j = json.loads(Path(row["json"]).read_text()); j.update(captured_at=stamp, machine=r.name, image=f"{row['word']}.png")
    (r / I.shard(row["word"]) / f"{row['word']}.json").write_text(json.dumps(j)); shutil.copy(row["image"], r / I.shard(row["word"]) / f"{row['word']}.png")
d = I.captures([r2, r1]); assert len(d) == 1 and d.iloc[0]["machine"] == "rootA"; print("3 ok: earlier capture kept across roots")

# 4 Lindner z vs direct rank-sum
from scipy.stats import rankdata
rng = np.random.default_rng(0); pre = OUT / "lpre"; shutil.rmtree(pre, ignore_errors=True)
words = [f"w{k}" for k in range(6)]; dense = {}
for w in words:
    T = rng.integers(3, 8); H = np.zeros((T, L.NB), np.float32)
    for t in range(T):
        bins = rng.choice(np.arange(40), rng.integers(1, 10), replace=False); H[t, bins] = rng.random(len(bins))
    dense[w] = H; tt, bb = np.nonzero(H)
    I.save_npz_atomic(I.out_path(pre, w), tile_n=np.full(T, 100), hsv_t=tt.astype(np.int32), hsv_b=bb.astype(np.int32),
                      hsv_v=H[tt, bb].astype(np.float32), meta=np.array(json.dumps(dict(word=w))))
L.stage_z(pre, OUT / "lz", passes=4); Z = np.load(OUT / "lz/z.npy"); zw = list(pd.read_csv(OUT / "lz/z_words.csv").word)
allH = np.concatenate([dense[w] for w in zw]); own = np.concatenate([[i] * len(dense[w]) for i, w in enumerate(zw)]); N = len(allH)
for b in [0, 5, 17, 39]:
    r = rankdata(allH[:, b])
    for i, w in enumerate(zw):
        Nw = (own == i).sum(); Tw = r[own == i].sum(); z = (Tw - Nw * (N + 1) / 2) / np.sqrt(Nw * (N - Nw) * (N + 1) / 12)
        assert abs(z - Z[i, b]) < 1e-4, (b, w, z, Z[i, b])
print("4 ok: Lindner z equals the direct rank-sum z")

# 5 end to end on 4 pilot words
p5 = OUT / "pre5"; shutil.rmtree(p5, ignore_errors=True)
import extract as EX                                                            # in-process: a stand-in categoriser for the test only
_real_nice = R.categorise_parraga
R.categorise_parraga = lambda: (lambda im01: 1 + (np.arange(im01.shape[0] * im01.shape[1]).reshape(im01.shape[:2]) % 11))
for r in I.captures([PILOT]).head(4).to_dict("records"): assert EX.one((r, p5))[1] == "ok"
clip = OUT / "clip5"; shutil.rmtree(clip, ignore_errors=True); ws = []
for f in sorted(p5.glob("??/*.npz")):
    z = np.load(f); w = json.loads(str(z["meta"]))["word"]; ws.append(w); T = len(z["tile_n"])
    lab = np.full(T, 2, np.int8) if w == ws[0] else rng.integers(0, 6, T).astype(np.int8)       # first word: graphic tiles only
    I.save_npz_atomic(I.out_path(clip, w), probs=np.zeros((T, 6), np.float32), label=lab, meta=np.array("{}"))
reff = OUT / "ref_words.txt"; reff.write_text("\n".join(ws))
import to_q; studies = OUT / "studies5"; shutil.rmtree(studies, ignore_errors=True)
to_q.main(p5, studies, clip_dir=clip, ref_file=reff, roots=[PILOT])
q = pd.read_parquet(studies / "ref/img__screenshot.parquet").set_index("word")
for w in ws[1:]:                                                                # same value as the stored per-tile shares (main table)
    z = np.load(I.out_path(p5, w)); lab = np.load(I.out_path(clip, w))["label"]; n = z["tile_n"]; o = np.isin(lab, CT.KEEP) & (n > 0)
    assert (q.loc[w].to_numpy() == (n[o, None] * z["tile_q"][o]).sum(0) / n[o].sum()).all(), w
assert q.loc[ws[0]].isna().all() and q.drop(ws[0]).notna().all().all(), "no photo tile must be 'no value'"
for s in ["screenshot", "ozbal", "rathore"]:
    t = pd.read_parquet(studies / f"assoc/img__{s}.parquet").set_index("word"); v = t.to_numpy(float)
    assert np.allclose(np.nansum(v, 1)[np.isfinite(v).all(1)], 1), s
gate = OUT / "gate5.txt"; gate.write_text("\n".join(ws))
r = subprocess.run([sys.executable, str(I.W / "merge/merge.py"), str(studies), str(OUT / "merged5"), "--gate", str(gate)], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]
v = pd.read_parquet(OUT / "merged5/values_main_assoc.parquet"); assert len(v) == 4 and {"g_img_black", "s_rathore_black"} <= set(v.columns)
print("5 ok: extract → to_q → merge.py; referent word with no object tile = no value; Rathore with a stand-in categoriser")

# 6 Özbal 125: nearest palette level per channel; GenColor palette on synthetic bins
px = np.array([[0, 31, 30], [100, 130, 150], [255, 200, 191]])
assert I.q125(px)[0] == 1 and I.q125(px)[(2 * 5 + 2) * 5 + 2] == 1 and I.q125(px)[(4 * 5 + 3) * 5 + 3] == 1
import gencolor as G
rng6 = np.random.default_rng(0); T_, B_, N_ = [], [], []
red, green = (15 * 16 + 1) * 16 + 1, (1 * 16 + 12) * 16 + 2            # bins: strong red, green
for i in range(10):                                                     # 7 red-dominant images, 3 green-dominant
    main = red if i < 7 else green
    for b, n in ((main, 500), (green if main == red else red, 50), (int(rng6.integers(0, 4096)), 30)):
        T_.append(i); B_.append(b); N_.append(n)
cols, wts, info = G.palette(np.array(T_), np.array(B_), np.array(N_))
sh = G.palette_shares(cols, wts)
assert info["groups_kept"] == 2 and abs(sh.sum() - 1) < 1e-9 and sh[I.C11.index("red")] > sh[I.C11.index("green")] > 0
cols0, w0, info0 = G.palette(np.array([0, 1]), np.array([red, green]), np.array([10, 10]))
assert info0["groups_kept"] == 0 and np.isnan(G.palette_shares(cols0, w0)).all()
f = _real_nice() if (R.W / "ext/parraga/ColourCategorisation").exists() else None
if f is not None:
    assert (f(R.uw58_rgb()[None] )[0] == R.CATEGORY).all(), "NICE does not reproduce the authors' Category.csv"
    print("6a ok: NICE categoriser reproduces the authors' Category.csv (58/58)")
else: print("6a SKIPPED: work/ext/parraga not present")
# Lindner Table 1 as printed (p.3)
import lindner as LN
assert LN.TEMPLATES["monochromatic"] == [(0, -.3, .05), (0, 0, .3), (0, 0, 0), (0, -.3, .3), (0, 0, -.2)]
assert LN.TEMPLATES["complementary"] == [(0, -.1, .3), (0, .1, -.2), (0, 0, 0), (.5, .2, -.2), (.5, 0, 0)]
print("6 ok: Özbal 125 quantisation; GenColor palette (2 groups kept, red > green; no group of 3 images → no value)")
# 7 lookup-table alternatives (subprocesses: WC_LUT is read at import)
code7 = f'''import sys, numpy as np; sys.path.insert(0, {str(HERE)!r}); import imgcore as I, frozen as FZ
row = I.captures([{str(PILOT)!r}]).iloc[0]; px = I.union_pixels(*I.load(row)); a = I.shares_from_splat(*I.splat(px))
if FZ.VARIANT == "v1":
    g = I.GRID; k = np.random.default_rng(0).integers(0, len(g), (200, 3)); nodes = g[k]
    assert (FZ.node_probs()[(k[:, 0] * len(g) + k[:, 1]) * len(g) + k[:, 2]] == FZ.lut(nodes)).all()
else:
    b = I.lut(px).mean(0); assert np.abs(a - b / b.sum()).max() < 1e-9
    assert np.abs(a - I.shares_from_splat(*I.splat(px), np.load(FZ.PATH)["probs"].reshape(-1, 11))).max() == 0
print(FZ.VARIANT, "ok")'''
for alt in ("xkcd", "v1"):
    r = subprocess.run([sys.executable, "-c", code7], capture_output=True, text=True, env={**__import__("os").environ, "WC_LUT": alt})
    assert r.returncode == 0, r.stderr[-1500:]
LN.stage_palette(OUT / "lz"); P7 = pd.read_parquet(OUT / "lz/palettes.parquet")
assert all((LN.palette_shares(json.loads(h)) == r[I.C11].to_numpy(float)).all() for h, (_, r) in zip(P7.palette_hsv, P7.iterrows()))
print("7 ok: WC_LUT=xkcd splat == per-pixel lookup on the xkcd table; WC_LUT=v1 grid nodes = v1 rule; Lindner table step from the stored palette")
print("IMAGE TEST PASSED —", OUT)
