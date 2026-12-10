"""Tests for color2vec.py: Eq. (1)–(4) on hand-made cases, the colour-unit assignment, the per-word steps on real captures.
Usage: python test_color2vec.py [scratch dir]   (uses the captures in work/hu_newword_check/shots if present)"""
import json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import imgcore as I, color2vec as C

def close(a, b, tol=1e-12): assert np.allclose(a, b, atol=tol, rtol=0), (a, b)

# Eq. (3): k = 1 → 1, k = n → 0.2; n = 1 → 1
close(C.O([1, 5], 5), [1.0, 0.2]); close(C.O([1], 1), [1.0])
# Eq. (4): peak at cp = 0.5, value 2/√(2π)·e; symmetric about 0.5
close(C.P(0.5), 2 / np.sqrt(2 * np.pi) * np.e); close(C.P(0.3), C.P(0.7))
# Eq. (2): two tiles, unit 0 covers tile 1 fully, unit 1 covers tile 2 half
st, su, sn, tn = np.array([0, 1, 1]), np.array([0, 1, 2]), np.array([10, 5, 5]), np.array([10, 10])
v = C.cf(st, su, sn, tn, nu=3)
o = C.O([1, 2], 2)
close(v, [o[0] * C.P(1.0) + o[1] * C.P(0.0), o[0] * C.P(0.0) + o[1] * C.P(0.5), o[0] * C.P(0.0) + o[1] * C.P(0.5)])
assert C.cf(np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0, int)) is None
# Eq. (1): the unit with the largest tf gets ln(max/(max+1)) < 0; others positive when tf is much smaller
tf = np.array([100.0, 10.0, 1.0]); s = C.cf_itf(np.ones(3), tf)
assert s[0] < 0 < s[1] < s[2]
# sRGB → Lab: white L = 100, a = b ≈ 0; black L = 0
close(C.srgb_to_lab([255, 255, 255]), [100, 0, 0], 2e-2); close(C.srgb_to_lab([0, 0, 0]), [0, 0, 0], 1e-9)
# same as the centroid build (colour-science 0.4.7: XYZ_to_Lab(sRGB_to_XYZ([0.2, 0.5, 0.7]), D65))
close(C.srgb_to_lab(np.array([0.2, 0.5, 0.7]) * 255), [50.9743677815063, -6.386465631891491, -33.70840177711849], 1e-9)
# units: 267 rows; every centroid's own sRGB (inside the gamut) is assigned to itself or a centroid within ΔE 1
lab, rgb = C.units(); assert lab.shape == (267, 3)
inside = (rgb > 0.5).all(1) & (rgb < 254.5).all(1)
a = C.assign(rgb[inside]); d = np.sqrt(((C.srgb_to_lab(rgb[inside]) - lab[a]) ** 2).sum(1)); assert d.max() < 0.05, d.max()
# patch rule: non-negative, sums to 1 or 0
q = C.q11(s := np.r_[np.ones(10), np.zeros(257)]); close(q.sum(), 1); assert (q >= 0).all()
close(C.q11(-np.ones(267)), np.zeros(11))

# calib choice: nearest 15, tie → smaller h, grid end flagged
assert C.choose({8: 30, 12: 16, 16: 14, 20: 9}) == (12, False)
assert C.choose({8: 30, 12: 18, 16: 12, 20: 9}) == (12, False)          # |18−15| = |12−15| → smaller h
assert C.choose({8: 15, 12: 10}) == (8, True)
# segment: label means and counts on a two-colour tile
px = np.r_[np.tile([200, 10, 10], (60, 1)), np.tile([10, 10, 200], (40, 1))]
m, n = C.segment(px, 24.0); o = np.argsort(n)
close(m[o], [[10, 10, 200], [200, 10, 10]], 1e-9); assert n[o].tolist() == [40, 60]
# cp sums to 1 per tile and ranks skip empty tiles (renumbering): word_segments on a fake capture
im = np.zeros((40, 120, 3), np.uint8) + np.array(I.PAGE_BG, np.uint8)
im[:, 0:40] = [200, 10, 10]; im[:, 80:120] = [10, 200, 10]                # middle tile = page background only
info = {"tiles": [[0, 0, 40, 40], [40, 0, 80, 40], [80, 0, 120, 40]]}
st, sr, sn, tn, ti = C.word_segments(info, im, 24.0)
assert ti.tolist() == [0, 2] and len(tn) == 2 and st.max() == 1
cp = np.zeros((2, 267)); np.add.at(cp, (st, C.assign(sr)), sn / tn[st]); close(cp.sum(1), [1, 1])
# partial files are not words
tmpd = Path(tempfile.mkdtemp()); (tmpd / "ab").mkdir()
np.savez(tmpd / "ab" / "x.npz", a=1); np.savez(tmpd / "ab" / "x.npz.part123.npz", a=1)
assert [f.name for f in C.pre_files(tmpd)] == ["x.npz"]

# real captures: pre → table round trip, two runs identical (bit for bit)
shots = I.W / "hu_newword_check/shots"
if shots.exists():
    tmp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    d = I.captures([shots]).head(3)
    for run in ("a", "b"):
        for r in d.to_dict("records"): C._pre_one((r, tmp / f"pre_{run}", 24.0))
    for r in d.word:
        za, zb = np.load(I.out_path(tmp / "pre_a", r)), np.load(I.out_path(tmp / "pre_b", r))
        for k in ("seg_tile", "seg_rgb", "seg_n", "tile_npx", "tile_index"): assert np.array_equal(za[k], zb[k]), (r, k)
        info, im = I.load(d[d.word == r].iloc[0])
        assert za["tile_npx"].sum() == sum(len(I.tile_pixels(c)) for c in I.tiles(info, im))
        assert np.array_equal(np.bincount(za["seg_tile"], weights=za["seg_n"]).astype(int), za["tile_npx"])
    C.table(tmp / "pre_a", tmp / "t.parquet", tf_out=tmp / "tf.json")
    t = pd.read_parquet(tmp / "t.parquet"); assert len(t) == 3
    vals = t[I.C11].to_numpy(); ok = ~np.isnan(vals).any(1)
    assert np.allclose(vals[ok].sum(1)[vals[ok].sum(1) > 0], 1)
    C.table(tmp / "pre_a", tmp / "t2.parquet", tf_in=tmp / "tf.json")
    assert pd.read_parquet(tmp / "t2.parquet").equals(t)
    # a stored tf for another bandwidth is refused; resuming with another bandwidth is an error
    r = json.loads((tmp / "tf.json").read_text()); r["bandwidth"] = 99.0; (tmp / "tf_bad.json").write_text(json.dumps(r))
    try: C.table(tmp / "pre_a", tmp / "t3.parquet", tf_in=tmp / "tf_bad.json"); raise SystemExit("bad tf accepted")
    except AssertionError: pass
    assert C._pre_one((d.iloc[0].to_dict(), tmp / "pre_a", 12.0))[1].startswith("error stored with bandwidth")
    C.summary(tmp / "pre_a")
    # --words: only the listed words of the folder (the module's new words), with the stored tf
    one = str(d.word.iloc[0]); (tmp / "one.txt").write_text(one + "\n")
    C.table(tmp / "pre_a", tmp / "t4.parquet", tf_in=tmp / "tf.json", words=tmp / "one.txt")
    t4 = pd.read_parquet(tmp / "t4.parquet"); assert t4.word.tolist() == [one]
    assert np.allclose(t4[I.C11].to_numpy(), t.set_index("word").loc[[one], I.C11].to_numpy(), equal_nan=True)
    print("real captures:", len(t), "words")
print("COLOR2VEC TEST PASSED")
