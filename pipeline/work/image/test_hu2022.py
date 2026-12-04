"""CPU smoke test of hu2022.py (+ hu2022_repro.py) with a tiny random network and synthetic screenshot tiles. Run: /opt/anaconda3/bin/python test_hu2022.py [scratch dir]
1 soft_encode: rows sum to 1, k non-zero bins, the nearest bin is the largest; rebalance weights = Zhang's PriorFactor
2 omega table: 25 lightness groups, rows sum to 1 and equal the direct eq. (3) computation at the group centre; group edges
3 image_rating == brute-force per-pixel eqs. (2)-(3) summed over the foreground (annealed softmax, group lookup, 56 x 56)
4 net layout: parameter names equal the released eccv16 names; logits 1/4 resolution; Caffe BatchNorm frozen at 1 / 0, momentum .001
5 training: loss = pixel sum / batch; epoch permutation covers every image once; 2 + 2 iterations with a resume == 4 straight
6 read-out end to end (fake mask): sums to 1, neutral (|a|, |b| < 1) entries halved, mean over images, 11 shares via patch_rule
7 NonGrayMask; concept_rating 'sum' = authors' sums, 'mean' = paper; restricted unpickler refuses non-numpy objects"""
import json, pickle, shutil, sys, tempfile
from pathlib import Path
import numpy as np, torch
from PIL import Image
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import hu2022 as H, imgcore as I
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp()); OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0); rng = np.random.default_rng(0)
pts = torch.from_numpy(np.stack(np.meshgrid(np.arange(-100, 101, 10), np.arange(-100, 101, 10)), -1).reshape(-1, 2)[rng.permutation(441)[:313]].astype(np.float32))

# 1
ab = torch.from_numpy(rng.uniform(-80, 80, (2, 2, 5, 5)).astype(np.float32))
for k in (5, 10):
    Z = H.soft_encode(ab, pts, k); assert torch.allclose(Z.sum(1), torch.ones(2, 5, 5), atol=1e-5) and ((Z > 0).sum(1) <= k).all()
    nearest = torch.cdist(ab.permute(0, 2, 3, 1).reshape(-1, 2), pts).argmin(1).reshape(2, 5, 5); assert (Z.argmax(1) == nearest).all()
prior = rng.random(313); wq = H.rebalance_weights(prior)
pp = prior / prior.sum(); pf = ((1 - .5) * pp + .5 / 313) ** -1.0; pf = pf / (pp * pf).sum()   # Zhang's PriorFactor, alpha 1, gamma .5
assert np.allclose(wq.numpy(), pf, rtol=1e-5) and torch.isfinite(wq).all() and (wq > 0).all(); print("1 ok: soft-encoding and rebalance weights")

# 2
lib = H.lab_of_rgb01(rng.random((58, 3))); om = H.omega_table(pts.numpy(), lib); assert om.shape == (25, 313, 58) and np.allclose(om.sum(2), 1, atol=1e-5)
g, i = 9, 100; d = np.linalg.norm(np.array([4 * g + 2, *pts[i].numpy()]) - lib, axis=1); z = (d - d.mean()) / d.std(); e = np.exp(-z)
assert np.allclose(om[g, i], e / e.sum(), atol=1e-6)
assert list(H.lightness_groups(np.array([-3., 0, 4, 4.01, 8, 96.5, 100, 103]))) == [0, 0, 0, 1, 1, 24, 24, 24]; print("2 ok: omega table == eq. (3); groups")

# 3
net3 = H.caffe_bn(H.ColorizationNet((4,) * 8)).eval(); rgb = rng.integers(0, 256, (90, 130, 3)).astype(np.uint8)
mask = rng.random((56, 56)) > 0.4; v, n = H.image_rating(rgb, mask, net3, {"x": om}); assert n == mask.sum()
L_in, L_map = H.infer_inputs(rgb); assert L_in.shape == (224, 224) and L_map.shape == (56, 56)
with torch.no_grad(): P = torch.softmax(net3(torch.from_numpy(L_in[None, None])) / 0.38, 1)[0].numpy()
gr = H.lightness_groups(L_map); brute = sum(om[gr[y, x]].T @ P[:, y, x] for y in range(56) for x in range(56) if mask[y, x])
assert np.allclose(v["x"], brute, rtol=1e-5); assert H.image_rating(rgb, np.zeros((56, 56), bool), net3, {"x": om}) == (None, 0)
print("3 ok: image_rating == per-pixel eqs. (2)-(3), summed over the foreground")

# 4
net = H.ColorizationNet((4,) * 8); out = net(torch.rand(2, 1, 64, 64) * 100); assert out.shape == (2, 313, 16, 16)
assert all(k.startswith(("model", "softmax")) for k in net.state_dict()) and "model1.4.weight" in net.state_dict() and "model8.6.weight" in net.state_dict()
assert "model_out.weight" in net.state_dict()
bns = [m for m in H.caffe_bn(net).modules() if isinstance(m, torch.nn.BatchNorm2d)]
assert len(bns) == 7 and all(m.momentum == 1e-3 and not m.weight.requires_grad and not m.bias.requires_grad and (m.weight == 1).all() and (m.bias == 0).all() for m in bns)
print("4 ok: layout; logits", tuple(out.shape), "; Caffe BatchNorm")

# synthetic captures
root = OUT / "pics"; shutil.rmtree(root, ignore_errors=True)
def make(word, ntiles):
    d = root / I.shard(word); d.mkdir(parents=True, exist_ok=True); im = np.full((937, 1920, 3), (34, 36, 42), np.uint8); tiles = []
    for t in range(ntiles):
        x0, y0 = 20 + 210 * (t % 8), 20 + 160 * (t // 8); im[y0:y0 + 150, x0:x0 + 200] = rng.integers(0, 256, 3)
        im[y0 + 40:y0 + 110, x0 + 50:x0 + 150] = rng.integers(0, 256, 3); tiles.append([x0, y0, x0 + 200, y0 + 150])
    Image.fromarray(im).save(d / f"{word}.png")
    (d / f"{word}.json").write_text(json.dumps(dict(word=word, image=f"{word}.png", tiles=tiles, captured_at="2026-10-20T10:00:00+0900", machine="t", order="")))
for w, n_ in [("alpha", 6), ("beta", 5), ("solo", 1)]: make(w, n_)
idx = H.word_index([root]); assert list(idx.word) == ["alpha", "beta", "solo"] and list(idx.n_train) == [6, 5, 1]

# 5
ds = H.TileStream(idx, seed=1); L0, ab0 = ds[0]; assert L0.shape == (1, 176, 176) and ab0.shape == (2, 44, 44)
assert torch.equal(ds[7][0], H.TileStream(idx, seed=1)[7][0]); wq = H.rebalance_weights(rng.random(313))
assert sorted(ds.order(i) for i in range(12)) == list(range(12)) and sorted(ds.order(i) for i in range(12, 24)) == list(range(12))
lg = torch.randn(3, 313, 4, 4); Zt = H.soft_encode(torch.rand(3, 2, 4, 4) * 60 - 30, pts); mk = torch.tensor([1., 0., 1.])
ref = -sum(mk[b] * (wq[Zt[b].argmax(0)] * (Zt[b] * torch.log_softmax(lg[b], 0)).sum(0)).sum() for b in range(3)) / 3
assert torch.allclose(H.loss_fn(lg, Zt, wq, mk), ref, atol=1e-4)
def run(tag, iters, init=None):
    torch.manual_seed(5); n_ = H.ColorizationNet((4,) * 8); n_.load_state_dict(init) if init else None
    return H.train(ds, n_, pts, wq, OUT / tag, iters=iters, batch=2, ckpt_every=2, log=lambda *_: None)
init = H.ColorizationNet((4,) * 8).state_dict(); torch.manual_seed(5); init = {k: v.clone() for k, v in init.items()}
for t in ("a", "b"): shutil.rmtree(OUT / t, ignore_errors=True)
a = run("a", 4, init); run("b", 2, init); b = run("b", 4, init)                                    # b: stop at 2, rerun to 4 -> resumes
for (k, va), (_, vb) in zip(a.state_dict().items(), b.state_dict().items()): assert torch.allclose(va, vb, atol=1e-6), k
s = torch.load(OUT / "a/last.pt"); assert s["it"] == 4; print("5 ok: loss normalisation; epoch permutation; resume reproduces the straight run")

# 6
class Fake:
    def __call__(self, rgb): m = np.zeros((56, 56), bool); m[14:42, 14:42] = True; return m
shutil.rmtree(OUT / "pre", ignore_errors=True); H.readout(idx, a.eval(), Fake(), pts.numpy(), OUT / "pre")
lab, lutl = H.library_uw58(); assert H.neutral_mask(lab).sum() == 5; labs = H.library_labs(); assert [len(v) for v in labs.values()] == [58, 71, 37]
assert np.abs(labs['uw58'] - lab).max() < 0.01 and [H.neutral_mask(v).sum() for v in labs.values()] == [5, 6, 5]
z = np.load(I.out_path(OUT / "pre", "alpha")); assert all(abs(z[f"p_{k}"].sum() - 1) < 1e-6 for k in labs) and abs(z["shares"].sum() - 1) < 1e-6 and z["n_read"] == 6 and z["n_used"] == 6
assert np.allclose(z["shares"], I.patch_rule(z["p_uw58"], lutl))
zs = np.load(I.out_path(OUT / "pre", "solo")); assert zs["n_read"] == 1 and np.isfinite(zs["shares"]).all()      # all: a one-tile word is read out
crops = I.tiles(*I.load(idx.iloc[0])); om6 = {"u": H.omega_table(pts.numpy(), labs['uw58'])}; nm = H.neutral_mask(labs['uw58'])
r6 = [H.image_rating(I.undo_overlay(c), H.tile_mask(c, Fake()), a.eval(), om6) for c in crops]
raw = np.mean([v["u"] / n for v, n in r6], 0); raw = raw / raw.sum()                                 # mean over pixels, then over images
ratio = z["p_uw58"][nm] / raw[nm]; other = z["p_uw58"][~nm] / raw[~nm]
assert np.allclose(ratio, ratio[0]) and np.allclose(other, other[0]) and abs(ratio[0] / other[0] - 0.5) < 1e-6
print("6 ok: read-out, mean over images, halving, patch rule, one-tile word")
d = H.table(OUT / "pre", OUT / "t.parquet", OUT / "libs"); import pandas as pd; assert d.shape == (3, 12)
for w_ in ("alpha", "beta", "solo"): assert (d.set_index("word").loc[w_].to_numpy() == np.load(I.out_path(OUT / "pre", w_))["shares"]).all()   # table step from p_uw58 = read-out shares (main table)
_e = I.out_path(OUT / "pre_nan", "empty"); I.save_npz_atomic(_e, **{f"p_{k}": np.full(len(v), np.nan) for k, v in labs.items()}, shares=np.full(11, np.nan))
assert H.table(OUT / "pre_nan", OUT / "t_nan.parquet").iloc[0, 1:].isna().all()                                                     # no value stays no value
assert pd.read_parquet(OUT / "libs/hu_bcp37.parquet").shape == (3, 38) and pd.read_parquet(OUT / "libs/hu_uw71.parquet").shape == (3, 72)

# 7
_g = torch.zeros(2, 2, 44, 44); _g[1, 0, 3, 3] = 20.0; assert H.nongray(_g).tolist() == [0.0, 1.0]
pi = [(np.array([2., 6., 2.]), 2), (np.array([1., 1., 8.]), 10)]; nm3 = np.array([False, False, True])
s_ = np.array([3., 7., 10. * .3]); assert np.allclose(H.concept_rating(pi, nm3, "sum", .3), s_ / s_.sum())
m_ = (np.array([1., 3., 1.]) + np.array([.1, .1, .8])) / 2; m_[2] *= .5; assert np.allclose(H.concept_rating(pi, nm3), m_ / m_.sum())
assert H.concept_rating([], nm3) is None
import hu2022_repro as RP
good = OUT / "m.pkl"; good.write_bytes(pickle.dumps({"mango": np.zeros((2, 3136), bool)})); assert RP.load_masks(good)["mango"].shape == (2, 3136)
class Evil:
    def __reduce__(self): return (print, ("should not run",))
bad = OUT / "bad.pkl"; bad.write_bytes(pickle.dumps({"x": Evil()}))
try: RP.load_masks(bad); raise AssertionError("unpickler accepted a non-numpy object")
except pickle.UnpicklingError: pass
print("7 ok: NonGrayMask; concept_rating sum / mean; restricted unpickler"); print("all ok; scratch", OUT)
