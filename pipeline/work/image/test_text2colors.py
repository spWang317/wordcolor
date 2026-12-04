"""CPU smoke test of text2colors_run.py (no PAT data, no download). Run: /opt/anaconda3/bin/python test_text2colors.py [scratch dir]
1 the authors' modules import; the released AttnDecoderRNN.forward fails at colour 0 as shipped
2 generation on a tiny random model: shape, determinism per word, a text with a token outside the training text = no
  value (also when the token is in the dictionary), shares sum to 1, equal weight per palette colour (== mean of the LUT
  over all 50 colours)
5 text length (P3, P4) and first colour (P1): attention weights are 0 after the T words and equal the softmax over the
  T words alone; the conditioning vectors of the T words equal the released encoder's and are 0 after them, so the
  authors' sum / T is the mean of the T vectors; mu and logvar cover the T words, so the authors' KL_loss equals the
  mean over those elements; the first colour's context is the attention context
3 the authors' main.py --mode train_TPN runs one epoch on synthetic PAT-shaped pickles (patched), writes its checkpoints,
  and `generate` loads them
4 `table` applies the table to the stored palettes: equals the generation shares under the main table; on synthetic
  palettes under WC_LUT=w2c the shares differ from main and rows sum to 1; out of vocabulary stays no value
Also checks that the cloned repo was not modified (no new files)."""
import pickle, sys, tempfile
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import text2colors_run as T, imgcore as I
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp()); OUT.mkdir(parents=True, exist_ok=True)
before = sorted(str(p) for p in T.REPO.rglob("*") if p.is_file())
torch.manual_seed(0); rng = np.random.default_rng(0)
vocab = ["red", "blue", "sunset", "ocean", "calm", "warm", "forest", "bright", "life", "love", "autumn", "sea"]
d = T.U.Dictionary()
for t in vocab: d.index_elements([t])
d.index_elements(["bright", "life"]); d.index_elements(["a", "b", "c", "d"])                  # max_len 4

# 1 original forward fails (CPU needs the device patches P2/P3 first; the decoder is left as released)
released_encoder_forward = T.TPN.EncoderRNN.forward
T.TPN.CA_NET.reparametrize = T._reparametrize; T.TPN.Attn.forward = T._attn_forward
enc, G = T.build_models(d, torch.randn(d.n_words, 300)); enc.eval(); G.eval()
txt = torch.zeros(3, d.max_len, dtype=torch.long); txt[:, 0] = 2
with torch.no_grad():
    e_out, dh, _, _ = enc(txt, enc.init_hidden(3))
    try: G(torch.zeros(3, 3), dh.squeeze(0), e_out, [1, 1, 1], 0); raise SystemExit("released forward unexpectedly worked")
    except (UnboundLocalError, RuntimeError) as ex: print("1 ok: released forward fails at colour 0:", type(ex).__name__)

# 2 generation (patched)
T.patch(); enc.eval(); G.eval()
p1 = T.generate_palettes(enc, G, d, "sunset"); p2 = T.generate_palettes(enc, G, d, "sunset"); p3 = T.generate_palettes(enc, G, d, "ocean")
assert p1.shape == (10, 5, 3) and np.array_equal(p1, p2) and not np.array_equal(p1, p3) and p1.std(0).max() > 0     # 10 different samples
pre = OUT / "pre2"; import shutil; shutil.rmtree(pre, ignore_errors=True)
known = set(d.word2index) - {"sea"}                                     # "sea": in the dictionary, not in the training text
T.generate(["sunset", "bright life", "zzzz", "ice cream", "sea", "calm sea"], enc, G, d, known, pre)
z = np.load(I.out_path(pre, "sunset")); assert abs(z["shares"].sum() - 1) < 1e-9 and z["in_vocab"]
m = I.lut(T.lab_to_rgb255(z["palettes_lab"]).reshape(-1, 3)).mean(0); assert np.allclose(z["shares"], m / m.sum())
assert np.load(I.out_path(pre, "bright life"))["in_vocab"] and not np.load(I.out_path(pre, "zzzz"))["in_vocab"]
assert np.isnan(np.load(I.out_path(pre, "ice cream"))["shares"]).all()                                        # "ice" not in vocabulary
for w in ("sea", "calm sea"): assert not np.load(I.out_path(pre, w))["in_vocab"] and np.isnan(np.load(I.out_path(pre, w))["shares"]).all()
print("2 ok: generation; no value for a text with a token outside the training text; palette-colour equal weights")

# 5 text length and first colour
with torch.no_grad():
    L = d.max_len; txt = torch.zeros(3, L, dtype=torch.long); lens = [1, 2, 4]
    for b, n in enumerate(lens): txt[b, :n] = torch.tensor([2 + b + k for k in range(n)])
    def noise(): T._NOISE["gen"] = torch.Generator().manual_seed(7)
    noise(); c_rel, h_rel, mu_rel, lv_rel = released_encoder_forward(enc, txt, enc.init_hidden(3))
    noise(); c, h, mu, lv = enc(txt, enc.init_hidden(3)); T._NOISE["gen"] = None
    assert torch.equal(h, h_rel)                                                                 # the GRU reads the padded text, as released
    for b, n in enumerate(lens):
        assert torch.equal(c[:n, b], c_rel[:n, b]) and (c[n:, b] == 0).all()
        assert torch.allclose(c.sum(0)[b] / n, c_rel[:n, b].mean(0), atol=1e-6)                  # the authors' sum / T = mean of the T vectors
    keep = torch.cat([mu_rel[:n, b] for b, n in enumerate(lens)]), torch.cat([lv_rel[:n, b] for b, n in enumerate(lens)])
    el = keep[0].pow(2) + keep[1].exp() - 1 - keep[1]
    assert mu.shape == (sum(lens), 150) and torch.allclose(T.U.KL_loss(mu, lv), 0.5 * el.mean(), atol=1e-6)
    s0 = h.squeeze(0); w = G.attn(s0, c, lens)
    assert w.shape == (3, 1, L) and torch.allclose(w.sum(2), torch.ones(3, 1))
    for b, n in enumerate(lens):
        assert (w[b, 0, n:] == 0).all()
        e = torch.stack([G.attn.score(s0[b:b + 1], c[j, b:b + 1]) for j in range(n)]).flatten()
        assert torch.allclose(w[b, 0, :n], torch.softmax(e, 0), atol=1e-6)                       # softmax over the T words alone
    pal0, ctx0, _, w0 = G(torch.zeros(3, 3), s0, c, lens, 0)
    assert w0 is not None and torch.allclose(ctx0.squeeze(0).squeeze(1), torch.bmm(w, c.transpose(0, 1)).squeeze(1), atol=1e-6)
print("5 ok: sums over the T words (attention, discriminator condition, KL); first colour by attention")

# 3 authors' training path on synthetic data
run = OUT / "run"; shutil.rmtree(run, ignore_errors=True); hx = run / "data/hexcolor_vf"; hx.mkdir(parents=True)
names = [[vocab[i] for i in rng.integers(0, len(vocab), rng.integers(1, 4))] for _ in range(70)]
pals = [rng.integers(0, 256, (5, 3)).tolist() for _ in range(70)]
for nm, obj in [("all_names", names), ("train_names", names[:64]), ("train_palettes_rgb", pals[:64]), ("test_names", names[64:]), ("test_palettes_rgb", pals[64:])]:
    pickle.dump(obj, open(hx / f"{nm}.pkl", "wb"))
dd = T.load_dictionary(run); torch.save(torch.randn(dd.n_words, 300), run / "data/Color-Hex-vf.pth")
T.train(run, ["--num_epochs", "1", "--save_interval", "1", "--log_interval", "1"])
assert (run / "models/TPN/1_G_encoder.ckpt").exists() and T.latest_epoch(run) == 1
enc2, G2 = T.build_models(dd, torch.load(run / "data/Color-Hex-vf.pth")); enc2.load_state_dict(torch.load(run / "models/TPN/1_G_encoder.ckpt")); G2.load_state_dict(torch.load(run / "models/TPN/1_G_decoder.ckpt"))
pre3 = OUT / "pre3"; shutil.rmtree(pre3, ignore_errors=True); T.generate(["red", "qqq"], enc2, G2, dd, T.load_train_vocab(run), pre3)
assert np.isfinite(np.load(I.out_path(pre3, "red"))["shares"]).all(); print("3 ok: train_TPN (authors' main.py) 1 epoch + generate")

# 4 table step from the stored palettes (main here; w2c in a subprocess, WC_LUT is read at import)
import pandas as pd, subprocess, os
t2 = T.table(pre, OUT / "t2.parquet").set_index("word")
for w in ("sunset", "bright life"): assert (t2.loc[w].to_numpy() == np.load(I.out_path(pre, w))["shares"]).all()
assert t2.loc[["zzzz", "ice cream"]].isna().all().all()
syn = OUT / "pre4"; shutil.rmtree(syn, ignore_errors=True)
for w in ("w0", "w1", "w2"):
    I.save_npz_atomic(I.out_path(syn, w), palettes_lab=np.stack([rng.uniform([20, -60, -60], [90, 60, 60], (5, 3)) for _ in range(10)]),
                      shares=np.full(11, np.nan), in_vocab=np.array(True))
I.save_npz_atomic(I.out_path(syn, "oov"), palettes_lab=np.full((10, 5, 3), np.nan), shares=np.full(11, np.nan), in_vocab=np.array(False))
T.table(syn, OUT / "t4_main.parquet")
r4 = subprocess.run([sys.executable, str(HERE / "text2colors_run.py"), "table", "--pre", str(syn), "--out", str(OUT / "t4_w2c.parquet")],
                    capture_output=True, text=True, env={**os.environ, "WC_LUT": "w2c"}); assert r4.returncode == 0, r4.stderr[-1500:]
a4, b4 = (pd.read_parquet(OUT / f).set_index("word") for f in ("t4_main.parquet", "t4_w2c.parquet"))
v = ["w0", "w1", "w2"]; assert np.allclose(a4.loc[v].sum(1), 1) and np.allclose(b4.loc[v].sum(1), 1)
assert (np.abs(a4.loc[v].to_numpy() - b4.loc[v].to_numpy()).max(1) > 1e-3).all() and a4.loc["oov"].isna().all() and b4.loc["oov"].isna().all()
print("4 ok: table = generation shares (main); synthetic palettes under WC_LUT=w2c differ from main, rows sum 1; out of vocabulary = no value")
assert sorted(str(p) for p in T.REPO.rglob("*") if p.is_file()) == before, "the cloned repo changed"
print("all ok; scratch", OUT)
