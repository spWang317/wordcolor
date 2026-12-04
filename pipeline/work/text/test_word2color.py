"""CPU smoke test for word2color.py (no downloads): a fake colour-name table, a tiny random CLIP text tower and a tiny byte-level
tokenizer built in a temp dir replace the real checkpoint.
 1. CIEDE2000 against Sharma et al. 2005 test pairs; split sizes (10 % test, 10 folds, disjoint).
 2. layer-wise lr groups: head 1e-3, top layer 7e-4 · … , embeddings 0.7^(L+1).
 3. train (3 folds, 3 epochs cap) → fold dirs, done.json, test.json; resume skips finished folds; predict → RGB in 0–255;
    q → frozen.lut → shares sum 1 (the real LUT file is read).
Run: python3 test_word2color.py"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import word2color as W                                                          # noqa: E402
ok = lambda m: print("ok  ", m)

# 1 --- CIEDE2000 (Sharma, Wu, Dalal 2005, Table 1 pairs 1, 2, 7, 17, 24)
pairs = [((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425), ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
         ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000), ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
         ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644)]
for a, b, e in pairs: assert abs(W.ciede2000(np.array(a), np.array(b)) - e) < 1e-3, (a, b, W.ciede2000(np.array(a), np.array(b)), e)
assert W.de2000_rgb(np.array([[10., 20, 30]]), np.array([[10., 20, 30]]))[0] < 1e-9
t, f = W.split(30000); allf = np.concatenate(f)
assert len(t) == 3000 and len(f) == 10 and len(set(t) | set(allf)) == 30000 and not set(t) & set(allf) and all(len(x) == 2700 for x in f)
ok("CIEDE2000 = Sharma table; split 3,000 test + 10 disjoint folds of 2,700")

# fake backbone
import torch
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer
def bytes_to_unicode():                                                         # GPT-2 / CLIP byte → printable char table
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))
tmp = Path(tempfile.mkdtemp(prefix="w2c_test_"))
chars = list(bytes_to_unicode().values()); vocab = chars + [c + "</w>" for c in chars] + ["<|startoftext|>", "<|endoftext|>"]
(tmp / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(vocab)})); (tmp / "merges.txt").write_text("#version: 0.2\n")
def fake_backbone(name):
    torch.manual_seed(0)
    tok = CLIPTokenizer(str(tmp / "vocab.json"), str(tmp / "merges.txt"))
    cfg = CLIPTextConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
                         max_position_embeddings=77, bos_token_id=len(vocab) - 2, eos_token_id=len(vocab) - 1, pad_token_id=len(vocab) - 1)
    return tok, CLIPTextModel(cfg)
W.load_backbone = fake_backbone

# 2 --- lr groups
tok, enc = fake_backbone("x"); net = W.make_model(enc); g = W.param_groups(net)
lrs = [x["lr"] for x in g]; L = 4
assert abs(lrs[0] - 1e-3) < 1e-12 and abs(lrs[1] - 1e-3 * 0.7 ** (L + 1)) < 1e-12 and abs(lrs[-2] - 1e-3 * 0.7) < 1e-12 and abs(lrs[2] - 1e-3 * 0.7 ** L) < 1e-12
assert abs(lrs[-1] - 7e-4) < 1e-12
assert sum(len(x["params"]) for x in g) == len(list(net.parameters()))
ok("lr groups: head 1e-3 · layer l: 1e-3·0.7^(L-l+1) · embeddings 1e-3·0.7^(L+1) · all parameters covered")

# padding / masking: a name's output must not depend on the batch it sits in
ids = W.encode(tok, ["red", "light blue green"]); x1, m1 = W.batch(ids, [0], tok.pad_token_id, "cpu"); x2, m2 = W.batch(ids, [0, 1], tok.pad_token_id, "cpu")
net.eval()
with torch.no_grad(): assert torch.allclose(net(x1, m1)[0], net(x2, m2)[0], atol=1e-5)
ok("max pooling ignores padding (same output alone and padded in a batch)")

# 3 --- train / resume / predict / q
rng = np.random.default_rng(0); base = {"red": (220, 30, 30), "blue": (30, 30, 220), "green": (30, 200, 30), "dark": (-60, -60, -60), "light": (50, 50, 50), "pale": (60, 60, 60)}
mods, cols = ["dark", "light", "pale", ""], ["red", "blue", "green"]
names, hexs = [], []
for i in range(400):
    m, c = mods[i % 4], cols[(i // 4) % 3]; nm = f"{m} {c}".strip() + (" " + "xyz"[i % 3] * (1 + i % 5) if i > 12 else "")
    v = np.clip(np.array(base[c]) + np.array(base.get(m, (0, 0, 0))) + rng.integers(-10, 10, 3), 0, 255)
    names.append(nm); hexs.append("%02x%02x%02x" % tuple(v))
csv = tmp / "colornames.csv"; csv.write_text("name,hex\n" + "\n".join(f"{n},#{h}" for n, h in zip(names, hexs)) + "\nRed,#ffffff\n")   # duplicate of "red" (any case) is dropped
nm, rgb = W.load_names(csv); assert len(nm) == len(set(n.lower() for n in nm)) <= 401
run = tmp / "run"; logs = []
res = W.train(csv, run, clip="fake", folds=3, bs=32, max_epochs=3, patience=2, device="cpu", log=logs.append)
assert all((run / f"fold{k}" / "done.json").exists() and (run / f"fold{k}" / "best.pt").exists() for k in range(3)) and (run / "test.json").exists()
d0 = json.loads((run / "fold0" / "done.json").read_text()); assert d0["epochs_run"] <= 3 and len(d0["hist"]) == d0["epochs_run"]
assert res["test_ensemble"] < res["test_mean_baseline"], res                    # the tiny net learns something beyond the mean colour
ok(f"train: 3 folds, test CIEDE2000 {res['test_ensemble']:.2f} vs mean baseline {res['test_mean_baseline']:.2f}")
(run / "fold1" / "done.json").unlink(); logs.clear()
W.train(csv, run, clip="fake", folds=3, bs=32, max_epochs=3, patience=2, device="cpu", log=logs.append)
assert sum("skipped" in l for l in logs) == 2 and (run / "fold1" / "done.json").exists()
ok("resume: finished folds skipped, missing fold retrained")
words = ["red", "dark blue", "light green xx", "qqq"]
df = W.predict(run, words, device="cpu", log=lambda *_: None)
assert len(df) == 4 and df[["r", "g", "b"]].to_numpy().min() >= 0 and df[["r", "g", "b"]].to_numpy().max() <= 255
sys.path.insert(0, str(HERE.parent / "lut"))
r = W.to_q(run, tmp / "q"); import pandas as pd
q = pd.read_parquet(tmp / "q/assoc/txt__word2color.parquet"); assert q.shape == (4, 12) and np.allclose(q.iloc[:, 1:].sum(1), 1, atol=1e-6)
ok("predict → RGB 0–255 → frozen.lut → 11 shares sum 1")
print("all word2color tests passed")
