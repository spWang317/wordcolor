"""Salim, Pial & Mueller 2026, "What is the Color of Serendipity?" (IEEE TVCG 32(1):670–680) — Word2Color, CLIP variant only.
Text group, association mode. Page numbers = PDF pages of references/pdf/salim2026_word2color.pdf.

The method as published (kept), pp.3–5:
  - concept (word or phrase) → CLIP text encoder → token-embedding sequence → regression head → RGB (0–255).
    Head: Conv1D(128 filters, kernel 1) → global max pooling over tokens → Linear(3).            (3.2, p.3–4)
  - loss: MSE over the three RGB channels.                                                       (3, p.3)
  - data: meodai/color-names (name → hex); 10 % kept as the final test set, the other 90 % for training and 10-fold
    cross-validation; early stopping patience 5 on validation CIEDE2000; repeated until < 15 epochs.   (3.1 p.3, 4.1 p.5)
  - CLIP setting: encoder fine-tuned (not frozen), head lr 1e-3, encoder layer-wise exponential decay 0.7 with later layers
    faster (Table 1, 3.2 (iii) p.4). Image encoder not used.                                      (3.2 p.4)
  - Our use: predict an RGB for every dictionary word (association mode) → frozen.lut(rgb) → 11 shares. One RGB per
    word, as in the paper (a point, no vibrancy/palette options, p.3 "optionally"). Not implemented: the Word2Vec / RoBERTa /
    GPT variants, vibrancy, the web interface.

Changes to the published method: data — none needed (CLIP weights and meodai/color-names are free); last step → frozen.lut;
fills where the paper is silent:
  W1  p.4 "CLIP text encoder (428M parameters)": no checkpoint named. 428M is the parameter count of the whole openai ViT-L/14
      model (text tower alone ≈ 123M), so the text tower of openai/clip-vit-large-patch14 is used (HF CLIPTextModel; the image
      tower is not loaded). Inference from the number, not stated by the paper.
  W2  p.4 which hidden states reach the head: "token embedding sequence" → last_hidden_state of the text tower (after its final
      layer norm), every token incl. start / end tokens; padding positions are excluded from the max pooling.
  W3  p.4 head activation not stated → ReLU after the Conv1D (the usual choice; the max pool of an un-activated linear map would
      make the 128 filters a plain linear map).
  W4  p.5 optimizer / batch / epochs cap / lr schedule / seed not stated → Adam (no weight decay), batch 64, constant lr (the
      paper says "constant" for RoBERTa, p.4 Table 1; nothing for CLIP), cap 50 epochs (paper: all folds < 15, so the cap is never
      reached when the paper's behaviour holds; it is logged if it is), seed 20261020 (+fold), fp32.
  W5  p.4 layer-wise decay indexing → head lr 1e-3; encoder layer l of L=12 (1 = lowest) gets 1e-3·0.7^(L−l+1); the token /
      position embeddings 1e-3·0.7^(L+1); the final layer norm shares the top layer's lr. (Top layer = 7e-4 …, bottom layer
      ≈ 2.0e-5.)
  W6  p.3 target scale: RGB/255 is regressed (same least-squares problem, only a constant factor on the loss); outputs × 255, clipped to
      0–255. Input text = name as is (CLIP tokenizer lower-cases), max 77 tokens (CLIP limit), dynamic padding.
  W7  p.5 CIEDE2000 between predicted and true RGB: sRGB (D65) → Lab → CIEDE2000 (Sharma et al. 2005, kL=kC=kH=1).
  W8  p.5 split and fold assignment: seeded shuffle (names de-duplicated by lower case, first kept); test = first 10 %, remaining 90 %
      cut into 10 consecutive folds. Dataset version: the paper's access date 2024-03-01 (ref [21]) → the commit of
      meodai/color-names that is the last one on or before 2024-03-01 (p.8 reference list; the paper names no commit).
  W9  p.5 which model predicts new words: the paper reports one CV mean and one test score and names no final model → the mean of
      the 10 fold models' RGB predictions (a point in RGB). Test CIEDE2000 is reported for this mean and for the single folds.
      (Alternative, not used: refit on all 90 %; needs a stopping epoch the paper does not give.)

Usage:
  python word2color.py train   --names colornames.csv --out RUNDIR [--clip openai/clip-vit-large-patch14]   (GPU; resumable by fold)
  python word2color.py predict --out RUNDIR [--words FILE] [--bs 512]    # → RUNDIR/word2color_rgb.parquet (one RGB per word)
  python word2color.py q       --out RUNDIR --qout OUT                  # frozen.lut → OUT/assoc/txt__word2color.parquet (local)
colornames.csv: columns name,hex (meodai src/colornames.csv).

Inputs:
  1. meodai/color-names, pinned commit: git clone https://github.com/meodai/color-names ; then
     git checkout $(git rev-list -1 --before="2024-03-02" origin/main)   (last commit on/before 2024-03-01; record the hash in
     frozen.json). File src/colornames.csv. Licence MIT. ~1–2 MB. (The paper says "30,282+" names; the script prints the count.)
  2. OpenAI CLIP ViT-L/14 weights via Hugging Face `openai/clip-vit-large-patch14` (licence MIT): ≈ 1.7 GB for the full repo;
     only the text-tower tensors (≈ 0.5 GB) are used, but from_pretrained reads the whole safetensors file. Pin the HF revision hash.
  3. Python packages on the server: torch, transformers (nothing else; CIEDE2000 is implemented here). No new package locally.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
CLIP = "openai/clip-vit-large-patch14"
SEED = 20261020
HEAD_LR, DECAY = 1e-3, 0.7
BATCH, MAX_EPOCHS, PATIENCE, FOLDS, TEST_FRAC = 64, 50, 5, 10, 0.10

# ---------------------------------------------------------------- colour metric (W7)
_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])
def rgb2lab(rgb):
    c = np.asarray(rgb, float) / 255
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    t = (lin @ _M.T) / _WHITE; d = 6 / 29
    f = np.where(t > d ** 3, np.cbrt(t), t / (3 * d ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)

def ciede2000(lab1, lab2):
    """Sharma, Wu & Dalal 2005 (kL = kC = kH = 1); arrays …×3."""
    L1, a1, b1 = np.moveaxis(np.asarray(lab1, float), -1, 0); L2, a2, b2 = np.moveaxis(np.asarray(lab2, float), -1, 0)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2); Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2; C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360; h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dL = L2 - L1; dC = C2p - C1p
    dh = h2p - h1p; dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh)); dh = np.where(C1p * C2p == 0, 0, dh)
    dH = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lm = (L1 + L2) / 2; Cpm = (C1p + C2p) / 2
    hs = h1p + h2p; hm = np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2))
    hm = np.where(C1p * C2p == 0, hs, hm)
    T = 1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm)) + 0.32 * np.cos(np.radians(3 * hm + 6)) - 0.20 * np.cos(np.radians(4 * hm - 63))
    dth = 30 * np.exp(-(((hm - 275) / 25) ** 2)); Rc = 2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2); Sc = 1 + 0.045 * Cpm; Sh = 1 + 0.015 * Cpm * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return np.sqrt((dL / Sl) ** 2 + (dC / Sc) ** 2 + (dH / Sh) ** 2 + Rt * (dC / Sc) * (dH / Sh))

def de2000_rgb(pred, true): return ciede2000(rgb2lab(np.clip(pred, 0, 255)), rgb2lab(true))

# ---------------------------------------------------------------- data (W8)
def load_names(path):
    import pandas as pd
    df = pd.read_csv(path, keep_default_na=False); df.columns = [c.strip().lower() for c in df.columns]
    df["key"] = df["name"].astype(str).str.strip().str.lower()
    df = df[df.key != ""].drop_duplicates("key", keep="first").reset_index(drop=True)
    h = df["hex"].astype(str).str.strip().str.lstrip("#")
    rgb = np.array([[int(x[i:i + 2], 16) for i in (0, 2, 4)] for x in h], float)
    return df["name"].astype(str).str.strip().tolist(), rgb

def split(n, seed=SEED, folds=FOLDS, test_frac=TEST_FRAC):
    p = np.random.default_rng(seed).permutation(n); nt = int(round(n * test_frac))
    return p[:nt], np.array_split(p[nt:], folds)

# ---------------------------------------------------------------- model (W1–W3, W5)
def load_backbone(name=CLIP):
    """(tokenizer, CLIPTextModel). The image tower is not loaded."""
    from transformers import CLIPTokenizer, CLIPTextModel
    return CLIPTokenizer.from_pretrained(name), CLIPTextModel.from_pretrained(name)

def make_model(encoder):
    import torch
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self, enc):
            super().__init__(); self.enc = enc; h = enc.config.hidden_size
            self.conv = nn.Conv1d(h, 128, kernel_size=1); self.out = nn.Linear(128, 3)
        def forward(self, ids, mask):
            x = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state              # B×T×H
            z = torch.relu(self.conv(x.transpose(1, 2)))                                   # B×128×T
            z = z.masked_fill(~mask.bool()[:, None, :], float("-inf")).max(-1).values      # global max pool over real tokens
            return self.out(z)                                                             # RGB / 255
    return Net(encoder)

def param_groups(net, head_lr=HEAD_LR, decay=DECAY):
    """W5. Layer l of L (1 = lowest): head_lr·decay^(L−l+1); embeddings: decay^(L+1); final layer norm = top layer."""
    enc = net.enc.text_model if hasattr(net.enc, "text_model") else net.enc
    L = len(enc.encoder.layers); groups = [dict(params=list(net.conv.parameters()) + list(net.out.parameters()), lr=head_lr)]
    groups.append(dict(params=list(enc.embeddings.parameters()), lr=head_lr * decay ** (L + 1)))
    for i, layer in enumerate(enc.encoder.layers, 1): groups.append(dict(params=list(layer.parameters()), lr=head_lr * decay ** (L - i + 1)))
    groups.append(dict(params=list(enc.final_layer_norm.parameters()), lr=head_lr * decay))
    seen = {id(p) for g in groups for p in g["params"]}
    extra = [p for p in net.parameters() if id(p) not in seen and p.requires_grad]
    assert not extra, "parameters outside the text tower and head"
    return groups

def encode(tok, texts):
    return tok(list(texts), truncation=True, max_length=77, padding=False)["input_ids"]

def batch(ids_list, idx, pad, device):
    import torch
    T = max(len(ids_list[i]) for i in idx); ids = torch.full((len(idx), T), pad, dtype=torch.long); m = torch.zeros((len(idx), T), dtype=torch.long)
    for r, i in enumerate(idx): ids[r, :len(ids_list[i])] = torch.tensor(ids_list[i]); m[r, :len(ids_list[i])] = 1
    return ids.to(device), m.to(device)

def predict_ids(net, ids_list, pad, device, bs=512):
    import torch
    net.eval(); out = []
    order = np.argsort([len(x) for x in ids_list], kind="stable")                            # sort by length: less padding
    with torch.no_grad():
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]; ids, m = batch(ids_list, idx, pad, device); out.append(net(ids, m).float().cpu().numpy())
    res = np.zeros((len(ids_list), 3)); res[order] = np.concatenate(out) if out else res[order]
    return np.clip(res * 255, 0, 255)

# ---------------------------------------------------------------- training (resumable by fold)
def train(names_csv, out, clip=CLIP, folds=FOLDS, bs=BATCH, max_epochs=MAX_EPOCHS, patience=PATIENCE, seed=SEED, device=None, log=print):
    import torch
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    names, rgb = load_names(names_csv); n = len(names)
    log(f"{n:,} unique names (paper: 30,282+)")
    test_idx, fold_idx = split(n, seed, folds)
    sig = hashlib.sha256(("\n".join(names) + f"|{seed}|{folds}").encode()).hexdigest()
    cfg_path = out / "config.json"
    cfg = dict(clip=clip, seed=seed, folds=folds, bs=bs, max_epochs=max_epochs, patience=patience, head_lr=HEAD_LR, decay=DECAY, sig=sig, n=n)
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text()); assert old["sig"] == sig and old["clip"] == clip, "run directory belongs to another data / model"
    cfg_path.write_text(json.dumps(cfg, indent=1))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok, enc0 = load_backbone(clip); pad = tok.pad_token_id
    init = {k: v.clone() for k, v in enc0.state_dict().items()}; ids = encode(tok, names)
    test_pred = []
    for k in range(folds):
        fd = out / f"fold{k}"; fd.mkdir(exist_ok=True)
        if (fd / "done.json").exists(): log(f"fold {k}: done, skipped"); continue
        torch.manual_seed(seed + k); np.random.seed(seed + k)
        enc0.load_state_dict(init); net = make_model(enc0).to(device)
        va = fold_idx[k]; tr = np.concatenate([f for j, f in enumerate(fold_idx) if j != k])
        opt = torch.optim.Adam(param_groups(net)); rng = np.random.default_rng(seed + k)
        best, best_ep, best_state, hist = np.inf, -1, None, []
        for ep in range(max_epochs):
            net.train(); perm = rng.permutation(tr); t0 = time.time(); tot = 0.0
            for s in range(0, len(perm), bs):
                idx = perm[s:s + bs]; x, m = batch(ids, idx, pad, device)
                y = torch.tensor(rgb[idx] / 255, dtype=torch.float32, device=device)
                loss = torch.nn.functional.mse_loss(net(x, m), y); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
            v = float(de2000_rgb(predict_ids(net, [ids[i] for i in va], pad, device), rgb[va]).mean()); hist.append(v)
            log(f"fold {k} epoch {ep + 1}: train mse {tot / len(tr):.5f}  val CIEDE2000 {v:.3f}  ({time.time() - t0:.0f}s)")
            if v < best: best, best_ep, best_state = v, ep, {a: b.detach().cpu().clone() for a, b in net.state_dict().items()}
            elif ep - best_ep >= patience: break
        capped = ep + 1 == max_epochs and ep - best_ep < patience
        torch.save(best_state, fd / "best.pt")
        (fd / "done.json").write_text(json.dumps(dict(fold=k, val_ciede2000=best, best_epoch=best_ep + 1, epochs_run=ep + 1, hist=hist, hit_cap=capped, n_train=len(tr), n_val=len(va))))
        log(f"fold {k}: best val {best:.3f} at epoch {best_ep + 1} ({ep + 1} epochs){' — HIT EPOCH CAP' if capped else ''}")
    # test set, used once at the end (W9): ensemble mean and single folds
    net = make_model(enc0).to(device); P = []
    for k in range(folds):
        net.load_state_dict(torch.load(out / f"fold{k}" / "best.pt", map_location=device)); P.append(predict_ids(net, [ids[i] for i in test_idx], pad, device))
    P = np.array(P); tr_all = np.concatenate(fold_idx)
    res = dict(n_test=len(test_idx), test_ensemble=float(de2000_rgb(P.mean(0), rgb[test_idx]).mean()),
               test_folds=[float(de2000_rgb(p, rgb[test_idx]).mean()) for p in P],
               test_mean_baseline=float(de2000_rgb(np.tile(rgb[tr_all].mean(0), (len(test_idx), 1)), rgb[test_idx]).mean()),
               cv_mean=float(np.mean([json.loads((out / f"fold{k}" / "done.json").read_text())["val_ciede2000"] for k in range(folds)])),
               paper=dict(cv=16.35, test=16.4, baseline=24.50))
    (out / "test.json").write_text(json.dumps(res, indent=1)); log("test: " + json.dumps(res)); return res

# ---------------------------------------------------------------- predict (W9) · q (frozen LUT)
def predict(out, words, bs=512, device=None, log=print):
    import torch, pandas as pd
    out = Path(out); cfg = json.loads((out / "config.json").read_text()); device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok, enc = load_backbone(cfg["clip"]); net = make_model(enc).to(device); ids = encode(tok, words); P = []
    for k in range(cfg["folds"]):
        net.load_state_dict(torch.load(out / f"fold{k}" / "best.pt", map_location=device)); P.append(predict_ids(net, ids, tok.pad_token_id, device, bs)); log(f"fold {k} predicted")
    rgb = np.mean(P, 0)
    df = pd.DataFrame(dict(word=words, r=rgb[:, 0], g=rgb[:, 1], b=rgb[:, 2])); df.to_parquet(out / "word2color_rgb.parquet", index=False); return df

def to_q(out, qout):
    import pandas as pd
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "lut"))
    import frozen; from text_common import write_q
    df = pd.read_parquet(Path(out) / "word2color_rgb.parquet"); q = frozen.lut(df[["r", "g", "b"]].to_numpy(float))
    return write_q(qout, "assoc", "word2color", df.word.tolist(), q)

def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--names", required=True); t.add_argument("--out", required=True); t.add_argument("--clip", default=CLIP)
    p = sub.add_parser("predict"); p.add_argument("--out", required=True); p.add_argument("--words"); p.add_argument("--bs", type=int, default=512)
    q = sub.add_parser("q"); q.add_argument("--out", required=True); q.add_argument("--qout", required=True)
    a = ap.parse_args()
    if a.cmd == "train": train(a.names, a.out, a.clip)
    elif a.cmd == "predict":
        if a.words: words = [w for w in Path(a.words).read_text().split("\n") if w]
        else:
            sys.path.insert(0, str(HERE)); from text_common import dictionary_words; words = dictionary_words()
        predict(a.out, words, a.bs)
    else: to_q(a.out, a.qout)

if __name__ == "__main__": main()
