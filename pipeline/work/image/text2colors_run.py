"""Bahng, Yoo, Cho, Park, Wu, Ma & Choo 2018 — "Coloring with Words: Guiding Image Colorization Through Text-based Palette
Generation" (ECCV; references/pdf/bahng2018_text2colors_arXiv1804.04128.pdf; page numbers = arXiv PDF pages). Authors' code
(MIT): work/ext/text2colors/Text2Colors (never edited; this wrapper patches it in memory only). Image group, association
mode: the colour knowledge is in human-made palettes (PAT dataset, 10,183 text–five-colour palette pairs: 9,165 for
training, 1,018 for testing).

What is run
  TPN only (the text -> palette half, p.6-8 §4.1). The palette-based colourisation half (PCN, p.9 §4.2) colours a grey image
  with a palette; it adds nothing to a word's colours and is not used.
  train    : the authors' own main.py --mode train_TPN (PAT training part, GloVe-initialised embeddings), with the in-memory
             patches below and the PAPER's settings: 500 epochs, Adam lr 0.0002 (p.10 §4.3; delta 1, lambda_H 100,
             lambda_KL 0.5 are also the code's defaults). `--code-defaults` runs the released code's own defaults instead
             (1000 epochs, lr 5e-4); the rest (batch 32, hidden 150, checkpoint every 50 epochs) are code defaults, the paper
             is silent.
  generate : for every word of the word list, the authors' test_TPN procedure (solver.test_TPN): the word is the input text, 10 palettes
             are sampled (solver.py: `for num_gen in range(10)`), each of five Lab(D50) colours. Palette colours -> sRGB with the
             authors' util.lab2rgb_1d (D50, clipped) -> frozen LUT (shared last step); every palette colour has equal weight
             (the paper defines no weights), 10 x 5 = 50 colours per word, mean of the LUT shares.
             Text with a token outside the training text -> NO VALUE (p.21: unknown tokens are "words not included in the
             training set", for which "our model fails and outputs the same washed-out grayish-brown palettes"). A word is
             lower-cased and split on spaces; every token must occur in train_names.pkl. The index of a token comes from the
             dictionary the authors build from all_names.pkl (solver.prepare_dict), which also holds the test-only words.

Paper and released code (the paper is the reference where it speaks, the released code where the paper is silent)
  - epochs: paper p.10 §4.3 "500 epochs", code default 1000. lr: paper "0.0002", code default 5e-4. `train` uses the
    paper's; `--code-defaults` gives the code's.
  - text length: a text has T words and is zero-padded to the longest text (11 tokens). The paper sums over the T words:
    the discriminator's condition is the mean of the T conditioning vectors (p.6), the attention weights are normalised
    over k = 1..T (p.8 eqs. 8-9), and the KL term is taken on the T hidden states (p.7 eq. 4). The released code computes
    all three over the 11 positions. P3 and P4 restrict them to the T words.
  - first colour: eqs. (7)-(10) on p.8 give the context of every colour by attention. The released code replaces it with a
    mean for the first colour, in a branch that cannot run (it averages over the batch axis and returns an unbound name).
    P1 uses attention for all five colours. The state before the first colour is the encoder's last hidden state and the
    colour before the first is zero (solver.py); the paper does not define them.
  - weight initialisation: paper p.10 "a Gaussian distribution with zero mean and standard deviation of 0.05"; the code
    applies it to the Linear layers (util.init_weights_normal), the embeddings come from GloVe and the GRUs keep the
    PyTorch default. The paper does not name the layers; the code is followed.
  - checkpoint used for generation = the last one saved (`--epoch`, default: the largest on disk).

In-memory patches
  P1 TPN.AttnDecoderRNN.forward: the context of every colour, the first included, = attention over the conditioning
     vectors (eqs. 7-10).
  P2 CA_NET.reparametrize: `torch.cuda.FloatTensor(...).normal_` -> torch.randn(..., generator) on the model's device (seeded
     per word for reproducibility). Same distribution (paper p.8: c = mu + sigma * eps, eps ~ N(0, I)).
  P3 Attn.forward: `.cuda()` -> the hidden state's device; positions after the T words get weight 0 (energy -inf before the
     softmax), from the text lengths the released function already receives (`each_size`).
  P4 EncoderRNN.forward: conditioning vectors after the T words are set to zero, so the sum the authors divide by T
     (solver.py, "Condition for the discriminator") is the mean of the T vectors; mu and logvar are returned for the T
     words only, so the authors' KL_loss (a mean over elements) covers the T hidden states. The GRU still reads the
     padded sequence, as released; padding follows the text, so the T vectors themselves are the same.
  Evaluation mode (`encoder.eval(); G.eval()`) for generation: solver.test_TPN never calls .eval(), so the released test code
     runs BatchNorm1d (decoder `out`) with the statistics of whichever words share the batch — a word's palettes would depend
     on its neighbours. eval() uses the running statistics and makes every word independent. Paper silent.

Inputs
  T1  PAT, the five pickle files the authors' code reads, in <run>/data/hexcolor_vf/: all_names, train_names,
      train_palettes_rgb, test_names, test_palettes_rgb (.pkl). The link in the authors' install_pre.sh no longer serves
      them; copies are kept in other public repositories (list and sha256: work/ext/text2colors/pat_original/SOURCE.md).
      PAT terms: free research use, cite the paper (authors' README). The files are not redistributed here.
      `pat_check.py --run <run>` verifies the sha256 of the five files and their counts.
  T2  GloVe 840B 300d, https://nlp.stanford.edu/data/glove.840B.300d.zip (2.0 GB zip / 5.6 GB txt, PDDL), at
      ../data/glove.840B.300d.txt relative to the run directory. On the first `train`, the authors' code
      (util.load_pretrained_embedding) builds <run>/data/Color-Hex-vf.pth from it: GloVe vectors for the dictionary words,
      unseeded N(0, 1) rows for the others. The function holds the whole GloVe file in memory.
  Python needs matplotlib and scikit-image (solver.py imports them); no other package.

Usage (run directory = a new empty folder holding data/):
  python3 text2colors_run.py train    --run runs/t2c [--code-defaults]
  python3 text2colors_run.py generate --run runs/t2c --words words.txt --out t2c_pre [--epoch 500]
  python3 text2colors_run.py table    --pre t2c_pre --out studies/assoc/img__text2colors.parquet
`generate` stores the palettes (palettes_lab, the pre-LUT output) and `shares` (table of that run, a record); `table` applies
the table selected by WC_LUT to palettes_lab, so a lookup-table alternative re-runs `table` only.
GPU cost: the TPN is a one-layer GRU, 9,165 training pairs, 500 epochs of 286 batches: under a GPU hour (a CPU run takes
longer but works); generation for 37,000 words x 10 palettes: minutes on a GPU."""
import argparse, hashlib, os, runpy, sys, types
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent; W = HERE.parent
REPO = W / "ext/text2colors/Text2Colors"
sys.dont_write_bytecode = True; os.environ["PYTHONDONTWRITEBYTECODE"] = "1"   # keep the cloned repo untouched (also in spawned loader workers)
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO))
import torch, torch.nn as nn
import imgcore as I
from model import TPN                                                   # authors' modules (noqa: E402)
import util as U                                                        # authors' util.py

N_GEN = 10                                                              # solver.test_TPN: `for num_gen in range(10)`
_NOISE = {"gen": None}

def _reparametrize(self, mu, logvar):                                   # P2
    std = logvar.mul(0.5).exp_()
    eps = torch.randn(std.shape, generator=_NOISE["gen"], dtype=std.dtype, device="cpu").to(std.device) if _NOISE["gen"] is not None \
        else torch.randn_like(std)
    return eps * std + mu

def _attn_forward(self, hidden, encoder_outputs, each_size):            # P3
    seq_len, batch_size = encoder_outputs.size(0), encoder_outputs.size(1)
    attn_energies = torch.zeros(seq_len, batch_size, 1, device=hidden.device)
    for i in range(seq_len): attn_energies[i] = self.score(hidden, encoder_outputs[i])
    length = torch.as_tensor(each_size, device=hidden.device).view(1, batch_size, 1)
    after_text = torch.arange(seq_len, device=hidden.device).view(seq_len, 1, 1) >= length
    return self.softmax(attn_energies.masked_fill(after_text, float("-inf"))).permute(1, 2, 0)

def _decoder_forward(self, last_palette, last_decoder_hidden, encoder_outputs, each_input_size, i):   # P1
    attn_weights = self.attn(last_decoder_hidden.squeeze(0), encoder_outputs, each_input_size)
    context = torch.bmm(attn_weights, encoder_outputs.transpose(0, 1))
    gru_input = torch.cat((last_palette, context.squeeze(1)), 1)
    gru_hidden = self.gru(gru_input, last_decoder_hidden)
    palette = self.out(gru_hidden.squeeze(0))
    return palette, context.unsqueeze(0), gru_hidden, attn_weights

def _encoder_forward(self, word_inputs, hidden):                        # P4
    embedded = self.embed(word_inputs).transpose(0, 1)
    output, hidden = self.gru(embedded, hidden)
    c_code, mu, logvar = self.ca_net(output)                            # (11, B, 150) each
    in_text = (word_inputs != 0).transpose(0, 1)                        # (11, B); index 0 = padding (data_loader.PAT_Dataset)
    return c_code * in_text.unsqueeze(2).to(c_code.dtype), hidden, mu[in_text], logvar[in_text]

def patch():
    TPN.CA_NET.reparametrize = _reparametrize; TPN.Attn.forward = _attn_forward; TPN.AttnDecoderRNN.forward = _decoder_forward
    TPN.EncoderRNN.forward = _encoder_forward

def lab_to_rgb255(lab_palettes):
    """(n,5,3) Lab (D50) -> (n,5,3) sRGB 0-255, the authors' util.lab2rgb_1d (clip=True)."""
    return np.array([[U.lab2rgb_1d(np.asarray(c, float)) for c in p] for p in lab_palettes]) * 255.0

# ---------- generation ----------
def load_dictionary(run):
    import pickle
    d = U.Dictionary()
    with open(Path(run) / "data/hexcolor_vf/all_names.pkl", "rb") as f:
        for t in pickle.load(f): d.index_elements(t)                    # solver.prepare_dict
    return d

def load_train_vocab(run):
    """Tokens of the training text (train_names.pkl): the words the model has seen (p.21)."""
    import pickle
    with open(Path(run) / "data/hexcolor_vf/train_names.pkl", "rb") as f:
        return {t for text in pickle.load(f) for t in text}

def tokens_of(word): return str(word).lower().split()

def words_in_vocab(d, known, word):
    t = tokens_of(word); return bool(t) and len(t) <= d.max_len and all(x in known and x in d.word2index for x in t)

@torch.no_grad()
def generate_palettes(encoder, G, d, word, n_gen=N_GEN, device="cpu"):
    """n_gen palettes (n_gen,5,3) in Lab(D50) for one input text; solver.test_TPN with the n_gen repeats as one batch."""
    _NOISE["gen"] = torch.Generator().manual_seed(int(hashlib.md5(str(word).encode()).hexdigest()[:8], 16))
    seq = [0] * d.max_len
    for k, x in enumerate(tokens_of(word)): seq[k] = d.word2index[x]
    txt = torch.LongTensor([seq] * n_gen).to(device); each = [len(tokens_of(word))] * n_gen
    palette = torch.zeros(n_gen, 3, device=device); fake = torch.zeros(n_gen, 15, device=device)
    h0 = encoder.init_hidden(n_gen).to(device); enc_out, dec_h, mu, logvar = encoder(txt, h0)
    for i in range(5):
        palette, _, dec_h, _ = G(palette, dec_h.squeeze(0), enc_out, each, i); fake[:, 3 * i:3 * (i + 1)] = palette
    return fake.view(-1, 5, 3).cpu().numpy().astype(np.float64)

def word_shares(lab_palettes):
    """palettes -> 11 shares: every palette colour equal weight, read by the frozen LUT (shared last step)."""
    q = I.lut(lab_to_rgb255(lab_palettes).reshape(-1, 3)).mean(0); return q / q.sum()

def build_models(d, W_emb, device="cpu", hidden=150, n_layers=1, dropout=0.2):
    enc = TPN.EncoderRNN(d.n_words, hidden, n_layers, dropout, W_emb).to(device)
    G = TPN.AttnDecoderRNN(d, hidden, n_layers, dropout).to(device); return enc, G

def generate(words, enc, G, d, known, out, device="cpu", log=print):
    enc.eval(); G.eval(); out = Path(out)
    for r, w in enumerate(words):
        p = I.out_path(out, w)
        if p.exists(): continue
        if not words_in_vocab(d, known, w):
            I.save_npz_atomic(p, palettes_lab=np.full((N_GEN, 5, 3), np.nan), shares=np.full(11, np.nan), in_vocab=np.array(False))
        else:
            pal = generate_palettes(enc, G, d, w, N_GEN, device)
            I.save_npz_atomic(p, palettes_lab=pal, shares=word_shares(pal), in_vocab=np.array(True))
        if r % 1000 == 0: log(f"{r}/{len(words)} {w}")

def table(pre, out):
    """word + 11 shares (word_shares of the stored palettes, table selected by WC_LUT; out of vocabulary = NaN) at `out`."""
    import pandas as pd
    rows, words = [], []
    for f in sorted(Path(pre).glob("??/*.npz")):
        z = np.load(f); words.append(f.stem)
        rows.append(word_shares(z["palettes_lab"]) if bool(z["in_vocab"]) else np.full(11, np.nan))
    t = pd.DataFrame(np.array(rows, float).reshape(-1, 11), columns=I.C11); t.insert(0, "word", words); I.parquet_atomic(t, Path(out)); return t

# ---------- training: the authors' main.py, unchanged ----------
def train(run, extra_args=(), device=None):
    run = Path(run).resolve(); run.mkdir(parents=True, exist_ok=True); patch(); cwd = os.getcwd(); os.chdir(run)
    argv = sys.argv; sys.argv = [str(REPO / "main.py"), "--mode", "train_TPN", *extra_args]
    try: runpy.run_path(str(REPO / "main.py"), run_name="__main__")
    finally: sys.argv = argv; os.chdir(cwd)

def latest_epoch(run):
    return max(int(p.name.split("_")[0]) for p in (Path(run) / "models/TPN").glob("*_G_encoder.ckpt"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--run", required=True); t.add_argument("--code-defaults", action="store_true")
    g = sub.add_parser("generate"); g.add_argument("--run", required=True); g.add_argument("--words", required=True); g.add_argument("--out", required=True)
    g.add_argument("--epoch", type=int); g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    tb = sub.add_parser("table"); tb.add_argument("--pre", required=True); tb.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "table": print(table(a.pre, a.out).shape)
    elif a.cmd == "train": train(a.run, [] if a.code_defaults else ["--num_epochs", "500", "--lr", "0.0002"])
    else:
        patch(); d = load_dictionary(a.run); known = load_train_vocab(a.run); W_emb = torch.load(Path(a.run) / "data/Color-Hex-vf.pth", map_location="cpu")
        enc, G = build_models(d, W_emb, a.device); ep = a.epoch or latest_epoch(a.run); m = Path(a.run) / "models/TPN"
        enc.load_state_dict(torch.load(m / f"{ep}_G_encoder.ckpt", map_location=a.device)); G.load_state_dict(torch.load(m / f"{ep}_G_decoder.ckpt", map_location=a.device))
        words = [x.strip() for x in Path(a.words).read_text().splitlines() if x.strip()]; print("epoch", ep, len(words), "words")
        generate(words, enc, G, d, known, a.out, a.device)
