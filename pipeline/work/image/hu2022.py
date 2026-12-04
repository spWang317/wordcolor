"""Hu, Ye, Chen, van Kaick & Huang 2022 — "Self-Supervised Color-Concept Association via Image Colorization"
(IEEE TVCG 29(1):247-256; local PDF references/pdf/hu2022_colorization.pdf, supplement hu2022_colorization_supplement.pdf).
Image group, association mode. Page numbers below are the journal pages (p.247 = PDF page 1).

Rule: where the paper states a value, the paper; where it is silent, the authors' code; else the simplest
rule. "Authors' code" = ColorConcept-Share (work/ext/hu2022/, provided by Bin Chen): the authors' PyTorch rebuild of
their 2022 Caffe code, checked by them against the 2022 outputs (Table 1 reproduced). Module names in [brackets] below are
files of that package.

Published method (as implemented)
  1. Network (p.249 §3.1, Fig. 3; suppl. §1 Table 1): Zhang et al. 2016 colorization network, L -> 313 ab-bin
     distribution (grid 10, in-gamut), pre-trained on ImageNet, fine-tuned on the concept images. Suppl. §1: batch 70,
     10,000 iterations, one training per dataset.
  2. Loss (p.249, eq. 1; "v(.) ... as defined in [37]"): class-rebalanced multinomial cross-entropy, ground truth
     soft-encoded to the 5 nearest ab bins with a Gaussian kernel, sigma = 5. Eq. (1) as printed swaps the roles of P and
     P_gt and puts v on P; we implement Zhang 2016's loss that it cites (v looked up from the ground truth's modal bin).
     The authors' code uses 10 nearest bins; the paper says 5 -> 5 (the authors report the same results).
  3. Read-out (p.249-250 §3.2): per pixel, the 313 bin probabilities p_i at the pixel's lightness give Lab colours c_i;
     eq. (2) p_bar_j = sum_i w_ij p_i; eq. (3) w_ij = exp(-z_ij) / sum_j exp(-z_ij), z = z-score over the library colours
     of the Lab Euclidean distances d_ij; eq. (4) image rating = mean over the foreground pixels F (U^2-Net, Qin 2020);
     concept rating = "the average probability distribution of all the images" (p.250); post-processing: halve the entry
     of p_bar whose library colour has a = b = 0, renormalise (p.250).
     The authors' 2022 code sums over pixels and images and multiplies the a = b = 0 entries by 0.3 / 0.75 chosen per data
     set; the paper states mean and halving -> paper. Both are options (--agg, --neutral-factor) for the
     reproduction check hu2022_repro.py only.
  4. Colour library: the paper has no single main library. Its datasets use BCP-37 (Recycling6), UW-58 (Fruit12),
     UW-71 (Fruit5, Vegetable5) (p.250-251 §4.1). We use UW-58: it is the example library of the method description
     (p.249 "e.g., UW-58 colors ... shown in this example"; Fig. 2 and the p.254-255 application) and the library
     of the largest dataset (Fruit12). All three libraries are computed in the read-out and stored (hu_<lib>.parquet, for
     the E2 check work/eval/reproduce.py); only UW-58 feeds the 11-colour value. Scores -> frozen.patch_rule over the 58
     colours' LUT shares (shared last step, like Rathore in to_q.py).

Paper silent -> authors' code
  training  Adam lr 3.16e-5, betas (.9, .99), weight decay 1e-3 on the trainable parameters, constant rate [net/finetune.py];
            Caffe-style BatchNorm: scale / shift frozen at 1 / 0, moving average .999 [net/model.py caffe_style_batchnorm];
            loss summed over pixels and bins, divided by the batch size [net/encode.py rebalanced_loss]; grey images
            (all |a|, |b| <= 5 on the subsampled grid) weight 0 [NonGrayMask]; ground-truth ab = every 4th pixel
            [data_ab_ss]; bf16 autocast on GPU; the prior p~ = Zhang's prior_probs.npy as is (same file);
            input = image resized to 256 x 256 (bilinear, no anti-aliasing, stored as uint8), random 176 crop, random
            mirror [imageio.train_lab, finetune.make_batch]; samples = a new random permutation of all training images
            per epoch [finetune.BatchSampler].
  read-out  input resized to 224 x 224 (caffe.io bilinear, no anti-aliasing) -> 56 x 56 output; probabilities
            softmax(logits / 0.38) [model.annealed_probs] (the paper names no temperature; read literally it would be 1); pixel lightness = full-resolution L zoomed to 56 x 56 (cubic
            spline) [imageio.infer_inputs]; w_ij table over 25 lightness groups of width 4 (centres 2, 6, ..., 98)
            [mapping.py]; z-score with population std; foreground = U^2-Net soft mask with rembg's pre-processing (LANCZOS
            to 320), 0-255, resized to the image then to 56 x 56 with LANCZOS, > 5 [masking.py]; "a = b = 0" = library
            colours with |a| < 1 and |b| < 1 [colorlib.zero_ab_indices]: UW-58 5, UW-71 6, BCP-37 5 colours (exactly zero
            would give 5 / 6 / 1 — only the BCP-37 E2 / reproduction rows differ; the 11-colour value uses UW-58).

Our assignments
  input   our shared screenshot tiles (imgcore.captures / tiles), overlay undone (imgcore.undo_overlay), one query
       per word. Exact page-background pixels are not part of any picture: they are removed from the foreground set F
       (same rule as imgcore.tile_pixels), on the 56 x 56 grid (area share > .5).
  model   ONE model for the whole dictionary as one "dataset" (the dictionary has no 5-12-concept groups);
       a tile whose foreground is empty is skipped, a word with no usable tile = no value.
  port    Caffe -> PyTorch, same released Zhang 2016 weights (colorization_release_v2, eccv16; the authors'
       package ships the same file, sha256 9b330a0b).
  Split: the paper defines none, and the concept rating is read out on the same images the network was fine-tuned on
       (p.249 §3; p.250 after eq. 4; the authors' code does the same [datasets.py]). So training uses every tile of every
       word and the read-out uses every tile.

Inputs (versions and hashes recorded in frozen.json)
  D1  Zhang 2016 PyTorch weights `colorization_release_v2-9b330a0b.pth` (richzhang/colorization, BSD-2-Clause)
  D2  `pts_in_hull.npy`, `prior_probs.npy` (richzhang/colorization caffe branch resources/, BSD-2-Clause)
  D3  U^2-Net code (xuebinqin/U-2-Net, Apache-2.0; model/u2net.py) and `u2net.pth`

Usage (server, GPU):
  python3 hu2022.py train   --roots <pictures roots> --weights D1 --pts D2 --prior D2 --out ckpt_dir [--device cuda]
  python3 hu2022.py readout --roots <pictures roots> --ckpt ckpt_dir/final.pt --pts D2 --u2net-repo <U-2-Net clone>
                            --u2net-weights u2net.pth --out hu_pre [--shard 0/4]
  python3 hu2022.py table   --pre hu_pre --out studies/assoc/img__hu2022.parquet [--lib-dir <dir>]  # + hu_uw58/uw71/bcp37.parquet
The read-out stores the library distributions p_uw58 / p_uw71 / p_bcp37 (pre-LUT output) and `shares` (main table, a record);
`table` applies the table selected by WC_LUT to p_uw58, so a lookup-table alternative re-runs `table` only.
Both train and readout are resumable (checkpoint every --ckpt-every iterations, deterministic sample stream;
readout skips finished words)."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F_
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import imgcore as I, rathore as R

NQ = 313; BATCH = 70; ITERS = 10_000                                    # suppl. §1
SIGMA = 5.0; KNN = 5                                                    # p.249 §3.1 (authors' code 10 -> paper)
GAMMA = 0.5                                                             # Zhang 2016 eq. (4) p.6 (checked): lambda = 1/2 mix with the uniform distribution
NEUTRAL_FACTOR = 0.5                                                    # p.250 "halve" (authors' code 0.3 / 0.75 per data set -> paper)
# paper silent -> authors' code
LR = 3.16e-5; BETAS = (0.9, 0.99); WD = 1e-3                            # [net/finetune.py] defaults = Zhang's Caffe solver; constant rate
BN_MOMENTUM = 1e-3                                                      # [net/model.py] Caffe BatchNorm moving average .999
TRAIN_SIZE, CROP = 256, 176                                             # [imageio.train_lab, finetune.make_batch]
TEST_SIZE = 224; OUT_SIZE = TEST_SIZE // 4; T_ANNEAL = 0.38             # [imageio.infer_inputs, model.annealed_probs]
N_GROUPS = 25                                                           # [mapping.py] lightness groups of width 4
ZERO_AB = 1.0                                                           # [colorlib.zero_ab_indices] |a| < 1 and |b| < 1
MASK_THRESHOLD = 5                                                      # [masking.py] 0-255 soft mask at 56 x 56, > 5
NONGRAY_THRESH = 5                                                      # [encode.py NonGrayMask]
LIB_FILES = dict(uw58="ext/rathore/repo/UW58_Colors.csv", uw71="ext/gptcca/gpt-cca-main/data/UW71coordinates_long.csv",
                 bcp37="ext/hu2022/ColorConcept-Share/data/color_libraries/bcp37_lab.csv")   # BCP-37: the authors' file behind Table 1 (4 colours differ
# from the Rathore repository copy by up to 4.7 in a, b; its white has b = -1.14, outside |b| < 1) — E2 check only
MAIN_LIB = "uw58"                                                        # library of the 11-colour value; the other two are stored for the E2 reproduction check

# ---------- network: Zhang et al. 2016 (eccv16) layout; key names match the released PyTorch state dict ----------
class ColorizationNet(nn.Module):
    """Same layers and parameter names as richzhang/colorization `ECCVGenerator`, but forward() returns the 313-bin
    logits (the released class only returns a regressed ab). `ch` lets the smoke test build a tiny random network."""
    def __init__(self, ch=(64, 128, 256, 512, 512, 512, 512, 256)):
        super().__init__()
        c1, c2, c3, c4, c5, c6, c7, c8 = ch; bn = nn.BatchNorm2d; C = nn.Conv2d; R_ = lambda: nn.ReLU(True)
        self.model1 = nn.Sequential(C(1, c1, 3, 1, 1), R_(), C(c1, c1, 3, 2, 1), R_(), bn(c1))
        self.model2 = nn.Sequential(C(c1, c2, 3, 1, 1), R_(), C(c2, c2, 3, 2, 1), R_(), bn(c2))
        self.model3 = nn.Sequential(C(c2, c3, 3, 1, 1), R_(), C(c3, c3, 3, 1, 1), R_(), C(c3, c3, 3, 2, 1), R_(), bn(c3))
        self.model4 = nn.Sequential(C(c3, c4, 3, 1, 1), R_(), C(c4, c4, 3, 1, 1), R_(), C(c4, c4, 3, 1, 1), R_(), bn(c4))
        self.model5 = nn.Sequential(C(c4, c5, 3, 1, 2, dilation=2), R_(), C(c5, c5, 3, 1, 2, dilation=2), R_(), C(c5, c5, 3, 1, 2, dilation=2), R_(), bn(c5))
        self.model6 = nn.Sequential(C(c5, c6, 3, 1, 2, dilation=2), R_(), C(c6, c6, 3, 1, 2, dilation=2), R_(), C(c6, c6, 3, 1, 2, dilation=2), R_(), bn(c6))
        self.model7 = nn.Sequential(C(c6, c7, 3, 1, 1), R_(), C(c7, c7, 3, 1, 1), R_(), C(c7, c7, 3, 1, 1), R_(), bn(c7))
        self.model8 = nn.Sequential(nn.ConvTranspose2d(c7, c8, 4, 2, 1), R_(), C(c8, c8, 3, 1, 1), R_(), C(c8, c8, 3, 1, 1), R_(), C(c8, NQ, 1, 1, 0))
        self.softmax = nn.Softmax(dim=1)
        self.model_out = nn.Conv2d(NQ, 2, 1, 1, 0, bias=False)        # released regression head; unused here (kept so the weights load strictly)

    def forward(self, L):
        """L: (B,1,H,W) lightness 0-100 -> logits (B,313,H/4,W/4)."""
        x = (L - 50.0) / 100.0                                          # Zhang's normalize_l
        for m in (self.model1, self.model2, self.model3, self.model4, self.model5, self.model6, self.model7, self.model8): x = m(x)
        return x

def caffe_bn(net):
    """Caffe BatchNorm as in the authors' code: no learnable scale / shift (frozen at 1 / 0), moving average .999."""
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = BN_MOMENTUM
            with torch.no_grad(): m.weight.fill_(1.0); m.bias.zero_()
            m.weight.requires_grad_(False); m.bias.requires_grad_(False)
    return net

# ---------- soft-encoding, rebalancing ----------
def soft_encode(ab, pts, k=KNN, sigma=SIGMA):
    """ab (B,2,h,w) -> (B,313,h,w): k nearest bins in ab space, Gaussian weights sigma = 5, normalised (p.249 §3.1)."""
    B, _, h, w = ab.shape
    d = torch.cdist(ab.permute(0, 2, 3, 1).reshape(-1, 2).float(), pts.float())              # (n,313)
    dk, ik = d.topk(k, dim=1, largest=False)
    wk = torch.exp(-dk ** 2 / (2 * sigma ** 2)); wk = wk / wk.sum(1, keepdim=True)
    Z = torch.zeros_like(d).scatter_(1, ik, wk)
    return Z.reshape(B, h, w, -1).permute(0, 3, 1, 2)

def rebalance_weights(prior, gamma=GAMMA):
    """class-rarity weights, Zhang 2016 eqs. (3)-(4) (p.5-6, checked): w ∝ ((1-lambda) p~_q + lambda/Q)^-1, lambda = 1/2,
    normalised to E_p~[w] = 1; v(Z) = w at the modal bin of Z. p~ = Zhang's prior_probs.npy as is, as the authors'
    PriorFactor uses it (no further smoothing)."""
    sm = torch.as_tensor(prior, dtype=torch.float64); sm = sm / sm.sum()
    uni = (sm > 0).double(); uni = uni / uni.sum()                       # PriorFactor: uniform over the prior's non-zero bins
    w = 1.0 / ((1 - gamma) * sm + gamma * uni); w = w / (sm * w).sum()
    return w.float()

def nongray(ab):
    """(B,2,h,w) ab → (B,) 1 if any |a| or |b| exceeds 5, else 0 — the authors' training code drops grayscale images."""
    return (ab.abs() > NONGRAY_THRESH).flatten(1).any(1).to(ab.dtype)

def loss_fn(logits, Z, wq, mask=None):
    """eq. (1) / Zhang 2016: -sum_hw v(Z_hw) sum_q Z_hwq log P_hwq, v = w at the modal bin of Z, times the per-image NonGrayMask;
    summed over pixels and divided by the batch size [encode.rebalanced_loss]."""
    v = wq[Z.argmax(1)]                                                                       # (B,h,w)
    if mask is not None: v = v * mask[:, None, None]
    return -(v * (Z * F_.log_softmax(logits.float(), 1)).sum(1)).sum() / logits.shape[0]

# ---------- colour library and w_ij table ----------
def lab_of_rgb01(rgb01):
    from skimage.color import rgb2lab
    return rgb2lab(np.asarray(rgb01, float).reshape(-1, 1, 3)).reshape(-1, 3)

def library_uw58():
    """UW-58 colours: Lab (58,3) and the 58 x 11 frozen-LUT shares (the LUT reads 0-255 sRGB, like to_q.py)."""
    rgb = R.uw58_rgb()
    return lab_of_rgb01(rgb), I.lut(rgb * 255)

def library_labs():
    """Lab (N,3) of the three libraries, from the same files work/eval/reproduce.py scores against (UW-58 = rathore repo
    UW58_Colors.csv, same order and values as rathore.uw58_rgb; UW-71 sorted by color_index; BCP-37 = the authors' headerless L,a,b file)."""
    import pandas as pd
    out = {}
    for k, f in LIB_FILES.items():
        if f.endswith("_lab.csv"): out[k] = np.loadtxt(R.W / f, delimiter=","); continue
        d = pd.read_csv(R.W / f)
        if "color_index" in d: d = d.sort_values("color_index")
        out[k] = d[["L", "a", "b"]].to_numpy(float)
    return out

def group_centres():
    h = 100.0 / N_GROUPS / 2; return np.linspace(h, 100 - h, N_GROUPS)

def lightness_groups(L):
    """L -> group 0..24: upper edges 4, 8, ..., 100 (right-closed), L > 100 (spline overshoot) -> last group [mapping.py]."""
    g = np.digitize(L, np.linspace(100.0 / N_GROUPS, 100.0, N_GROUPS), right=True); g[L > 100] = N_GROUPS - 1
    return g

def omega_table(pts, lib_lab):
    """w[g, i, j] for lightness group g (centre 2, 6, ..., 98): Lab Euclidean distance of colour (L_g, pts_i) to library
    colour j, z-score over j (population std), softmax(-z) over j (eq. 3). -> (25, 313, N) float32."""
    pts = np.asarray(pts, float); lib = np.asarray(lib_lab, float); out = np.empty((N_GROUPS, len(pts), len(lib)), np.float32)
    for g, l in enumerate(group_centres()):
        c = np.concatenate([np.full((len(pts), 1), l), pts], 1)
        d = np.linalg.norm(c[:, None, :] - lib[None, :, :], axis=2)
        z = (d - d.mean(1, keepdims=True)) / d.std(1, keepdims=True)
        e = np.exp(-z); out[g] = e / e.sum(1, keepdims=True)
    return out

def neutral_mask(lib_lab):
    return (np.abs(lib_lab[:, 1]) < ZERO_AB) & (np.abs(lib_lab[:, 2]) < ZERO_AB)

# ---------- image pre-processing [imageio.py] ----------
def caffe_resize(img01, size):
    """caffe.io.resize_image(img, (size, size), interp_order=1) for a 3-channel float image in [0, 1]."""
    from skimage import transform
    lo, hi = float(img01.min()), float(img01.max())
    if hi <= lo: return np.full((size, size, img01.shape[2]), lo, np.float32)
    out = transform.resize((img01 - lo) / (hi - lo), (size, size), order=1, mode="constant", anti_aliasing=False)
    return (out * (hi - lo) + lo).astype(np.float32)

def infer_inputs(rgb):
    """uint8 RGB -> (L_in (224,224) network input, L_map (56,56) lightness of the output pixels)."""
    from skimage.color import rgb2lab; from scipy import ndimage
    x = rgb.astype(np.float64) / 255.0
    L_in = rgb2lab(caffe_resize(x, TEST_SIZE))[..., 0].astype(np.float32)
    Lf = rgb2lab(x)[..., 0]; h, w = Lf.shape
    Lm = ndimage.zoom(Lf, (OUT_SIZE / h, OUT_SIZE / w), order=3)
    if Lm.shape != (OUT_SIZE, OUT_SIZE):                                 # rounding of the zoom factor: pad / crop with edge values
        Lm = np.pad(Lm, ((0, max(0, OUT_SIZE - Lm.shape[0])), (0, max(0, OUT_SIZE - Lm.shape[1]))), mode="edge")[:OUT_SIZE, :OUT_SIZE]
    return L_in, Lm.astype(np.float32)

def train_example(rgb, rng):
    """uint8 RGB -> (L (1,176,176) 0-100, ab target (2,44,44)): resize 256 as uint8, Lab, random crop 176, random mirror,
    ab point-sampled every 4th pixel."""
    from skimage import transform; from skimage.color import rgb2lab
    rs = transform.resize(rgb.astype(np.float64) / 255.0, (TRAIN_SIZE, TRAIN_SIZE), order=1, mode="constant", anti_aliasing=False)
    lab = rgb2lab(np.clip(np.round(rs * 255.0), 0, 255).astype(np.uint8)).astype(np.float32)
    y, x = rng.integers(0, TRAIN_SIZE - CROP + 1, 2); lab = lab[y:y + CROP, x:x + CROP]
    if rng.random() < 0.5: lab = lab[:, ::-1]
    ab = np.ascontiguousarray(lab[::4, ::4, 1:].transpose(2, 0, 1)); L = np.ascontiguousarray(lab[..., 0:1].transpose(2, 0, 1))
    return L, ab

def split_tiles(crops):
    """(train tiles, read-out tiles): every tile for both."""
    return list(crops), list(crops)

# ---------- training streams ----------
class PermStream(torch.utils.data.Dataset):
    """item i = training image perm_e[i mod n] of epoch e = i // n, with a fresh permutation per epoch [finetune.BatchSampler];
    crop / mirror drawn from rng(seed, i). A pure function of (seed, i), so a run resumes by skipping."""
    def __init__(self, n, seed=0):
        self.n = int(n); self.seed = seed; self._perm = (None, None)
    def __len__(self): return 10 ** 12
    def order(self, i):
        e, k = divmod(int(i), self.n)
        if self._perm[0] != e: self._perm = (e, np.random.default_rng([self.seed, 7, e]).permutation(self.n))
        return int(self._perm[1][k])
    def image(self, g): raise NotImplementedError
    def __getitem__(self, i):
        L, ab = train_example(self.image(self.order(i)), np.random.default_rng([self.seed, int(i)]))
        return torch.from_numpy(L), torch.from_numpy(ab)

class TileStream(PermStream):
    """training images = the training tiles of all words (overlay undone)."""
    def __init__(self, idx, seed=0):
        self.idx = idx; self.cum = np.cumsum(idx.n_train.to_numpy()); super().__init__(self.cum[-1], seed)
    def image(self, g):
        wi = int(np.searchsorted(self.cum, g, side="right")); k = g - (int(self.cum[wi - 1]) if wi else 0); row = self.idx.iloc[wi]
        info, im = I.load(row); train, _ = split_tiles(I.tiles(info, im))
        if not train: train = I.tiles(info, im)[:1]
        return I.undo_overlay(train[k % len(train)])

class ImageStream(PermStream):
    """training images = image files (the reproduction check on the authors' data sets)."""
    def __init__(self, paths, seed=0):
        self.paths = [str(p) for p in paths]; super().__init__(len(self.paths), seed)
    def image(self, g):
        from PIL import Image
        with Image.open(self.paths[g]) as im: return np.asarray(im.convert("RGB"))

# ---------- captured words ----------
def word_index(roots):
    """DataFrame word,json,image + n_tiles (rectangle count in the json) + n_train (= n_tiles); words with >= 1 tile."""
    caps = I.captures(roots); n = []
    for j in caps.json: n.append(len(json.loads(Path(j).read_text())["tiles"]))
    caps["n_tiles"] = n; caps = caps[caps.n_tiles > 0].reset_index(drop=True); caps["n_train"] = caps.n_tiles
    return caps

# ---------- train ----------
def build_net(weights=None, ch=None):
    net = ColorizationNet() if ch is None else ColorizationNet(ch)
    if weights: net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))   # strict: names must match the released port
    return caffe_bn(net)

def train(dataset, net, pts, wq, out, iters=ITERS, batch=BATCH, device="cpu", ckpt_every=500, workers=0, log=print, knn=KNN):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); pts = pts.to(device); wq = wq.to(device); net = caffe_bn(net.to(device)).train()
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=LR, betas=BETAS, weight_decay=WD); it = 0; last = out / "last.pt"
    if last.exists():
        s = torch.load(last, map_location=device); net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); it = s["it"]; log(f"resume at iteration {it}")
    def save(name):
        tmp = out / (name + ".part"); torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), it=it), tmp); os.replace(tmp, out / name)
    amp = str(device).startswith("cuda")                                                     # bf16 autocast on GPU [finetune.py]
    sampler = range(it * batch, iters * batch)
    dl = torch.utils.data.DataLoader(dataset, batch_size=batch, sampler=sampler, num_workers=workers, drop_last=True, pin_memory=amp)
    for L, ab in dl:
        L, ab = L.to(device), ab.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp): logits = net(L)
        loss = loss_fn(logits, soft_encode(ab, pts, knn), wq, nongray(ab)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); it += 1
        if it % 50 == 0 or it == iters: log(f"it {it}/{iters} loss {loss.item():.4f}")
        if it % ckpt_every == 0 and it < iters: save("last.pt")
    save("last.pt"); torch.save(net.state_dict(), out / "final.pt"); return net

# ---------- read-out ----------
class U2Masker:
    """U^2-Net foreground (Qin et al. 2020) as the authors' masking.py through rembg's u2net session: RGB resized to 320
    (LANCZOS), divided by its max, ImageNet normalised, fused output d0 min-max normalised, as 0-255 resized back to the
    image size (LANCZOS); then resized to 56 x 56 (LANCZOS) and thresholded > 5. Returns (56,56) bool."""
    def __init__(self, repo, weights, device="cpu"):
        sys.path.insert(0, str(repo)); from model import U2NET
        self.net = U2NET(3, 1); self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)); self.net.to(device).eval(); self.device = device
    @torch.no_grad()
    def __call__(self, rgb):
        from PIL import Image
        img = Image.fromarray(rgb); x = np.asarray(img.resize((320, 320), Image.LANCZOS), np.float64); x = x / max(float(x.max()), 1e-6)
        x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        d1 = self.net(torch.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32)).to(self.device))[0][0, 0]
        d1 = ((d1 - d1.min()) / (d1.max() - d1.min())).cpu().numpy()
        soft = Image.fromarray((d1 * 255).astype(np.uint8), mode="L").resize(img.size, Image.LANCZOS)
        return np.asarray(soft.resize((OUT_SIZE, OUT_SIZE), Image.LANCZOS)) > MASK_THRESHOLD

def tile_mask(crop, masker):
    """foreground of one raw tile on the 56 x 56 grid: U^2-Net on the corrected tile minus page-background pixels."""
    import cv2
    fg = masker(I.undo_overlay(crop))
    bg = cv2.resize(np.all(crop == I.PAGE_BG, axis=2).astype(np.float32), (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA) > 0.5
    return fg & ~bg

def image_rating(rgb, mask, net, omegas, device="cpu"):
    """uint8 RGB + (56,56) bool foreground -> ({library: SUM over the foreground pixels of eq. (2)}, number of pixels);
    (None, 0) for an empty foreground. omegas = {library: w table (25,313,N)}."""
    n = int(mask.sum())
    if n == 0: return None, 0
    L_in, L_map = infer_inputs(rgb)
    with torch.no_grad(): P = F_.softmax(net(torch.from_numpy(L_in[None, None]).to(device)).float() / T_ANNEAL, 1)[0]   # (313,56,56)
    m = torch.from_numpy(mask).to(device)
    S = torch.zeros(N_GROUPS, NQ, dtype=torch.float64, device=device)
    S.index_add_(0, torch.from_numpy(lightness_groups(L_map)[mask]).to(device), P[:, m].T.double())
    return {k: torch.einsum("gi,gij->j", S, torch.as_tensor(o, dtype=torch.float64, device=device)).cpu().numpy() for k, o in omegas.items()}, n

def concept_rating(per_image, neutral, agg="mean", factor=NEUTRAL_FACTOR):
    """per_image = [(pixel-sum vector, n pixels), ...] with n > 0. agg 'mean' (paper): eq. (4) mean over pixels, then the
    average over images; 'sum' (authors' 2022 code; reproduction check only): sum over pixels and images. Then the a = b = 0
    entries x factor (paper: halve) and renormalise (p.250). None if no image."""
    if not per_image: return None
    p = np.mean([v / n for v, n in per_image], 0) if agg == "mean" else np.sum([v for v, _ in per_image], 0)
    p = np.array(p, float); p[neutral] *= factor
    return p / p.sum()

def word_rating(crops, net, masker, omegas, neutral, device="cpu"):
    """tiles of one word -> ({library: p_hat}, tiles used) or (None, 0)."""
    r = [image_rating(I.undo_overlay(c), tile_mask(c, masker), net, omegas, device) for c in crops]; r = [x for x in r if x[0] is not None]
    if not r: return None, 0
    return {k: concept_rating([(v[k], n) for v, n in r], neutral[k]) for k in omegas}, len(r)

def no_tf32():
    """evaluation in full fp32 [infer.full_fp32]."""
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False

def readout(idx, net, masker, pts, out, device="cpu", shard=(0, 1), log=print):
    no_tf32(); _, lut_lib = library_uw58(); labs = library_labs(); omega = {k: omega_table(pts, v) for k, v in labs.items()}; neutral = {k: neutral_mask(v) for k, v in labs.items()}
    net = net.to(device).eval(); out = Path(out)
    for r in range(shard[0], len(idx), shard[1]):
        row = idx.iloc[r]; p = I.out_path(out, row.word)
        if p.exists(): continue
        info, im = I.load(row); train, read = split_tiles(I.tiles(info, im))
        ph, n = word_rating(read, net, masker, omega, neutral, device)
        if ph is None: I.save_npz_atomic(p, **{f"p_{k}": np.full(len(v), np.nan) for k, v in labs.items()}, shares=np.full(11, np.nan), n_train=len(train), n_read=len(read), n_used=0)
        else: I.save_npz_atomic(p, **{f"p_{k}": v for k, v in ph.items()}, shares=I.patch_rule(ph[MAIN_LIB], lut_lib), n_train=len(train), n_read=len(read), n_used=n)
        if r % 200 == 0: log(f"{r}/{len(idx)} {row.word}")

def table(pre, out, lib_dir=None):
    """11-colour parquet (word + 11 shares: patch rule over p_uw58 with the table selected by WC_LUT; NaN = no value) at `out`;
    with lib_dir also hu_uw58/hu_uw71/hu_bcp37.parquet = word + p00.. (library distribution before the lookup; NaN rows = no value)
    for work/eval/reproduce.py --hu-dir."""
    import pandas as pd
    rows, words, libs = [], [], {k: [] for k in LIB_FILES}; _, lut_lib = library_uw58()
    for f in sorted(Path(pre).glob("??/*.npz")):
        z = np.load(f); words.append(f.stem); p = z[f"p_{MAIN_LIB}"]
        rows.append(I.patch_rule(p, lut_lib) if np.isfinite(p).all() else np.full(11, np.nan))
        for k in libs: libs[k].append(z[f"p_{k}"])
    d = pd.DataFrame(np.array(rows, float).reshape(-1, 11), columns=I.C11); d.insert(0, "word", words); I.parquet_atomic(d, Path(out))
    if lib_dir:
        for k, v in libs.items():
            a = np.array(v, float); t = pd.DataFrame(a, columns=[f"p{j:02d}" for j in range(a.shape[1])]); t.insert(0, "word", words)
            I.parquet_atomic(t, Path(lib_dir) / f"hu_{k}.parquet")
    return d

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "readout"):
        s = sub.add_parser(name); s.add_argument("--roots", nargs="+", required=True); s.add_argument("--pts", required=True)
        s.add_argument("--out", required=True); s.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        s.add_argument("--seed", type=int, default=0)
    t = sub.choices["train"]; t.add_argument("--weights", required=True); t.add_argument("--prior", required=True)
    t.add_argument("--iters", type=int, default=ITERS); t.add_argument("--batch", type=int, default=BATCH)
    t.add_argument("--ckpt-every", type=int, default=500); t.add_argument("--workers", type=int, default=8)
    r_ = sub.choices["readout"]; r_.add_argument("--ckpt", required=True); r_.add_argument("--u2net-repo", required=True)
    r_.add_argument("--u2net-weights", required=True)
    r_.add_argument("--shard", default="0/1", help="i/n: process words i, i+n, ... (parallel GPUs)")
    tb = sub.add_parser("table"); tb.add_argument("--pre", required=True); tb.add_argument("--out", required=True); tb.add_argument("--lib-dir")
    a = ap.parse_args()
    if a.cmd == "table": print(table(a.pre, a.out, a.lib_dir).shape); sys.exit()
    pts = torch.from_numpy(np.load(a.pts).astype(np.float32)); idx = word_index([Path(x) for x in a.roots]); print(len(idx), "words")
    if a.cmd == "train":
        net = build_net(a.weights); wq = rebalance_weights(np.load(a.prior))
        train(TileStream(idx, a.seed), net, pts, wq, a.out, a.iters, a.batch, a.device, a.ckpt_every, a.workers)
    else:
        net = build_net(); s = torch.load(a.ckpt, map_location="cpu"); net.load_state_dict(s["net"] if "net" in s else s)
        i, n = map(int, a.shard.split("/")); readout(idx, net, U2Masker(a.u2net_repo, a.u2net_weights, a.device), pts, a.out, a.device, (i, n))
