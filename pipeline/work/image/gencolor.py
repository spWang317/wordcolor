"""GenColor (Hou et al. 2025, CHI; arXiv 2503.03236) — referent mode only.
Per word: 50 generated images (p.7), 1024×1024, prompt "{word}, natural light, realistic photo" with the paper's negative
prompt (p.7, Fig. 4; the hand-written context phrase is left out: one fixed prompt for every word), guidance scale drawn
uniformly in [3, 6]; the paper randomises the seed per image (p.7) — here seed = first 8 hex digits of md5("word|i")
as an integer (different for every word and image, reproducible), guidance drawn from the same seed;
segmentation (p.8): GroundingDINO boxes for the word → NMS → SAM masks from the boxes → union = one object mask;
colour (p.8–9, the original palette steps): mask pixels → 16×16×16 RGB bins; per image the most frequent
bin = its dominant colour; images grouped by CIEDE2000 ≤ 12 between dominant colours; groups sorted by image count, top 5
kept, groups of fewer than 3 images dropped; per group the images' bins are summed, its most frequent bin = the group's
dominant colour, bins within CIEDE2000 ≤ 7 of it = "top colours" (centroid = primary colour), the rest = "other colours";
accent colours = k-means (k = 5) over the other colours. Palette shares = the counts behind each colour (primary: its top
colours; accent: its cluster), as the paper's glyph angles. Each palette colour → frozen LUT, weighted → 11 shares.
Filled where the paper is silent, simplest reading: grouping = leader rule (images in descending order of their
dominant bin's count across the word's images; an image joins the first group whose leader is within 12, else starts a
group); "across all images" for k-means = the other colours of the kept groups, weighted by bin count, in CIELAB;
centroids are count-weighted means in CIELAB; bin colour = bin centre. No overlay correction (no Google overlay).
"No value" = no image with an object mask; "no signal" = masks but no group of 3 or more images (the paper's own
threshold not met) — word_q.
Pre-LUT output per word: per-image sparse 16³ bin counts (img_t, img_b, img_n) + per-image pixel counts.
Images are not stored (seeds make them reproducible); about 265 k images for ~5,300 referent words.
GPU only (SD3 Medium is gated on Hugging Face: accept the licence, HF_TOKEN in the environment).
Usage: python3 gencolor.py --words referent_words.txt --out gencolor [--device cuda] [--images 50]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import imgcore as I

SD3 = "stabilityai/stable-diffusion-3-medium-diffusers"
GDINO, SAM = "IDEA-Research/grounding-dino-tiny", "facebook/sam-vit-huge"
NEGATIVE = "cropped, out of frame, worst quality, blurry, cartoon, unreal, artwork"
BOX_TH, TEXT_TH, NMS_IOU = 0.35, 0.25, 0.8          # GroundingDINO demo defaults; NMS IoU is not given in the paper

def prompt(word): return f"{word.replace('_', ' ')}, natural light, realistic photo"
def seed(word, i):
    import hashlib; return int(hashlib.md5(f"{word}|{i}".encode()).hexdigest()[:8], 16)
def guidance(word, i): return 3.0 + 3.0 * np.random.default_rng(seed(word, i)).random()

class Models:
    def __init__(self, device):
        import torch
        from diffusers import StableDiffusion3Pipeline
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor
        self.torch, self.device = torch, device
        self.sd = StableDiffusion3Pipeline.from_pretrained(SD3, torch_dtype=torch.float16).to(device)
        self.gp = AutoProcessor.from_pretrained(GDINO); self.gd = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO).to(device)
        self.sp = SamProcessor.from_pretrained(SAM); self.sm = SamModel.from_pretrained(SAM).to(device)

    def image(self, word, i):
        g = self.torch.Generator(self.device).manual_seed(seed(word, i))
        return self.sd(prompt(word), negative_prompt=NEGATIVE, guidance_scale=guidance(word, i), height=1024, width=1024, generator=g).images[0]

    def mask(self, img, word):
        import torchvision
        inp = self.gp(images=img, text=f"{word.replace('_', ' ')}.", return_tensors="pt").to(self.device)
        with self.torch.no_grad(): out = self.gd(**inp)
        r = self.gp.post_process_grounded_object_detection(out, inp.input_ids, threshold=BOX_TH, text_threshold=TEXT_TH,
                                                           target_sizes=[img.size[::-1]])[0]
        if len(r["boxes"]) == 0: return None
        keep = torchvision.ops.nms(r["boxes"], r["scores"], NMS_IOU); boxes = r["boxes"][keep].tolist()
        si = self.sp(img, input_boxes=[boxes], return_tensors="pt").to(self.device)
        with self.torch.no_grad(): so = self.sm(**si, multimask_output=False)
        m = self.sp.image_processor.post_process_masks(so.pred_masks.cpu(), si["original_sizes"].cpu(), si["reshaped_input_sizes"].cpu())[0]
        m = m.reshape(-1, *m.shape[-2:]).any(0).numpy()
        return m if m.any() else None

def bins16(px):
    """pixels (n×3, 0–255) → (bin index 0–4095, count) for the 16×16×16 RGB bins."""
    b = px // 16; u, n = np.unique((b[:, 0] * 16 + b[:, 1]) * 16 + b[:, 2], return_counts=True); return u, n

def bin_rgb(b):
    b = np.asarray(b); return np.stack([b // 256, (b // 16) % 16, b % 16], -1) * 16 + 8.0      # bin centres

def _lab(rgb):
    from skimage.color import rgb2lab
    return rgb2lab(np.asarray(rgb, float).reshape(-1, 1, 3) / 255.0).reshape(-1, 3)

def _de(a, b):
    from skimage.color import deltaE_ciede2000
    return deltaE_ciede2000(np.broadcast_to(a, np.broadcast_shapes(a.shape, b.shape)), np.broadcast_to(b, np.broadcast_shapes(a.shape, b.shape)))

def palette(img_t, img_b, img_n, seed=20261019):
    """stored per-image bins → (palette colours in CIELAB (k×3), shares (k,), info). Empty palette = no group of three images."""
    from sklearn.cluster import KMeans
    imgs = sorted(set(img_t.tolist())); H = {i: (img_b[img_t == i], img_n[img_t == i]) for i in imgs}
    dom = {i: int(H[i][0][H[i][1].argmax()]) for i in imgs}
    freq = {}
    for i in imgs: freq[dom[i]] = freq.get(dom[i], 0) + 1
    order = sorted(imgs, key=lambda i: (-freq[dom[i]], i))
    groups = []                                                                 # [leader Lab, [images]]
    for i in order:
        L = _lab(bin_rgb([dom[i]]))[0]
        for g in groups:
            if _de(g[0], L) <= 12: g[1].append(i); break
        else: groups.append([L, [i]])
    groups = sorted(groups, key=lambda g: -len(g[1]))[:5]
    groups = [g for g in groups if len(g[1]) >= 3]
    info = dict(groups_kept=len(groups))
    if not groups: return np.zeros((0, 3)), np.zeros(0), info
    cols, wts, other_b, other_n = [], [], [], []
    for _, members in groups:
        b = np.concatenate([H[i][0] for i in members]); n = np.concatenate([H[i][1] for i in members])
        u, inv = np.unique(b, return_inverse=True); c = np.bincount(inv, weights=n)
        lab = _lab(bin_rgb(u)); top = _de(lab, lab[c.argmax()]) <= 7
        cols.append((lab[top] * c[top, None]).sum(0) / c[top].sum()); wts.append(c[top].sum())
        other_b.append(lab[~top]); other_n.append(c[~top])
    ob = np.concatenate(other_b); on = np.concatenate(other_n)
    k = min(5, len(ob))
    if k > 0:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(ob, sample_weight=on)
        for j in range(k):
            s = km.labels_ == j
            if s.any(): cols.append((ob[s] * on[s, None]).sum(0) / on[s].sum()); wts.append(on[s].sum())
    w = np.array(wts, float); info["palette_colours"] = len(w)
    return np.array(cols), w / w.sum(), info

def palette_shares(cols_lab, wts):
    """palette (CIELAB) → frozen LUT → shares-weighted 11 shares; empty palette → NaN (no value)."""
    if len(wts) == 0: return np.full(11, np.nan)
    from skimage.color import lab2rgb
    rgb = np.clip(lab2rgb(np.asarray(cols_lab).reshape(-1, 1, 3)).reshape(-1, 3) * 255, 0, 255)       # real values: the LUT is trilinear
    v = np.asarray(wts) @ I.lut(rgb); return v / v.sum()

def word_q(z):
    """one GenColor file → (11 shares, state, info). No image with an object mask → no value (NaN, "no_value"); masks but
    no group of three or more images → no signal (zeros, "no_signal": the method's own threshold is not met, section
    2.2.4); otherwise the palette's table shares ("value"). The one rule for to_q.py and the module."""
    info = dict(images=int(len(z["image_px"])), images_with_mask=int((np.asarray(z["image_px"]) > 0).sum()))
    if info["images_with_mask"] == 0: return np.full(11, np.nan), "no_value", info
    cols, wts, pinfo = palette(z["img_t"], z["img_b"], z["img_n"]); info.update(pinfo)
    if len(wts) == 0: return np.zeros(11), "no_signal", info
    return palette_shares(cols, wts), "value", info

def word_values(word, n_images, models):
    """one word → per-image sparse 16³ bin counts of the mask pixels (pre-LUT output) and pixel counts."""
    T, B, N, counts = [], [], [], []
    for i in range(n_images):
        img = models.image(word, i); m = models.mask(img, word)
        if m is None: counts.append(0); continue
        px = np.asarray(img.convert("RGB"))[m].astype(np.int32); u, n = bins16(px)
        T.append(np.full(len(u), i, np.int32)); B.append(u.astype(np.int32)); N.append(n.astype(np.int64)); counts.append(len(px))
    cat = lambda x, d: np.concatenate(x) if x else np.zeros(0, d)
    return cat(T, np.int32), cat(B, np.int32), cat(N, np.int64), np.array(counts)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--words", required=True); a.add_argument("--out", default="gencolor")
    a.add_argument("--device", default="cuda"); a.add_argument("--images", type=int, default=50); x = a.parse_args()
    words = [w.strip() for w in open(x.words) if w.strip()]; M = Models(x.device)
    import diffusers, transformers
    for w in words:
        p = I.out_path(x.out, w)
        if p.exists(): continue
        it, ib, inn, ct = word_values(w, x.images, M)
        I.save_npz_atomic(p, img_t=it, img_b=ib, img_n=inn, image_px=ct, meta=np.array(json.dumps(dict(
            word=w, sd3=SD3, gdino=GDINO, sam=SAM, thresholds=[BOX_TH, TEXT_TH, NMS_IOU], images=x.images,
            diffusers=diffusers.__version__, transformers=transformers.__version__))))
