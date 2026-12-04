"""Referent-mode tile filter: OpenCLIP ViT-L-14 `laion2b_s32b_b82k`, six fixed English label
sentences (no word inside), each tile gets the label with the highest probability; tiles labelled as a photo (single
object, person, scene) enter the referent screenshot value, graphic tiles (logo or text, poster or cover, collage) are left
out — what a word refers to may be a thing, an animal, a dish, a person or a place, and the labels cannot tell these apart
without the word, but they do separate photos from graphics. Input = the raw tile crop (no background removal, no overlay correction — the model sees the
tile as captured), the model's own preprocessing. Only the referent words need it (≈ 5,300 words × ~25 tiles ≈ 130 k tiles); GPU recommended, CPU works for tests.
Resumable: writes <out>/<2 hex>/<word>.npz with probs (T, 6) and label (T,); words already done are skipped.
Usage: python3 clip_tiles.py --roots <pictures root> [...] --out clip [--device cuda] [--batch 64]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import imgcore as I

MODEL, PRETRAINED = "ViT-L-14", "laion2b_s32b_b82k"
# the six fixed label sentences (no word inside); KEEP = the photo labels that enter the referent value
LABELS = ["a photo of a single object", "a photo of a person", "a logo or a picture of text",
          "a poster, a book cover or a magazine cover", "a photo of a scene with many things", "a collage of several different pictures"]
KEEP = (0, 1, 4)

class Clip:
    def __init__(self, device):
        import torch, open_clip
        self.torch = torch; self.device = device
        self.model, _, self.pre = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED, device=device)
        self.model.eval(); tok = open_clip.get_tokenizer(MODEL)
        with torch.no_grad():
            t = self.model.encode_text(tok(LABELS).to(device)); self.text = t / t.norm(dim=-1, keepdim=True)
        self.version = open_clip.__version__
    def probs(self, crops, batch=64):
        from PIL import Image
        out = []
        for i in range(0, len(crops), batch):
            x = self.torch.stack([self.pre(Image.fromarray(c)) for c in crops[i:i + batch]]).to(self.device)
            with self.torch.no_grad():
                f = self.model.encode_image(x); f = f / f.norm(dim=-1, keepdim=True)
                out.append((self.model.logit_scale.exp() * f @ self.text.T).softmax(-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 6))

def run(roots, out, clf, batch=64, words=None):
    d = I.captures(roots); done = 0
    if words is not None: d = d[d.word.isin(words)]                              # referent words only (the filter is not needed elsewhere)
    for row in d.to_dict("records"):
        p = I.out_path(out, row["word"])
        if p.exists(): continue
        info, im = I.load(row); pr = clf.probs(I.tiles(info, im), batch)
        I.save_npz_atomic(p, probs=pr.astype(np.float32), label=pr.argmax(1).astype(np.int8) if len(pr) else np.zeros(0, np.int8),
                          meta=np.array(json.dumps(dict(word=row["word"], model=MODEL, pretrained=PRETRAINED, labels=LABELS))))
        done += 1
    return done

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--roots", nargs="+", required=True); a.add_argument("--out", default="clip")
    a.add_argument("--device", default="cuda"); a.add_argument("--batch", type=int, default=64)
    a.add_argument("--words", default=str(I.W / "llm/referent_words.txt"), help="only these words (default: referent words)"); x = a.parse_args()
    clf = Clip(x.device); print(f"open_clip {clf.version} {MODEL} {PRETRAINED}", flush=True)
    print("done", run(x.roots, x.out, clf, x.batch, set(Path(x.words).read_text().split())))
