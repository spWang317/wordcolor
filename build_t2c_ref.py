"""What the module needs to run Text2Colors (Bahng et al. 2018) for a word outside the dictionary: the generator the
dictionary was built with, in the folder layout the pipeline's image/text2colors_run.py reads.
  models/TPN/<epoch>_G_encoder.ckpt, <epoch>_G_decoder.ckpt   the trained text-to-palette network (the last epoch)
  data/Color-Hex-vf.pth                                       its input embeddings (GloVe vectors of its vocabulary)
  data/hexcolor_vf/all_names.pkl, train_names.pkl             the network's VOCABULARY only: one token per entry, in the
        order of the network's token index, and the tokens seen in training. The palette data set itself (the names
        with their palettes) is not copied; these two files give the same token index, the same longest length and the
        same set of training tokens as the originals, which is all that generation reads.
→ <data>/full/t2c_ref/.   Usage: python build_t2c_ref.py [--work <pipeline work folder>] [--out <folder>]"""
import argparse, hashlib, json, pickle, shutil
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", default=str(Path(__file__).resolve().parent.parent)); ap.add_argument("--out")
    a = ap.parse_args(); run = Path(a.work) / "image/runs/t2c"
    if a.out: out = Path(a.out)
    else:
        from wordcolor import data as D
        out = D.data_dir() / "full" / "t2c_ref"
    ep = max(int(p.name.split("_")[0]) for p in (run / "models/TPN").glob("*_G_encoder.ckpt"))
    (out / "models/TPN").mkdir(parents=True, exist_ok=True); (out / "data/hexcolor_vf").mkdir(parents=True, exist_ok=True)
    for f in (f"models/TPN/{ep}_G_encoder.ckpt", f"models/TPN/{ep}_G_decoder.ckpt", "data/Color-Hex-vf.pth"): shutil.copyfile(run / f, out / f)
    allt = pickle.load(open(run / "data/hexcolor_vf/all_names.pkl", "rb")); train = pickle.load(open(run / "data/hexcolor_vf/train_names.pkl", "rb"))
    order = list(dict.fromkeys(t for text in allt for t in text)); longest = max(len(text) for text in allt); seen = sorted({t for text in train for t in text})
    pickle.dump([[t] for t in order] + [[order[0]] * longest], open(out / "data/hexcolor_vf/all_names.pkl", "wb"))       # the last entry only carries the longest length
    pickle.dump([[t] for t in seen], open(out / "data/hexcolor_vf/train_names.pkl", "wb"))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    meta = dict(epoch=ep, tokens=len(order), training_tokens=len(seen), longest_text=longest, files={str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != "t2c_ref.json"})
    (out / "t2c_ref.json").write_text(json.dumps(meta, indent=1)); print(json.dumps({k: v for k, v in meta.items() if k != "files"}), out)

if __name__ == "__main__": main()
