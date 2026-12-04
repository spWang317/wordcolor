"""Check of the Palette-and-Text (PAT; Bahng et al. 2018) files before Text2Colors training.

The authors' code reads five pickle files in <run>/data/hexcolor_vf/. This script verifies that they are the expected
files (sha256), that they hold the paper's 10,183 pairs (p.3) as 9,165 training and 1,018 test pairs, that the training
text has 4,312 unique words (the number p.5 gives for the dataset; all 10,183 texts have 4,644), that all_names =
train_names + test_names, and that every palette is five (r, g, b) triples of 0-255.
With --csv-dir it also compares them with the copy of PAT in CyberAgentAILab/text2palette
(full_palette_generation/data/colors/palette_and_text_{train,val,test}.csv): the test part must be equal row by row and
the training part must hold the same pairs as the copy's train + val.

The files are opened with an unpickler that loads no classes (they hold lists, tuples, strings and integers only).

Usage: python3 pat_check.py --run runs/t2c [--csv-dir ../ext/text2colors/pat_cyberagent]
"""
import argparse, ast, csv, hashlib, pickle
from collections import Counter
from pathlib import Path

SHA256 = {
    "all_names.pkl": "e993d8346de14ba94789f8452be3a1a697b384b3f76a6971744bd28067b9c0ac",
    "train_names.pkl": "b57ee2792464cabf4942a72de5fb37efbb18d371f064db7ec46d89498e931c81",
    "train_palettes_rgb.pkl": "60d09536832b438d8af42e913cf0a7894ffca72e84bda22ddb0ea47c5bf98f70",
    "test_names.pkl": "e60c2bf017e4528381582b720963154db283d5a754e6184b969d15de14dc8321",
    "test_palettes_rgb.pkl": "bd15d6f4a53f94dcf0f34c492fd888984f0b50c1778752cf5d8d189a3b54f296",
}
N_TRAIN, N_TEST, N_TRAIN_WORDS = 9165, 1018, 4312


class _NoClasses(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"class {module}.{name} in a data file")


def load(path):
    with open(path, "rb") as f:
        return _NoClasses(f).load()


def check_palettes(pals, name):
    for p in pals:
        if not (len(p) == 5 and all(len(c) == 3 and all(isinstance(v, int) and 0 <= v <= 255 for v in c) for c in p)):
            raise SystemExit(f"{name}: bad palette {p!r}")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [(tuple(ast.literal_eval(r["text_input"])), tuple(tuple(c) for c in ast.literal_eval(r["palette"])))
                for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--csv-dir")
    a = ap.parse_args()
    d = Path(a.run) / "data/hexcolor_vf"
    for name, want in SHA256.items():
        got = hashlib.sha256((d / name).read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{name}: sha256 {got}, expected {want}")
    x = {n[:-4]: load(d / n) for n in SHA256}
    if (len(x["train_names"]), len(x["train_palettes_rgb"])) != (N_TRAIN, N_TRAIN):
        raise SystemExit("training part: wrong number of pairs")
    if (len(x["test_names"]), len(x["test_palettes_rgb"])) != (N_TEST, N_TEST):
        raise SystemExit("test part: wrong number of pairs")
    if x["all_names"] != x["train_names"] + x["test_names"]:
        raise SystemExit("all_names is not train_names + test_names")
    check_palettes(x["train_palettes_rgb"], "train_palettes_rgb")
    check_palettes(x["test_palettes_rgb"], "test_palettes_rgb")
    n_words = len({t for text in x["train_names"] for t in text})
    if n_words != N_TRAIN_WORDS:
        raise SystemExit(f"training text: {n_words} unique words, expected {N_TRAIN_WORDS}")
    print(f"ok: sha256 of 5 files; {N_TRAIN} + {N_TEST} pairs; {n_words} unique words in the training text; "
          f"{len({t for text in x['all_names'] for t in text})} in all")

    if a.csv_dir:
        c = {p: read_csv(Path(a.csv_dir) / f"palette_and_text_{p}.csv") for p in ("train", "val", "test")}
        pairs = lambda names, pals: [(tuple(n), tuple(tuple(k) for k in p)) for n, p in zip(names, pals)]
        if pairs(x["test_names"], x["test_palettes_rgb"]) != c["test"]:
            raise SystemExit("test part differs from the copy's test rows")
        if Counter(pairs(x["train_names"], x["train_palettes_rgb"])) != Counter(c["train"] + c["val"]):
            raise SystemExit("training part differs from the copy's train + val rows")
        print("ok: test part = copy's test (same order); training part = copy's train + val (same pairs)")


if __name__ == "__main__":
    main()
