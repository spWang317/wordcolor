"""The two fixed tables of the referent-mode text group, in the form the module ships for computing new words:
  quasimodo_hascolor.tsv   the hasColor rows of Quasimodo v4.3 (quasimodo43.tsv), the release's own columns
                           (Romero et al. 2019; CC BY 2.0) — the only rows the method reads
  vicomte_color-dist.jsonl ViComTe's color-dist.jsonl as released (Zhang et al. 2022; MIT; source Visual Genome, CC BY 4.0)
→ <data>/full/ref_tables/.   Usage: python build_ref_tables.py [--work <pipeline work folder>] [--out <folder>]"""
import argparse, hashlib, json, shutil
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", default=str(Path(__file__).resolve().parent.parent)); ap.add_argument("--out")
    a = ap.parse_args(); W = Path(a.work)
    if a.out: out = Path(a.out)
    else:
        from wordcolor import data as D
        out = D.data_dir() / "full" / "ref_tables"
    out.mkdir(parents=True, exist_ok=True); src = W / "ext/quasimodo/quasimodo43.tsv"; n = 0
    with open(src, encoding="utf-8", newline="") as f, open(out / "quasimodo_hascolor.tsv", "w", encoding="utf-8", newline="") as g:
        head = f.readline(); g.write(head); p = [c.strip().lower() for c in head.rstrip("\r\n").split("\t")].index("predicate")
        for line in f:
            c = line.split("\t")
            if len(c) > p and c[p].lower().replace("_", "") == "hascolor": g.write(line); n += 1
    shutil.copyfile(W / "ext/vicomte/color-dist.jsonl", out / "vicomte_color-dist.jsonl")
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    meta = dict(quasimodo=dict(source="quasimodo43.tsv (Quasimodo v4.3)", rows=n, sha256=sha(out / "quasimodo_hascolor.tsv"), licence="CC BY 2.0"),
                vicomte=dict(source="color-dist.jsonl (ViComTe release)", sha256=sha(out / "vicomte_color-dist.jsonl"), licence="MIT; source Visual Genome, CC BY 4.0"))
    (out / "ref_tables.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta, indent=1))

if __name__ == "__main__": main()
