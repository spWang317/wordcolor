"""Write the two release bundles: release/CWCD-data-<version>/ (the dictionary files, for the archive) and
release/CWCD-<version>/ (what a user downloads and starts: the module, the start files, and those files in data/).

    python build_release.py [--out release]

Only the files named here are copied. The data folder of a working installation also holds things that must not be
published — human data and norms fetched from their publishers, and tables converted from them — so the bundle is built
from a list, never by packing the folder. The script stops if a listed file is a link, is missing, or is not the file
named in MANIFEST.sha256 (human data: in wordcolor/human.py)."""
import argparse, hashlib, json, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent; DATA = HERE / "data"
VALUES = ["values_assoc.parquet", "values_ref.parquet", "methods_assoc.parquet", "methods_ref.parquet", "senses_assoc.parquet", "meta.json",
          "lut_merged.npz", "colour_names.csv", "color2vec_tf.json"]
LICENCE_TEXT = {"coda", "nadler"}                     # sets whose publisher supplies a licence file (Apache-2.0, CC0 1.0)

def bundled_human():
    """the human data sets distributed with the dictionary: their files (as named in wordcolor/human.py), NOTICE and,
    for the sets in LICENCE_TEXT, LICENSE. Every one of them must be there."""
    from wordcolor.human import SETS
    out = []
    for k, s in SETS.items():
        if s["get"] != "bundled": continue
        out += [(f"human/{s['folder']}/{n}", s["files"].get(n)) for n in [*s["files"], "NOTICE"] + (["LICENSE"] if k in LICENCE_TEXT else [])]
    return out
DOCS = ["LICENSE-DATA", "ATTRIBUTION.md"]

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main(out):
    version = json.loads((DATA / "meta.json").read_text())["data_version"]; dst = Path(out) / f"CWCD-data-{version}"
    if dst.exists(): shutil.rmtree(dst)
    want = dict(reversed(l.split("  ", 1)) for l in (DATA / "MANIFEST.sha256").read_text().splitlines() if l.strip())
    human = bundled_human(); want.update({rel: h for rel, h in human if h})              # a human data file must be the file the module expects
    plan = [(DATA / n, n) for n in VALUES + ["MANIFEST.sha256"]] + [(DATA / rel, rel) for rel, _ in human] + [(HERE / n, n) for n in DOCS]
    for src, rel in plan:
        if src.is_symlink() or any(q.is_symlink() for q in src.parents if DATA in q.parents or q == DATA): raise SystemExit(f"{src} is a link; the bundle takes real files only")
        if not src.is_file(): raise SystemExit(f"{src} is missing")
        if rel in want and sha(src) != want[rel]: raise SystemExit(f"{rel} is not the file named in MANIFEST.sha256 (or, for human data, in wordcolor/human.py)")
    for src, rel in plan:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, dst / rel)
    lines = [f"{sha(dst / rel)}  {rel}" for _, rel in plan if rel != "MANIFEST.sha256"]
    (dst / "BUNDLE.sha256").write_text("\n".join(lines) + "\n")
    extra = sorted(str(p.relative_to(dst)) for p in dst.rglob("*") if p.is_file()); assert set(extra) == {rel for _, rel in plan} | {"BUNDLE.sha256"}
    for rel in extra: print(f"{(dst / rel).stat().st_size / 1e6:8.2f} MB  {rel}")
    print(f"data bundle: {dst}")

    return dst, version

MODULE = ["README.md", "LICENSE", "LICENSE-DATA", "ATTRIBUTION.md", "pyproject.toml", "Start Word Colour.command", "Start Word Colour.bat"]

def user_bundle(out, data_bundle, version):
    """release/CWCD-<version>/: what a user downloads, unpacks and starts — the module, the start files and the dictionary
    files in data/. Again from a list: the package's own files, nothing from a working folder."""
    dst = Path(out) / f"CWCD-{version}"
    if dst.exists(): shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for n in MODULE: shutil.copy2(HERE / n, dst / n)                                  # copy2 keeps the start file executable
    pkg = [p for p in sorted((HERE / "wordcolor").rglob("*")) if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")]
    for p in pkg:
        if p.is_symlink() or p.suffix not in (".py", ".html", ".woff2", ".txt"): raise SystemExit(f"{p}: not a file that belongs to the package")
        (dst / p.relative_to(HERE)).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dst / p.relative_to(HERE))
    shutil.copytree(data_bundle, dst / "data")
    n = sum(1 for p in dst.rglob("*") if p.is_file()); size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file())
    assert not any(p.is_symlink() for p in dst.rglob("*"))
    print(f"user bundle: {dst}  ({n} files, {size / 1e6:.0f} MB)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="release"); a = ap.parse_args()
    d, v = main(a.out); user_bundle(a.out, d, v)
