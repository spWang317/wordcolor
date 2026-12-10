"""Write the public page: the Word tab of the screen as plain files that any static host can serve (no Python, no server).

    python build_site.py [--out site]

The folder holds the screen and the dictionary values in the form the screen reads. Of the human data only the sets
distributed with the dictionary are included (converted, with each set's NOTICE and LICENSE); nothing from the user's
human-data folder is copied.
The page shows the Word tab only: analysing a text needs the function-word list and the language analyser, which the
installed module fetches from their publishers."""
import argparse, hashlib, json, shutil
from pathlib import Path
from wordcolor import server as S

HERE = Path(__file__).resolve().parent

def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out / "text.json").unlink(missing_ok=True)                   # the page reads no text data (Word tab only)
    shutil.copyfile(S.WEB / "index.html", out / "index.html")
    files = {"core.json": S.core_json(), "methods_assoc.json": S.methods_json("assoc"), "methods_ref.json": S.methods_json("ref"),
             "human.json": S.human_json(bundled_only=True)}          # no text.json: the page has the Word tab only
    for n, b in files.items(): (out / n).write_bytes(b)
    from wordcolor.human import SETS
    free = {k for k, s in SETS.items() if s["get"] == "bundled"}; h = json.loads(files["human.json"])
    shown = set(h["dist"]) | set(h["rating"]) | {next(k for k in SETS if t == k or t.startswith(k + "_")) for t in h["top"]}
    assert shown <= free and not h["errors"], "only the human data distributed with the dictionary may be on the public page"
    for n in ("LICENSE-DATA", "ATTRIBUTION.md"): shutil.copyfile(HERE / n, out / n)
    for k in sorted(free):
        f = SETS[k]["folder"]; (out / f).mkdir(exist_ok=True)
        for n in ("LICENSE", "NOTICE"):
            if (HERE / "data/human" / f / n).exists(): shutil.copyfile(HERE / "data/human" / f / n, out / f / n)
    shutil.copytree(S.WEB / "fonts", out / "fonts", dirs_exist_ok=True)
    (out / ".nojekyll").write_text("")
    lines = [f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}" for n in ["index.html", *files]]
    (out / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    for n in ["index.html", *files]: print(f"{(out / n).stat().st_size / 1e6:7.2f} MB  {n}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="site"); main(ap.parse_args().out)
