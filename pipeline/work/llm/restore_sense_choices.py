"""Put the NRC clue column back into the deposited sense choices.

    python restore_sense_choices.py --noclue <sense_choices_noclue.csv> --items sense_items.csv --out sense/sense_choices.csv

The sense choices are deposited without their `clue` column, because a clue is the sense label of the NRC Word–Colour
Association Lexicon, which is not redistributed. sense_items.csv, rebuilt from your own copy of the lexicon
(`python sense_select.py build --out sense_items.csv`), has the same rows in the same order; this script takes each clue
from it, after checking that the words agree row by row, and writes the file the later steps read."""
import argparse, csv, hashlib
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--noclue", required=True); ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = list(csv.reader(open(a.noclue, newline=""))); items = list(csv.DictReader(open(a.items, newline="")))
    head, body = rows[0], rows[1:]
    if len(body) != len(items): raise SystemExit(f"{len(body)} choices but {len(items)} items: the items file is not the one the choices were made from")
    for i, (r, it) in enumerate(zip(body, items)):
        if r[0] != it["word"]: raise SystemExit(f"row {i + 2}: the words differ ({r[0]!r} / {it['word']!r})")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow([head[0], "clue"] + head[1:])
        for r, it in zip(body, items): w.writerow([r[0], it["clue"]] + r[1:])
    print(f"wrote {a.out}: {len(body)} rows, sha256 {hashlib.sha256(Path(a.out).read_bytes()).hexdigest()}")

if __name__ == "__main__": main()
