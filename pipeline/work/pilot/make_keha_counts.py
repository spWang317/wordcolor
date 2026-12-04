"""Build pilot/keha_counts.csv — how many respondents chose each of the 11 colours for each word of Keha et al. (2026)
— from the item-level file of their OSF project (https://osf.io/twqys/), which is not redistributed here.

    python make_keha_counts.py [--osf <folder holding Supplementary/Full_Item-Level_Data.xlsx>]

Reads the sheet "Trials RGB+colors Associations": one block of columns per word, each response a colour name with the
RGB value of the patch that was picked. A response is counted under its colour name; where the name cell holds something
that is not one of the 11 colour names, it is counted under the name that its RGB value carries in the other responses.
The fit / test half of each word comes from keha_half.csv (the assignment was drawn once at random and cannot be
regenerated); its `osf_name` column gives the word as that sheet writes it where the two spellings differ. The scoring inputs (eval/build_inputs.py) read the file this writes. Needs pandas and openpyxl."""
import argparse, collections, csv
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
C = ["pink", "orange", "red", "green", "yellow", "purple", "black", "grey", "white", "brown", "blue"]   # column order of the counts file

def counts(xlsx):
    t = pd.read_excel(xlsx, sheet_name="Trials RGB+colors Associations", header=None)
    cols = [j for j in range(t.shape[1]) if str(t.iloc[1, j]).strip() == "Color" and str(t.iloc[1, j + 1]).strip() == "Rate"]
    def key(rgb):
        try: return tuple(int(float(x)) for x in rgb)
        except (TypeError, ValueError): return None
    seen = collections.defaultdict(collections.Counter)                # an RGB value → the colour name it usually carries
    for j in cols:
        for name, *rgb in t.iloc[2:, [j, j + 3, j + 4, j + 5]].dropna().itertuples(index=False):
            b = str(name).strip().lower().replace("gray", "grey")
            if b in C and key(rgb) is not None: seen[key(rgb)][b] += 1
    rgb_name = {k: v.most_common(1)[0][0] for k, v in seen.items()}
    out = {}
    for j in cols:
        cnt = collections.Counter()
        for name, *rgb in t.iloc[2:, [j, j + 3, j + 4, j + 5]].dropna(subset=[j]).itertuples(index=False):
            b = str(name).strip().lower().replace("gray", "grey")
            if b not in C: b = rgb_name.get(key(rgb))
            if b: cnt[b] += 1
        out[str(t.iloc[0, j]).strip().lower()] = cnt
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--osf", default=str(HERE / "ext/keha/osf_full/twqys-osfstorage-archive"))
    a = ap.parse_args(); got = counts(Path(a.osf) / "Supplementary/Full_Item-Level_Data.xlsx")
    half = list(csv.DictReader(open(HERE / "keha_half.csv")))
    missing = [r["osf_name"] for r in half if r["osf_name"] not in got]
    if missing or len(got) != len(half): raise SystemExit(f"the OSF file and keha_half.csv do not hold the same words ({len(got)} vs {len(half)}; missing {missing[:5]})")
    with open(HERE / "keha_counts.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["word"] + C + ["n", "half"])
        for r in half:
            c = got[r["osf_name"]]; w.writerow([r["word"]] + [c[k] for k in C] + [sum(c.values()), r["half"]])
    print(f"wrote {HERE / 'keha_counts.csv'}: {len(half)} words")

if __name__ == "__main__": main()
