"""Merge the n-gram pass parts into the shared tables (the only files the text studies read).
Inputs: OUT/parts/<n>-<i>-of-<k>.tsv with .done markers, OUT/totalcounts-1.txt.
Outputs in OUT/tables/:
  unigrams.parquet        word, n                (1920–2006 sum; every alphabetic word — presence and MI denominators)   ← 1-grams
  unigrams_year.parquet   word, year, n          (colours + words with a "<word> <colour>" pair)                        ← 1-grams
  pairs.parquet           word, colour, order, distance, n   (distance 1 = 2-grams; 2–4 = end pairs of 3/4/5-grams)
  wc_year.parquet         word, colour, year, n  ("<word> <colour>" 2-grams per year)                                ← 2-grams
  manymuch.parquet        quant (many|much), word, n                                                                 ← 2-grams
  totals.parquet          year, n                (1-gram match_count per year, 1920–2006)                            ← totalcounts-1
  tables_meta.json        orders included, shard counts, hash of the .done records, row counts
The year rows of totalcounts-1.txt must be exactly 1920–2006 (87). tables_meta.json is removed before the first table
file is written and written last, so a build that dies while writing leaves no meta (studies then refuse the tables);
a build refused by the checks, or one that dies while reading the parts, leaves the previous tables and meta as they were.
--orders (default 1,2,3,4,5): only the parts of these n-gram orders are read (the shard file name starts with its order);
every shard of each included order (0 … k−1 of "-of-k") must have its part and its .done, or the build stops. Parts of
other orders — finished or still being written — are not read. A table row depends on one order only (the order is in
the key: U/UY from 1-grams, WY/Q and pairs distance 1 from 2-grams, pairs distance n−1 from n-grams), so the tables of
--orders 1,2 equal the full build's except pairs at distance 2–4 (test_text.py asserts this).
Usage: python build_tables.py OUT [--orders 1,2]"""
import argparse, json, re, sys, hashlib
from collections import defaultdict
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); from text_common import Y0, Y1   # noqa: E402

ALL_ORDERS = (1, 2, 3, 4, 5)
SHARD = re.compile(r"^([1-5])-(\d{5})-of-(\d{5})$")

def complete_parts(parts, n):
    """the part files of order n, after checking that every shard 0 … k−1 has its part and its .done."""
    found = {}
    for f in list(parts.glob(f"{n}-*.done")) + list(parts.glob(f"{n}-*.tsv")):
        m = SHARD.match(f.stem)
        if m: found.setdefault(f.stem, int(m.group(3)))
    ks = set(found.values())
    if not ks: sys.exit(f"order {n}: no parts in {parts}")
    if len(ks) > 1: sys.exit(f"order {n}: shard names disagree on the shard count: {sorted(ks)}")
    k = ks.pop(); names = [f"{n}-{i:05d}-of-{k:05d}" for i in range(k)]
    missing = [s for s in names if not ((parts / f"{s}.tsv").exists() and (parts / f"{s}.done").exists())]
    if missing: sys.exit(f"order {n}: {len(missing)} of {k} shards unfinished (no part or no .done), e.g. {missing[:5]}")
    return [parts / f"{s}.tsv" for s in names], [parts / f"{s}.done" for s in names]

def main(out, orders=ALL_ORDERS):
    orders = tuple(sorted(set(int(n) for n in orders)))
    if not orders or not set(orders) <= set(ALL_ORDERS): sys.exit(f"--orders must be a subset of {ALL_ORDERS}: {orders}")
    out = Path(out); parts = out / "parts"; T = out / "tables"
    tsv, dones = [], []
    for n in orders:
        t, d = complete_parts(parts, n); tsv += t; dones += d
    tot_f = out / "totalcounts-1.txt"
    if not tot_f.exists(): sys.exit(f"{tot_f} missing (written by ngram_pass.py at the end of a pass; see README)")
    T.mkdir(exist_ok=True)
    acc = {k: defaultdict(int) for k in ("U", "UY", "P", "WY", "Q")}
    for p in tsv:
        for line in open(p):
            *k, v = line.rstrip("\n").split("\t")
            acc[k[0]][tuple(k[1:])] += int(v)
    def df(key, cols, ints=()):
        d = pd.DataFrame([(*k, v) for k, v in acc[key].items()], columns=cols + ["n"])
        for c in ints: d[c] = d[c].astype(int)
        return d
    tabs = dict(unigrams=df("U", ["word"]), unigrams_year=df("UY", ["word", "year"], ["year"]),
                pairs=df("P", ["word", "colour", "order", "distance"], ["distance"]),
                wc_year=df("WY", ["word", "colour", "year"], ["year"]), manymuch=df("Q", ["quant", "word"]))
    tot = []
    for f in tot_f.read_text().split():
        y, m, *_ = f.split(",")
        if y.isdigit() and Y0 <= int(y) <= Y1: tot.append((int(y), int(m)))
    if sorted(y for y, _ in tot) != list(range(Y0, Y1 + 1)):
        sys.exit(f"{tot_f}: expected one row per year {Y0}–{Y1} ({Y1 - Y0 + 1}), found {len(tot)} — truncated or wrong file?")
    tabs["totals"] = pd.DataFrame(tot, columns=["year", "n"])
    (T / "tables_meta.json").unlink(missing_ok=True)       # no meta while the table files change: a crash here leaves tables
    for name, d in tabs.items(): d.to_parquet(T / f"{name}.parquet", index=False)   # without meta, which every study refuses
    meta = dict(orders=list(orders), shards={n: sum(1 for d in dones if d.name.startswith(f"{n}-")) for n in orders},
                done_records_sha256=hashlib.sha256("".join(d.read_text() for d in sorted(dones)).encode()).hexdigest(),
                pair_distances=sorted(int(x) for x in tabs["pairs"].distance.unique()),
                rows={k: len(v) for k, v in tabs.items()}, years=[Y0, Y1])
    (T / "tables_meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta, indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out")
    ap.add_argument("--orders", default="1,2,3,4,5", help="n-gram orders to build from, e.g. 1,2 (default: all five)")
    a = ap.parse_args(); main(a.out, [int(x) for x in a.orders.split(",") if x.strip()])
