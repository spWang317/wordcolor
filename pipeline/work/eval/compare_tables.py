"""Before / after check of method tables: for every parquet in <before> (recursively), the same path in <after> — rows
(words) only on one side, and rows whose 11 shares differ (NaN = NaN), as counts only (no values are printed).
Usage: python3 compare_tables.py <before folder> <after folder> [--expect-change <file name> ...]
Stops with exit 1 when a table not listed in --expect-change differs."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

C11 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]

def main(before, after, expect):
    bad = 0
    for f in sorted(Path(before).rglob("*.parquet")):
        rel = f.relative_to(before); g = Path(after) / rel
        if not g.exists(): print(f"{rel}: missing after"); bad += rel.name not in expect; continue
        a, b = pd.read_parquet(f), pd.read_parquet(g)
        cols = [c for c in C11 if c in a.columns and c in b.columns]
        if "word" not in a.columns or not cols:
            same = a.equals(b); print(f"{rel}: {'same' if same else 'DIFFERENT'} (whole table)"); bad += (not same) and rel.name not in expect; continue
        a, b = a.set_index("word"), b.set_index("word"); only_a, only_b = len(a.index.difference(b.index)), len(b.index.difference(a.index))
        common = a.index.intersection(b.index); x, y = a.loc[common, cols].to_numpy(float), b.loc[common, cols].to_numpy(float)
        diff = int((~((x == y) | (np.isnan(x) & np.isnan(y)))).any(1).sum())
        flag = "" if (diff == 0 and only_a == 0 and only_b == 0) else ("  (expected)" if rel.name in expect else "  ← DIFFERENT")
        print(f"{rel}: rows {len(common)}, differing {diff}, only before {only_a}, only after {only_b}{flag}")
        bad += bool(flag.strip().startswith("←"))
    if bad: raise SystemExit(f"STOP: {bad} table(s) differ that were expected to stay the same")
    print("all unexpected tables unchanged")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("before"); ap.add_argument("after"); ap.add_argument("--expect-change", nargs="*", default=[])
    x = ap.parse_args(); main(x.before, x.after, set(x.expect_change))
