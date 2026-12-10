"""After the referent word list grew: the merge's referent tables against the ones before.
  values_*_ref.parquet (the published gate words) must be identical; refall_main.parquet must hold every earlier
  row unchanged plus the new words. Exit code 1 otherwise. Prints counts only.
    python3 compare_refall.py <merged folder before> <merged folder now> <words_new.txt>
    python3 compare_refall.py --tables <studies/ref before> <studies/ref now> <words_new.txt>"""
import sys
from pathlib import Path
import pandas as pd
if sys.argv[1] == "--tables":                                                   # the referent method tables: earlier rows unchanged, new rows = the new words
    old, now, new = Path(sys.argv[2]), Path(sys.argv[3]), set(Path(sys.argv[4]).read_text().split()); ok = True
    C11 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
    for f in sorted(old.glob("*.parquet")):
        a = pd.read_parquet(f).set_index("word"); b = pd.read_parquet(now / f.name).set_index("word")
        gone = len(a.index.difference(b.index)); add = set(b.index) - set(a.index); x, y = a[C11].to_numpy(float), b.loc[a.index.intersection(b.index), C11].to_numpy(float)
        diff = int((~((x == y) | (pd.isna(x) & pd.isna(y)))).any(1).sum()) if gone == 0 else -1
        good = gone == 0 and diff == 0 and add <= new; ok &= good
        print(f"{f.name}: earlier rows {len(a):,}, gone {gone}, changed {diff}, added {len(add)} (of the {len(new)} new words){'' if good else '  ← DIFFERENT'}")
    sys.exit(0 if ok else 1)
old, now, new = Path(sys.argv[1]), Path(sys.argv[2]), set(Path(sys.argv[3]).read_text().split()); bad = []
for f in sorted(old.glob("values_*_ref.parquet")):
    a = pd.read_parquet(f); b = pd.read_parquet(now / f.name)
    if not a.set_index("word").equals(b.set_index("word")): bad.append(f.name)   # by word: the stored row numbers shift when words are added
print(f"published referent tables compared: {len(list(old.glob('values_*_ref.parquet')))}, different: {bad}")
a = pd.read_parquet(old / "refall_main.parquet").set_index("word"); b = pd.read_parquet(now / "refall_main.parquet").set_index("word")
same = a.equals(b.loc[a.index][a.columns]); extra = set(b.index) - set(a.index)
print(f"refall: {len(a):,} → {len(b):,} words; earlier rows unchanged: {same}; added = the new words: {extra == new} ({len(extra)})")
print(f"new words with a distribution: {int(b.loc[sorted(extra), [c for c in b.columns if c.startswith('m_')]].notna().all(axis=1).sum())}")
sys.exit(0 if (not bad and same and extra == new) else 1)
