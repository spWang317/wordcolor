"""Paik 2021 countability table: a word is countable when "many <plural>" occurs at least as often as
"much <singular>" in Google Books 1920–2006 (ties, incl. 0 vs 0, count as countable = the paper's plural templates —
work/llm/README.md). Plural forms by `inflect` (version recorded in the output header comment line of the log).
Words = the referent words Paik is run on (work/llm/referent_words.txt).
Output: TSV word, plural, many_plural, much_singular — the format work/llm/paik.py reads.
Stops unless the tables were built from n-gram orders 1 and 2 (tables_meta.json). Writes <out>.meta.json next to the TSV:
the tables' path, orders, .done-record hash, tables_meta.json sha256, inflect version, counts, sha256 of the TSV.
Usage: python countability.py --tables T --out countability.tsv"""
import argparse, hashlib, json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from text_common import referent_words, require_orders, tables_provenance, NEED   # noqa: E402

def main(tables, out):
    require_orders(tables, NEED["countability"], "countability")
    import inflect
    eng = inflect.engine(); words = referent_words()
    mm = pd.read_parquet(Path(tables) / "manymuch.parquet")
    many = mm[mm.quant == "many"].set_index("word").n; much = mm[mm.quant == "much"].set_index("word").n
    rows = []
    for w in words:
        pl = eng.plural_noun(w) or w
        rows.append(dict(word=w, plural=pl, many_plural=int(many.get(pl, 0)), much_singular=int(much.get(w, 0))))
    d = pd.DataFrame(rows); d.to_csv(out, sep="\t", index=False)
    from importlib.metadata import version; ver = version("inflect")
    meta = dict(source=tables_provenance(tables), inflect=ver, words=len(d), countable=int((d.many_plural >= d.much_singular).sum()),
                tsv_sha256=hashlib.sha256(Path(out).read_bytes()).hexdigest())
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(d):,} words; countable {meta['countable']:,}; inflect {ver}; tsv sha256 {meta['tsv_sha256'][:16]}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tables", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); main(a.tables, a.out)
