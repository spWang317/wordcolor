"""How many of our ~40k lexicon words (Lancaster ∩ Brysbaert) appear as a single-word entry in Roget's
Thesaurus 1911 (Project Gutenberg #10681, public domain)? Evidence for not substituting
Roget for the Macquarie thesaurus in Mohammad (2011). Run: work/pilot/.venv/bin/python ext/roget1911/roget_coverage.py"""
import re, csv
from pathlib import Path
import openpyxl
W = Path(__file__).resolve().parent.parent.parent
txt = (W/"ext/roget1911/pg10681.txt").read_text(encoding="utf-8")
body = txt.split("*** START OF")[1].split("*** END OF")[0]
# category entries start like "44:1. Existence — N. ..." ; collect text of numbered categories
cats = re.split(r"\n\s*#?(\d+[a-z]?)\. [^\n—]{1,60} —", body)
words, ncat = set(), 0
for i in range(1, len(cats), 2):
    ncat += 1
    seg = re.sub(r"\[[^\]]*\]", " ", cats[i+1])          # drop [Lat.] etc.
    for item in re.split(r"[,;.:\n]", seg):
        item = item.strip().lower()
        if re.fullmatch(r"[a-z][a-z'-]*", item): words.add(item)
lex = {l.strip() for l in open(W/"lexicon/lexicon_words.csv", encoding="utf-8").read().split("\n")[1:] if l.strip()}   # frozen dictionary list
cov = lex & words
print(f"Roget 1911 categories parsed: {ncat}; single-word entries: {len(words):,}")
print(f"dictionary (work/lexicon/lexicon_words.csv): {len(lex):,}")
print(f"covered by Roget 1911: {len(cov):,} ({len(cov)/len(lex):.1%})")
