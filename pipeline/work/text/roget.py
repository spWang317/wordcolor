"""Roget's Thesaurus 1911 (Project Gutenberg #10681, public domain) → categories and their single-word entries, for
Mohammad 2011 (Roget 1911 in place of Macquarie; a word's value = the union of the words of all categories that
contain it, each word once, then the original "sum of co-occurrences → normalise"). Same parsing rule as
work/ext/roget1911/roget_coverage.py (numbered category headings; [..] notes dropped; single-word entries only)."""
import re
from collections import defaultdict
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "ext/roget1911/pg10681.txt"

def categories(src=SRC):
    """{category id: set of single-word entries (lower case)}."""
    txt = Path(src).read_text(encoding="utf-8")
    body = txt.split("*** START OF")[1].split("*** END OF")[0]
    parts = re.split(r"\n\s*#?(\d+[a-z]?)\. [^\n—]{1,60} —", body)
    cats = {}
    for i in range(1, len(parts), 2):
        seg = re.sub(r"\[[^\]]*\]", " ", parts[i + 1]); words = set()
        for item in re.split(r"[,;.:\n]", seg):
            item = item.strip().lower()
            if re.fullmatch(r"[a-z][a-z'-]*", item): words.add(item)
        cid = parts[i]
        while cid in cats: cid += "'"                                         # repeated heading numbers stay separate
        cats[cid] = words
    return cats

def union_sets(cats):
    """{word: union of the words of every category containing it}."""
    member = defaultdict(set)
    for cid, ws in cats.items():
        for w in ws: member[w].add(cid)
    return {w: set().union(*(cats[c] for c in cs)) for w, cs in member.items()}
