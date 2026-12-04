"""Paik 2021 (EMNLP) cloze sentences for the referent mode.
Base models (the paper scored pre-trained models; instruction tuning sharpens probabilities). The 10 cloze templates of
the CoDa release (template_group 1, idx 0–9). For each word and template: 11 sentences
with the colour names as in the original data (gray spelling), each scored by the sum of its token log-probabilities
(whole sentence incl. the final full stop; sentences of one template share every token before the colour, so the
shared start cancels) → softmax over the 11 → shares; the 10 templates averaged with equal weight (no template is chosen
with human data). Output column "grey" holds the "gray" sentence.
Countability: count noun if Google Books "many + plural" ≥ "much + singular" (the larger of the two; a tie or no
evidence keeps the original plural templates, which are the paper's default form); a mass noun takes "{singular} is" in
the nine plural templates. The table (word, plural, many_plural, much_singular) is built with the shared n-gram tables:
plural form by `inflect` (pinned version), counts from Google Books 1920–2006 (text/countability.py); paik.py stops without it.
Words: the referent-mode set (gate words + CoDa words linked to the dictionary) given as --words.
Output per model: <out>/paik_logprobs.parquet (item + 110 sentence log-probabilities, raw), then paik.parquet (item, 11
shares), then paik.parquet.done; meta.json with the sentences of the first word.
Usage: python3 paik.py --model <base repo> --revision <sha> --out <dir> --words words.txt --countability counts.tsv"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
import common as C

COLOURS = ["black", "blue", "brown", "gray", "green", "orange", "pink", "purple", "red", "white", "yellow"]   # → C11 order
TEMPLATES = ["All {pl} are [MASK].", "Commonly {pl} are [MASK].", "Everyone knows that most {pl} are [MASK].",
             "Everyone knows that {pl} are [MASK].", "It is known that most {pl} are [MASK].", "It is known that {pl} are [MASK].",
             "It's known that most {pl} are [MASK].", "It's known that {pl} are [MASK].", "Most {pl} are [MASK].", "This {sg} is [MASK]."]

class CountabilityTable:
    """TSV with columns word, plural, many_plural, much_singular (Google Books 1920–2006 counts, shared n-gram tables)."""
    def __init__(self, path):
        self.t = pd.read_csv(path, sep="\t", keep_default_na=False).set_index("word")
    def plural(self, w): return self.t.at[w, "plural"]
    def countable(self, w):
        r = self.t.loc[w]; return int(r.many_plural) >= int(r.much_singular)

def sentences(w, cnt):
    pl, mass = cnt.plural(w), not cnt.countable(w)
    out = []
    for t in TEMPLATES:
        if mass and "{pl} are" in t: t = t.replace("{pl} are", "{sg} is")
        s = t.replace("{pl}", pl).replace("{sg}", w)
        out.append([s.replace("[MASK]", c) for c in COLOURS])
    return out

def run(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f = out / "paik.parquet"
    if C.done(f): print("done already"); return
    C.disk_guard(out)
    E = C.engine(a.engine, a.model, a.revision)
    words = [w for w in Path(a.words).read_text().split("\n") if w]
    cnt = CountabilityTable(a.countability) if isinstance(a.countability, str) else a.countability   # tests pass an object
    rows, raw, t0 = [], [], time.time()
    meta = dict(model=a.model, revision=a.revision, engine=a.engine, templates=TEMPLATES, colours=COLOURS, scoring="sum of token log-probs, softmax over 11, mean over 10 templates")
    for i, w in enumerate(words):
        S = sentences(w, cnt)
        if i == 0: meta["example_sentences"] = S
        lp = np.array(E.score([""] * 110, [s for t in S for s in t])).reshape(10, 11)
        raw.append(dict(item=w, **{f"t{a_}_{c}": float(lp[a_, b_]) for a_ in range(10) for b_, c in enumerate(COLOURS)}))
        p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        rows.append(dict(item=w, **dict(zip(C.C11, p.mean(0)))))
        if i % 500 == 0: print(f"{i}/{len(words)} {time.time() - t0:.0f}s", flush=True)
    C.parquet_atomic(pd.DataFrame(raw), out / "paik_logprobs.parquet")             # raw first,
    C.write_atomic(out / "meta.json", json.dumps(meta, indent=1))
    C.parquet_atomic(pd.DataFrame(rows), f); C.mark_done(f, dict(words=len(rows)))  # then shares, then the marker

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--revision"); ap.add_argument("--out"); ap.add_argument("--words")
    ap.add_argument("--countability"); ap.add_argument("--engine", default=None)
    a = ap.parse_args(); a.engine = a.engine or C.default_engine()
    if not a.countability or not Path(a.countability).exists():
        raise SystemExit("countability table (Google Books many/much counts) not built yet — build it from the 1/2-gram tables (text/countability.py)")
    run(a)
