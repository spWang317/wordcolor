"""Sense selection (used by D4 and by the module).
Candidates: the word's common (non-instance) Open English WordNet 2024 synsets, all parts of speech, through the same
Morphy lookup as the gate labels, in OEWN order, numbered 1..n. Each instruct model is shown the word, the context and
the numbered definitions, and the probability of each answer "k" (the number followed by the end-of-turn token, so
that "1" and "12" are different answers) is read from the model — no free generation, so no answer outside the
candidates. Per model the probabilities are renormalised over all options (n senses + the name option below); the three models are averaged with equal weight (the same
operation as the model mean of the LLM studies); the chosen sense is the largest average (an exact tie goes to the
lower number). Per-model choices and the averaged probabilities are stored.
Name option: after the WordNet definitions one fixed last option NAME_OPTION ("a name of a company, …")
is shown, numbered n+1, and scored the same way; the probabilities are renormalised over all n+1 options. When the
averaged probability is largest there, the choice is "name": no sense value — the module gives the word value with a
"name" flag. A word with no WordNet candidate is not scored ("no WordNet senses").
Modes:
  build  --out items.csv [--half test|fit|all]   D4 input: NRC words with at least two coloured senses whose colours
                                    are not shared by every coloured sense (D4), linked to the dictionary
                                    (eval/rules.link); one row per (word, NRC sense clue). The colour labels are used only
                                    to decide which words enter, and are not written. D4 uses every such word;
                                    --half only splits the work into the part computed first (test, the default) and the
                                    rest (fit); all = both.
  score  --items items.csv --model <instruct repo> --revision <sha> --out <dir> [--limit N]   one model's probabilities;
                                    the server's candidate count must equal the local n_candidates (same OEWN data)
  allitems --items items.csv --out sense_all_items.csv   every candidate sense of the D4 words as LLM-study items
                                    (id = word|synset, text = "word (definition)"), so each model family computes them
                                    in its single pass, before the three-model choice exists; only chosen senses are used
  combine --runs <dir> <dir> <dir> --all-items sense_all_items.csv --out <dir>   choices + image query + LLM item text;
                                    every chosen word|synset must be among the items the LLM studies computed
Combine also writes the sense items for the LLM studies (id = word|synset, text = "word (definition)") and the image
search query per chosen sense (word + first lemma of the first direct hypernym; a synset without a hypernym — adjectives
and many verbs in WordNet — uses the word alone, recorded in a column)."""
import os, argparse, collections, hashlib, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
import common as C

NAME_OPTION = "a name of a company, brand, product, person or place"      # fixed last option
NAME_CHOICE = "name"                                                           # the choice when NAME_OPTION wins
USER = ("Which meaning of the word '{w}' is intended here?\nContext: {ctx}\nMeanings:\n{opts}\n"
        "Answer with the number of the meaning only.")
NRC = Path(os.environ.get("WC_NRC", str(Path(__file__).resolve().parents[1] / "ext/nrc/NRC-color-lexicon-senselevel-v0.92.txt")))   # NRC lexicon v0.92 (not redistributed; set WC_NRC to its location)
LINE = re.compile(r"^(?P<w>.+?)--(?P<s>.*?)\tColour=(?P<c>\S+)\tVotesForThisColour=(?P<v>\d+|None)\s+TotalVotesCast=(?P<n>\d+)\s*$")

_EN = []
def candidates(w):
    if not _EN:
        import wn, wn.morphy
        _EN.append(wn.Wordnet("oewn:2024", lemmatizer=wn.morphy.Morphy()))
    return [s for s in _EN[0].synsets(w) if not s.relations("instance_hypernym")]

def build(out, nrc_path=NRC, which="test"):
    sys.path.insert(0, str(C.W / "eval")); from rules import link
    lex = set(C.lexicon())
    d = collections.defaultdict(lambda: collections.defaultdict(set))
    for raw in Path(nrc_path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = LINE.match(raw)
        if m and m["c"] != "None": d[m["w"]][m["s"]].add(m["c"])
    sp = pd.read_csv(C.W / "ext/splits/nrc_split.csv", keep_default_na=False); half = dict(zip(sp.word, sp.half))
    nrc_half = lambda w: half.get(w) or ("fit" if int(hashlib.sha256(w.encode()).hexdigest(), 16) % 2 == 0 else "test")
    rows = []
    for name, senses in d.items():
        if len(senses) < 2 or set.intersection(*senses.values()): continue           # colours differ between senses
        w = link(name, "nrc", lex)
        if w is None or (which != "all" and nrc_half(w) != which): continue
        n = len(candidates(w))
        for clue in sorted(senses): rows.append(dict(word=w, nrc_name=name, clue=clue, n_candidates=n))
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    print(f"words {df.word.nunique():,}, word-sense rows {len(df):,}, rows without WordNet candidates {int((df.n_candidates == 0).sum()):,}")

def options(syns): return [s.definition() for s in syns] + [NAME_OPTION]     # WordNet senses 1..n, then the name option n+1
def prompt(E, w, ctx, syns):
    opts = "\n".join(f"{k}. {d}" for k, d in enumerate(options(syns), 1))
    return E.chat(USER.format(w=w, ctx=ctx, opts=opts))

def score(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    E = C.engine(a.engine, a.model, a.revision)
    it = pd.read_csv(a.items, keep_default_na=False)
    if getattr(a, "limit", None): it = it.head(a.limit)
    end = E.tok.eos_token or ""
    rows = []
    for r in it.itertuples():
        syns = candidates(r.word)
        assert len(syns) == int(r.n_candidates), f"candidate senses differ from the local build for {r.word}: {len(syns)} vs {r.n_candidates} (OEWN data)"
        if len(syns) == 0: rows.append(dict(word=r.word, clue=r.clue, synsets="", probs="", name_option="")); continue
        p = prompt(E, r.word, r.clue, syns); n = len(syns) + 1                    # + the name option
        lp = np.array(E.score([p] * n, [f"{k}{end}" for k in range(1, n + 1)]))
        q = np.exp(lp - lp.max()); q /= q.sum()
        rows.append(dict(word=r.word, clue=r.clue, synsets="|".join(s.id for s in syns), probs="|".join(f"{x:.6g}" for x in q),
                         name_option=n))                                         # 1-based number of the name option = last
    C.write_atomic(out / "sense_probs.csv", pd.DataFrame(rows).to_csv(index=False))
    C.write_atomic(out / "meta.json", json.dumps(dict(model=a.model, revision=a.revision, engine=a.engine, user=USER, end_token=end, name_option=NAME_OPTION,
                                                      rows=len(rows), example_prompt=prompt(E, "bank", "slope", candidates("bank"))), indent=1))

def allitems(a):
    it = pd.read_csv(a.items, keep_default_na=False); rows = {}
    for w in it.word.drop_duplicates():
        for s in candidates(w): rows[f"{w}|{s.id}"] = f"{w} ({s.definition()})"
    pd.DataFrame({"id": list(rows), "text": list(rows.values())}).to_csv(a.out, index=False); print(f"candidate sense items {len(rows):,}")

def combine(a):
    import wn
    en = wn.Wordnet("oewn:2024")
    runs = [pd.read_csv(Path(d) / "sense_probs.csv", keep_default_na=False) for d in a.runs]
    for d, r in zip(a.runs, runs):                                               # runs scored without the name option are refused
        assert "name_option" in r.columns, f"{d}: scored without the name option — rescore it"
    base = runs[0][["word", "clue", "synsets"]]
    for r in runs[1:]: assert (r[["word", "clue", "synsets"]].values == base.values).all(), "runs differ in items or candidates"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rows, items = [], {}
    for i, row in base.iterrows():
        if not row.synsets: rows.append(dict(word=row.word, clue=row.clue, chosen="", note="no WordNet senses")); continue
        P = np.array([[float(x) for x in r.probs.iloc[i].split("|")] for r in runs]); m = P.mean(0)
        ids = row.synsets.split("|"); assert P.shape[1] == len(ids) + 1, f"{row.word}: probabilities are not n senses + name"
        assert all(int(r.name_option.iloc[i]) == len(ids) + 1 for r in runs), f"{row.word}: name option is not last"
        k = int(np.flatnonzero(m == m.max())[0])                                  # exact tie: the lower number (name is last)
        per_model = "|".join(str(int(p.argmax()) + 1) for p in P); agree = bool(len({int(p.argmax()) for p in P}) == 1)
        if k == len(ids):                                                         # the name option: no sense value
            rows.append(dict(word=row.word, clue=row.clue, chosen=NAME_CHOICE, chosen_number=k + 1, mean_prob=float(m[k]),
                             per_model=per_model, models_agree=agree, note="name")); continue
        syn = en.synset(ids[k])
        hyp = syn.hypernyms(); q = f"{row.word} {hyp[0].lemmas()[0]}" if hyp else row.word
        rows.append(dict(word=row.word, clue=row.clue, chosen=syn.id, chosen_number=k + 1, mean_prob=float(m[k]),
                         per_model=per_model, models_agree=agree,
                         image_query=q, query_has_hypernym=bool(hyp), definition=syn.definition()))
        items[f"{row.word}|{syn.id}"] = f"{row.word} ({syn.definition()})"
    if getattr(a, "all_items", None):
        known = set(pd.read_csv(a.all_items, keep_default_na=False, dtype=str)["id"])
        missing = [k for k in items if k not in known]
        assert not missing, f"{len(missing)} chosen senses were not computed by the LLM studies, e.g. {missing[:3]}"
    pd.DataFrame(rows).to_csv(out / "sense_choices.csv", index=False)
    pd.DataFrame({"id": list(items), "text": list(items.values())}).to_csv(out / "sense_items.csv", index=False)
    scored = [r for r in rows if r.get("chosen")]; n_name = sum(r["chosen"] == NAME_CHOICE for r in rows)
    print(f"choices {len(rows):,}; distinct sense items {len(items):,}; all three models agree on "
          f"{np.mean([r['models_agree'] for r in scored]):.0%}; name option chosen {n_name:,} of {len(scored):,} scored rows "
          f"({n_name / max(len(scored), 1):.1%}); no WordNet senses {len(rows) - len(scored):,}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["build", "score", "allitems", "combine"])
    ap.add_argument("--out"); ap.add_argument("--items"); ap.add_argument("--model"); ap.add_argument("--revision")
    ap.add_argument("--engine", default=None); ap.add_argument("--runs", nargs="+"); ap.add_argument("--limit", type=int)
    ap.add_argument("--all-items")
    ap.add_argument("--half", choices=["test", "fit", "all"], default="test")
    a = ap.parse_args()
    if a.mode == "build": build(a.out, which=a.half)
    elif a.mode == "score": a.engine = a.engine or C.default_engine(); score(a)
    elif a.mode == "allitems": allitems(a)
    else: combine(a)
