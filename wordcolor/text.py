"""Text analysis: a document's colour profile from the dictionary values of its words.

Rules
  1. Sentences, lemmas and parts of speech come from spaCy (`en_core_web_trf`).
  2. The unit is one word. Stop words (the NLTK English list), numbers and punctuation are left out. A proper noun is
     left out only when its lower-case lemma is not a dictionary word. Colour words are kept.
  3. Each word takes its dictionary value. In referent mode only nouns that have a referent value take part.
  4. Profile = each word's value before normalisation (its colours above the baseline, on the common scale), added once
     per occurrence, then normalised to sum 1. A word with weak colour has a small value and barely moves the profile.
  5. Words outside the dictionary are listed, and the share of counted words the dictionary covers is reported.
With `prefer="human"` the profile is built from downloaded human data instead: only words that have a human distribution
take part, each occurrence adds that distribution once (several sets for one word: their equal-weight mean), and the
share of words covered is reported. The top colours of the top-colour sets are tallied separately as votes, never mixed in.
"""
from dataclasses import dataclass, field
import numpy as np, pandas as pd
from . import data as D
from .core import COLOURS, GROUPS, _combined, _selection, resolve

SPACY_MODEL = "en_core_web_trf"
_NLP = {}

class TextBackendMissing(RuntimeError): pass

def _spacy(model=None):
    name = model or SPACY_MODEL
    if name not in _NLP:
        try:
            import spacy; _NLP[name] = spacy.load(name, disable=["ner"])
        except Exception as e:
            raise TextBackendMissing(f"Text analysis needs spaCy and its model {name}:\n  pip install 'wordcolor[text]'\n"
                                     f"  python -m spacy download {name}\n(or pass nlp=, any function that turns text into tokens "
                                     f"with .text .lemma_ .pos_ .idx .is_punct .is_space .like_num and sentence starts)") from e
    return _NLP[name]

@dataclass
class TextProfile:
    mode: str
    source: str                     # "computed" or "human"
    profile: dict                   # {colour: share}, sum 1 (None if no word took part)
    top: str
    words: pd.DataFrame = field(repr=False)        # one row per dictionary word that took part: count, strength, contribution, 11 shares
    tokens: pd.DataFrame = field(repr=False)       # one row per token: text, lemma, pos, sentence, start, end, word, status
    segments: pd.DataFrame = field(repr=False)     # one row per sentence / given span: its 11-colour profile
    out_of_dictionary: list = field(repr=False, default_factory=list)
    n_tokens: int = 0               # words in the text (punctuation and spaces aside)
    n_content: int = 0              # after stop words, numbers and unlisted names are left out
    n_counted: int = 0              # of those, words that took part
    coverage: float = None          # n_counted / n_content
    top_votes: dict = field(default=None, repr=False)   # human source: {dataset: {colour: votes}} for the top-colour sets
    def vector(self): return np.array([self.profile[c] for c in COLOURS]) if self.profile else np.full(11, np.nan)

def _strength_table(mode, keep):
    """value before normalisation per word (words × 11): mean over the groups that have a value."""
    T = _combined(mode, keep)
    A = np.stack([T[[f"g_{g}_{c}" for c in COLOURS]].to_numpy(float) for g in GROUPS]); has = np.isfinite(A).all(2)
    return pd.DataFrame(np.where(has[..., None], A, 0).sum(0) / np.maximum(has.sum(0), 1)[:, None], index=T.index, columns=COLOURS)

def tokenize(text, nlp=None, model=None):
    """→ table of tokens: text, lemma, pos, sentence, start, end (character offsets), plus is_punct / like_num."""
    doc = (nlp or _spacy(model))(text); rows = []; sent = -1
    for t in doc:
        if getattr(t, "is_sent_start", False) or sent < 0: sent += 1
        if t.is_space: continue
        rows.append(dict(text=t.text, lemma=t.lemma_.lower(), pos=t.pos_, sentence=sent, start=t.idx, end=t.idx + len(t.text),
                         is_punct=bool(t.is_punct or t.pos_ in ("PUNCT", "SYM")), like_num=bool(t.like_num or t.pos_ == "NUM")))
    return pd.DataFrame(rows, columns=["text", "lemma", "pos", "sentence", "start", "end", "is_punct", "like_num"])

def classify(text, mode="assoc", nlp=None, model=None):
    """tokens with the dictionary word each stands for and what happens to it (rules 2 and 3):
    punctuation · number · stop_word · name · out_of_dictionary · not_a_noun · no_referent_value · content"""
    mode = D._mode(mode); tok = tokenize(text, nlp, model)
    try: stop = D.stopwords()
    except D.DataMissing as e: raise TextBackendMissing(str(e)) from e
    lex = D.values("assoc").index; ref = D.values("ref").index
    word, status = [], []
    for t in tok.itertuples(index=False):
        low = t.text.lower(); w = None
        if t.is_punct: st = "punctuation"
        elif t.like_num: st = "number"
        elif low in stop or t.lemma in stop: st = "stop_word"
        else:
            w = t.lemma if t.lemma in lex else low if low in lex else resolve(t.lemma)[0]
            if mode == "ref" and t.pos not in ("NOUN", "PROPN"): st = "not_a_noun"          # referent mode looks at nouns only
            elif w is None: st = "name" if t.pos == "PROPN" else "out_of_dictionary"
            elif mode == "ref" and w not in ref: st = "no_referent_value"
            else: st = "content"
        word.append(w); status.append(st)
    return tok.assign(word=word, status=status).drop(columns=["is_punct", "like_num"])

def text_profile(text, mode="assoc", exclude=None, sources=None, by="sentence", prefer="computed", dataset=None, nlp=None, model=None,
                 computed_words=None):
    """The colour profile of a text.
    computed_words  None (default): dictionary words only. "stored": words outside the dictionary that were computed
            earlier on this computer are counted as well. "compute": those not yet computed are computed first
            (wordcolor.extra; it can take minutes). Only with dictionary values of all methods (no exclude / sources).
            Such tokens have computed_here = True in `tokens`.
    by      "sentence" (default), None, or a list of (start, end) character spans: the units of `segments`
    prefer  "computed" (dictionary values) or "human" (downloaded human distributions only)"""
    mode = D._mode(mode); keep = _selection(mode, exclude, sources)
    if prefer not in ("computed", "human"): raise ValueError("prefer: 'computed' or 'human'")
    if dataset is not None:
        from . import human as H
        if prefer != "human": raise ValueError("dataset= names a human data set: use it with prefer='human'")
        H.check_dataset(dataset, mode)
    tok = classify(text, mode, nlp, model)
    content = tok.status.isin(["content", "out_of_dictionary", "no_referent_value"] + (["not_a_noun"] if mode == "assoc" else []))
    top_votes = None
    if prefer == "computed":
        V = _strength_table(mode, keep); val = lambda w: V.loc[w].to_numpy()
        ok = tok.status.eq("content"); vals = {w: val(w) for w in tok.word[ok].unique()}
        took = ok & tok.word.map(lambda w: w in vals and vals[w].sum() > 0)
        ng = _combined(mode, keep)["n_groups"]                                         # no method left has a value / a value with no colour
        tok.loc[ok & ~took, "status"] = [("no_value" if ng.get(w, 0) == 0 else "no_signal") for w in tok.word[ok & ~took]]
        if computed_words is not None:
            from . import extra as X
            if computed_words not in ("stored", "compute"): raise ValueError("computed_words: None, 'stored' or 'compute'")
            if keep != frozenset(X.methods(mode)): raise ValueError("computed_words works with the dictionary values of all methods (no exclude= / sources=)")
            new = tok.status.eq("out_of_dictionary"); lem = tok.lemma[new].str.lower(); have = X.computed_many(lem.unique(), mode)
            if computed_words == "compute":
                todo = [w for w in lem.unique() if X.computed(w, mode) is None]
                if todo: X.compute_many(todo, mode); have = X.computed_many(lem.unique(), mode)
            hit = new & tok.lemma.str.lower().isin(list(have))
            tok.loc[hit, "word"] = tok.lemma[hit].str.lower(); vals.update({w: np.asarray(v["raw"], float) for w, v in have.items()})
            took = took | hit; tok["computed_here"] = hit
    else:
        from . import human as H
        sets = [dataset] if dataset else H.available(mode, "dist")
        if not sets: raise H.HumanDataMissing(f"No human distribution data for {mode} mode is in the human-data folder. See wordcolor.human_status().")
        tabs = [H.load(k) for k in sets]; vals = {}
        for w in tok.word[tok.status.eq("content")].unique():
            vs = [T.loc[w, COLOURS].to_numpy(float) for T in tabs if w in T.index]
            if vs: vals[w] = np.mean(vs, 0)
        took = tok.status.eq("content") & tok.word.isin(list(vals)); tok.loc[tok.status.eq("content") & ~took, "status"] = "no_human_data"
        top_votes = {}
        for k in H.available(mode, "top"):
            T = H.load(k); votes = dict.fromkeys(COLOURS, 0.0)
            for w in tok.word[content & tok.word.notna()]:
                if w in T.index:
                    cs = str(T.loc[w, "top"]).split("|")
                    for c in cs: votes[c] += 1 / len(cs)
            top_votes[k] = votes
    tok.loc[took, "status"] = "counted"
    def prof(mask):
        ws = tok.word[mask & took]
        if not len(ws): return np.full(11, np.nan)
        v = np.sum([vals[w] for w in ws], 0); return v / v.sum() if v.sum() > 0 else np.full(11, np.nan)
    P = prof(pd.Series(True, index=tok.index)); cnt = tok.word[took].value_counts(); tot = sum(vals[w].sum() * n for w, n in cnt.items())
    rows = [dict(word=w, count=int(n), strength=float(vals[w].sum()), contribution=float(vals[w].sum() * n / tot) if tot else np.nan,
                 top=COLOURS[int(np.argmax(vals[w]))], **dict(zip(COLOURS, vals[w] / vals[w].sum()))) for w, n in cnt.items()]
    W = pd.DataFrame(rows, columns=["word", "count", "strength", "contribution", "top"] + COLOURS).sort_values("contribution", ascending=False, kind="stable").reset_index(drop=True)
    if by is None: seg = pd.DataFrame(columns=["segment", "start", "end", "n_counted"] + COLOURS)
    else:
        spans = [(int(g.start.min()), int(g.end.max())) for _, g in tok.groupby("sentence")] if isinstance(by, str) and by == "sentence" else [tuple(s) for s in by]
        seg = pd.DataFrame([dict(segment=i, start=a, end=b, n_counted=int(((tok.start >= a) & (tok.end <= b) & took).sum()),
                                 **dict(zip(COLOURS, prof((tok.start >= a) & (tok.end <= b))))) for i, (a, b) in enumerate(spans)])
    nt = int((~tok.status.isin(["punctuation"])).sum()); nc = int(content.sum()) if prefer == "computed" else int((content | tok.status.eq("no_human_data") | took).sum()); nk = int(took.sum())
    ood = sorted(set(tok.lemma[tok.status.eq("out_of_dictionary")]))
    ok = np.isfinite(P).all()
    return TextProfile(mode=mode, source=prefer, profile=dict(zip(COLOURS, map(float, P))) if ok else None, top=COLOURS[int(np.argmax(P))] if ok else None,
                       words=W, tokens=tok, segments=seg, out_of_dictionary=ood, n_tokens=nt, n_content=nc, n_counted=nk,
                       coverage=nk / nc if nc else None, top_votes=top_votes)
