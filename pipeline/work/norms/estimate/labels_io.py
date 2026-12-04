"""Shared readers for the gate labels and estimates, and the referent-gate decision.
Every script that reads all_labels.csv / estimates_all.csv goes through here, so "null" / "nan" stay words and the
three-valued labels (True / False / unknown) are read the same way everywhere."""
from pathlib import Path
import numpy as np, pandas as pd
E = Path(__file__).parent; TH = 3.5
TRI = {"True": True, "False": False, "": None}

def read_labels():
    """all_labels.csv with noun / phys / joint as True / False / None (object columns)."""
    d = pd.read_csv(E / "all_labels.csv", dtype=str, keep_default_na=False)
    d["Visual.mean"] = pd.to_numeric(d["Visual.mean"], errors="raise"); d["test"] = d.test.map({"True": True, "False": False})
    assert d.test.notna().all(); d["test"] = d.test.astype(bool)
    assert d.route.isin(["data", "est_phys", "est_noun_phys"]).all()
    for c in ("noun", "phys", "joint"):
        assert d[c].isin(list(TRI)).all(), c
        d[c] = d[c].map(TRI).astype(object)
    assert d.word.is_unique and d.word.ne("").all()
    return d

def known(s): return s.map(lambda x: x is not None).to_numpy(bool)
def true(s):  return s.map(lambda x: x is True).to_numpy(bool)

ROUTES = {"est_phys": ("p3", "noun known, physical unknown → P(③ | noun)"), "est_noun_phys": ("pj", "noun unknown → P(①∧③)")}

def gate(labels=None, est=None, meta=None):
    """Referent gate for every dictionary word: visual ≥ 3.5 (Lancaster) and ①∧③.
    route data: ①∧③ from the labels. route est_phys / est_noun_phys: the estimator of that route, P ≥ its calibrated cut-off
    (estimator_meta.json). Data are never overridden by an estimate. Returns a DataFrame word, gate (bool), basis."""
    import json
    d = read_labels() if labels is None else labels
    if est is None: est = pd.read_csv(E / "estimates_all.csv", keep_default_na=False, na_values=[""])
    if meta is None: meta = json.loads((E / "estimator_meta.json").read_text())
    e = est.set_index("word").reindex(d.word)
    j = true(d.joint).copy()
    for route, (k, _) in ROUTES.items():
        m = (d.route == route).to_numpy()
        p = e[f"{k}_est"].to_numpy(float)[m]
        assert np.isfinite(p).all(), f"estimates missing for route {route}"
        j[m] = p >= meta["routes"][k]["cut_p"]
    return pd.DataFrame({"word": d.word, "gate": (d["Visual.mean"].to_numpy() >= TH) & j, "basis": d.route.to_numpy()})

# ---- the label rule itself; used by build_labels.py and by the module -------------
_R = {}
def _resources():
    if not _R:
        import wn, wn.morphy
        W = E.parents[1]
        s = pd.read_excel(W / "ext/subtlexus/SUBTLEX-US frequency list with PoS and Zipf information.xlsx", dtype=str,
                          keep_default_na=False, usecols=["Word", "All_PoS_SUBTLEX", "All_freqs_SUBTLEX"]).fillna("")
        s["w"] = s.Word.str.strip().str.lower(); _R["sub"] = s.drop_duplicates("w").set_index("w")
        en = wn.Wordnet("oewn:2024", lemmatizer=wn.morphy.Morphy()); _R["en"] = en
        _R["PE"] = en.synset("oewn-00001930-n"); assert _R["PE"].lemmas() == ["physical entity"]
    return _R
OPEN = {"Noun": "n", "Verb": "v", "Adjective": "a", "Adverb": "r"}

def subtlex_tags(w):
    """{tag: frequency} from SUBTLEX-US; {} if the word is absent or its part-of-speech cell is empty."""
    sub = _resources()["sub"]
    if w not in sub.index or not sub.at[w, "All_PoS_SUBTLEX"]: return {}
    p, f = sub.at[w, "All_PoS_SUBTLEX"].split("."), sub.at[w, "All_freqs_SUBTLEX"].split(".")
    assert len(p) == len(f), w
    return {k: int(n) for k, n in zip(p, f)}

def _common(form, pos=None):
    """common (non-instance) OEWN synsets of a form, looked up with Morphy; named individuals are a different word."""
    return [s for s in _resources()["en"].synsets(form, pos=pos) if not s.relations("instance_hypernym")]

def _physical(synsets):
    PE = _resources()["PE"]
    return any(PE in path for s in synsets if s.pos == "n" for path in s.hypernym_paths())

def split_noun(w):
    """common OEWN noun senses of the word written apart (space or hyphen, any position): steeringwheel → steering
    wheel. Spelling only, like Morphy; noun senses only, so phrasal verbs (payout → pay out) are not matched."""
    return [s for i in range(1, len(w)) for f in (w[:i] + " " + w[i:], w[:i] + "-" + w[i:]) for s in _common(f, "n")]

def label_word(w):
    """① noun, its source, ③ physical, its source — the gate label rule for one lower-case word.
    ① SUBTLEX-US part-of-speech counts without Name / Unclassified and, for a word in OEWN, without open-class tags OEWN
       does not list for it; noun = Noun > 0 and no smaller than any remaining tag (ties = noun). No tag left: OEWN
       (noun sense or not); not in OEWN: the split form (noun); otherwise unknown.
    ③ any common OEWN noun sense under physical entity; not in OEWN: the split form's noun senses; otherwise unknown.
    The split form never filters SUBTLEX tags."""
    ss = _common(w); pos = {"a" if s.pos == "s" else s.pos for s in ss}; inoewn = bool(ss)
    sp = [] if inoewn else split_noun(w)
    t = {k: v for k, v in subtlex_tags(w).items() if k not in ("Name", "Unclassified") and not (inoewn and k in OPEN and OPEN[k] not in pos)}
    if t:        noun, nsrc = t.get("Noun", 0) > 0 and t.get("Noun", 0) >= max(t.values()), "SUBTLEX-US"
    elif inoewn: noun, nsrc = "n" in pos, "OEWN"
    elif sp:     noun, nsrc = True, "OEWN-split"
    else:        noun, nsrc = None, "none"
    if inoewn:   phys, psrc = _physical(ss), "OEWN"
    elif sp:     phys, psrc = _physical(sp), "OEWN-split"
    else:        phys, psrc = None, "none"
    return noun, nsrc, phys, psrc
