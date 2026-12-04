"""Text analysis against a hand computation, with a small stand-in for spaCy (the rules are what is tested)."""
import re
import numpy as np, pandas as pd, pytest
import wordcolor as wc
from wordcolor import data as D, text as T
C = wc.COLOURS

class Tok:
    def __init__(s, text, idx, lemma, pos, start): s.text, s.idx, s.lemma_, s.pos_, s.is_sent_start = text, idx, lemma, pos, start
    is_space = False
    @property
    def is_punct(s): return not re.search(r"\w", s.text)
    @property
    def like_num(s): return bool(re.fullmatch(r"[\d.,]+", s.text)) and any(ch.isdigit() for ch in s.text)
LEMMA = {"loved": "love", "bananas": "banana", "skies": "sky", "was": "be", "colours": "colour", "ran": "run"}
POS = {"banana": "NOUN", "bananas": "NOUN", "sky": "NOUN", "skies": "NOUN", "ocean": "NOUN", "justice": "NOUN", "blue": "ADJ", "yellow": "ADJ",
       "london": "PROPN", "zxqv": "NOUN", "rose": "PROPN", "ran": "VERB", "colours": "NOUN"}
def fake_nlp(text):
    out, start = [], True
    for m in re.finditer(r"\w+|[^\w\s]", text):
        low = m.group().lower(); out.append(Tok(m.group(), m.start(), LEMMA.get(low, low), POS.get(low, "X"), start)); start = m.group() in ".!?"
    return out

TEXT = "The bananas were yellow. The sky was blue, the ocean too! Zxqv ran 3 times in London. Rose loved justice and colours."

def by_hand(mode, words):
    V = D.values(mode); v = np.zeros(11)
    for w in words:
        G = np.stack([V.loc[w, [f"g_{g}_{c}" for c in C]].to_numpy(float) for g in wc.GROUPS]); has = np.isfinite(G).all(1)
        v += G[has].mean(0)
    return v / v.sum()

def test_profile_equals_hand_computation():
    p = wc.text_profile(TEXT, nlp=fake_nlp); st = dict(zip(p.tokens.text.str.lower(), p.tokens.status))
    assert st["the"] == "stop_word" and st["3"] == "number" and st["."] == "punctuation" and st["zxqv"] == "out_of_dictionary"
    assert st["london"] in ("counted", "name") and st["rose"] == "counted"                # a name that is a dictionary word stays
    counted = p.tokens.word[p.tokens.status == "counted"].tolist()
    assert {"banana", "yellow", "sky", "blue", "ocean", "justice", "color"} <= set(counted)   # lemma; British spelling converted
    assert np.allclose(p.vector(), by_hand("assoc", counted), atol=1e-12) and abs(sum(p.profile.values()) - 1) < 1e-12
    assert p.out_of_dictionary == ["zxqv"] and p.n_counted == len(counted) and 0 < p.coverage <= 1
    assert abs(p.words.contribution.sum() - 1) < 1e-9 and p.words["count"].sum() == len(counted)
    assert len(p.segments) == 4 and np.allclose(p.segments.loc[0, C].to_numpy(float), by_hand("assoc", ["banana", "yellow"]), atol=1e-12)

def test_repeats_add_once_per_occurrence_and_weak_words_weigh_less():
    a = wc.text_profile("banana banana banana idea", nlp=fake_nlp, by=None); w = a.words.set_index("word")
    assert w.loc["banana", "count"] == 3 and np.allclose(a.vector(), by_hand("assoc", ["banana"] * 3 + ["idea"]), atol=1e-12)
    assert w.loc["banana", "strength"] > w.loc["idea", "strength"]

def test_referent_mode_nouns_with_a_referent_value_only():
    p = wc.text_profile(TEXT, mode="ref", nlp=fake_nlp); st = dict(zip(p.tokens.text.str.lower(), p.tokens.status))
    assert st["yellow"] == "not_a_noun" and st["justice"] == "no_referent_value" and st["bananas"] == "counted"
    counted = p.tokens.word[p.tokens.status == "counted"].tolist(); assert np.allclose(p.vector(), by_hand("ref", counted), atol=1e-12)

def test_exclude_and_spans_and_missing_backend(monkeypatch):
    p = wc.text_profile(TEXT, nlp=fake_nlp, exclude="llm", by=[(0, 24), (25, 57)]); assert len(p.segments) == 2 and p.profile
    T._NLP.clear(); monkeypatch.setattr(T, "SPACY_MODEL", "no_such_model")
    with pytest.raises(T.TextBackendMissing): wc.text_profile("a red rose")

def test_human_source(human_folder):
    p = wc.text_profile("The banana and the sky and justice.", mode="ref", prefer="human", nlp=fake_nlp)
    assert p.source == "human" and set(p.tokens.word[p.tokens.status == "counted"]) <= set(wc.human.load("coda").index) and p.n_counted >= 1
    assert abs(sum(p.profile.values()) - 1) < 1e-6 and (p.tokens.status == "no_human_data").sum() + (p.tokens.status == "no_referent_value").sum() >= 1

def test_with_spacy_itself():
    """the real backend: lemmas, parts of speech and sentences from spaCy feed the same rules."""
    import importlib.util
    if not (importlib.util.find_spec("spacy") and importlib.util.find_spec(T.SPACY_MODEL)): pytest.skip("spaCy model not installed")
    T._NLP.clear(); p = wc.text_profile(TEXT); t = p.tokens
    assert t.sentence.nunique() == 4 and (t.apply(lambda r: TEXT[r.start:r.end] == r.text, axis=1)).all()
    st = dict(zip(t.text.str.lower(), t.status)); assert st["the"] == "stop_word" and st["3"] == "number" and st["bananas"] == "counted" and st["zxqv"] in ("out_of_dictionary", "name")
    assert dict(zip(t.text.str.lower(), t.word))["bananas"] == "banana"
    counted = t.word[t.status == "counted"].tolist(); assert np.allclose(p.vector(), by_hand("assoc", counted), atol=1e-12)
    r = wc.text_profile(TEXT, mode="ref"); rs = dict(zip(r.tokens.text.str.lower(), r.tokens.status)); assert rs["yellow"] == "not_a_noun" and rs["bananas"] == "counted"
