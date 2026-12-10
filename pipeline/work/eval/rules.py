"""Shared rules for reference data (one implementation, used by build_inputs.py, referent_gate_counts.py and the Sutton
parser).
- basic_of(name): colour name → basic colour by the narrow rule: a basic name, or one or more modifiers + a basic name
  ("dark blue", "very light blue"). The same rule as the 3D-LUT name filter (lut/prepare_xkcd.py `rule`, frozen).
- link(name, data, lex): reference name → dictionary word: exact form → noun lemma (plural → singular, OEWN Morphy);
  two or more candidates → not linked; CoDa only: undo a faulty singular. Verb / adjective lemmas are not used — an
  inflected verb is a different word to score (hating ≠ hat).
- colour_shares(name): colour name → 11 shares by the shared colour-word list: basic_of → that colour; an included xkcd
  synonym → its normalised overlap shares; anything else → None. The one implementation for text methods (Quasimodo,
  ViComTe) and reference inputs (Sutton).
- whole_object_question(category, question): ImageNetVC colour questions — True when the question asks the colour of
  the whole thing the category names (no part of it, no further qualifier).
- strip_sense_tag(name): a concept name with a tag that only picks out a sense ("bat_(animal)") → the word."""
import re
import wn, wn.morphy

C11 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
MODS = {"light", "dark", "pale", "bright", "deep", "pastel", "dull", "muted", "vivid", "medium", "very", "faded",
        "dusty", "soft", "rich", "neon", "hot", "baby", "royal", "dirty"}
SPELL = {"caterpiller": "caterpillar", "hand granade": "hand grenade", "hippopatumus": "hippopotamus",
         "fireengine": "fire engine", "handgrenade": "hand grenade", "stopsign": "stop sign", "lady bug": "ladybug"}
_M = []
_SW = {}

def colour_shares(name):
    import numpy as np, pandas as pd
    from pathlib import Path
    b = basic_of(name)
    if b is not None:
        v = np.zeros(11); v[C11.index(b)] = 1; return v
    if not _SW:
        s = pd.read_csv(Path(__file__).resolve().parents[1] / "lut/data/synonyms_A1.csv", keep_default_na=False)
        s = s[s.included.astype(str) == "True"]
        S = s.set_index("name")[[f"bc_{c}" for c in C11]].astype(float); _SW["t"] = S.div(S.sum(1), axis=0)
    n = norm_name(name).replace("gray", "grey")
    return _SW["t"].loc[n].to_numpy() if n in _SW["t"].index else None

def norm_name(s):
    s = re.sub(r"\s+", " ", str(s).replace("_", " ").strip().lower()); return SPELL.get(s, s)

def basic_of(name):
    t = norm_name(name).replace("gray", "grey").split()
    if len(t) == 1 and t[0] in C11: return t[0]
    if len(t) >= 2 and t[-1] in C11 and all(x in MODS for x in t[:-1]): return t[-1]
    return None

def link(name, data, lex, log=None):
    """dictionary word or None. log (list) receives (data, name, word, how) for every non-exact link and every
    ambiguous name."""
    s = norm_name(name)
    if s in lex: return s
    if not _M: _M.append(wn.morphy.Morphy(wn.Wordnet("oewn:2024")))
    cands = sorted(c for c in _M[0](s, "n").get("n", set()) if c in lex and c != s)
    if len(cands) == 1:
        if log is not None: log.append((data, name, cands[0], "noun lemma"))
        return cands[0]
    if len(cands) > 1:
        if log is not None: log.append((data, name, "|".join(cands), "ambiguous — not linked"))
        return None
    if data != "coda": return None                                            # faulty singulars are a CoDa processing artefact
    for cand in [s[:-1] if s.endswith("e") else None,                       # mangoe → mango
                 s + "s",                                                   # rhinocero → rhinoceros
                 s[:-2] + "f" if s.endswith("ve") else None]:               # scarve → scarf
        if cand and cand in lex:
            if log is not None: log.append((data, name, cand, "faulty singular"))
            return cand
    return None

IVC_FUNCTION_WORDS = frozenset("""what is are the a an of color colors colour colours this most common main general usual
usually typical typically predominant predominantly dominant primary overall mostly generally in on""".split())
def whole_object_question(category, question):
    """ImageNetVC: the question, in lower case with "what's" written out, has the category name (singular or with
    -s / -es) not followed by a possessive, and every other word is in IVC_FUNCTION_WORDS."""
    s = str(question).lower().replace("\u2019", "'").replace("what's", "what is"); c = str(category).lower()
    if c not in s: return False
    s = re.sub(r" X (e?s)\b", " X ", s.replace(c, " X "))
    if re.search(r"X\s*'\s*s?\b|X\s*s'", s): return False
    return all(w in IVC_FUNCTION_WORDS for w in re.findall(r"[a-z']+|X", s) if w != "X")

def strip_sense_tag(name):
    """McRae et al. (2005) mark a sense as "bat_(animal)": the tag is dropped, the word stays."""
    return re.sub(r"_\(.*\)$", "", str(name))
