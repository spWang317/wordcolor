"""Shared pieces of the text group.
- paths, the 11 colours and each study's grey spelling, the year range 1920–2006, the token rule of the shared n-gram tables
- word lists: dictionary (association mode) and referent words (gate ∪ CoDa, work/llm/referent_words.txt)
- colour-name → 11 shares: the shared colour-word list (basic name / modifiers + basic name → that colour; xkcd synonym →
  its normalised overlap shares; anything else → None) — the same rule as the Sutton reference input (build_inputs)
- write_q: q tables in merge.py's input layout <out>/<mode>/txt__<study>.parquet"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[1]; V2 = W.parent
sys.path.insert(0, str(W / "eval")); sys.path.insert(0, str(W / "merge"))
from rules import C11, colour_shares                                         # noqa: E402  (shared rules)

# the grey token each method's own colour list uses: Setlur & Stone list "gray"; Özbal, Mohammad and the
# LSA colour vectors "grey". The tables keep the two spellings apart.
GREY = dict(setlur=("gray",), ozbal_mi=("grey",), mohammad=("grey",), ozbal_lsa=("grey",))
# Grefenstette 2005 p.85: the 20 colour words of his list (gray and grey both; "striped" is in the list but is not a colour
# by the colour-word rule, so it reads as nothing — the paper itself calls it "more of a texture word")
GREFENSTETTE = "purple red orange yellow green blue black beige ivory brown white gray grey silver copper gold golden bronze pink striped".split()
def colour_tokens(study):
    """token → 11-colour column for this study: the 10 other basic names plus its own grey spelling(s)."""
    return {c: c for c in C11 if c != "grey"} | {g: "grey" for g in GREY[study]}
Y0, Y1 = 1920, 2006                                                           # Setlur & Stone 2016 Fig. 2; all text methods
WORD_RE = r"^[A-Za-z]+$"                                                      # n-gram token rule (pilot ngram_cooc.py)

NEED = dict(grefenstette=(1, 2), setlur=(1, 2), ozbal_mi=(1, 2), countability=(1, 2), mohammad=(2, 3, 4, 5))
def require_orders(T, need, study):
    """stop unless tables_meta.json says the tables were built from every n-gram order in `need` (build_tables.py
    --orders): e.g. a partial build has no pairs at distance 2–4 and a build without order 1 has empty unigrams, which
    would give silent zeros / no-values, not an error."""
    import json
    f = Path(T) / "tables_meta.json"
    have = set(json.loads(f.read_text()).get("orders", [])) if f.exists() else set()
    if not set(need) <= have:
        sys.exit(f"{study} needs tables built from n-gram orders {sorted(need)}; {f} has {sorted(have) or 'none'} — "
                 f"build them with build_tables.py (Mohammad: after the 3/4/5-gram passes, without --orders)")

def tables_provenance(T):
    """which tables a result came from: path, orders, the .done-record hash and the sha256 of tables_meta.json."""
    import hashlib, json
    f = Path(T) / "tables_meta.json"; b = f.read_bytes(); m = json.loads(b)
    return dict(tables=str(Path(T).resolve()), orders=m.get("orders"), done_records_sha256=m.get("done_records_sha256"),
                tables_meta_sha256=hashlib.sha256(b).hexdigest())

def dictionary_words():
    return pd.read_csv(W / "lexicon/lexicon_words.csv", keep_default_na=False).word.tolist()

def referent_words():
    """gate words ∪ CoDa words linked to the dictionary, as built by work/llm/make_referent_words.py."""
    return (W / "llm/referent_words.txt").read_text().split()

def words_for(mode): return dictionary_words() if mode == "assoc" else referent_words()

colour11 = colour_shares                                                      # the one colour-name rule (eval/rules.py)

def write_q(out, mode, study, words, q, info=None):
    """q (len(words) × 11; NaN row = no value; all-zero row = computed, no colour signal) → parquet."""
    q = np.asarray(q, float); assert q.shape == (len(words), 11)
    ok = np.isfinite(q).all(1); s = q.sum(1)
    assert np.allclose(s[ok & (s > 0)], 1, atol=1e-6), f"{study}: rows not summing to 1"
    p = Path(out) / mode; p.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(q, columns=C11); df.insert(0, "word", words)
    df.to_parquet(p / f"txt__{study}.parquet", index=False)
    n_val = int(ok.sum()); n_sig = int((ok & (s > 0)).sum())
    print(f"{mode}/txt__{study}: {len(words):,} words, value {n_val:,} (colour signal {n_sig:,}, no signal {n_val - n_sig:,}), no value {len(words) - n_val:,}"
          + (f" | {info}" if info else ""), flush=True)
    return dict(study=study, mode=mode, words=len(words), value=n_val, signal=n_sig, info=info or {})

def normalise(V):
    """rows → shares; rows summing to 0 stay all-zero (no signal); NaN rows stay NaN."""
    V = np.asarray(V, float); s = V.sum(1, keepdims=True)
    return np.where(s > 0, V / np.where(s > 0, s, 1), V)
