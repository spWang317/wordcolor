"""Text-group studies → q tables for merge.py (<out>/<mode>/txt__<study>.parquet).
Reads the shared n-gram tables (build_tables.py) and the local resource files. "No value" = the method could not compute
(the word is absent from its corpus / thesaurus / knowledge base); "no signal" = it computed and every colour is 0.

  grefenstette Grefenstette 2005 (pp.85–86), referent mode: counts of the contiguous phrase "<colour word> <word>" for his
              20 colour words (web page counts → Google Books 2-grams); the word's own form (he counted singular and
              plural forms separately); each colour word → 11 shares by the colour-word list ("striped" → nothing);
              counts summed → shares (the paper leaves the representation open, p.91). Presence = 1-gram count > 0.
  setlur      Setlur & Stone 2016: "<word> <colour>" only, colour list with "gray" (p.3), C = 1, per year 1920–2006 NPMI = log[p(w,c)/(p(w)p(c))] /
              −log p(w,c) with p = count_y / N_y; per colour the maximum over years; keep ≥ 0.5, others 0; shares.
  ozbal_mi    Özbal et al. 2011 eq. 3, referent mode: MI(C,W) = f(C,W) / (f(C)·f(W)) with "<colour> <word>" 2-grams (no log,
              as printed; "grey"); shares. Presence = 1-gram count > 0. --repro-out also writes the same values over the
              whole dictionary for the reproduction check.
  mohammad    Mohammad 2011 §8.2 / Table 7 (e): the words of every Roget 1911 category containing the word (union, each
              once); colour co-occurrence counts within a four-word window (distance 1–4, both orders) summed over that
              union ("grey", Table 6) → shares, as in the original (no smoothing). Present = the word is in Roget (single-word entry).
  quasimodo   Romero et al. 2019: hasColor rows of the subject, positive only, weighted by τ = the `typicality` column of
              the MPI release v4.3 (quasimodo43.tsv — the only release whose columns are named); each object → 11 shares by the colour-word list; summed; shares.
              A subject without a hasColor fact read by the colour-word list has no value (the knowledge base does not
              say) — the same rule as ViComTe.
  vicomte     Zhang et al. 2022: color-dist.jsonl (12 classes incl. silver); silver → its colour-word-list shares; shares.
Usage: python studies.py --tables T --out OUT [--quasimodo FILE] [--vicomte FILE] [--only a,b] [--repro-out DIR]
Each n-gram study stops unless tables_meta.json lists the orders it reads (grefenstette, setlur, ozbal_mi: 1–2; mohammad:
2–5, which a build_tables.py --orders 1,2 build does not have). <out>/text_studies_log.json is append-only: one entry per
study and run, with the tables' path, orders, .done-record hash and tables_meta.json sha256.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from text_common import C11, Y0, Y1, words_for, write_q, normalise, colour11, colour_tokens, GREFENSTETTE, NEED, \
    require_orders, tables_provenance   # noqa: E402
import roget                                                                            # noqa: E402

def load(T, name): return pd.read_parquet(Path(T) / f"{name}.parquet")

def matrix(df, words, study, colour_col="colour", value="n"):
    """long (word, colour token, n) → words × 11 array (zeros where missing); only the study's colour tokens, its grey
    spelling(s) → the grey column."""
    W = pd.Index(words); out = np.zeros((len(words), 11)); tok = colour_tokens(study)
    df = df[df[colour_col].isin(tok)].assign(**{colour_col: lambda x: x[colour_col].map(tok)})
    if len(df) == 0: return out
    d = df.groupby(["word", colour_col])[value].sum().unstack(fill_value=0).reindex(columns=C11, fill_value=0)
    idx = W.get_indexer(d.index); ok = idx >= 0
    out[idx[ok]] = d.to_numpy(float)[ok]; return out

def presence(T, words):
    u = load(T, "unigrams").set_index("word").n
    return np.array([u.get(w, 0) > 0 for w in words])

def grefenstette(T):
    require_orders(T, NEED["grefenstette"], "grefenstette")
    words = words_for("ref"); p = load(T, "pairs"); p = p[(p.distance == 1) & (p.order == "cw") & p.colour.isin(GREFENSTETTE)]
    present = presence(T, words); W = pd.Index(words)
    M = {c: colour11(c) for c in GREFENSTETTE}; M = {c: v for c, v in M.items() if v is not None}
    d = p[p.colour.isin(M)].groupby(["word", "colour"]).n.sum().unstack(fill_value=0)
    C = np.zeros((len(words), 11))
    if len(d):
        S = d.to_numpy(float) @ np.array([M[c] for c in d.columns]); idx = W.get_indexer(d.index); ok = idx >= 0
        C[idx[ok]] = S[ok]
    q = np.where(present[:, None], normalise(C), np.nan)
    return words, q, dict(present_with_zero_counts=int((present & (C.sum(1) == 0)).sum()))

def setlur(T):
    require_orders(T, NEED["setlur"], "setlur")
    words = words_for("assoc"); present = presence(T, words)
    wc = load(T, "wc_year"); uy = load(T, "unigrams_year"); N = load(T, "totals").set_index("year").n
    wc = wc[(wc.year >= Y0) & (wc.year <= Y1) & wc.colour.isin(colour_tokens("setlur"))]
    uyi = uy.set_index(["word", "year"]).n
    pw = uyi.reindex(list(zip(wc.word, wc.year))).to_numpy(float)
    pc = uyi.reindex(list(zip(wc.colour, wc.year))).to_numpy(float)
    Ny = wc.year.map(N).to_numpy(float)
    pj = wc.n.to_numpy(float) / Ny
    with np.errstate(divide="ignore", invalid="ignore"):
        npmi = np.log(pj / ((pw / Ny) * (pc / Ny))) / -np.log(pj)
    d = wc.assign(npmi=npmi).dropna(subset=["npmi"])
    best = d.groupby(["word", "colour"]).npmi.max().reset_index()
    best["v"] = np.where(best.npmi >= 0.5, best.npmi, 0.0)
    V = matrix(best, words, "setlur", value="v")
    q = np.where(present[:, None], normalise(V), np.nan)
    years_of_max = d.loc[d.groupby(["word", "colour"]).npmi.idxmax()]
    info = dict(words_with_any_npmi_ge_0_5=int((V.sum(1) > 0).sum()),
                max_year_count_median=float(years_of_max[years_of_max.npmi >= 0.5].n.median()) if (years_of_max.npmi >= 0.5).any() else None)
    return words, q, info

def ozbal_mi(T, mode="ref"):
    """referent mode (the "<colour> <word>" phrase reads the colour said of the thing the word names). mode="assoc" gives
    the same values over the whole dictionary — the input of the reproduction check (Özbal's gold standard has words
    outside the referent set)."""
    require_orders(T, NEED["ozbal_mi"], "ozbal_mi")
    words = words_for(mode); present = presence(T, words)
    p = load(T, "pairs"); p = p[(p.distance == 1) & (p.order == "cw")]
    u = load(T, "unigrams").set_index("word").n
    F = matrix(p, words, "ozbal_mi")
    fc = np.array([u.get(c, 0) for c in C11], float)                           # C11 spells "grey", Özbal's token
    fw = np.array([u.get(w, 0) for w in words], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        MI = np.where((fw[:, None] > 0) & (fc[None] > 0), F / (fc[None] * fw[:, None]), 0.0)
    q = np.where(present[:, None], normalise(MI), np.nan)
    return words, q, {}

def mohammad(T):
    require_orders(T, NEED["mohammad"], "mohammad")                              # window 1–4 = 2/3/4/5-gram pairs
    words = words_for("assoc"); p = load(T, "pairs"); p = p[(p.distance >= 1) & (p.distance <= 4)]
    U = roget.union_sets(roget.categories())
    allw = sorted(set().union(*(U.get(w, set()) for w in words)))
    Cw = pd.DataFrame(matrix(p, allw, "mohammad"), index=allw)                             # every union member's colour counts
    counts = np.zeros((len(words), 11)); present = np.zeros(len(words), bool)
    for i, w in enumerate(words):
        if w in U:
            present[i] = True; counts[i] = Cw.loc[sorted(U[w])].to_numpy().sum(0)
    q = np.where(present[:, None], normalise(counts), np.nan)
    return words, q, dict(in_roget=int(present.sum()), present_with_zero_counts=int((present & (counts.sum(1) == 0)).sum()))

def _norm_cols(df): return df.rename(columns=lambda c: str(c).strip().lower().replace(" ", "_"))

def quasimodo(path):
    words = words_for("ref"); d = _norm_cols(pd.read_csv(path, sep="\t", keep_default_na=False, dtype=str, quoting=3))
    wcol = "typicality"
    if wcol not in d: sys.exit(f"Quasimodo file has no typicality column (use v4.3 quasimodo43.tsv): {list(d.columns)}")
    d["subject"] = d.subject.str.strip().str.lower()
    c = d[d.predicate.str.lower().str.replace("_", "").eq("hascolor")]
    if "is_negative" in c: c = c[~c.is_negative.str.strip().isin(["1", "True", "true"])]
    V = np.zeros((len(words), 11)); pos = {w: i for i, w in enumerate(words)}; unmapped = 0
    for s, o, t in zip(c.subject, c.object, c[wcol].astype(float)):
        if s not in pos: continue
        v = colour11(o)
        if v is None: unmapped += 1; continue
        V[pos[s]] += t * v
    q = np.where((V.sum(1) > 0)[:, None], normalise(V), np.nan)                 # no colour fact → no value
    return words, q, dict(weight=wcol, hascolor_rows=int(len(c)), objects_outside_colour_list=unmapped)

VICOMTE12 = ["black", "blue", "brown", "gray", "green", "orange", "pink", "purple", "red", "silver", "white", "yellow"]
def vicomte(path):
    """color-dist.jsonl as released (commit 6f781f9): ONE JSON object {subject: [12 counts]} in the README / utils.py
    order (black blue brown gray green orange pink purple red silver white yellow = VICOMTE12)."""
    words = words_for("ref"); pos = {w: i for i, w in enumerate(words)}; V = np.full((len(words), 11), np.nan)
    M12 = np.array([colour11(c) for c in VICOMTE12])                         # silver → its colour-word-list shares
    d = json.load(open(path, encoding="utf-8"))
    if not (isinstance(d, dict) and all(isinstance(v, list) and len(v) == 12 for v in d.values())):
        sys.exit("unrecognised ViComTe file: expected {subject: [12 counts]}")
    for subj, dist in d.items():
        x = np.array(dist, float)
        s = str(subj).strip().lower()
        if s in pos and x.sum() > 0: V[pos[s]] = normalise([(x / x.sum()) @ M12])[0]
    return words, V, {}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tables"); ap.add_argument("--out", required=True)
    ap.add_argument("--quasimodo"); ap.add_argument("--vicomte"); ap.add_argument("--only")
    ap.add_argument("--repro-out", help="folder for the whole-dictionary Özbal MI table read by eval/reproduce.py (outside the mode folders merge.py reads)")
    a = ap.parse_args(); only = set(a.only.split(",")) if a.only else None
    run = lambda k: only is None or k in only
    # <out>/text_studies_log.json is append-only: an entry is added right after each table is written, with the run time
    # and the tables (or file) it came from; later runs of other studies, or of the same study on other tables, add
    # entries and never remove earlier ones
    lf = Path(a.out) / "text_studies_log.json"; now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    def logged(entry, source):
        old = json.loads(lf.read_text()) if lf.exists() else []
        tmp = lf.with_suffix(".tmp"); tmp.write_text(json.dumps(old + [entry | dict(source=source, run=now)], indent=1, default=str)); tmp.replace(lf)
    TAB = [k for k in ("grefenstette", "setlur", "ozbal_mi", "mohammad") if a.tables and run(k)]
    for k in TAB: require_orders(a.tables, NEED[k], k)                         # before anything is written
    prov = tables_provenance(a.tables) if TAB else None
    for k in TAB:
        w, q, i = globals()[k](a.tables); logged(write_q(a.out, "ref" if k in ("grefenstette", "ozbal_mi") else "assoc", k, w, q, i), prov)
    if a.tables and run("ozbal_mi") and a.repro_out:                         # the whole-dictionary table for reproduce.py, outside the mode folders
        w, q, i = ozbal_mi(a.tables, "assoc"); Path(a.repro_out).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(q, columns=C11).assign(word=w)[["word"] + C11].to_parquet(Path(a.repro_out) / "txt__ozbal_mi_dictionary.parquet", index=False)
    if a.quasimodo and run("quasimodo"): w, q, i = quasimodo(a.quasimodo); logged(write_q(a.out, "ref", "quasimodo", w, q, i), dict(file=str(Path(a.quasimodo).resolve())))
    if a.vicomte and run("vicomte"): w, q, i = vicomte(a.vicomte); logged(write_q(a.out, "ref", "vicomte", w, q, i), dict(file=str(Path(a.vicomte).resolve())))
