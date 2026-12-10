"""Lookup and recombination.

A word's value is built in three layers: methods → groups (image, text, language model) → the dictionary value.
  method value  r~ : the method's 11 colours after its baseline is removed, on a common scale (not normalised)
  group value      : mean of the group's methods that have a value for the word
  dictionary value : mean of the groups that have a value, normalised to sum 1 at the end
  S                : colour strength. Each group's total is standardised against that group's baseline words (Z);
                     S = sum of Z / sqrt(number of groups with a value)
  U                : agreement between groups. Mean over group pairs of 1 − Jensen–Shannon divergence (log base 2)
`exclude=` / `sources=` leave methods or whole groups out and recombine with the same rules as the released table.
"""
from dataclasses import dataclass, field, asdict
from functools import lru_cache
import numpy as np, pandas as pd
from . import data as D
from .spelling import american

COLOURS = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
GROUPS = ["img", "txt", "llm"]
GROUP_NAMES = {"img": "image", "txt": "text", "llm": "language model"}
_ALIAS = {"image": "img", "images": "img", "img": "img", "text": "txt", "txt": "txt", "llm": "llm", "lm": "llm",
          "language model": "llm", "language models": "llm"}

def methods(mode="assoc"):
    """{method: group} for the mode."""
    return dict(D.meta()["modes"][D._mode(mode)]["methods"])

def _selection(mode, exclude, sources):
    """frozenset of the methods that take part."""
    allm = methods(mode)
    def expand(names, what):
        out = set()
        for n in ([names] if isinstance(names, str) else list(names)):
            k = str(n).strip().lower()
            if k in _ALIAS: out |= {m for m, g in allm.items() if g == _ALIAS[k]}
            elif k in allm: out.add(k)
            else: raise ValueError(f"{what}: {n!r} is not a group ({', '.join(GROUPS)}) or a {D._mode(mode)} method ({', '.join(sorted(allm))})")
        return out
    if exclude is not None and sources is not None: raise ValueError("give exclude= or sources=, not both")
    if sources is not None: keep = expand(sources, "sources")
    elif exclude is not None: keep = set(allm) - expand(exclude, "exclude")
    else: keep = set(allm)
    if not keep: raise ValueError("no method is left")
    return frozenset(keep)

def _jsd(P, Q):
    M = (P + Q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = lambda A: np.where(A > 0, A * np.log2(A / M), 0).sum(-1)
        return (kl(P) + kl(Q)) / 2

@lru_cache(maxsize=16)
def _combined(mode, keep):
    """The value table for a set of methods. With every method: the released table as stored."""
    V = D.values(mode)
    if keep == frozenset(methods(mode)): return V
    R = D.method_values(mode); allm = methods(mode); n = len(V); nb = D.meta()["n_baseline"]
    order = np.argsort(V["order"].to_numpy(), kind="stable")                           # baseline order = capture order
    A, groups = [], []
    for g in GROUPS:
        ms = sorted(m for m in keep if allm[m] == g)
        if not ms: continue
        X = np.stack([R[[f"r_{m}_{c}" for c in COLOURS]].to_numpy(float) for m in ms])  # methods × words × 11
        has = np.isfinite(X).all(2); k = has.sum(0)
        G = np.where(k[:, None] > 0, np.where(has[..., None], X, 0).sum(0) / np.maximum(k, 1)[:, None], np.nan)
        A.append(G); groups.append(g)
    A = np.stack(A); present = np.isfinite(A).all(2); ng = present.sum(0)
    mean = np.where(present[..., None], A, 0).sum(0) / np.maximum(ng, 1)[:, None]; tot = mean.sum(1)
    M = np.where(((ng > 0) & (tot > 0))[:, None], mean / np.where(tot > 0, tot, 1)[:, None], np.nan)
    out = {"order": V["order"].to_numpy(), "n_groups": ng}
    Z = np.full(present.shape, np.nan)
    for i, g in enumerate(groups):
        base = order[present[i][order]][:nb]; T = A[i].sum(1)                          # first baseline words with a value
        mu, sd = T[base].mean(), T[base].std(ddof=1)                                   # sd 0: the group's baseline words all have the same total
        Z[i] = np.where(present[i], (T - mu) / sd, np.nan) if sd > 0 else np.nan       # (a single sparse method) — no scale, so the group gives no Z
    kz = np.isfinite(Z).sum(0)
    out["S"] = np.where(kz > 0, np.nansum(Z, 0) / np.sqrt(np.maximum(kz, 1)), np.nan)
    tg = A.sum(2); sig = present & (tg > 0)
    shapes = np.where(sig[..., None], A / np.where(tg > 0, tg, 1)[..., None], 0.0)
    num, cnt = np.zeros(n), np.zeros(n)
    for a in range(len(groups)):
        for b in range(a + 1, len(groups)):
            ok = sig[a] & sig[b]; num += np.where(ok, 1 - _jsd(shapes[a], shapes[b]), 0); cnt += ok
    out["U"] = np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)
    for g in GROUPS:
        out[f"z_{g}"] = Z[groups.index(g)] if g in groups else np.full(n, np.nan)
    for j, c in enumerate(COLOURS): out[f"m_{c}"] = M[:, j]
    for g in GROUPS:
        for j, c in enumerate(COLOURS): out[f"g_{g}_{c}"] = A[groups.index(g)][:, j] if g in groups else np.full(n, np.nan)
    T = pd.DataFrame(out, index=V.index)
    if "basis" in V: T["basis"] = V["basis"]
    return T

@lru_cache(maxsize=16)
def _group_baseline(mode, keep):
    """For a set of methods: {group: (mean, sd)} of the group totals over that group's baseline words — the scale a
    group's Z is read on. With every method these are the values recorded when the dictionary was merged."""
    V = D.values(mode); R = D.method_values(mode); allm = methods(mode); nb = D.meta()["n_baseline"]
    order = np.argsort(V["order"].to_numpy(), kind="stable"); out = {}
    for g in GROUPS:
        ms = sorted(m for m in keep if allm[m] == g)
        if not ms: continue
        X = np.stack([R[[f"r_{m}_{c}" for c in COLOURS]].to_numpy(float) for m in ms]); has = np.isfinite(X).all(2); k = has.sum(0)
        G = np.where(k[:, None] > 0, np.where(has[..., None], X, 0).sum(0) / np.maximum(k, 1)[:, None], np.nan)
        present = np.isfinite(G).all(1); base = order[present[order]][:nb]; T = G.sum(1)
        out[g] = (float(T[base].mean()), float(T[base].std(ddof=1)))
    return out

def table(mode="assoc", exclude=None, sources=None):
    """The whole value table (one row per word), recombined if methods or groups are left out."""
    mode = D._mode(mode); return _combined(mode, _selection(mode, exclude, sources)).copy()

@lru_cache(maxsize=32)
def _sorted(mode, keep, col):
    v = _combined(mode, keep)[col].to_numpy(float); return np.sort(v[np.isfinite(v)])

def _pct(mode, keep, col, x):
    """percent of dictionary words with a lower value."""
    if x is None or not np.isfinite(x): return None
    s = _sorted(mode, keep, col); return float(100 * np.searchsorted(s, x, side="left") / len(s))

@dataclass
class Value:
    word: str                      # the dictionary word the value belongs to
    mode: str                      # "assoc" or "ref"
    status: str                    # ok · no_signal · no_value · no_referent_value · gate_unknown · not_in_dictionary · no_human_data
    query: str = ""                # what was asked
    spelling_changed: bool = False # the query was a British spelling of `word`
    dist: dict = None              # {colour: share}, sum 1 (None unless status is ok)
    top: str = None                # the strongest colour
    S: float = None
    U: float = None
    S_pct: float = None            # percent of dictionary words with a lower S
    U_pct: float = None
    n_groups: int = 0
    basis: str = None              # referent mode: how the gate was decided (data · est_phys · est_noun_phys)
    methods_used: tuple = ()
    groups: dict = field(default=None, repr=False)   # detail: {group: {"z": Z, "value": {colour: r~}}}
    methods: dict = field(default=None, repr=False)  # detail: {method: {colour: r~}} (None = the method has no value)
    source: str = "computed"       # "computed" (dictionary value), "human" (prefer="human") or "computed_here" (a word outside the dictionary, computed on this computer)
    human: dict = field(default=None, repr=False)    # prefer="human": the sets, respondents, top colours, agreement with the computed value
    message: str = ""
    def __bool__(self): return self.status == "ok"
    def to_dict(self): return asdict(self)
    def vector(self): return np.array([self.dist[c] for c in COLOURS]) if self.dist else np.full(11, np.nan)

_MSG = {"not_in_dictionary": "{q!r} is not in the dictionary.",
        "no_referent_value": "{w!r} has no referent value: it did not pass the referent gate (a noun naming a physical thing).",
        "gate_unknown": "{w!r} has no referent value here: the referent gate could not be checked on this computer ({why}).",
        "no_value": "No remaining method has a value for {w!r}.",
        "no_signal": "{w!r} has a value but no colour above the baseline in any group."}

def resolve(word, mode="assoc"):
    """(dictionary word or None, spelling_changed). British spellings are tried only when the word itself is absent."""
    q = " ".join(str(word).strip().lower().split()); idx = D.values("assoc").index
    if q in idx: return q, False
    us = american(q, idx); return (us, True) if us else (None, False)

def lookup(word, mode="assoc", exclude=None, sources=None, detail=False, prefer="computed", dataset=None, compute=False):
    """The value of one word: 11-colour distribution, S, U and the number of groups that took part.
    compute=True: a word that is not in the dictionary is computed on this computer if the extra parts are installed
    (wordcolor.extra; the value says which groups took part). Without it such a word is reported as not in the dictionary.
    prefer="human": the distribution from downloaded human data instead (equal-weight mean of the sets that have the
    word, or the one set named by dataset=). A word without human data is reported as such; no computed value is put
    in its place. S and U belong to the computed value and are left empty."""
    mode = D._mode(mode); keep = _selection(mode, exclude, sources); w, changed = resolve(word)
    if prefer == "human": return _lookup_human(word, w, changed, mode, keep, dataset)
    if prefer != "computed": raise ValueError("prefer: 'computed' or 'human'")
    base = dict(mode=mode, query=str(word), spelling_changed=changed, methods_used=tuple(sorted(keep)))
    if w is None and compute and prefer == "computed" and keep == frozenset(methods(mode)):
        from . import extra
        return extra.compute(word, mode)
    if w is None: return Value(word=str(word), status="not_in_dictionary", message=_MSG["not_in_dictionary"].format(q=str(word)), **base)
    T = _combined(mode, keep)
    if w not in T.index: return Value(word=w, status="no_referent_value", message=_MSG["no_referent_value"].format(w=w), **base)
    r = T.loc[w]; m = r[[f"m_{c}" for c in COLOURS]].to_numpy(float); ng = int(r["n_groups"])
    S = float(r["S"]) if np.isfinite(r["S"]) else None; U = float(r["U"]) if np.isfinite(r["U"]) else None
    status = "no_value" if ng == 0 else "ok" if np.isfinite(m).all() else "no_signal"
    v = Value(word=w, status=status, S=S, U=U, n_groups=ng, S_pct=_pct(mode, keep, "S", S), U_pct=_pct(mode, keep, "U", U),
              basis=r["basis"] if "basis" in r else None, message=_MSG.get(status, "").format(w=w, q=word), **base)
    if status == "ok":
        v.dist = {c: float(x) for c, x in zip(COLOURS, m)}; v.top = COLOURS[int(np.argmax(m))]
    if detail:
        v.groups = {}
        for g in GROUPS:
            gv = r[[f"g_{g}_{c}" for c in COLOURS]].to_numpy(float)
            v.groups[g] = None if not np.isfinite(gv).all() else {"z": float(r[f"z_{g}"]), "value": dict(zip(COLOURS, map(float, gv)))}
        R = D.method_values(mode).loc[w]; v.methods = {}
        for mth in sorted(keep):
            mv = R[[f"r_{mth}_{c}" for c in COLOURS]].to_numpy(float)
            v.methods[mth] = dict(zip(COLOURS, map(float, mv))) if np.isfinite(mv).all() else None
    return v

def _lookup_human(query, w, changed, mode, keep, dataset):
    from . import human as H
    base = dict(mode=mode, query=str(query), spelling_changed=changed, source="human")
    if w is None: return Value(word=str(query), status="not_in_dictionary", message=_MSG["not_in_dictionary"].format(q=str(query)), **base)
    if not (H.available(mode, "dist") or H.available(mode, "top")):
        raise H.HumanDataMissing(f"No human data for {mode} mode is in the human-data folder. See wordcolor.human_status().")
    h = H.human_values(w, mode, dataset)
    if h["mean"] is None:
        return Value(word=w, status="no_human_data", human=h, message=f"No human distribution data for {w!r}" + (f" in {dataset}" if dataset else "") + ".", **base)
    c = lookup(w, mode, sources=sorted(keep)); h["agreement_with_computed"] = H.agreement(h["mean"], c.dist) if c.dist else None
    h["computed"] = dict(S=c.S, U=c.U, top=c.top)
    return Value(word=w, status="ok", dist=h["mean"], top=h["top_colour"], human=h, **base)

def lookup_many(words, mode="assoc", exclude=None, sources=None):
    """A table, one row per queried word: word, status, the 11 shares, S, U, n_groups (and basis in referent mode)."""
    mode = D._mode(mode); keep = _selection(mode, exclude, sources); T = _combined(mode, keep); rows = []
    for q in words:
        w, changed = resolve(q)
        row = {"query": q, "word": w, "spelling_changed": changed}
        if w is None: row["status"] = "not_in_dictionary"
        elif w not in T.index: row["status"] = "no_referent_value"
        else:
            r = T.loc[w]; m = r[[f"m_{c}" for c in COLOURS]].to_numpy(float)
            row["status"] = "no_value" if r["n_groups"] == 0 else "ok" if np.isfinite(m).all() else "no_signal"
            row.update(dict(zip(COLOURS, m)), S=r["S"], U=r["U"], n_groups=int(r["n_groups"]))
            if "basis" in r: row["basis"] = r["basis"]
        rows.append(row)
    cols = ["query", "word", "spelling_changed", "status"] + COLOURS + ["S", "U", "n_groups"] + (["basis"] if mode == "ref" else [])
    T = pd.DataFrame(rows).reindex(columns=cols); T["n_groups"] = T["n_groups"].astype("Int64"); return T
