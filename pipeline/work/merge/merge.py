"""Merging: from per-study 11-colour distributions to the published value table and its alternatives.
From per-study (or per-study-per-model) 11-colour distributions to the published value table and its alternatives.

Input folder layout:  <in>/<mode>/<group>__<study>[__<model>].parquet, mode = assoc / ref, group = img / txt / llm;
  each file: word + 11 colour columns (q, sum 1). A word that is absent, or has NaN, = "no value" (the method could
  not compute it). A row of all zeros = "computed, no colour signal".
Steps per unit (a study, or one model of an LLM study):
  B   = mean q over the unit's baseline words: the first words of capture_pkg/words.txt (referent: the first that pass
        the referent gate, gate_words.txt) for which the unit has a distribution (a value with colour signal), extended
        in the same order until 1,000 have one; all of the population if fewer (B's bootstrap error is then logged;
        the unit is never dropped)
  r   = max(q − B, 0) per colour;  m0 = mean over the same baseline words of Σ r;  r~ = r / m0
Study r~ = mean of its units' r~ that have a value (LLM: models). Group r~ = mean of its studies' r~ that have a value.
Merged: mean over groups that have a value (each group the same weight), normalised to sum 1 once, at the end.
S = Stouffer combination of per-group Z: each group's Σ r~ standardised against the baseline words where that group
    has a value (zeros included), S = Σ Z / √(groups with a value); per-group z_<grp> columns kept.
U = mean over group pairs of 1 − JSD between group shapes (each group's r~ normalised); only groups with Σ r~ > 0;
    fewer than two such groups → no U. n_groups = groups with a value.
All participating groups without signal (every r~ = 0): m_* empty (NaN), n_groups ≥ 1, S has a value (low), U none —
    "value, no signal" is kept apart from "no value" (n_groups = 0, S none).
Referent mode: the published table holds the gate words only. The other referent words that were computed (reference-set
    words outside the gate, kept for the gate alternatives) go to refall_<variant>.parquet with the same columns.
Variants: main · nobaseline (q averaged in place of r~, no B · m0 → no S / U) · colourZ (r~ = per-colour Z
of q against the baseline words, negatives clipped) · studyweight (studies, not groups, weighted equally) ·
seed<k> (baseline = 1,000 words drawn with seed k from the population, k = 1..20).
Output: values_<variant>_<mode>.parquet in score.py's format (word, n_groups, U, S, m_<c>, g_<grp>_<c>, s_<study>_<c>),
merge_log.json (B, m0, baseline sizes and errors per unit; unit name = file stem, e.g. llm__zhang__qwen)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[1]; V2 = W.parent
C11 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
GROUPS = ["img", "txt", "llm"]; NBASE = 1000
GATE = W / "norms/estimate/gate_words.txt"                                            # the frozen referent gate

def jsd(P, Q):
    P, Q = np.asarray(P, float), np.asarray(Q, float); M = (P + Q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = lambda A: np.where(A > 0, A * np.log2(A / M), 0).sum(-1)
        return (kl(P) + kl(Q)) / 2

def baseline_order(mode, words):
    """population order for the baseline: capture order; referent mode keeps gate words only."""
    order = (V2 / "capture_pkg/words.txt").read_text().split()
    if mode == "ref":
        gate = set(GATE.read_text().split())
        order = [w for w in order if w in gate]
    return [w for w in order if w in words]

def baseline_words(q, order, seed=None):
    """the unit's baseline words: first 1,000 with a value in the order (or a seeded draw of 1,000 with a value)."""
    has = q.notna().all(axis=1) & (q.sum(axis=1) > 0)                                           # all-zero rows have no distribution
    cand = [w for w in order if has.get(w, False)]
    if seed is not None:
        rng = np.random.default_rng(seed); cand = list(rng.permutation(cand))
    return cand[:NBASE]

def unit_residual(q, order, variant, seed=None):
    """r~ for every word of one unit, and its log entry."""
    bw = baseline_words(q, order, seed); Q = q.loc[bw].to_numpy(float)
    if variant == "nobaseline": return q.copy(), dict(n_base=len(bw))
    B = Q.mean(0)
    if variant == "colourZ":
        sd = Q.std(0, ddof=1); sd[sd == 0] = np.nan
        Z = ((q - B) / sd).clip(lower=0).fillna(0).where(q.notna().all(axis=1), np.nan); return Z, dict(n_base=len(bw))
    r = (q - B).clip(lower=0)
    m0 = float((Q - B).clip(min=0).sum(1).mean())
    boot = np.std([Q[np.random.default_rng(i).integers(0, len(Q), len(Q))].mean(0) for i in range(200)], 0)
    return r / m0, dict(n_base=len(bw), B=B.round(5).tolist(), m0=m0, B_boot_se_max=float(boot.max()))

def merge(folder, mode, variant="main", seed=None):
    files = sorted((Path(folder) / mode).glob("*.parquet"))
    units = {}
    for f in files:
        parts = f.stem.split("__"); g, study = parts[0], parts[1]
        assert g in GROUPS, f
        q = pd.read_parquet(f).set_index("word")[C11].astype(float)
        bad = q.notna().all(axis=1) & ((q.sum(axis=1) - 1).abs() > 1e-6) & (q.sum(axis=1) > 0)
        assert not bad.any(), f"{f.name}: rows not summing to 1"
        units.setdefault((g, study), []).append((f.stem, q))
    words = sorted(set().union(*[set(q.index) for qs in units.values() for _, q in qs]))
    order = baseline_order(mode, set(words)); log = {}; study_r, study_q = {}, {}
    for (g, s), qs in units.items():
        rs = []
        for name, q in qs:                                                               # unit name = file stem (model tag, e.g. llm__zhang__qwen)
            q = q.reindex(words); r, lg = unit_residual(q, order, variant, seed); rs.append(r); log[name] = lg
        study_r[(g, s)] = pd.concat(rs).groupby(level=0).mean().reindex(words)          # mean of units with a value
        study_q[(g, s)] = pd.concat([q.reindex(words) for _, q in qs]).groupby(level=0).mean().reindex(words)
    cols = {"word": words}
    for (g, s), r in study_r.items():                                                    # per-study column: its r~ as shares
        tot = r.sum(axis=1, min_count=11); P = r.div(tot.where(tot > 0), axis=0)
        for c in C11: cols[f"s_{s}_{c}"] = P[c].to_numpy()
    G = {}
    for g in GROUPS:
        rs = [r for (gg, s), r in study_r.items() if gg == g]
        if not rs: continue
        if variant == "studyweight": G[g] = pd.concat(rs).groupby(level=0).sum(min_count=1).reindex(words)
        else: G[g] = pd.concat(rs).groupby(level=0).mean().reindex(words)
        for c in C11: cols[f"g_{g}_{c}"] = G[g][c].to_numpy()
    for g in GROUPS:
        if g not in G:
            for c in C11: cols[f"g_{g}_{c}"] = np.full(len(words), np.nan)
    A = np.stack([G[g].to_numpy(float) for g in G])                                    # groups × words × 11
    present = np.isfinite(A).all(2)
    if variant == "studyweight":
        nst = sum(np.isfinite(r.to_numpy(float)).all(1).astype(int) for r in study_r.values())   # studies with a value
        mean = np.nansum(np.where(present[..., None], A, 0), 0) / np.maximum(nst, 1)[:, None]
    else:
        mean = np.nansum(np.where(present[..., None], A, 0), 0) / np.maximum(present.sum(0), 1)[:, None]
    n_groups = present.sum(0); tot = mean.sum(1)
    M = np.where((n_groups > 0)[:, None] & (tot > 0)[:, None], mean / np.where(tot > 0, tot, 1)[:, None], np.nan)
    for j, c in enumerate(C11): cols[f"m_{c}"] = M[:, j]
    cols["n_groups"] = n_groups
    if variant == "nobaseline":
        cols["S"] = np.full(len(words), np.nan); cols["U"] = np.full(len(words), np.nan)
    else:
        # S (Stouffer): each group's total r~ as a Z against the baseline words where that group has a value (all-zero
        # totals included — "no signal" is a value), then Σ Z / √(number of groups with a value): the same scale whether
        # 1, 2 or 3 groups take part, and recomputable for exclude= from the per-group z_<grp> columns.
        Z = np.full(present.shape, np.nan); widx = pd.Index(words); log["_S"] = {}
        for i, g in enumerate(G):
            has = pd.Series(present[i], index=words); cand = [w for w in order if has.get(w, False)]
            if seed is not None: cand = list(np.random.default_rng(seed).permutation(cand))
            bi = widx.get_indexer(cand[:NBASE]); T = A[i].sum(1)
            mu, sd = T[bi].mean(), T[bi].std(ddof=1); Z[i] = np.where(present[i], (T - mu) / sd, np.nan)
            cols[f"z_{g}"] = Z[i]; log["_S"][g] = dict(mean=float(mu), sd=float(sd), n_base=int(len(bi)))
        k = np.isfinite(Z).sum(0)
        cols["S"] = np.where(k > 0, np.nansum(Z, 0) / np.sqrt(np.maximum(k, 1)), np.nan)
        shapes = np.where((A.sum(2) > 0)[..., None], A / np.where(A.sum(2) > 0, A.sum(2), 1)[..., None], np.nan)
        U = []
        for k in range(len(words)):
            ok = [i for i in range(len(G)) if np.isfinite(shapes[i, k]).all()]
            U.append(np.mean([1 - jsd(shapes[a, k], shapes[b, k]) for ii, a in enumerate(ok) for b in ok[ii + 1:]]) if len(ok) >= 2 else np.nan)
        cols["U"] = np.array(U)
    return pd.DataFrame(cols), log

if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) < 2: sys.exit("usage: merge.py <study folder> <out folder> [--variants main,nobaseline,colourZ,studyweight,seeds]")
    inp, out = Path(args[0]), Path(args[1]); out.mkdir(parents=True, exist_ok=True)
    vs = args[args.index("--variants") + 1].split(",") if "--variants" in args else ["main"]
    if "--gate" in args: GATE = Path(args[args.index("--gate") + 1])                      # another gate file (tests, alternatives)
    LOG = {}
    for mode in ["assoc", "ref"]:
        if not (inp / mode).exists(): continue
        for v in vs:
            runs = [(f"seed{k}", k) for k in range(1, 21)] if v == "seeds" else [(v, None)]
            for name, seed in runs:
                df, lg = merge(inp, mode, "main" if name.startswith("seed") else name, seed)
                if mode == "ref":                                                            # published = gate words only
                    gate = set(GATE.read_text().split()); keep = df.word.isin(gate).to_numpy()
                    if name == "main": df.to_parquet(out / "refall_main.parquet")          # every computed referent word
                    lg["n_outside_gate"] = int((~keep).sum()); df = df[keep]
                df.to_parquet(out / f"values_{name}_{mode}.parquet"); LOG[f"{name}_{mode}"] = lg
    (out / "merge_log.json").write_text(json.dumps(LOG, indent=1, default=float)); print(f"wrote {out}")
