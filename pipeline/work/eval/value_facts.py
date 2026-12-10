"""Facts about the released value tables that need no human data: how large each method's or model's r~ gets, how much
of a word's value one unit or one group gives, and how close the first two colours of the dictionary value are.

Inputs: the per-method distributions (studies/<mode>/<group>__<method>[__<model>].parquet) and the released tables
(values_main_<mode>.parquet, values_seed<k>_<mode>.parquet). No human data are read.
Before anything is counted, the released main table of each mode is rebuilt from the per-method distributions with
merge.py's merge(); the script stops unless the rebuilt dictionary value, S, U and group values equal the released ones,
and unless the per-unit r~ computed here add up to the released group values.

Definitions (per word w; a "unit" is one method, or one model of an LLM method):
  r~_u(w)   the unit's 11 values after baseline subtraction and division by m0 (merge.py unit_residual)
  t_u(w)    = sum over colours of r~_u(w)
  k_s(w)    = number of units of method s with a value for w;  k_g(w) = number of methods of group g with a value for w
  c_u(w)    = t_u(w) / k_s(w) / k_g(w)      (the unit's part of its group value's sum; 0 if the unit has no value)
  G_g(w)    = sum of c_u(w) over the units of group g  (= the sum of the released group value g_<group>_*)
  share_u(w) = c_u(w) / sum_g G_g(w)       (the unit's share of the dictionary value before normalisation;
                                            the shares of all units of a word sum to 1)
  alpha_g(w) = G_g(w) / sum_h G_h(w)       (the group's share)
  gap(w)    = first − second largest colour share of the dictionary value

Reported for each mode:
  1. per unit: largest t_u over all words, number of words with t_u > 10; the unit with the largest t_u and the largest
     t_u among all other units;
  2. per group: largest Z and its 99th percentile (z_<group> of the released table);
  3. among the 20 and 100 words with the highest S: words in which one unit's share is >= 0.4; over all words: words in
     which one unit's share is >= 0.5 (counts only, and which unit gives most of them);
  4. group shares alpha_g: mean and median, and the proportion of words in which the largest group share is > 0.67 and > 0.8;
  5. gap: number and proportion of words with gap < 0.02 and < 0.01; and, by gap bin, the proportion of words whose
     first colour in at least one of the released seed tables (values_seed<k>_<mode>) differs from the main table.
Only counts and summaries are written; no word is listed.

Output (--out, default score_report_355/value_facts/): report.md, report_numbers.json (script hash, input hashes by
file name, environment; no local paths).
Run: python3 value_facts.py [--studies <folder>] [--values <folder>] [--out <folder>]"""
import json, sys, hashlib, platform
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; W = HERE.parent
sys.path.insert(0, str(W / "merge"))
import merge as MG

C11 = MG.C11; GROUPS = MG.GROUPS; MODES = ("assoc", "ref")
GAP_BINS = [0.0, 0.01, 0.02, 0.05, np.inf]
def h16(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]
def mcols(prefix): return [f"{prefix}{c}" for c in C11]

def rebuild_check(studies, mode, V):
    """merge.py's merge() on the per-method files must give the released table (dictionary value, S, U, group values)."""
    df, _ = MG.merge(studies, mode, "main"); df = df.set_index("word").reindex(V.index)
    bad = []
    for cols in [mcols("m_"), ["S"], ["U"]] + [mcols(f"g_{g}_") for g in GROUPS]:
        a, b = df[cols].to_numpy(float), V[cols].to_numpy(float)
        same = (np.isnan(a) == np.isnan(b)).all() and np.allclose(np.nan_to_num(a), np.nan_to_num(b), rtol=0, atol=1e-12)
        if not same: bad.append(cols[0].rsplit("_", 1)[0] if len(cols) > 1 else cols[0])
    if bad: sys.exit(f"{mode}: rebuilt table differs from the released table in {bad}")

def unit_parts(studies, mode, V):
    """t_u and c_u for every unit on the released table's words; checks that the c_u add up to the group values."""
    files = sorted((Path(studies) / mode).glob("*.parquet"))
    qs = {f.stem: pd.read_parquet(f).set_index("word")[C11].astype(float) for f in files}
    words = sorted(set().union(*[set(q.index) for q in qs.values()]))            # same word set as merge()
    order = MG.baseline_order(mode, set(words))
    T = {}
    for name, q in qs.items():
        r, _ = MG.unit_residual(q.reindex(words), order, "main"); T[name] = r.reindex(V.index).sum(axis=1, min_count=11).to_numpy(float)
    meth = {}
    for name in T: g, s = name.split("__")[:2]; meth.setdefault((g, s), []).append(name)
    has = {n: np.isfinite(t) for n, t in T.items()}
    k_s = {gs: sum(has[n].astype(int) for n in ns) for gs, ns in meth.items()}
    k_g = {g: sum((k_s[gs] > 0).astype(int) for gs in meth if gs[0] == g) for g in GROUPS}
    c = {}
    for (g, s), ns in meth.items():
        for n in ns: c[n] = np.where(has[n], np.nan_to_num(T[n]) / np.maximum(k_s[(g, s)], 1) / np.maximum(k_g[g], 1), 0.0)
    G = {g: sum(c[n] for n in c if n.startswith(g + "__")) for g in GROUPS}
    for g in GROUPS:
        rel = V[mcols(f"g_{g}_")].to_numpy(float).sum(1); ok = np.isfinite(rel)
        if not np.allclose(G[g][ok], rel[ok], rtol=0, atol=1e-9) or (G[g][~ok] != 0).any():
            sys.exit(f"{mode}: unit parts do not add up to the released {g} group value")
    return T, c, G

def facts(studies, values, mode):
    V = pd.read_parquet(Path(values) / f"values_main_{mode}.parquet").set_index("word")
    rebuild_check(studies, mode, V)
    T, c, G = unit_parts(studies, mode, V)
    tot = sum(G.values()); ok = tot > 0
    out = {"words": int(len(V)), "words_with_distribution": int(ok.sum())}
    # 1. unit sums
    mx = {n: float(np.nanmax(t)) for n, t in T.items()}
    top = max(mx, key=mx.get)
    out["units"] = [dict(unit=n, max_sum=round(mx[n], 3), words_over_10=int(np.nansum(T[n] > 10))) for n in sorted(T)]
    out["largest_unit"] = dict(unit=top, max_sum=mx[top], largest_among_other_units=max(v for n, v in mx.items() if n != top),
                               words_over_10_other_units=int(sum(np.nansum(T[n] > 10) for n in T if n != top)))
    # 2. group Z
    out["group_Z"] = {g: dict(max=float(np.nanmax(V[f"z_{g}"])), p99=float(np.nanpercentile(V[f"z_{g}"], 99))) for g in GROUPS if f"z_{g}" in V}
    # 3. unit shares
    names = sorted(c); Sh = np.stack([c[n] for n in names]) / np.where(ok, tot, np.nan)
    best = np.nanmax(Sh, 0); arg = np.nanargmax(np.where(np.isfinite(Sh), Sh, -1), 0)
    Sv = V["S"].to_numpy(float); order = np.argsort(-np.where(np.isfinite(Sv), Sv, -np.inf), kind="stable")
    out["top_S"] = {}
    for n in (20, 100):
        idx = order[:n]; sel = idx[best[idx] >= 0.4]
        out["top_S"][str(n)] = dict(one_unit_share_at_least_0_4=int(len(sel)),
                                    by_unit={u: int((arg[sel] == names.index(u)).sum()) for u in names if (arg[sel] == names.index(u)).any()})
    sel = np.flatnonzero(ok & (best >= 0.5))
    out["one_unit_share_at_least_0_5"] = dict(words=int(len(sel)), by_unit={u: int((arg[sel] == names.index(u)).sum()) for u in names if (arg[sel] == names.index(u)).any()})
    # 4. group shares
    A = np.stack([G[g] for g in GROUPS]) / np.where(ok, tot, np.nan); A = A[:, ok]; amax = A.max(0)
    out["group_share"] = {g: dict(mean=float(A[i].mean()), median=float(np.median(A[i]))) for i, g in enumerate(GROUPS)}
    out["largest_group_share"] = dict(over_0_67=float(np.mean(amax > 0.67)), over_0_8=float(np.mean(amax > 0.8)), median=float(np.median(amax)))
    # 5. gap and seed tables
    M = V[mcols("m_")].to_numpy(float); okm = np.isfinite(M).all(1); s = np.sort(M[okm], 1); gap = s[:, -1] - s[:, -2]
    out["gap"] = {f"under_{t}": dict(words=int((gap < t).sum()), proportion=float(np.mean(gap < t))) for t in (0.02, 0.01)}
    first = M[okm].argmax(1); changed = np.zeros(okm.sum(), bool); seeds = sorted(Path(values).glob(f"values_seed*_{mode}.parquet"))
    for f in seeds:
        X = pd.read_parquet(f).set_index("word").reindex(V.index)[mcols("m_")].to_numpy(float)[okm]
        if not np.isfinite(X).all(): sys.exit(f"{f.name}: words with a distribution in the main table have none here")
        changed |= X.argmax(1) != first
    out["seed_tables"] = len(seeds)
    out["first_colour_changes_by_gap"] = []
    for lo, hi in zip(GAP_BINS[:-1], GAP_BINS[1:]):
        b = (gap >= lo) & (gap < hi)
        out["first_colour_changes_by_gap"].append(dict(gap=f"[{lo}, {hi})", words=int(b.sum()), changes_in_some_seed_table=int(changed[b].sum()),
                                                       proportion=(float(changed[b].mean()) if b.any() else None)))
    out["first_colour_changes_all"] = dict(words=int(changed.sum()), proportion=float(changed.mean()))
    return out

def units_txt(d): return ", ".join(f"{u} {n}" for u, n in d.items()) or "none"

def run(studies, values, out):
    res = {m: facts(studies, values, m) for m in MODES if (Path(studies) / m).exists()}
    inputs = {}
    for m in res:
        for f in sorted((Path(studies) / m).glob("*.parquet")): inputs[f"studies/{m}/{f.name}"] = h16(f)
        for f in sorted(Path(values).glob(f"values_*_{m}.parquet")):
            if f.stem.startswith(("values_main_", "values_seed")): inputs[f.name] = h16(f)
    for f in (MG.V2 / "capture_pkg/words.txt", MG.GATE):                                 # baseline order (merge.baseline_order)
        if Path(f).exists(): inputs[Path(f).name] = h16(f)
    code = h16(__file__); mg = h16(Path(MG.__file__))
    env = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__)
    meta = dict(script=f"value_facts.py {code}", merge_py=mg, environment=env, input_hashes=inputs,
                rebuild_check="released main tables equal merge() on the per-method files; unit parts add up to the group values")
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out / "report_numbers.json").write_text(json.dumps({"meta": meta, **res}, indent=1, default=float))
    L = [f"# Value facts (value_facts.py {code}, merge.py {mg})", "", meta["rebuild_check"] + ".", "",
         "Environment: " + ", ".join(f"{k} {v}" for k, v in env.items()), "", "Input hashes: in report_numbers.json (meta.input_hashes).", ""]
    for m, r in res.items():
        L += [f"## {m}", "", f"Words: {r['words']} (with a distribution: {r['words_with_distribution']})", "",
              "### 1. Sum of r~ per unit (largest over all words; words with a sum > 10)", "", "| unit | largest sum | words > 10 |", "|---|---|---|"]
        L += [f"| {u['unit']} | {u['max_sum']:.2f} | {u['words_over_10']} |" for u in r["units"]]
        lu = r["largest_unit"]
        L += ["", f"Largest: {lu['unit']} {lu['max_sum']:.2f}; largest among the other units {lu['largest_among_other_units']:.2f}; words > 10 in the other units {lu['words_over_10_other_units']}.", "",
              "### 2. Group Z", ""] + [f"- {g}: largest {z['max']:.2f}, 99th percentile {z['p99']:.2f}" for g, z in r["group_Z"].items()]
        L += ["", "### 3. One unit's share of the dictionary value", ""]
        for n, t in r["top_S"].items(): L.append(f"- Top {n} words by S: {t['one_unit_share_at_least_0_4']} with one unit's share >= 0.4 (by unit: {units_txt(t['by_unit'])})")
        o = r["one_unit_share_at_least_0_5"]; L += [f"- All words: {o['words']} with one unit's share >= 0.5 (by unit: {units_txt(o['by_unit'])})", "", "### 4. Group shares", ""]
        L += [f"- {g}: mean {v['mean']:.3f}, median {v['median']:.3f}" for g, v in r["group_share"].items()]
        lg = r["largest_group_share"]
        L += [f"- Largest group share per word: median {lg['median']:.3f}; > 0.67 in {100*lg['over_0_67']:.1f}% of words; > 0.8 in {100*lg['over_0_8']:.1f}%", "",
              "### 5. Gap between the first and second colour", ""]
        L += [f"- gap {k.replace('under_', '< ')}: {v['words']} words ({100*v['proportion']:.1f}%)" for k, v in r["gap"].items()]
        L += ["", f"First colour differs from the main table in at least one of {r['seed_tables']} seed tables, by gap:", "", "| gap | words | changed | proportion |", "|---|---|---|---|"]
        pct = lambda x: "" if x is None else f"{100 * x:.1f}%"
        L += [f"| {b['gap']} | {b['words']} | {b['changes_in_some_seed_table']} | {pct(b['proportion'])} |" for b in r["first_colour_changes_by_gap"]]
        a = r["first_colour_changes_all"]; L += [f"| all | | {a['words']} | {100*a['proportion']:.1f}% |", ""]
    (out / "report.md").write_text("\n".join(L))
    return out

def main():
    a = sys.argv[1:]
    get = lambda k, d: Path(a[a.index(k) + 1]) if k in a else d
    out = run(get("--studies", W / "studies"), get("--values", W / "merged_main"), get("--out", W / "score_report_355/value_facts"))
    print(f"wrote {out.name}")

if __name__ == "__main__": main()
