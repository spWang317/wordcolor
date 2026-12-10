"""Cross-mode scoring: the association value and the referent value of the same words, scored against the same human data.

Each human data set is scored in score.py with the value of its own mode only (B1). Here every data set that score.py
scores for agreement (distribution sets and top-colour sets; Binder, a strength rating only, has no colours to score)
is also scored with the value of the other mode, on the words that have a distribution in BOTH published tables:
the association table (all dictionary words) and the referent table (the words that pass the referent gate). On those
words the two values are scored side by side with score.py's measures (JSD, top-colour match with its tie rule) and
the paired difference d = referent value − association value is given with its 95% interval from score.py's
word-level paired bootstrap. For JSD lower is closer, so d < 0 means the referent value is closer; for top-colour
match higher is closer, so d > 0 means the referent value agrees more.

The scored rows, halves and word linking are those of score.py B1: distribution sets go through ref_rows and are
scored on the rows whose word is in the table of the set's mode; top-colour sets use their rows as score.py does.
Within those rows, only words with a distribution in both tables are compared here.

Semantic Stroop (as in score.py D3): the predictor is the value's proportion for the word's congruent colour, the outcome the
mean of the two experiments' effects, Spearman correlation, as in score.py D3; computed for the association value and
the referent value on the Stroop words that have both, with the difference of the two correlations (referent −
association) and its interval from the same resamples. Keha's own strength rating and top-colour share on the same words
are given as references, as in score.py D3.

Check (stops on failure): (1) the input files must be the ones the score.py report was made from: every input hash
listed in the report.md next to the report's numbers must equal the hash of the same file here, and the two value
tables, every ref_* file and stroop.parquet must be among them; (2) for every data set, the value of its own mode is
first scored on all words score.py scores, and its word count, mean JSD and mean top-colour match must equal the merged
row of the score.py report at the third decimal; the Stroop correlation of the association value on all Stroop words
must equal the D3 row (n and rho). The report is recorded by file name and hash, not by path.

Resampling: each data set (and the Stroop part) gets its own generator, numpy default_rng([SEED, crc32(name)]), so a
row does not depend on which other sets are present. SEED = 20261210. Bootstrap 2,000 resamples (--boot).
Only aggregates are written; no per-word reference values.

Output (--out, default score_report_355/cross_mode/): report.md and report_numbers.json (script hash, input hashes,
seed, boot, environment).
Run: python3 cross_mode.py <score input folder> [--out <folder>] [--check <report_numbers.json> | --check none] [--boot 2000]"""
import json, sys, hashlib, platform, zlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent; W = HERE.parent
sys.path.insert(0, str(HERE))
import score as S

C11 = S.C11
SEED = 20261210
MODES = ("assoc", "ref")

def rng_for(name):
    return np.random.default_rng([SEED, zlib.crc32(name.encode())])

def tables(D):
    """published dictionary values of both modes as 11-colour frames (NaN rows = no distribution)."""
    return {m: D["values"]["main"][m][S.mcols("m_")].set_axis(C11, axis=1) for m in MODES}

def both_words(T):
    """words with a distribution in both published tables."""
    ok = {m: set(T[m].index[T[m].notna().all(axis=1).to_numpy()]) for m in MODES}
    return ok["assoc"] & ok["ref"]

def scored_rows(D, name, kind):
    """(mode, words, human top sets, human distributions or None) on the rows score.py B1 scores for the set."""
    if kind == "dist":
        R = S.ref_rows(D["dist"][name]); mode = R["mode"].iloc[0]; V = D["values"]["main"][mode]
        R = R[R.word.isin(V.index)]; H = R.set_index("word")[C11]
        return mode, H.index, S.topset(H.to_numpy()), H.to_numpy(float)
    R = D["top"][name]; mode = R["mode"].iloc[0]; V = D["values"]["main"][mode]
    R = R[R.word.isin(V.index)]
    return mode, pd.Index(R.word), [set(C11.index(c) for c in t.split("|")) for t in R.top], None

def score_value(P, words, hs, H):
    """per-word JSD (or None) and top-colour match of distributions P on the given words (all must have values)."""
    X = P.reindex(words).to_numpy(float)
    return (S.jsd(X, H) if H is not None else None), S.top_match(X, hs)

def per_set(D, T, both, name, kind, B):
    mode, words, hs, H = scored_rows(D, name, kind)
    own = T[mode]; okown = own.reindex(words).notna().all(axis=1).to_numpy()
    own_j, own_t = score_value(own, words[okown], [hs[i] for i in np.flatnonzero(okown)], H[okown] if H is not None else None)
    own_full = dict(n=int(okown.sum()), jsd=(float(own_j.mean()) if own_j is not None else None), top=float(own_t.mean()))
    sel = np.array([w in both for w in words], bool)
    row = dict(ref=name, mode=mode, kind=kind, n_scored=own_full["n"], n_both=int(sel.sum()))
    if sel.sum() == 0: return row, own_full
    w = words[sel]; hh = [hs[i] for i in np.flatnonzero(sel)]; Hs = H[sel] if H is not None else None
    ja, ta = score_value(T["assoc"], w, hh, Hs); jr, tr = score_value(T["ref"], w, hh, Hs)
    S.RNG = rng_for(name)
    if Hs is not None:
        d = S.boot_paired(jr, ja, B)
        row.update(jsd_assoc=float(ja.mean()), jsd_ref=float(jr.mean()), d_jsd=d[0], d_jsd_lo=d[1], d_jsd_hi=d[2])
    d = S.boot_paired(tr, ta, B)
    row.update(top_assoc=float(ta.mean()), top_ref=float(tr.mean()), d_top=d[0], d_top_lo=d[1], d_top_hi=d[2])
    return row, own_full

def stroop(D, T, both, B):
    St = D["stroop"]
    if St is None: return [], None
    X = St.set_index("word").copy(); X["effect_mean"] = X[["effect_exp2", "effect_exp3"]].mean(axis=1)
    def share(Tm, words):
        return np.array([Tm.loc[w, c] for w, c in zip(words, X.loc[words, "congruent_colour"])], float)
    rho = lambda a, b: spearmanr(a, b)[0]
    # association value on every Stroop word with an association distribution (= score.py D3 'ours')
    wa = [w for w in X.index if w in T["assoc"].index and T["assoc"].loc[w].notna().all()]
    wa = [w for w in wa if np.isfinite(X.loc[w, "effect_mean"])]
    full = dict(n=len(wa), rho=float(rho(share(T["assoc"], wa), X.loc[wa, "effect_mean"])))
    wb = [w for w in wa if w in both]
    S.RNG = rng_for("stroop"); y = X.loc[wb, "effect_mean"].to_numpy(float)
    a, r = share(T["assoc"], wb), share(T["ref"], wb)
    rows = []
    for lab, p in [("association value", a), ("referent value", r),
                   ("Keha strength rating (reference)", X.loc[wb, "human_strength"].to_numpy(float)),
                   ("Keha top-colour share (reference)", X.loc[wb, "human_top_share"].to_numpy(float))]:
        ok = np.isfinite(p)
        est, lo, hi = S.boot_stat2(rho, p[ok], y[ok], B=B)
        rows.append(dict(predictor=lab, n=int(ok.sum()), rho=est, lo=lo, hi=hi))
    est, lo, hi = S.boot_stat2(lambda u, v, t: rho(u, t) - rho(v, t), r, a, y, B=B)
    rows.append(dict(predictor="referent − association (difference of the two correlations)", n=len(wb), rho=est, lo=lo, hi=hi))
    return rows, full

def check_inputs(report_json, hashes):
    """the report.md beside the report's numbers lists the input hashes score.py read; they must match these inputs."""
    md = Path(report_json).with_name("report.md")
    if not md.exists(): sys.exit(f"input check failed — no report.md beside {Path(report_json).name}")
    line = next((l for l in md.read_text().splitlines() if l.startswith("Input hashes: ")), None)
    if line is None: sys.exit("input check failed — report.md has no input hash line")
    rep = dict(x.strip().rsplit(" ", 1) for x in line[len("Input hashes: "):].split(", "))
    need = [k for k in hashes if k.startswith(("values_main_", "ref_")) or k == "stroop.parquet"]
    bad = [k for k in need if k not in rep] + [k for k in rep if k in hashes and rep[k] != hashes[k]]
    if bad: sys.exit("input check failed — " + ", ".join(sorted(set(bad))))
    return len(rep)

def check_against(report_json, own, stroop_full, tol=3):
    J = json.loads(Path(report_json).read_text())
    k1 = [h for h in J if h.startswith("B1")]; k3 = [h for h in J if h.startswith("D3")]
    if not k1 or not k3: sys.exit(f"{report_json}: no B1 or D3 part")
    merged = {r["ref"]: r for r in J[k1[0]] if r.get("value") == "merged"}; bad = []
    for name, o in own.items():
        m = merged.get(name)
        if m is None: bad.append(f"{name}: no merged row"); continue
        if int(m["n"]) != o["n"]: bad.append(f"{name}: n {o['n']} vs {m['n']}")
        if round(o["top"], tol) != round(float(m["top"]), tol): bad.append(f"{name}: top")
        if o["jsd"] is not None and round(o["jsd"], tol) != round(float(m["jsd"]), tol): bad.append(f"{name}: jsd")
    if set(merged) - set(own): bad.append(f"report has sets not scored here: {sorted(set(merged) - set(own))}")
    if stroop_full is not None:
        d3 = [r for r in J[k3[0]] if r.get("predictor") == "ours" and r.get("outcome") == "effect_mean"]
        if not d3: bad.append("no D3 'ours' row")
        elif int(d3[0]["n"]) != stroop_full["n"] or round(float(d3[0]["rho"]), tol) != round(stroop_full["rho"], tol):
            bad.append(f"stroop: n {stroop_full['n']} rho {stroop_full['rho']:.4f} vs {d3[0]['n']} {float(d3[0]['rho']):.4f}")
    if bad: sys.exit("own-mode check failed — " + "; ".join(bad))
    return len(own)

def run(inp, out, check, B):
    D = S.load(inp)
    S.SCORE_HALF = "pilot" if D["input_log"].get("mode") == "pilot" else "test"      # same halves as score.py
    if check: check_inputs(check, D["hash"])
    T = tables(D); both = both_words(T)
    rows, own = [], {}; prev_rng = S.RNG                                            # restored below: no side effect on score.py
    try:
        for kind, names in (("dist", D["dist"]), ("top", D["top"])):
            for name in names:
                r, o = per_set(D, T, both, name, kind, B); rows.append(r); own[name] = o
        srows, sfull = stroop(D, T, both, B)
    finally:
        S.RNG = prev_rng
    n_checked = check_against(check, own, sfull) if check else 0
    check_id = f"{Path(check).name} sha256 {hashlib.sha256(Path(check).read_bytes()).hexdigest()[:16]}" if check else None
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    score_hash = hashlib.sha256((HERE / "score.py").read_bytes()).hexdigest()[:16]
    env = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
               scipy=__import__("scipy").__version__, sklearn=__import__("sklearn").__version__)
    meta = dict(script=f"cross_mode.py {code_hash}", score_py=score_hash, seed=SEED, seed_rule="default_rng([SEED, crc32(name)]) per data set; name 'stroop' for the Stroop part",
                boot=B, words_with_both=len(both), checked_against=check_id, sets_checked=n_checked,
                environment=env, input_hashes=D["hash"])
    parts = [("Per data set: association value vs referent value on the words with both (d = referent − association, paired, word-level bootstrap; JSD lower = closer, top higher = closer)", pd.DataFrame(rows)),
             ("Semantic Stroop on the Stroop words with both values: Spearman with the mean effect (last row: difference of the two correlations, same resamples)", pd.DataFrame(srows))]
    txt = [f"# Cross-mode scoring (cross_mode.py {code_hash}, score.py {score_hash}, boot {B}, seed {SEED})", "",
           f"Words with a distribution in both published tables: {len(both)}. Each data set: n_scored = words score.py scores with the set's own mode; n_both = of these, words with both values.", "",
           (f"Inputs and own-mode scores checked against the score.py report ({check_id}; B1 merged rows, D3): {n_checked} data sets and the Stroop row" if check else "Own-mode scores not checked against a report."), "",
           "Environment: " + ", ".join(f"{k} {v}" for k, v in env.items()), "",
           "Input hashes: in report_numbers.json (meta.input_hashes).", ""]
    for h, df in parts: txt += [f"## {h}", "", S.md(df)]
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(txt))
    (out / "report_numbers.json").write_text(json.dumps({"meta": meta, **{h: df.to_dict("records") for h, df in parts}}, default=float, indent=1))
    return out

def main():
    a = sys.argv[1:]
    if not a: sys.exit(__doc__.splitlines()[-1])
    inp = Path(a[0])
    out = Path(a[a.index("--out") + 1]) if "--out" in a else W / "score_report_355/cross_mode"
    check = (None if a[a.index("--check") + 1] == "none" else Path(a[a.index("--check") + 1])) if "--check" in a else W / "score_report_355/report_numbers.json"
    B = int(a[a.index("--boot") + 1]) if "--boot" in a else 2000
    if out.resolve() == inp.resolve(): sys.exit("output folder must differ from the input folder")
    print(f"wrote {run(inp, out, check, B)}")

if __name__ == "__main__": main()
