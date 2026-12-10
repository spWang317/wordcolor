"""Word-independent baseline for the agreement scores: how far a value that carries no word information gets.

The word-independent distribution of a mode is the mean of the published dictionary values (m_<c>) over every word of
that mode's table (association: all dictionary words; referent: the words that pass the referent gate), renormalised
to sum 1. Every scored word receives this same distribution. It is built from the dictionary alone; no reference data
enter it. For data sets that give only a top colour, it is scored with the same top-colour rule as the dictionary
value, i.e. by its own (constant) top colour.

The scored words, the treatment of halves and of the referent gate are those of score.py (B1); inputs built in pilot
mode (input_log mode = pilot) are scored on their pilot rows only, as in score.py, and the scores are not hidden. The measures (JSD, top-colour
match with its tie rule) and the word-level paired bootstrap are imported from score.py; this script fixes its own seed.

Output (--out, default score_report_355/floor/): report.md and report_numbers.json with
  1. distribution data sets: JSD of the dictionary value and of the word-independent distribution, paired difference
     (word-independent − dictionary) with its 95% interval, number of words;
  2. every data set scored on the top colour: top-colour match of both and the paired difference;
  3. the same comparisons within the concreteness and frequency (Zipf) tertiles used for the word-type bins of score.py;
  4. mean entropy (bits) of the reference distribution and of the dictionary value over the scored words.
Only aggregates are written; no per-word reference values.

Before writing, the dictionary's own JSD and top-colour match (and word counts) are compared with the merged rows of the
score.py report (--check); the script stops if any differs at the third decimal.

Run: python3 floor_check.py <score input folder> [--out <folder>] [--check <report_numbers.json> | --check none] [--boot 2000]"""
import json, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; W = HERE.parent
sys.path.insert(0, str(HERE))
import score as S

C11 = S.C11
SEED = 20261210

def floor_distribution(V):
    """mean of the published dictionary values over the table's words, renormalised to sum 1."""
    M = V[S.mcols("m_")].dropna()
    f = M.mean(axis=0).to_numpy(float)
    return f / f.sum(), len(M)

def entropy(P):
    P = np.asarray(P, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(P > 0, P * np.log2(P), 0).sum(1)

def paired(a, b, B):
    """mean(a − b) with its 95% interval from a word-level bootstrap (same resamples for both)."""
    return S.boot_paired(a, b, B)

def scored_sets(D):
    """per data set: per-word scores of the dictionary value and of the word-independent distribution, on the words
    score.py B1 scores (reference rows in the dictionary table of the set's mode, dictionary value present)."""
    floors, out = {}, {}
    for mode, V in D["values"]["main"].items():
        floors[mode] = floor_distribution(V)
    for name, R in D["dist"].items():
        R = S.ref_rows(R); mode = R["mode"].iloc[0]; V = D["values"]["main"][mode]
        R = R[R.word.isin(V.index)]
        H = R.set_index("word")[C11]; hs = S.topset(H.to_numpy())
        base = V[S.mcols("m_")].set_axis(C11, axis=1).reindex(H.index)
        ok = base.notna().all(axis=1).to_numpy()
        Hk, Pk = H[ok].to_numpy(float), base[ok].to_numpy(float); hk = [hs[i] for i in np.flatnonzero(ok)]
        F = np.repeat(floors[mode][0][None], ok.sum(), 0)
        out[name] = dict(mode=mode, kind="dist", words=H.index[ok],
                         jsd=S.jsd(Pk, Hk), jsd_floor=S.jsd(F, Hk), top=S.top_match(Pk, hk), top_floor=S.top_match(F, hk),
                         ent_ref=entropy(Hk), ent_dict=entropy(Pk))
    for name, R in D["top"].items():
        mode = R["mode"].iloc[0]; V = D["values"]["main"][mode]
        R = R[R.word.isin(V.index)]; hs = [set(C11.index(c) for c in t.split("|")) for t in R.top]
        base = V[S.mcols("m_")].reindex(R.word); ok = base.notna().all(axis=1).to_numpy()
        Pk = base[ok].to_numpy(float); hk = [hs[i] for i in np.flatnonzero(ok)]
        F = np.repeat(floors[mode][0][None], ok.sum(), 0)
        out[name] = dict(mode=mode, kind="top", words=pd.Index(R.word[ok]),
                         top=S.top_match(Pk, hk), top_floor=S.top_match(F, hk), ent_ref=None, ent_dict=entropy(Pk))
    return floors, out

def summary_rows(name, s, idx, B, extra):
    """rows for one data set (idx = positions of the words to use)."""
    r = dict(ref=name, mode=s["mode"], **extra, n=int(len(idx)))
    if len(idx) == 0: return r
    if s["kind"] == "dist":
        d = paired(s["jsd_floor"][idx], s["jsd"][idx], B)
        r.update(jsd_dict=float(s["jsd"][idx].mean()), jsd_floor=float(s["jsd_floor"][idx].mean()),
                 d_jsd=d[0], d_jsd_lo=d[1], d_jsd_hi=d[2])
    d = paired(s["top_floor"][idx], s["top"][idx], B)
    r.update(top_dict=float(s["top"][idx].mean()), top_floor=float(s["top_floor"][idx].mean()), d_top=d[0], d_top_lo=d[1], d_top_hi=d[2])
    return r

def check_against(report_json, sets, tol_digits=3):
    """the dictionary's own scores must equal the merged rows of the score.py report at the third decimal."""
    J = json.loads(Path(report_json).read_text())
    key = [h for h in J if h.startswith("B1")]
    if not key: sys.exit(f"{report_json}: no B1 part")
    merged = {r["ref"]: r for r in J[key[0]] if r.get("value") == "merged"}
    bad = []
    for name, s in sets.items():
        m = merged.get(name)
        if m is None: bad.append(f"{name}: no merged row"); continue
        if int(m["n"]) != len(s["words"]): bad.append(f"{name}: n {len(s['words'])} vs {m['n']}")
        if round(float(s["top"].mean()), tol_digits) != round(float(m["top"]), tol_digits): bad.append(f"{name}: top")
        if s["kind"] == "dist" and round(float(s["jsd"].mean()), tol_digits) != round(float(m["jsd"]), tol_digits): bad.append(f"{name}: jsd")
    extra = set(merged) - set(sets)
    if extra: bad.append(f"report has sets not scored here: {sorted(extra)}")
    if bad: sys.exit("merged check failed — " + "; ".join(bad))
    return len(sets)

def run(inp, out, check, B):
    D = S.load(inp)
    S.SCORE_HALF = "pilot" if D["input_log"].get("mode") == "pilot" else "test"   # same halves as score.py
    S.RNG = np.random.default_rng(SEED)                                          # this script's own resampling stream
    floors, sets = scored_sets(D)
    n_checked = check_against(check, sets) if check else 0
    rows, bin_rows, ent_rows = [], [], []
    for name, s in sets.items():
        rows.append(summary_rows(name, s, np.arange(len(s["words"])), B, {}))
        ent_rows.append(dict(ref=name, mode=s["mode"], n=len(s["words"]),
                             entropy_reference=(float(s["ent_ref"].mean()) if s["ent_ref"] is not None else np.nan),
                             entropy_dictionary=float(s["ent_dict"].mean())))
    if D["norms"] is not None:                                                   # tertiles over the whole dictionary, as score.py
        N = D["norms"].set_index("word"); BN = S.bins(N)
        for name, s in sets.items():
            w = s["words"]; has = N.reindex(w)[["concreteness", "zipf"]].notna().all(axis=1).to_numpy()
            Xb = BN.reindex(w)
            for col in ["conc_bin", "zipf_bin"]:
                for k in ["low", "mid", "high"]:
                    idx = np.flatnonzero(has & (Xb[col].astype(str).to_numpy() == k))
                    if len(idx): bin_rows.append(summary_rows(name, s, idx, B, dict(by=col, bin=k)))
    head = pd.DataFrame([dict(mode=m, words_in_table=n, **{c: round(float(v), 4) for c, v in zip(C11, f)}) for m, (f, n) in floors.items()])
    parts = [("Word-independent distribution per mode (mean of the published dictionary values, sum 1)", head),
             ("Agreement: dictionary value vs word-independent distribution (d = word-independent − dictionary, paired, word-level bootstrap)", pd.DataFrame(rows)),
             ("By concreteness and frequency tertiles (same bins as score.py B2)", pd.DataFrame(bin_rows)),
             ("Mean entropy (bits) over the scored words; maximum for 11 colours = log2 11 = 3.459", pd.DataFrame(ent_rows))]
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    txt = [f"# Word-independent baseline (floor_check.py {code_hash}, boot {B}, seed {SEED})", "",
           "The word-independent distribution of a mode is the mean of the published dictionary values over every word of "
           "that mode's table, renormalised to sum 1, given to every scored word. Top-colour data sets score its constant "
           "top colour with the dictionary's top-colour rule. JSD: lower = closer; top-colour match: higher = closer.", "",
           f"Dictionary scores checked against the score.py report: {n_checked} data sets" if check else "Dictionary scores not checked against a report.", "",
           "Input hashes: " + ", ".join(f"{k} {v}" for k, v in D["hash"].items()), ""]
    for h, df in parts: txt += [f"## {h}", "", S.md(df)]
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(txt))
    (out / "report_numbers.json").write_text(json.dumps({h: df.to_dict("records") for h, df in parts}, default=float, indent=1))
    return out

def main():
    a = sys.argv[1:]
    if not a: sys.exit(__doc__.splitlines()[-1])
    inp = Path(a[0])
    out = Path(a[a.index("--out") + 1]) if "--out" in a else W / "score_report_355/floor"
    check = (None if a[a.index("--check") + 1] == "none" else Path(a[a.index("--check") + 1])) if "--check" in a else W / "score_report_355/report_numbers.json"
    B = int(a[a.index("--boot") + 1]) if "--boot" in a else 2000
    if out.resolve() == inp.resolve(): sys.exit("output folder must differ from the input folder")
    print(f"wrote {run(inp, out, check, B)}")

if __name__ == "__main__": main()
