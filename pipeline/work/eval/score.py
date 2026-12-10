"""Scoring for the validation analyses. Every reported number comes from one run of this file on
frozen inputs. Inputs are in standard formats (below), so the same code runs on fake data (fake_inputs.py) and on the
real dictionary and reference data.

Standard inputs (one folder):
  values_<variant>_<mode>.parquet   one row per dictionary word, mode = assoc / ref; columns
      word, n_groups, U, S,
      m_<c>            merged 11-colour distribution (sum 1; NaN when no value),
      g_<grp>_<c>      per-group residual mass r~ before normalising (grp = img/txt/llm; NaN = group gave no value),
      s_<study>_<c>    per-study 11-colour distribution (sum 1; NaN = no value)
    variant "main" is the published dictionary; others are alternatives (same columns).
  ref_*_<name>.parquet all have word, half ("pilot"/"test", "fit"/"test" or "all") and mode ("assoc"/"ref").
  ref_dist_<name>.parquet    11 shares (published aggregate)
  ref_resp_<name>.parquet    resp, word, 11 shares: one row per response or respondent, for the human split-half scale
                             (one-colour-per-respondent data: one row per response, its colour mapped to 11 shares)
  ref_top_<name>.parquet     word, half, mode, top (colours joined by "|", ties allowed); NRC (A) / (C) and SWOW
  ref_strength_<name>.parquet word, half, mode, strength; NRC uses none_flag instead
  stroop.parquet             word, half, congruent_colour, effect_exp2, effect_exp3, human_strength, human_top_share
  senses.parquet             word, sense, kind, top, m_<c> of the sense value, groups_row (build_senses.py). kind:
                             sense → sense value; name / no_wordnet / no_sense_value → the word value (difference 0);
                             no_signal → left out, counted. The word value of a row uses that row's groups (groups_row).
                             Without kind: sense = "name" → name, else sense
  norms.parquet              word, concreteness, zipf
  colour_words.txt           colour names excluded from D1 / D2 (11 basic names and modifier + basic name)
  input_log.json             optional: reference words dropped because they are not in the dictionary, per data set
Output: report.md (all tables), report_numbers.json.
Run: python3 score.py <input folder> --out <output folder> [--boot 2000]"""
import json, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LinearRegression

C11 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
GROUPS = ["img", "txt", "llm"]
TOP_SHARE_STRENGTH = ["sutton", "coda", "ozbal", "gptcca", "nadler", "ccb"]   # Goodhew has its own strength input (reports / participants)              # distribution sets without a strength rating of their own (Jonauskaite: reversed direction, left out)
D1_SETS = ("keha", "coda", "sutton", "nrc", "swow", "ozbal", "gptcca", "jonauskaite", "memcol", "nadler", "goodhew", "usf", "ccb", "imagenetvc", "featnorms")   # every reference set with per-word agreement scores; small sets show wide intervals
RNG = np.random.default_rng(20261019)

# ---------- basic measures ----------
def jsd(P, Q):
    """row-wise Jensen-Shannon divergence, base 2 (0 = same, 1 = disjoint)."""
    P, Q = np.asarray(P, float), np.asarray(Q, float); M = (P + Q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = lambda A: np.where(A > 0, A * np.log2(A / M), 0).sum(1)
        return (kl(P) + kl(Q)) / 2
def topset(P, tol=1e-12):
    P = np.asarray(P, float); mx = P.max(1, keepdims=True)
    return [set(np.flatnonzero(r >= m - tol)) for r, m in zip(P, mx)]
def top_match(P_ours, human_sets):
    """Top-colour match. A tie on the reference side counts as a match if our top colour is any of the tied colours;
    a tie on the scored side is broken at random in expectation (share of our tied colours that match)."""
    return np.array([len(a & b) / len(a) for a, b in zip(topset(P_ours), human_sets)], float)
def boot_ci(x, stat=np.mean, B=2000):
    x = np.asarray(x, float); n = len(x)
    if n == 0: return np.nan, np.nan, np.nan
    idx = RNG.integers(0, n, (B, n)); bs = np.array([stat(x[i]) for i in idx])
    return stat(x), *np.percentile(bs, [2.5, 97.5])
def boot_paired(a, b, B=2000):
    """mean(a - b) with a word-level bootstrap (same resamples for both)."""
    return boot_ci(np.asarray(a, float) - np.asarray(b, float), B=B)
def partial_spearman(x, y, z):
    r = lambda v: rankdata(v)
    X, Y, Z = r(x), r(y), r(z).reshape(-1, 1)
    ex = X - LinearRegression().fit(Z, X).predict(Z); ey = Y - LinearRegression().fit(Z, Y).predict(Z)
    return np.corrcoef(ex, ey)[0, 1]
def boot_stat2(f, *cols, B=2000):
    cols = [np.asarray(c, float) for c in cols]; n = len(cols[0])
    est = f(*cols); bs = []
    for _ in range(B):
        i = RNG.integers(0, n, n); bs.append(f(*[c[i] for c in cols]))
    return est, *np.nanpercentile(bs, [2.5, 97.5])

# ---------- human split-half scale ----------
def split_half(resp, ours, reps=1000):
    """For each word, split its response rows at random into halves A and B; score half A and our value against the
    same half B (JSD, top match). resp: rows of 11 shares with a word column; ours: DataFrame of 11 shares by word.
    Returns DataFrame by word: jsd_ab, top_ab, jsd_ob, top_ob (means over repetitions)."""
    out = {}
    for w, g in resp.groupby("word"):
        if w not in ours.index or not np.isfinite(ours.loc[w].to_numpy(float)).all(): continue
        X = g[C11].to_numpy(float); n = len(X) // 2; q = ours.loc[w].to_numpy(float)[None]
        if n == 0: continue
        r = np.empty((reps, 4))
        for k in range(reps):
            p = RNG.permutation(len(X)); a = X[p[:n]].mean(0); b = X[p[n:2 * n]].mean(0)
            a, b = a / a.sum(), b / b.sum(); tb = topset(b[None])
            r[k] = (jsd(a[None], b[None])[0], top_match(a[None], tb)[0], jsd(q, b[None])[0], top_match(q, tb)[0])
        out[w] = r.mean(0)
    return pd.DataFrame.from_dict(out, orient="index", columns=["jsd_ab", "top_ab", "jsd_ob", "top_ob"])

# ---------- loading ----------
def load(folder):
    F = Path(folder); D = {"values": {}, "dist": {}, "resp": {}, "top": {}, "strength": {}}
    for p in sorted(F.glob("values_*.parquet")):
        variant, mode = p.stem[7:].rsplit("_", 1); D["values"].setdefault(variant, {})[mode] = pd.read_parquet(p).set_index("word")
    for kind in ["dist", "resp", "top", "strength"]:
        for p in sorted(F.glob(f"ref_{kind}_*.parquet")): D[kind][p.stem[len(f"ref_{kind}_"):]] = pd.read_parquet(p)
    for k in ["stroop", "senses", "norms"]:
        p = F / f"{k}.parquet"; D[k] = pd.read_parquet(p) if p.exists() else None
    ra = F / "refall_main.parquet"; D["refall"] = pd.read_parquet(ra).set_index("word") if ra.exists() else None
    D["gates"] = {p.stem: set(p.read_text().split()) for p in sorted((F / "gates").glob("*.txt"))} if (F / "gates").exists() else {}
    D["alt_dist"] = {p.stem[len("alt_dist_"):]: pd.read_parquet(p) for p in sorted(F.glob("alt_dist_*.parquet"))}
    cw = F / "colour_words.txt"; D["colour_words"] = set(cw.read_text().splitlines()) if cw.exists() else set()
    il = F / "input_log.json"; D["input_log"] = json.loads(il.read_text()) if il.exists() else {}
    D["hash"] = {str(p.relative_to(F)): hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(F.rglob("*")) if p.is_file()}
    return D
def mcols(prefix): return [f"{prefix}{c}" for c in C11]
def variant_dists(V):
    """merged, each group (normalised), each study — as {label: DataFrame of 11 shares}."""
    out = {"merged": V[mcols("m_")].set_axis(C11, axis=1)}
    for g in GROUPS:
        G = V[mcols(f"g_{g}_")].set_axis(C11, axis=1); out[f"group:{g}"] = G.div(G.sum(axis=1), axis=0)
    for i, g1 in enumerate(GROUPS):                                             # pairs = exclude one group
        for g2 in GROUPS[i + 1:]:
            w = tuple(0.5 if g in (g1, g2) else 0.0 for g in GROUPS)
            P = merge_with_weights(V, w); both = V[mcols(f"g_{g1}_")].notna().all(axis=1) & V[mcols(f"g_{g2}_")].notna().all(axis=1)
            out[f"pair:{g1}+{g2}"] = P.where(np.repeat(both.to_numpy()[:, None], len(C11), 1))
    studies = sorted({c[2:].rsplit("_", 1)[0] for c in V.columns if c.startswith("s_") and c.rsplit("_", 1)[1] in C11})
    for s in studies: out[f"study:{s}"] = V[mcols(f"s_{s}_")].set_axis(C11, axis=1)
    return out
SCORE_HALF = "test"                                                             # "pilot" when the inputs are the pilot-only build
def ref_rows(R, scoring_half=True):
    """scoring rows (B1): every word of every reference set; the pilot-mode build is for code checks only."""
    halves = set(R.half)
    if not (halves <= {"pilot", "test"} or halves <= {"fit", "test"} or halves == {"all"}):
        raise ValueError(f"unknown half labels {sorted(halves)}")                 # e.g. Keha's "held_out" must be mapped to "test" first
    if not scoring_half: return R
    if SCORE_HALF == "pilot": return R[R.half.isin(["pilot", "fit"])]          # code check run (inputs built in pilot mode; scores hidden)
    return R                                                                    # the scoring run uses every word

# ---------- B1: agreement ----------
def b1(D, B):
    rows, perword = [], {}
    for name, R in D["dist"].items():
        R = ref_rows(R); V = D["values"]["main"][R["mode"].iloc[0]]; VD = variant_dists(V)   # each mode scored on its own data
        of = len(R)                                                             # reference words in the dictionary (incl. words outside the referent gate)
        R = R[R.word.isin(V.index)]
        H = R.set_index("word")[C11]; hs = topset(H.to_numpy())
        base = VD["merged"].reindex(H.index)
        ok_m = base.notna().all(axis=1).to_numpy()
        jm = jsd(base[ok_m], H[ok_m]); tm = top_match(base[ok_m].to_numpy(), [hs[i] for i in np.flatnonzero(ok_m)])
        perword[name] = pd.DataFrame({"jsd": jm, "top": tm}, index=H.index[ok_m]).assign(mode=R["mode"].iloc[0])
        for g in GROUPS:                                                        # per-word group scores for B2
            G = VD[f"group:{g}"].reindex(perword[name].index); okg = G.notna().all(axis=1).to_numpy(); Hg = H.loc[perword[name].index]
            perword[name][f"jsd_{g}"] = np.where(okg, jsd(G.fillna(1 / 11), Hg), np.nan)
            perword[name][f"top_{g}"] = np.where(okg, top_match(G.fillna(1 / 11).to_numpy(), topset(Hg.to_numpy())), np.nan)
        for lab, P in VD.items():
            P = P.reindex(H.index); ok = (P.notna().all(axis=1) & base.notna().all(axis=1)).to_numpy()   # common words (principle 7)
            if ok.sum() == 0: continue
            j = jsd(P[ok], H[ok]); t = top_match(P[ok].to_numpy(), [hs[i] for i in np.flatnonzero(ok)])
            jb = jsd(base[ok], H[ok]); tb = top_match(base[ok].to_numpy(), [hs[i] for i in np.flatnonzero(ok)])
            dj = boot_paired(j, jb, B); dt = boot_paired(t, tb, B)
            rows.append(dict(ref=name, value=lab, n=int(ok.sum()), of=of, jsd=j.mean(), top=t.mean(),
                             d_jsd=dj[0], d_jsd_lo=dj[1], d_jsd_hi=dj[2], d_top=dt[0], d_top_lo=dt[1], d_top_hi=dt[2]))
        studies = [k for k in VD if k.startswith("study:")]                     # side by side on the same words (contribution 3)
        if studies:
            allok = np.logical_and.reduce([VD[k].reindex(H.index).notna().all(axis=1).to_numpy() for k in studies] + [base.notna().all(axis=1).to_numpy()])
            if allok.sum() > 0:
                hh = [hs[i] for i in np.flatnonzero(allok)]
                for k in studies + ["merged"]:
                    P = VD[k].reindex(H.index)[allok]
                    rows.append(dict(ref=name, value=f"{k} (words where every study has a value)", n=int(allok.sum()), of=of,
                                     jsd=jsd(P, H[allok]).mean(), top=top_match(P.to_numpy(), hh).mean()))
        # human scale on equal footing: half A vs half B and merged vs the same half B
        if name in D["resp"]:
            sh = split_half(D["resp"][name][lambda d: d.word.isin(H.index)], base, reps=min(1000, B))
            dj = boot_paired(sh.jsd_ob, sh.jsd_ab, B); dt = boot_paired(sh.top_ob, sh.top_ab, B)
            hn = D["resp"][name].groupby("word").size().reindex(sh.index) // 2
            rows.append(dict(ref=name, value=f"human half vs half (half size median {int(hn.median())}, min {int(hn.min())})", n=len(sh), of=of, jsd=sh.jsd_ab.mean(), top=sh.top_ab.mean()))
            rows.append(dict(ref=name, value="merged vs half", n=len(sh), of=of, jsd=sh.jsd_ob.mean(), top=sh.top_ob.mean(),
                             d_jsd=dj[0], d_jsd_lo=dj[1], d_jsd_hi=dj[2], d_top=dt[0], d_top_lo=dt[1], d_top_hi=dt[2]))
    for name, R in D["top"].items():
        V = D["values"]["main"][R["mode"].iloc[0]]; VD = variant_dists(V); of = len(R)
        R = R[R.word.isin(V.index)]; hs = [set(C11.index(c) for c in t.split("|")) for t in R.top]
        base = VD["merged"].reindex(R.word); okb = base.notna().all(axis=1).to_numpy()
        hb = [hs[i] for i in np.flatnonzero(okb)]
        perword[name] = pd.DataFrame({"top": top_match(base[okb].to_numpy(), hb)}, index=R.word[okb]).assign(mode=R["mode"].iloc[0])
        for g in GROUPS:
            G = VD[f"group:{g}"].reindex(perword[name].index); okg = G.notna().all(axis=1).to_numpy()
            perword[name][f"top_{g}"] = np.where(okg, top_match(G.fillna(1 / 11).to_numpy(), hb), np.nan)
        for lab, P in VD.items():
            P = P.reindex(R.word); ok = (P.notna().all(axis=1) & base.notna().all(axis=1)).to_numpy()
            if ok.sum() == 0: continue
            hh = [hs[i] for i in np.flatnonzero(ok)]; t = top_match(P[ok].to_numpy(), hh); tb = top_match(base[ok].to_numpy(), hh)
            dt = boot_paired(t, tb, B)
            rows.append(dict(ref=name, value=lab, n=int(ok.sum()), of=of, top=t.mean(), d_top=dt[0], d_top_lo=dt[1], d_top_hi=dt[2]))
    return pd.DataFrame(rows), perword

# ---------- B2: where it agrees ----------
def bins(N):
    """word-type bins shared by B2 and C1: tertiles over the whole dictionary for both concreteness and Zipf."""
    return pd.DataFrame({"conc_bin": pd.qcut(N.concreteness, 3, labels=["low", "mid", "high"]),
                         "zipf_bin": pd.qcut(N.zipf, 3, labels=["low", "mid", "high"])}, index=N.index)
def b2(D, perword, B):
    if D["norms"] is None: return pd.DataFrame(), pd.DataFrame()
    N = D["norms"].set_index("word"); BN = bins(N); rows, out_bins = [], []
    for name, P in perword.items():
        X = P.drop(columns="mode").join(N, how="inner").dropna(subset=["concreteness", "zipf"]).dropna(subset=["jsd"] if "jsd" in P else ["top"])
        y = -X["jsd"] if "jsd" in X else X["top"]                             # agreement: higher = agrees more
        Z = X[["concreteness", "zipf"]]; Zs = (Z - Z.mean()) / Z.std()
        lr = LinearRegression().fit(Zs, y); bs = []
        for _ in range(B):
            i = RNG.integers(0, len(X), len(X)); bs.append(LinearRegression().fit(Zs.iloc[i], y.iloc[i]).coef_)
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        rows.append(dict(ref=name, score="−JSD" if "jsd" in X else "top", n=len(X), b_conc=lr.coef_[0], b_conc_lo=lo[0], b_conc_hi=hi[0],
                         b_zipf=lr.coef_[1], b_zipf_lo=lo[1], b_zipf_hi=hi[1]))
        for g in GROUPS:                                                        # merged − single group
            col = ("jsd_" if "jsd" in X else "top_") + g
            if col not in X: continue
            Y = X.dropna(subset=[col]); d = y.loc[Y.index] - (-Y[col] if col.startswith("jsd") else Y[col]); Zg = (Y[["concreteness", "zipf"]] - Z.mean()) / Z.std()
            if len(Y) < 3: continue
            lg = LinearRegression().fit(Zg, d); bg = []
            for _ in range(B):
                i = RNG.integers(0, len(Y), len(Y)); bg.append(LinearRegression().fit(Zg.iloc[i], d.iloc[i]).coef_)
            lo2, hi2 = np.percentile(bg, [2.5, 97.5], axis=0)
            rows.append(dict(ref=name, score=f"merged − {g} ({'−JSD' if 'jsd' in X else 'top'})", n=len(Y), mean_diff=d.mean(),
                             b_conc=lg.coef_[0], b_conc_lo=lo2[0], b_conc_hi=hi2[0], b_zipf=lg.coef_[1], b_zipf_lo=lo2[1], b_zipf_hi=hi2[1]))
        Xb = BN.reindex(X.index)
        for col in ["conc_bin", "zipf_bin"]:
            for k, g in Xb.groupby(col, observed=True):
                r = dict(ref=name, by=col, bin=str(k), n=len(g), mean=y.loc[g.index].mean())
                for grp in GROUPS:                                              # merged − single group in the bin, with 95% interval
                    c = ("jsd_" if "jsd" in X else "top_") + grp
                    if c not in X: continue
                    ii = g.index[X.loc[g.index, c].notna()]
                    if len(ii) == 0: continue
                    dd = y.loc[ii] - (-X.loc[ii, c] if c.startswith("jsd") else X.loc[ii, c]); e = boot_ci(dd.to_numpy(), B=B)
                    r.update({f"d_{grp}": e[0], f"d_{grp}_lo": e[1], f"d_{grp}_hi": e[2]})
                out_bins.append(r)
    return pd.DataFrame(rows), pd.DataFrame(out_bins)

# ---------- C1: coverage ----------
def c1(D):
    BN = bins(D["norms"].set_index("word")) if D["norms"] is not None else None; rows = []
    for mode, V in D["values"]["main"].items():
        for lab, P in variant_dists(V).items():
            has = V.index[P.notna().all(axis=1).to_numpy()]; r = dict(mode=mode, value=lab, words=len(has))
            if BN is not None:
                for col in ["conc_bin", "zipf_bin"]:
                    for k, v in BN.reindex(has)[col].value_counts().sort_index().items(): r[f"{col}:{k}"] = int(v)
            rows.append(r)
        rows.append(dict(mode=mode, value="no value (no participating group)", words=int((V.n_groups == 0).sum())))
        rows.append(dict(mode=mode, value="value without signal (every participating group r~ = 0: S only, no distribution)",
                         words=int(((V.n_groups > 0) & V[mcols("m_")].isna().any(axis=1)).sum())))
    nrc = D["input_log"].get("nrc", {}).get("in_file")                         # largest human data set: all NRC words
    if nrc: rows.append(dict(mode="assoc", value="human: NRC (all words)", words=int(nrc)))
    return pd.DataFrame(rows)

# ---------- D1 / D2 ----------
def d1(D, perword, B):
    rows = []
    for name, P in perword.items():
        V = D["values"]["main"][P["mode"].iloc[0]]; X = P.join(V[["U", "S", "n_groups"]], how="inner")
        if not name.startswith(D1_SETS): continue
        no_u = X.U.isna()                                                       # U not computed: fewer than two groups with
        one = int((no_u & (X.n_groups == 1)).sum())                             # signal — one participating group, or
        X = X[~no_u & ~X.index.isin(D["colour_words"])].dropna(subset=["S"])   # several of which only one has signal
        agree = -X["jsd"] if "jsd" in X else X["top"]               # higher = agrees more
        est, lo, hi = boot_stat2(partial_spearman, X.U, agree, X.S, B=B) if len(X) >= 3 else (np.nan,) * 3   # too few words:
        # the row stays, with its counts (dropped_no_U is counted before the colour words, so it overlaps
        # dropped_colour_words — do not add them)
        rows.append(dict(ref=name, n=len(X), partial_rho=est, lo=lo, hi=hi, dropped_no_U=int(no_u.sum()), of_which_one_group=one,
                         dropped_colour_words=int(P.index.isin(D["colour_words"]).sum())))
    return pd.DataFrame(rows)
def d2(D, B):
    rows = []
    for name, R in D["strength"].items():
        V = D["values"]["main"][R["mode"].iloc[0]]; R = ref_rows(R); R = R[R.word.isin(V.index) & ~R.word.isin(D["colour_words"])]
        X = R.set_index("word").join(V[["S"]]).dropna(subset=["S"])
        if len(X) < 3: continue                                                 # no S (e.g. the no-baseline alternative)
        if "none_flag" in X:
            est = roc_auc_score(1 - X.none_flag.astype(int), X.S)
            b = []
            for _ in range(B):
                i = RNG.integers(0, len(X), len(X)); y = 1 - X.none_flag.iloc[i].astype(int)
                if y.nunique() == 2: b.append(roc_auc_score(y, X.S.iloc[i]))
            rows.append(dict(ref=name, stat="AUC (colour vs None)", n=len(X), est=est, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
        else:
            est, lo, hi = boot_stat2(lambda a, b: spearmanr(a, b)[0], X.S, X.strength, B=B)
            rows.append(dict(ref=name, stat="Spearman", n=len(X), est=est, lo=lo, hi=hi))
    for name in TOP_SHARE_STRENGTH:                                            # D2: share of the top colour
        if name not in D["dist"]: continue
        R = ref_rows(D["dist"][name]); V = D["values"]["main"][R["mode"].iloc[0]]
        R = R[R.word.isin(V.index) & ~R.word.isin(D["colour_words"])]
        X = R.set_index("word").assign(strength=lambda d: d[C11].max(axis=1)).join(V[["S"]]).dropna(subset=["S"])
        if len(X) < 3: continue
        est, lo, hi = boot_stat2(lambda a, b: spearmanr(a, b)[0], X.S, X.strength, B=B)
        rows.append(dict(ref=name, stat="Spearman (top-colour share)", n=len(X), est=est, lo=lo, hi=hi))
    return pd.DataFrame(rows)

# ---------- D3: Stroop ----------
def d3(D, B):
    S = D["stroop"]; V = D["values"]["main"]["assoc"]
    if S is None: return pd.DataFrame()
    rows = []
    for out in ["effect_exp2", "effect_exp3"]:                                  # input check on all Stroop words, before joining
        for pred in ["human_top_share", "human_strength"]:                     # with our values (Keha's own Pearson values)
            Z = S.dropna(subset=[out, pred]); rows.append(dict(words="all Stroop words (input check)", outcome=out, predictor=f"{pred} (Pearson)", n=len(Z), rho=np.corrcoef(Z[pred], Z[out])[0, 1]))
    X = S.set_index("word").join(V[mcols("m_") + ["S"]], how="inner").dropna(subset=["m_black"])
    missing = {"human_strength", "human_top_share"} - set(X.columns)
    if missing: raise ValueError(f"stroop input lacks {sorted(missing)} (D3 compares with Keha's own norms)")
    X["ours"] = [r[f"m_{r.congruent_colour}"] for _, r in X.iterrows()]
    X["effect_mean"] = X[["effect_exp2", "effect_exp3"]].mean(axis=1)
    for pred in ["ours", "S", "human_strength", "human_top_share"]:            # outcome fixed in advance: mean of the two experiments
        Z = X.dropna(subset=["effect_mean", pred]) if pred in X else X.iloc[:0]
        if len(Z) < 3: continue
        est, lo, hi = boot_stat2(lambda a, b: spearmanr(a, b)[0], Z[pred], Z["effect_mean"], B=B)
        rows.append(dict(words="all overlapping", outcome="effect_mean", predictor=pred, n=len(Z), rho=est, lo=lo, hi=hi))
    Z = X.dropna(subset=["effect_exp2", "effect_exp3"])
    est, lo, hi = boot_stat2(lambda a, b: spearmanr(a, b)[0], Z.effect_exp2, Z.effect_exp3, B=B)
    rows.append(dict(words="all overlapping", outcome="exp2 vs exp3 (replication between experiments)", predictor="-", n=len(Z), rho=est, lo=lo, hi=hi))
    return pd.DataFrame(rows)

# ---------- D4: sense module ----------
D4_KINDS = ["sense", "name", "no_wordnet", "no_sense_value", "no_signal"]
def d4(D, B):
    """sense value vs the value from the same groups without sense selection (image + LLM); resampled by word.
    Per kind (what the module returns): sense → the sense value; name, no_wordnet, no_sense_value → the
    word value (pair difference 0); no_signal (sense value without signal: no distribution) → left out of the
    comparison and counted, as in B1 / C1. The word value of a row uses that row's groups (groups_row)."""
    S = D["senses"]; V = D["values"]["main"]["assoc"]
    if S is None: return pd.DataFrame()
    inm = S.word.isin(V.index); not_in_main = int((~inm).sum())                 # reported, not dropped silently
    S = S[inm].reset_index(drop=True); hs = [set(C11.index(c) for c in t.split("|")) for t in S.top]
    if "kind" not in S:                                                         # older inputs (fake_inputs): sense / name only
        S = S.assign(kind=np.where(S["sense"] == "name", "name", "sense"))
    if "groups_row" in S: grp = S["groups_row"].fillna("")
    elif "groups" in S: grp = S["groups"].fillna("")
    else: grp = pd.Series("img|llm", index=S.index)
    word = np.full((len(S), len(C11)), np.nan)
    for gs in grp.unique():                                                     # one weighting per group combination
        w = tuple(0.5 if g in gs.split("|") else 0.0 for g in GROUPS); rows = (grp == gs).to_numpy()
        if sum(w) > 0: word[rows] = merge_with_weights(V, w).reindex(S.word[rows]).to_numpy()
    sense = S[mcols("m_")].to_numpy().copy(); kind = S["kind"].to_numpy()
    back = np.isin(kind, ["name", "no_wordnet", "no_sense_value"])             # the module returns the word value
    sense[back] = word[back]
    ok = (kind != "no_signal") & np.isfinite(sense).all(1) & np.isfinite(word).all(1)
    hh = [hs[i] for i in np.flatnonzero(ok)]
    W = pd.DataFrame({"word": S.word[ok].to_numpy(), "a": top_match(sense[ok], hh), "b": top_match(word[ok], hh)}).groupby("word").mean()
    d = boot_paired(W.a, W.b, B)
    counts = {f"rows_{k}": int((kind == k).sum()) for k in D4_KINDS}
    asked = kind != "no_wordnet"                                               # the name option is offered only with candidates
    return pd.DataFrame([dict(groups=",".join(sorted(grp.unique())), words=len(W), pairs=int(ok.sum()), **counts, rows_not_in_main=not_in_main,
                              left_out_no_signal=int((kind == "no_signal").sum()),
                              left_out_no_word_value=int(((kind != "no_signal") & ~np.isfinite(word).all(1)).sum()),
                              name_share=float((kind[asked] == "name").mean()) if asked.any() else np.nan,   # = build_senses
                              sense_value=W.a.mean(), no_sense_value=W.b.mean(), diff=d[0], lo=d[1], hi=d[2])])

# ---------- E1: alternatives ----------
def merge_with_weights(V, w):
    G = np.stack([V[mcols(f"g_{g}_")].to_numpy() for g in GROUPS])            # groups x words x 11
    present = np.isfinite(G).all(2); W = np.where(present, np.array(w)[:, None], 0.0)
    W = W / np.where(W.sum(0) > 0, W.sum(0), np.nan)                          # absent groups drop out
    M = np.nansum(G * W[:, :, None], 0); s = M.sum(1, keepdims=True)
    return pd.DataFrame(np.where(s > 0, M / s, np.nan), index=V.index, columns=C11)
def score_on(P, R, kind):
    """mean agreement of distributions P on reference rows R (lower JSD / higher top)."""
    R = R[R.word.isin(P.index)]; Q = P.reindex(R.word); ok = Q.notna().all(axis=1).to_numpy()
    if kind == "dist":
        H = R[C11].to_numpy()[ok]; return jsd(Q.to_numpy()[ok], H), top_match(Q.to_numpy()[ok], topset(H)), R.word.to_numpy()[ok]
    hs = [set(C11.index(c) for c in t.split("|")) for t in R.top]; hh = [hs[i] for i in np.flatnonzero(ok)]
    return None, top_match(Q.to_numpy()[ok], hh), R.word.to_numpy()[ok]
def refs_all(D):
    return {**{k: ("dist", v) for k, v in D["dist"].items()}, **{k: ("top", v) for k, v in D["top"].items()}}
def e1(D, B):
    """(a) each alternative value table re-scored through B1 (paired differences for the merged value; per-study rows
    kept — the no-baseline alternative gives the before-subtraction study scores) and through C1, D2, D3 (re-computed:
    coverage and S change with the values); B2 and D1 are not recomputed. Baseline-seed alternatives (seed<k>) get the
    B1 merged row only. Weights fitted to human data are not computed."""
    base = D["values"]["main"]; alt, alt_rest = [], []
    for vname, VV in D["values"].items():
        if vname == "main": continue
        for name, (kind, R) in refs_all(D).items():
            R = ref_rows(R); mode = R["mode"].iloc[0]
            if mode not in VV: continue
            P = VV[mode][mcols("m_")].set_axis(C11, axis=1); P0 = base[mode][mcols("m_")].set_axis(C11, axis=1)
            j, t, w = score_on(P, R, kind); j0, t0, w0 = score_on(P0, R, kind); common = np.intersect1d(w, w0)
            if len(common) == 0: continue
            sel = lambda arr, ws: pd.Series(arr, index=ws).loc[common].to_numpy()
            dt = boot_paired(sel(t, w), sel(t0, w0), B)
            r = dict(change=vname, ref=name, n=len(common), d_top=dt[0], d_top_lo=dt[1], d_top_hi=dt[2])
            if kind == "dist":
                dj = boot_paired(sel(j, w), sel(j0, w0), B); r.update(d_jsd=dj[0], d_jsd_lo=dj[1], d_jsd_hi=dj[2])
            alt.append(r)
        if vname.startswith("seed"): continue                                   # baseline seeds: the B1 merged row above is enough
        Dv = {**D, "values": {"main": {m: VV.get(m, base[m]) for m in base}}}
        b1v, _ = b1(Dv, B)
        for part, df in [("B1 per study", b1v[b1v.value.astype(str).str.startswith("study:")] if len(b1v) else b1v),
                         ("C1", c1(Dv).query("value == 'merged'")), ("D2", d2(Dv, B)), ("D3", d3(Dv, B))]:
            alt_rest.append(df.assign(change=vname, part=part))
    return pd.DataFrame(alt), pd.concat(alt_rest) if alt_rest else pd.DataFrame()

def e1_gates(D, B):
    """Referent-gate alternatives (Table 4): for each gate file and each referent-mode reference set, the words of the
    set the gate covers and the merged value's agreement on those words (from refall, every computed referent word),
    next to the published gate. Distribution sets: JSD and top colour; top-colour sets: top colour."""
    if D["refall"] is None or not D["gates"]: return pd.DataFrame()
    P = D["refall"][mcols("m_")].set_axis(C11, axis=1); rows = []
    for ref, (kind, R) in refs_all(D).items():
        R = ref_rows(R)
        if R["mode"].iloc[0] != "ref": continue
        for name, gate in sorted(D["gates"].items()):
            Rg = R[R.word.isin(gate)]; j, t, w = score_on(P, Rg, kind)
            r = dict(ref=ref, gate=name, gate_words=len(gate), ref_in_gate=int(R.word.isin(gate).sum()), ref_scored=len(w))
            if len(w):
                tm, tlo, thi = boot_ci(t, B=B); r.update(top=float(tm), top_lo=float(tlo), top_hi=float(thi))
                if kind == "dist":
                    jm, jlo, jhi = boot_ci(j, B=B); r.update(jsd=float(jm), jsd_lo=float(jlo), jsd_hi=float(jhi))
            rows.append(r)
    return pd.DataFrame(rows)
def e1_alt_refs(D, B):
    """Reference-data alternatives (Table 4, Jonauskaite row): the published value re-scored against each alternative
    aggregate, as a paired difference to the main aggregate on the common words."""
    rows = []
    for name, A in D["alt_dist"].items():
        base_name = name.split("_")[0]
        if base_name not in D["dist"]: continue
        R0 = ref_rows(D["dist"][base_name]); mode = R0["mode"].iloc[0]; P = D["values"]["main"][mode][mcols("m_")].set_axis(C11, axis=1)
        j0, t0, w0 = score_on(P, R0, "dist"); j, t, w = score_on(P, A.assign(mode=mode), "dist"); common = np.intersect1d(w, w0)
        if len(common) == 0: continue
        sel = lambda arr, ws: pd.Series(arr, index=ws).loc[common].to_numpy()
        dj = boot_paired(sel(j, w), sel(j0, w0), B); dt = boot_paired(sel(t, w), sel(t0, w0), B)
        rows.append(dict(ref=base_name, alternative=name[len(base_name) + 1:], n=len(common), jsd=float(np.mean(sel(j, w))), d_jsd=dj[0], d_jsd_lo=dj[1], d_jsd_hi=dj[2],
                         top=float(np.mean(sel(t, w))), d_top=dt[0], d_top_lo=dt[1], d_top_hi=dt[2]))
    return pd.DataFrame(rows)

# ---------- report ----------
def md(df, fl=3):
    if df is None or len(df) == 0: return "_(no input)_\n"
    f = lambda v: (f"{v:.{fl}f}" if isinstance(v, (float, np.floating)) else str(v))
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"
def main():
    args = sys.argv[1:]; inp = Path(args[0])
    if "--out" not in args: sys.exit("usage: score.py <input folder> --out <output folder> [--boot 2000]")
    out = Path(args[args.index("--out") + 1])
    if out.resolve() == inp.resolve(): sys.exit("output folder must differ from the input folder")
    B = int(args[args.index("--boot") + 1]) if "--boot" in args else 2000
    D = load(inp)
    global SCORE_HALF; SCORE_HALF = "pilot" if D["input_log"].get("mode") == "pilot" else "test"
    B1, perword = b1(D, B); B2r, B2b = b2(D, perword, B); C1 = c1(D); D1 = d1(D, perword, B); D2 = d2(D, B)
    D3 = d3(D, B); D4 = d4(D, B); E1a, E1r = e1(D, B); E1g = e1_gates(D, B); E1j = e1_alt_refs(D, B)
    parts = [("B1 agreement (merged vs groups / studies / human split-half; d = value − merged, paired, common words)", B1),
             ("B2 where it agrees — regression of per-word agreement (−JSD or top match; higher = agrees more) on standardised concreteness and Zipf; rows 'merged − group' regress the difference", B2r), ("B2 bins (display)", B2b),
             ("C1 coverage", C1), ("D1 U — partial Spearman with agreement, S controlled", D1), ("D2 S — human-side distinctness", D2),
             ("D3 Stroop", D3), ("D4 sense module (NRC (D))", D4),
             ("E1 alternatives — B1 merged (d = alternative − published)", E1a), ("E1 alternatives — B1 per study, C1, D2, D3 re-computed", E1r),
             ("E1 referent-gate alternatives — coverage of each referent-mode reference set and agreement", E1g), ("E1 reference-data alternatives — paired difference to the main aggregate", E1j)]
    if SCORE_HALF == "pilot":                                                   # code check only: counts stay, scores are hidden
        keep_cols = {"ref", "value", "mode", "n", "of", "words", "pairs", "change", "part", "by", "bin", "stat", "outcome", "predictor",
                     "gate", "gate_words", "ref_in_gate", "ref_scored", "alternative",
                     "fitted_on", "scored_on", "score", "groups", "dropped_no_U", "of_which_one_group", "dropped_colour_words", "left_out_no_signal", "left_out_no_word_value",
                     "rows_sense", "rows_name", "rows_no_wordnet", "rows_no_sense_value", "rows_no_signal", "rows_not_in_main"}
        parts = [(h, df if df is None or len(df) == 0 else df.assign(**{c: "hidden (pilot)" for c in df.columns if c not in keep_cols and c[:4] not in ("conc", "zipf")}))
                 for h, df in parts]
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    txt = [f"# Validation report (generated by score.py {code_hash}, boot {B}, scored: {"pilot-mode code check, scores hidden" if SCORE_HALF == "pilot" else "all words of every reference set"})", "", "Input hashes: " + ", ".join(f"{k} {v}" for k, v in D["hash"].items()), ""]
    if D["input_log"]: txt += ["## Input log (reference words not in the dictionary, dropped)", "", md(pd.DataFrame([dict(data=k, **v) for k, v in D["input_log"].items() if isinstance(v, dict)]))]
    for h, df in parts: txt += [f"## {h}", "", md(df)]
    out.mkdir(exist_ok=True, parents=True); (out / "report.md").write_text("\n".join(txt))
    (out / "report_numbers.json").write_text(json.dumps({h: (df.to_dict("records") if df is not None else []) for h, df in parts}, default=float, indent=1))
    print("\n".join(txt[:3])); print(f"wrote {out/'report.md'}")
if __name__ == "__main__": main()
