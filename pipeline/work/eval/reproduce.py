"""E2 reproduction check: for each original paper that reported a number on human data we also have,
score OUR re-run of that method on the same human data with the same metric as the paper, and put the paper's number
next to ours. Results never select, drop or re-tune a method.

Metrics, exactly as the papers define them (page = printed page of the PDF in references/pdf):
  Mukherjee et al. 2026 (Cognitive Science 50(6) e70219; XML references/pdf/mukherjee2026_cogsci_PMC13286014.xml)
      Pearson r between model ratings and mean human ratings over the 71 UW-71 patches, one r per concept, averaged
      over concepts (Sec. 2.3.1: "we used Pearson correlations between human and model ratings"; "average of r (69) = .71
      across the 70 concepts"). Ours = our raw per-patch scores of variant 1.1 (work/llm/mukherjee.py part_*.parquet),
      NOT the 11 shares. A patch with no valid answer is left out of that concept's correlation; a concept with no
      variance (the paper excluded "beside" for GPT-4V for this reason) has no r and is counted, not scored.
  Rathore et al. 2020 (arXiv 1908.00220, p.5-6 Sec. 4.1.2, 4.3.2, Table 2; per-fruit r Fig. S.5, p.16)
      Pearson r between estimates and mean human ratings pooled over all concepts x 58 UW-58 colours
      ("over all 12 fruits x 58 colors", 696 items). Ours = the tile mean of â_j (rathore.estimate), NOT clipped, NOT
      turned into 11 shares. Human = RatingsAllMethods.csv "True Rating" of the authors' repository.
  Hu et al. 2023 (IEEE TVCG 29(1), VIS 2022; Sect. 4.3 eq. 5-8 p.5, Table 1 p.6): per concept, between the estimated
      distribution p̂ and the human rating r on the colour library, then the mean over the concepts of a data set:
      Corr = Pearson r; TV = 1/2 sum|p̂_i - r_i|; EMD = optimal transport cost with Lab (Euclidean) ground distance
      (eq. 6-7); ED = |sum p̂ log p̂ - sum r log r| (eq. 8; natural log — the paper does not state the base). p̂ and r
      are both normalised to sum 1 ("as both p̂ and r are normalised", p.5). Data sets: Fruit12 (UW-58, Rathore ratings),
      Fruit5 and Vegetable5 (UW-71, gpt-cca ratings), Recycling6 (BCP-37, RatingsTestConcepts.csv).
  Ozbal et al. 2011 (ICIAP 2011 LNCS 6978; references/pdf/ozbal2011_comparison.pdf, Sec. 3.2 p.4-5 (printed 45-46), results
      Table 2(a) p.7 (printed 48); the Table 3 of the PDF only lists sample outputs)
      lexical-substitution "best" and "oot" (out-of-three) scores in STRICT mode: only items that have a most frequent
      annotation (a unique modal colour) count; best credits the system's top answer (credit split among tied answers),
      oot the top three answers (no split); credit 1 when the modal colour is among the answers; accuracy = mean credit
      over items. The published accuracies are k/169 (13.02 = 22/169, 36.69 = 62/169, 53.25 = 90/169 ...): 169 is the
      number of items with a unique mode in GoldStandard.txt, which confirms "strict" = unique mode and credit 0/1.
      The printed formula (1) (credit = vote share) is also computed (extra rows, no paper value).

Inputs (all paths are arguments; defaults are the real files; the test passes fake ones):
  --lexicon       lexicon_words.csv (column word); concept names are linked with rules.link (exact, noun lemma)
  --mukherjee     LABEL=DIR (repeatable): a work/llm output folder of one model with part_####.parquet (item, s00..s70)
  --rathore-pre   work/image `pre` folder (<2 hex>/<word>.npz with sec_i1, sec_i6, cat_i1)
  --hu-dir        folder with hu_uw58.parquet / hu_uw71.parquet / hu_bcp37.parquet: word + p00..p{N-1} = the colour-
                  library distribution p̂ of our Hu run before the 11-colour lookup (any non-negative scale; normalised here)
  --ozbal-img / --ozbal-mi / --ozbal-lsa   parquet: word + 11 shares (black ... yellow; NaN = no value, zeros = no signal)
  --mode pilot|final   pilot (default): our values hidden, counts only (as score.py's pilot mode); final: the single
                  scoring run
Output: <out>/reproduce.md, <out>/reproduce_numbers.json.
Run: python3 reproduce.py --out <folder> [--mode final] [--mukherjee qwen=<dir> ...] [...]"""
import argparse, json, hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; W = HERE.parent
sys.path.insert(0, str(HERE))
from rules import C11, link as _link, norm_name

HUMAN = dict(
    gptcca=W / "ext/gptcca/gpt-cca-main/data/uw71_all_concept_ratings.csv",
    uw71=W / "ext/gptcca/gpt-cca-main/data/UW71coordinates_long.csv",
    fruit12=W / "ext/rathore/repo/RatingsAllMethods.csv",
    uw58=W / "ext/rathore/repo/UW58_Colors.csv",
    recycling=W / "ext/rathore/repo/RatingsTestConcepts.csv",
    bcp37=W / "ext/hu2022/ColorConcept-Share/data/color_libraries/bcp37_lab.csv",   # authors' file behind Hu Table 1
    ozbal=W / "ext/ozbal2011/GoldStandard.txt",
    lexicon=W / "lexicon/lexicon_words.csv")

# ---------- the papers' reported numbers (typed from the PDFs; page / table cited) ----------
PAPER = {
    "mukherjee": {
        "gpt4_noanchor": dict(value=0.71, cite="Mukherjee 2026, Exp. 1 Sec. 2.3.1, Fig. 3: GPT-4 no anchoring (= variant 1.1), mean r over 70 concepts"),
        "qwen3_4b": dict(value=0.39, cite="Mukherjee 2026, Exp. 2B Sec. 5.2, Fig. 8: Qwen-3 4B text-only, mean r"),
        "human_splithalf": dict(value=0.93, cite="Mukherjee 2026, Sec. 2.3.1: human split-half r (ceiling), mean over concepts"),
    },
    "rathore": {
        "pooled_sector_category_top50": dict(value=0.81, cite="Rathore 2020 p.6-7 Table 2: Sector+Category, Top 50, r over 12 fruits x 58 colours (leave-one-fruit-out weights)"),
        "per_fruit": dict(  # Fig. S.5 p.16 (Sector+Category, Top 50)
            value={"orange": .94, "lemon": .92, "mango": .92, "grapefruit": .84, "cantaloupe": .94, "honeydew": .91, "lime": .91,
                   "avocado": .76, "strawberry": .66, "watermelon": .65, "raspberry": .45, "blueberry": .84},
            cite="Rathore 2020 Fig. S.5 (p.16): r per fruit, Sector+Category"),
        "recycling": dict(value=0.68, cite="Rathore 2020 p.8 Sec. 4.5.2: Sector+Category on 6 recycling concepts x 37 BCP colours, r pooled"),
    },
    "hu": {  # Table 1, p.6, row "Our method" (Hu's colourisation method)
        "Recycling6": dict(Corr=0.717, TV=0.163, EMD=8.043, ED=0.034),
        "Fruit12": dict(Corr=0.697, TV=0.210, EMD=12.346, ED=0.068),
        "Fruit5": dict(Corr=0.497, TV=0.301, EMD=18.448, ED=0.204),
        "Vegetable5": dict(Corr=0.510, TV=0.323, EMD=20.432, ED=0.205),
        "cite": "Hu 2023 p.6 Table 1 (row 'Our method'): mean over the concepts of each data set",
    },
    "ozbal": {  # Table 2(a), p.7 (printed 48): accuracy (%), best / oot
        "Image": (36.69, 56.80), "N-Gram": (21.89, 53.25), "LSA": (16.57, 31.95), "Baseline": (13.02, 30.18),
        "cite": "Ozbal 2011 p.7 Table 2(a) (printed p.48), strict mode, 169 items with a unique modal colour",
    },
}
HIDDEN = "hidden (pilot)"

# ---------- helpers ----------
def load_lexicon(path): return set(pd.read_csv(path, keep_default_na=False).word)
def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3: return np.nan
    a, b = a[ok], b[ok]
    if a.std() == 0 or b.std() == 0: return np.nan
    return float(np.corrcoef(a, b)[0, 1])
def linker(lex, log):
    cache = {}
    def f(name, data):
        k = (data, name)
        if k not in cache: cache[k] = _link(name, data, lex, log)
        return cache[k]
    return f

# ---------- Mukherjee ----------
def load_mukherjee(d):
    """folder of one model → DataFrame indexed by item with s00..s70 (raw per-patch scores, NaN = invalid)."""
    parts = sorted(Path(d).glob("part_*.parquet"))
    if not parts: raise SystemExit(f"{d}: no part_*.parquet")
    A = pd.concat([pd.read_parquet(p) for p in parts]).drop_duplicates("item").set_index("item")
    cols = [f"s{k:02d}" for k in range(71)]
    if list(A.columns) != cols: raise SystemExit(f"{d}: columns must be s00..s70")
    return A
def human_uw71(path):
    H = pd.read_csv(path, index_col=0)
    if list(H.columns) != [str(k) for k in range(71)]: raise SystemExit("UW-71 ratings: columns must be '0'..'70'")
    H.index = [norm_name(x) for x in H.index]; return H
def mukherjee(models, Hh, link):
    """per model: mean over linked concepts of the Pearson r over the 71 patches."""
    names = list(Hh.index); words = {n: link(n, "gptcca") for n in names}; out = []
    for label, A in models.items():
        r = {}
        for n, w in words.items():
            if w is None or w not in A.index: continue
            r[n] = pearson(A.loc[w].to_numpy(float), Hh.loc[n].to_numpy(float))
        v = pd.Series(r, dtype=float); ok = v.dropna()
        out.append(dict(model=label, mean_r=float(ok.mean()) if len(ok) else np.nan, n_concepts=len(names), n_linked=sum(w is not None for w in words.values()),
                        n_with_values=len(v), n_scored=len(ok), n_no_variance=int(v.isna().sum()), per_concept=ok.to_dict()))
    if not models: out.append(dict(model=None, n_concepts=len(names), n_linked=sum(w is not None for w in words.values())))
    return out

# ---------- Rathore ----------
def rathore_estimate():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rathore_mod", W / "image/rathore.py"); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m.estimate
def rathore_vectors(pre, words, estimate):
    """word → 58-vector: tile mean of â over the tiles whose features are all finite (as image/to_q.py); no tile → absent."""
    out = {}
    for w in words:
        f = sorted(Path(pre).glob(f"*/{w}.npz"))
        if not f: continue
        z = np.load(f[0]); est = estimate(z["sec_i1"], z["sec_i6"], z["cat_i1"]); good = np.isfinite(est).all(1)
        if good.any(): out[w] = est[good].mean(0)
    return out
def human_matrix(path, concept_col, colour_col):
    d = pd.read_csv(path, keep_default_na=False); d["c"] = d[concept_col].map(norm_name)
    n = int(d[colour_col].max()); P = d.pivot(index="c", columns=colour_col, values="True Rating").reindex(columns=range(1, n + 1))
    return P
def rathore(pre, path, link, estimate=None):
    P = human_matrix(path, "Concept", "UW-58 Colors"); names = list(P.index); words = {n: link(n, "rathore_fruit12") for n in names}
    row = dict(n_concepts=len(names), n_linked=sum(w is not None for w in words.values()))
    if pre is None: return row
    V = rathore_vectors(pre, [w for w in words.values() if w], estimate or rathore_estimate())
    use = [n for n in names if words[n] in V]
    if not use: return dict(row, n_with_values=0)
    a = np.concatenate([V[words[n]] for n in use]); b = np.concatenate([P.loc[n].to_numpy(float) for n in use])
    per = {n: pearson(V[words[n]], P.loc[n].to_numpy(float)) for n in use}
    return dict(row, n_with_values=len(use), pooled_r=pearson(a, b), n_items=len(a), per_fruit=per,
                mean_per_fruit_r=float(np.nanmean(list(per.values()))))

# ---------- Hu ----------
def emd(p, r, D):
    """eq. 6-7: minimum transport cost between two normalised distributions, ground distance D (N×N)."""
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix
    N = len(p); A = lil_matrix((2 * N - 1, N * N))
    for i in range(N): A[i, i * N:(i + 1) * N] = 1                       # sum_j f_ij = p_i
    for j in range(N - 1):                                                # sum_i f_ij = r_j (last one is implied)
        A[N + j, j::N] = 1
    b = np.concatenate([p, r[:-1]])
    res = linprog(D.reshape(-1), A_eq=A.tocsr(), b_eq=b, bounds=(0, None), method="highs")
    if not res.success: raise RuntimeError(f"EMD failed: {res.message}")
    return float(res.fun)
def entropy_term(p):
    p = p[p > 0]; return float((p * np.log(p)).sum())
def hu_metrics(p, r, D):
    p = np.clip(np.asarray(p, float), 0, None); r = np.clip(np.asarray(r, float), 0, None)
    corr = pearson(p, r); p, r = p / p.sum(), r / r.sum()
    return dict(Corr=corr, TV=0.5 * float(np.abs(p - r).sum()), EMD=emd(p, r, D), ED=abs(entropy_term(p) - entropy_term(r)))
def lab_of(path):
    if str(path).endswith("_lab.csv"): return np.loadtxt(path, delimiter=",")                      # headerless L,a,b (Hu authors' package)
    d = pd.read_csv(path)
    if "color_index" in d: d = d.sort_values("color_index")
    return d[["L", "a", "b"]].to_numpy(float)
def hu_datasets(paths):
    """data set → (library, human rating DataFrame concepts × colours (0-based columns), Lab)."""
    U71 = human_uw71(paths["gptcca"]); F12 = human_matrix(paths["fruit12"], "Concept", "UW-58 Colors"); F12.columns = range(58)
    R6 = human_matrix(paths["recycling"], "Concept", "BCP-37 colors"); R6.columns = range(37)
    U71.columns = range(71)
    sel = lambda names: U71.loc[[n for n in names if n in U71.index]]
    return {"Fruit12": ("uw58", F12, lab_of(paths["uw58"])),
            "Fruit5": ("uw71", sel(["apple", "banana", "cherry", "grape", "peach"]), lab_of(paths["uw71"])),
            "Vegetable5": ("uw71", sel(["carrot", "celery", "corn", "eggplant", "mushroom"]), lab_of(paths["uw71"])),
            "Recycling6": ("bcp37", R6, lab_of(paths["bcp37"]))}
def hu(hu_dir, paths, link):
    out = []
    for ds, (lib, Hh, lab) in hu_datasets(paths).items():
        D = np.linalg.norm(lab[:, None, :] - lab[None, :, :], axis=2); names = list(Hh.index)
        words = {n: link(n, f"hu_{ds}") for n in names}
        row = dict(dataset=ds, library=lib, n_concepts=len(names), n_linked=sum(w is not None for w in words.values()))
        f = Path(hu_dir) / f"hu_{lib}.parquet" if hu_dir else None
        if f is not None and f.exists():
            Pm = pd.read_parquet(f).set_index("word"); cols = [c for c in Pm.columns if c.startswith("p")]
            if len(cols) != len(lab): raise SystemExit(f"{f}: needs {len(lab)} columns p00.., has {len(cols)}")
            per = {}
            for n, w in words.items():
                if w is None or w not in Pm.index: continue
                p = Pm.loc[w, cols].to_numpy(float)
                if not np.isfinite(p).all() or p.sum() <= 0: continue
                per[n] = hu_metrics(p, Hh.loc[n].to_numpy(float), D)
            row.update(n_scored=len(per), per_concept=per)
            for m in ("Corr", "TV", "EMD", "ED"):
                v = [x[m] for x in per.values() if np.isfinite(x[m])]; row[m] = float(np.mean(v)) if v else np.nan
        out.append(row)
    return out

# ---------- Ozbal ----------
def parse_gold(path):
    """GoldStandard.txt → list of (name, {colour: votes})."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "::" not in line: continue
        left, right = line.split("::"); name = left.strip().rsplit(" ", 1)[0]; v = dict.fromkeys(C11, 0.0)
        for part in right.strip().strip(";").split(";"):
            if not part.strip(): continue
            c, k = part.strip().rsplit(" ", 1); v[c.replace("gray", "grey")] += float(k)
        rows.append((name, v))
    return rows
def system_answers(q, k):
    """the system's answer set of size k from 11 values: colours strictly above the k-th value in full, the colours
    tied at the k-th value share the remaining slots → {colour index: weight} (weights sum to k); None if no signal."""
    q = np.asarray(q, float)
    if not np.isfinite(q).all() or q.sum() <= 0: return None
    order = np.sort(q)[::-1]; thr = order[k - 1]; above = np.flatnonzero(q > thr); tied = np.flatnonzero(q == thr)
    w = {int(i): 1.0 for i in above}; rest = k - len(above)
    for i in tied: w[int(i)] = rest / len(tied)
    return w
def ozbal_scores(Q, gold, link, mode_only=True):
    """Q: DataFrame word × 11 shares. Returns dict of precision / recall for best and oot (strict, unique-mode items)."""
    items = []
    for name, v in gold:
        votes = np.array([v[c] for c in C11]); mx = votes.max(); modal = np.flatnonzero(votes == mx)
        items.append(dict(word=link(name, "ozbal"), votes=votes, unique_mode=len(modal) == 1, mode=int(modal[0])))
    strict = [i for i in items if i["unique_mode"]]; linked = [i for i in strict if i["word"] is not None]
    res = dict(n_items=len(items), n_strict=len(strict), n_linked_strict=len(linked), n_linked_all=sum(i["word"] is not None for i in items))
    if Q is None: return res
    for tag, k in (("best", 1), ("oot", 3)):
        cr, cr1 = [], []
        for i in linked:
            if i["word"] not in Q.index: continue
            a = system_answers(Q.loc[i["word"], C11].to_numpy(float), k)
            if a is None: continue                                         # no value / no signal: not attempted
            cr.append(float(a.get(i["mode"], 0.0)))                        # weights = chance each colour is in the answer set
            cr1.append(sum(wt * i["votes"][j] for j, wt in a.items()) / i["votes"].sum())   # printed formula (1)
        res[tag] = dict(attempted=len(cr), precision=float(np.mean(cr)) if cr else np.nan, recall=float(np.sum(cr) / len(linked)) if linked else np.nan,
                        formula1_precision=float(np.mean(cr1)) if cr1 else np.nan)
    return res
def chance(k): return k / 11

# ---------- report ----------
def f3(v, nd=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)): return "–"
    return f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v)

def build(args):
    lex = load_lexicon(args.lexicon); log = []; link = linker(lex, log); P = HUMAN | {k: Path(v) for k, v in args.human.items()}
    final = args.mode == "final"; show = (lambda v, nd=3: f3(v, nd)) if final else (lambda v, nd=3: HIDDEN)
    rows, js = [], {}
    # --- Mukherjee ---
    models = {lab: load_mukherjee(d) for lab, d in args.mukherjee}
    M = mukherjee(models, human_uw71(P["gptcca"]), link); js["mukherjee"] = []
    for m in M:
        if m["model"] is None: m = dict(m, model="(no model input)", mean_r=np.nan, n_scored=0)
        for key, nm in (("gpt4_noanchor", "GPT-4 no anchoring"), ("qwen3_4b", "Qwen-3 4B text-only")):
            rows.append(["Mukherjee 2026", f"variant 1.1, ours: {m['model']}", "gpt-cca UW-71 (70 concepts x 71 patches)", "mean per-concept Pearson r",
                         f"{PAPER['mukherjee'][key]['value']:.2f} ({nm})", show(m.get("mean_r")), f"{m['n_linked']}/{m['n_concepts']}", m.get("n_scored", 0)])
        js["mukherjee"].append({k: v for k, v in m.items() if final or k in ("model", "n_concepts", "n_linked", "n_scored", "n_with_values", "n_no_variance")})
    # --- Rathore ---
    ra = rathore(args.rathore_pre, P["fruit12"], link); js["rathore"] = ra if final else {k: v for k, v in ra.items() if k.startswith("n_")}
    rows.append(["Rathore 2020", "Sector+Category, fixed weights", "UW-58, 12 fruits x 58 colours", "pooled Pearson r (Table 2)",
                 f"{PAPER['rathore']['pooled_sector_category_top50']['value']:.2f}", show(ra.get("pooled_r")), f"{ra['n_linked']}/{ra['n_concepts']}", ra.get("n_with_values", 0)])
    rows.append(["Rathore 2020", "Sector+Category, fixed weights", "UW-58, 12 fruits", "mean of per-fruit r (Fig. S.5)",
                 f"{np.mean(list(PAPER['rathore']['per_fruit']['value'].values())):.2f}", show(ra.get("mean_per_fruit_r")), f"{ra['n_linked']}/{ra['n_concepts']}", ra.get("n_with_values", 0)])
    rows.append(["Rathore 2020", "Sector+Category, fixed weights", "BCP-37 recycling, 6 concepts x 37 colours", "pooled Pearson r (Exp. 3)",
                 f"{PAPER['rathore']['recycling']['value']:.2f}", "not computed (our features cover UW-58 only)", "–", 0])
    # --- Hu ---
    H = hu(args.hu_dir, P, link); js["hu"] = []
    for h in H:
        pv = PAPER["hu"][h["dataset"]]
        for m in ("Corr", "TV", "EMD", "ED"):
            rows.append(["Hu 2023", "colourisation, ours", f"{h['dataset']} ({h['library'].upper()})", m + (" (mean over concepts)"),
                         f"{pv[m]:.3f}", show(h.get(m)), f"{h['n_linked']}/{h['n_concepts']}", h.get("n_scored", 0)])
        js["hu"].append({k: v for k, v in h.items() if final or k in ("dataset", "library", "n_concepts", "n_linked", "n_scored")})
    # --- Ozbal ---
    gold = parse_gold(P["ozbal"]); js["ozbal"] = {}
    inputs = {"Image": args.ozbal_img, "N-Gram": args.ozbal_mi, "LSA": args.ozbal_lsa}; pv = PAPER["ozbal"]
    for nm, path in inputs.items():
        Q = pd.read_parquet(path).set_index("word") if path else None
        r = ozbal_scores(Q, gold, link); js["ozbal"][nm] = r if final else {k: v for k, v in r.items() if k.startswith("n_")}
        for j, tag in enumerate(("best", "oot")):
            val = r[tag]["recall"] * 100 if tag in r else None          # the paper's accuracy: every strict item in the denominator (its systems always answer); no value = wrong
            rows.append(["Ozbal 2011", {"Image": "image (125 colours → shared table), ours", "N-Gram": "MI on Web 1T bigrams (ours: MI)", "LSA": "LSA similarity, ours"}[nm],
                         "gold standard (strict: unique-mode items)", f"{tag} accuracy %", f"{pv[nm][j]:.2f} ({nm})", show(val, 2),
                         f"{r['n_linked_strict']}/{r['n_strict']}", r[tag]["attempted"] if tag in r else 0])
    for j, tag in enumerate(("best", "oot")):
        rows.append(["Ozbal 2011", "random baseline (paper: one random draw; ours: exact chance)", "gold standard (strict)", f"{tag} accuracy %",
                     f"{pv['Baseline'][j]:.2f}", f"{chance(1 if tag == 'best' else 3) * 100:.2f} (expected)", "–", "–"])
    js["links_non_exact"] = [list(x) for x in sorted(set(map(tuple, log)))]
    hdr = ["paper", "method (re-run)", "data", "metric", "paper value", "our value", "concepts / words linked (of)", "n scored"]
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    cites = [f"- {v['cite']}" for g in ("mukherjee", "rathore") for v in PAPER[g].values() if isinstance(v, dict) and "cite" in v] + \
            [f"- {PAPER['hu']['cite']}", f"- {PAPER['ozbal']['cite']}"]
    txt = [f"# E2 reproduction check (reproduce.py {code}; {'final scoring run' if final else 'pilot mode: our values hidden, counts only'})", "",
           "Paper value next to our re-run, same data and same metric as the paper. No result selects or drops a method.", "",
           "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + \
          ["", "Paper values from:"] + cites + ["",
           "Differences that are expected by design (not faults): shared screenshots instead of each paper's own images; Rathore weights are the "
           "authors' fixed all-12-fruit weights (the paper's .81 is leave-one-fruit-out); LLMs are open-weight models, not GPT-4; Ozbal's 125 → 11 step "
           "uses the shared table."]
    return "\n".join(txt) + "\n", js

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True); ap.add_argument("--mode", choices=["pilot", "final"], default="pilot")
    ap.add_argument("--lexicon", default=str(HUMAN["lexicon"]))
    ap.add_argument("--mukherjee", action="append", default=[], metavar="LABEL=DIR")
    ap.add_argument("--rathore-pre"); ap.add_argument("--hu-dir")
    ap.add_argument("--ozbal-img"); ap.add_argument("--ozbal-mi"); ap.add_argument("--ozbal-lsa")
    ap.add_argument("--human", action="append", default=[], metavar="KEY=PATH", help="override a human-data path (tests)")
    a = ap.parse_args(argv)
    a.mukherjee = [tuple(x.split("=", 1)) for x in a.mukherjee]; a.human = dict(x.split("=", 1) for x in a.human)
    txt, js = build(a); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "reproduce.md").write_text(txt); (out / "reproduce_numbers.json").write_text(json.dumps(js, default=float, indent=1))
    print(txt); print(f"wrote {out/'reproduce.md'}")
if __name__ == "__main__": main()
