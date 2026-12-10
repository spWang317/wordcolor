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
  Wang & Park 2026 (PLOS ONE; published S1 Table, rows "NRC Word-Colour Lexicon" and "Rathore et al. (2019)")
      NRC: the paper's 100 evaluation words (data/v1_nrc_words.txt); NRC top colour per word as the v1 code (sense lines
      without "none", votes summed per colour over senses, ties alphabetical); per colour one-vs-rest ROC AUC with the
      colour's share as score, colours that have positives and negatives among the scored words, median over colours;
      chromatic top-3 = share of words whose NRC top is chromatic (red orange yellow green blue purple pink) that have it
      among the three largest of those seven shares (ties: alphabetical). Rathore: 12 fruits (UW-58, RatingsAllMethods)
      + 6 materials (BCP-37, RatingsTestConcepts); human palette ratings → 11 colours by the shared patch rule
      (frozen.patch_rule with the table shares of each palette colour); per concept cosine (11), cosine within the
      chromatic 7 and the achromatic 3 (black grey white), Pearson r (11); means over concepts.
  ViComTe, Zhang et al. 2022 (NAACL; references/pdf/zhang2022_vicomte_arXiv2205.01850.pdf, Sec. 3.5, Table 2): per CoDa
      object, Spearman rho between the colour distribution and CoDa's; mean ± SD over objects, all and per CoDa group
      (object_group 0/1/2 = Single/Multi/Any); Acc@1 in the Single group (top colour = CoDa top colour).
  Paik et al. 2021 (EMNLP; references/pdf/paik2021_octopus_coda_EMNLP.pdf, Sec. 2.3, 4.1, Table 6, Table 9): per CoDa
      object (all 521), Spearman rho, Kendall tau-b, Acc@1 and the Jensen-Shannon divergence (base 2) between the
      model's 11-colour distribution and CoDa's; mean ± SD per group.
  Rule for every method: the output with all four modifications of the paper's section 2.2.2 is scored on the paper's
  evaluation items with the paper's metric, in the colour space where the human data are defined (palette / patches
  for Mukherjee, Rathore, Hu; the 11 colour names for Ozbal, Wang & Park, ViComTe, Paik). Values from the original
  procedure only split the difference (decomposition rows): Paik = per object the template with the highest tau
  (ties: lower index); ViComTe = the released 12-colour file without silver, exact names; Wang & Park = the v1 value
  form (brown dropped, chromatic 7 and achromatic 3 each summing to 1).

Inputs (all paths are arguments; defaults are the real files; the test passes fake ones):
  --lexicon       lexicon_words.csv (column word); concept names are linked with rules.link (exact, noun lemma)
  --mukherjee     LABEL=DIR (repeatable): a work/llm output folder of one model with part_####.parquet (item, s00..s70)
  --rathore-pre   work/image `pre` folder (<2 hex>/<word>.npz with sec_i1, sec_i6, cat_i1)
  --rathore-bcp37 image/rathore_bcp37.py output (.csv or .parquet): word + a01..a37 (Exp. 3, BCP-37 targets)
  --hu-dir        folder with hu_uw58.parquet / hu_uw71.parquet / hu_bcp37.parquet: word + p00..p{N-1} = the colour-
                  library distribution p̂ of our Hu run before the 11-colour lookup (any non-negative scale; normalised here)
  --ozbal-img / --ozbal-mi / --ozbal-lsa   parquet: word + 11 shares (black ... yellow; NaN = no value, zeros = no signal)
  --wp            parquet: word + 11 shares of Wang & Park (association; studies/assoc/img__screenshot.parquet)
  --vicomte       parquet: word + 11 shares of ViComTe (studies/ref/txt__vicomte.parquet); --vicomte-raw = color-dist.jsonl
  --paik          LABEL=DIR (repeatable): a work/llm output folder with paik/paik.parquet and paik/paik_logprobs.parquet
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
    recycling_data_test=W / "ext/rathore/repo/TestScripts/data_test.csv",       # Exp. 3 notebook's copy of the same ratings
    bcp37=W / "ext/hu2022/ColorConcept-Share/data/color_libraries/bcp37_lab.csv",   # authors' file behind Hu Table 1
    ozbal=W / "ext/ozbal2011/GoldStandard.txt",
    lexicon=W / "lexicon/lexicon_words.csv",
    nrc=W / "ext/nrc/NRC-color-lexicon-senselevel-v0.92.txt",
    v1_nrc_words=HERE / "data/v1_nrc_words.txt",
    bcp37_rathore=W / "ext/rathore/repo/BCP37_Colors.csv",                        # the file Wang & Park used (Lab)
    coda=W / "ext/coda")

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
        "recycling": dict(value=0.68, cite="Rathore 2020 p.8 Sec. 4.5.2: Sector+Category on 6 recycling concepts x 37 BCP colours, r pooled (authors' Exp3 notebook output 0.678)"),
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
    "wp": {
        "nrc_auc_median": dict(value=0.65, cite="Wang & Park 2026 S1 Table, NRC row: median per-colour one-vs-rest AUC over 10 base colours, 100 random words"),
        "nrc_top3_chromatic": dict(value=0.680, cite="Wang & Park 2026 S1 Table, NRC row: top-3 chromatic accuracy (chance 0.429)"),
        "rathore_cos": dict(value=0.853, cite="Wang & Park 2026 S1 Table, Rathore row: mean per-concept cosine, 18 concepts"),
        "rathore_cos_chrom": dict(value=0.777, cite="Wang & Park 2026 S1 Table, Rathore row: chromatic block cosine"),
        "rathore_cos_achrom": dict(value=0.920, cite="Wang & Park 2026 S1 Table, Rathore row: achromatic block cosine"),
        "rathore_r": dict(value=0.656, cite="Wang & Park 2026 S1 Table, Rathore row: Pearson r (mean of per-concept r)"),
    },
    "vicomte": {  # Table 2, VG rows: Spearman x100 mean ± SD (number of common subjects); Acc@1 Single
        "All": (64.3, 23.9, 355), "Single": (62.2, 24.0, 131), "Multi": (69.3, 20.7, 136), "Any": (58.4, 27.1, 88), "acc1_single": 80.2,
        "cite": "Zhang 2022 Table 2 (VG rows), Sec. 3.5: mean Spearman rho x100 over subjects, Acc@1 of the Single group",
    },
    "paik": {  # Table 6, GPT-2 rows (Single, Any = GPT-2 XL; Multi = GPT-2 L, Table 9): rho, tau x100 mean ± SD, Acc@1, DJS mean ± SD
        "Single": dict(rho=(40.3, 26.6), tau=(33.6, 22.1), acc1=40.4, djs=(0.39, 0.07)),
        "Multi": dict(rho=(44.8, 20.9), tau=(36.5, 16.8), acc1=29.8, djs=(0.26, 0.06)),
        "Any": dict(rho=(48.1, 25.1), tau=(38.2, 20.2), acc1=40.0, djs=(0.09, 0.04)),
        "cite": "Paik 2021 Table 6 (GPT-2 rows; Single and Any from GPT-2 XL, Multi from GPT-2 L, Table 9): zero-shot, per object the template with the highest tau",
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

def rathore_recycling(path_est, path, link, data_test=None):
    """Exp. 3: pooled Pearson r over 6 concepts × 37 BCP-37 colours between our tile-mean â (image/rathore_bcp37.py) and
    the mean human rating (RatingsTestConcepts.csv, the same numbers as the notebook's data_test.csv — checked here)."""
    P = human_matrix(path, "Concept", "BCP-37 colors"); names = list(P.index); words = {n: link(n, "rathore_recycling") for n in names}
    if data_test is not None and Path(data_test).exists():
        D = pd.read_csv(data_test, header=None).to_numpy(float); Hm = P.to_numpy(float)          # same rows, another concept order
        match = [np.flatnonzero(np.abs(D - h).max(1) < 1e-12) for h in Hm]
        if D.shape != Hm.shape or any(len(m) != 1 for m in match) or len({int(m[0]) for m in match}) != len(Hm):
            raise SystemExit("STOP: RatingsTestConcepts.csv and data_test.csv do not hold the same ratings")
    row = dict(n_concepts=len(names), n_linked=sum(w is not None for w in words.values()))
    if not path_est: return row
    E = (pd.read_csv(path_est) if str(path_est).endswith(".csv") else pd.read_parquet(path_est)).set_index("word"); a, b = [], []
    for n in names:
        w = words[n]
        if w is None or w not in E.index: continue
        a.extend(E.loc[w, [f"a{j:02d}" for j in range(1, 38)]].to_numpy(float)); b.extend(P.loc[n].to_numpy(float))
    row.update(n_with_values=len(a) // 37, pooled_r=pearson(a, b)); return row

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

# ---------- Wang & Park ----------
CHROM = ["red", "orange", "yellow", "green", "blue", "purple", "pink"]; ACHROM = ["black", "grey", "white"]
def nrc_top(path):
    """word → NRC top colour by the v1 rule (sense lines without none; votes summed per colour; ties alphabetical)."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split("\t")
        if len(p) < 4 or "--" not in p[0]: continue
        w = p[0].split("--", 1)[0].strip().lower(); c = p[1].replace("Colour=", "").strip().lower()
        if c in ("", "none"): continue
        try: v = int(p[2].replace("VotesForThisColour=", "").strip())
        except ValueError: continue
        rows.append((w, c.replace("gray", "grey"), v))
    d = pd.DataFrame(rows, columns=["word", "colour", "votes"]).groupby(["word", "colour"]).votes.sum().reset_index()
    d = d.sort_values(["word", "votes", "colour"], ascending=[True, False, True]).drop_duplicates("word")
    return dict(zip(d.word, d.colour))
def v1_form(V):
    """v1 value form: brown dropped, chromatic 7 and achromatic 3 each normalised to 1."""
    V = V.copy(); V["brown"] = 0.0
    for blk in (CHROM, ACHROM):
        s = V[blk].sum(1); V.loc[s > 0, blk] = V.loc[s > 0, blk].div(s[s > 0], axis=0)
    return V
def auc_top3(V, top):
    """V: word × colours, top: word → colour. Median one-vs-rest AUC over colours with positives and negatives; chromatic top-3."""
    from sklearn.metrics import roc_auc_score
    y = pd.Series(top).reindex(V.index); aucs = {}
    for c in C11:
        pos = (y == c).to_numpy()
        if 0 < pos.sum() < len(pos): aucs[c] = float(roc_auc_score(pos.astype(int), V[c].to_numpy(float)))
    ch = [w for w in V.index if y[w] in CHROM]; hit = []
    for w in ch:
        s = V.loc[w, CHROM]; order = sorted(CHROM, key=lambda c: (-float(s[c]), c)); hit.append(y[w] in order[:3])
    return dict(auc_median=float(np.median(list(aucs.values()))) if aucs else np.nan, n_colours_auc=len(aucs), aucs=aucs,
                top3_chromatic=float(np.mean(hit)) if hit else np.nan, n_chromatic=len(ch), n_words=len(V))
def wp_nrc(Q, P, link):
    top = nrc_top(P["nrc"]); words = [w for w in Path(P["v1_nrc_words"]).read_text().split("\n") if w and not w.startswith("#")]
    lk = {w: link(w, "nrc") for w in words}
    items = {w: lk[w] for w in words if lk[w] is not None and w in top and top[w] != "brown"}
    res = dict(n_words_v1=len(words), n_linked=sum(v is not None for v in lk.values()), n_items=len(items))
    if Q is None: return res
    have = {w: x for w, x in items.items() if x in Q.index and np.isfinite(Q.loc[x, C11].to_numpy(float)).all() and Q.loc[x, C11].sum() > 0}
    V = pd.DataFrame({w: Q.loc[x, C11].astype(float) for w, x in have.items()}).T
    res["main"] = auc_top3(V, top); res["decomp_v1_form"] = auc_top3(v1_form(V), top)
    cand = [w for w in top if w in Q.index and np.isfinite(Q.loc[w, C11].to_numpy(float)).all() and Q.loc[w, C11].sum() > 0]
    res["extra_all_candidates"] = auc_top3(Q.loc[cand, C11].astype(float), top)
    return res
def lab_to_rgb255(lab):
    """CIE Lab (D65 white) → sRGB 0–255, the standard formulas (as skimage.color.lab2rgb); out-of-gamut values clipped."""
    lab = np.asarray(lab, float).reshape(-1, 3); fy = (lab[:, 0] + 16) / 116; fx = fy + lab[:, 1] / 500; fz = fy - lab[:, 2] / 200
    f = np.stack([fx, fy, fz], 1); xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * np.array([0.95047, 1.0, 1.08883])
    M = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]])
    rgb = xyz @ M.T; rgb = np.where(rgb > 0.0031308, 1.055 * np.clip(rgb, 0, None) ** (1 / 2.4) - 0.055, 12.92 * rgb)
    return np.clip(rgb, 0, 1) * 255
def palette_lut(kind, P):
    sys.path.insert(0, str(W / "lut")); sys.path.insert(0, str(W / "image")); import frozen as FZ
    if kind == "uw58":
        import rathore as R; rgb = R.uw58_rgb() * 255                              # as image/to_q.py (gpt-cca uw58.json)
    else:
        rgb = lab_to_rgb255(pd.read_csv(P["bcp37_rathore"])[["L", "a", "b"]].to_numpy(float))
    return FZ.lut(rgb), FZ
def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan
def wp_rathore(Q, P, link):
    sets = [("uw58", P["fruit12"], "UW-58 Colors", "rathore_fruit12"), ("bcp37", P["recycling"], "BCP-37 colors", "rathore_recycling")]
    H, words = {}, {}
    for kind, path, col, tag in sets:
        M = human_matrix(path, "Concept", col).fillna(0.0); plut, FZ = palette_lut(kind, P)
        for c in M.index:
            H[c] = FZ.patch_rule(M.loc[c].to_numpy(float), plut); words[c] = link(c, tag)
    res = dict(n_concepts=len(H), n_linked=sum(w is not None for w in words.values()))
    if Q is None: return res
    ci, ai = [C11.index(c) for c in CHROM], [C11.index(c) for c in ACHROM]
    def score(form):
        rows = []
        for c, h in H.items():
            w = words[c]
            if w is None or w not in Q.index: continue
            o = Q.loc[w, C11].to_numpy(float)
            if not np.isfinite(o).all() or o.sum() <= 0: continue
            o = o / o.sum(); hh = h.copy()
            if form == "v1":
                o, hh = v1_form(pd.DataFrame([o], columns=C11)).iloc[0].to_numpy(), v1_form(pd.DataFrame([hh], columns=C11)).iloc[0].to_numpy()
                keep = [i for i, cc in enumerate(C11) if cc != "brown"]; o, hh = o[keep], hh[keep]
                cio = [i for i, cc in enumerate([x for x in C11 if x != "brown"]) if cc in CHROM]; aio = [i for i, cc in enumerate([x for x in C11 if x != "brown"]) if cc in ACHROM]
            else: cio, aio = ci, ai
            rows.append(dict(cos=cos(hh, o), cos_chrom=cos(hh[cio], o[cio]), cos_achrom=cos(hh[aio], o[aio]), r=pearson(hh, o)))
        R = pd.DataFrame(rows)
        return dict(n_scored=len(R), **{k: float(R[k].mean()) for k in ("cos", "cos_chrom", "cos_achrom", "r")}) if len(R) else dict(n_scored=0)
    res["main"] = score("main"); res["decomp_v1_form"] = score("v1")
    return res

# ---------- CoDa: ViComTe, Paik ----------
GROUPS = {0: "Single", 1: "Multi", 2: "Any"}
def load_coda(d):
    rows = [json.loads(l) for f in ("default_train", "default_validation", "default_test") for l in open(Path(d) / f"{f}.jsonl")]
    t = pd.DataFrame([dict(name=r["ngram"], group=GROUPS[int(r["object_group"])], **dict(zip(C11, r["label"]))) for r in rows]).drop_duplicates("name")
    return t.set_index("name")
def dist_metrics(p, r):
    """one object: Spearman rho, Kendall tau-b, top-1 match (ties: C11 order), JS divergence base 2."""
    from scipy.stats import spearmanr, kendalltau
    from scipy.spatial.distance import jensenshannon
    p, r = np.asarray(p, float), np.asarray(r, float)
    rho = spearmanr(p, r).statistic if p.std() > 0 and r.std() > 0 else np.nan
    tau = kendalltau(p, r).statistic if p.std() > 0 and r.std() > 0 else np.nan
    pn, rn = p / p.sum(), r / r.sum()
    return dict(rho=float(rho), tau=float(tau), acc1=float(np.argmax(p) == np.argmax(r)), djs=float(jensenshannon(pn, rn, base=2) ** 2))
def group_summary(rows):
    R = pd.DataFrame(rows); out = {}
    for g in ("All", "Single", "Multi", "Any"):
        S = R if g == "All" else R[R.group == g]
        out[g] = dict(n=len(S), **{f"{k}_mean": float(S[k].mean()) for k in ("rho", "tau", "djs")}, **{f"{k}_sd": float(S[k].std(ddof=1)) for k in ("rho", "tau", "djs")},
                      acc1=float(S.acc1.mean()) if len(S) else np.nan, n_no_rank=int(S.rho.isna().sum()))
    return out
def vicomte_check(Q, raw, P, link):
    T = load_coda(P["coda"]); lk = {n: link(n, "coda") for n in T.index}
    res = dict(n_objects=len(T), n_linked=sum(w is not None for w in lk.values()))
    if Q is None: return res
    rows = []
    for n, w in lk.items():
        if w is None or w not in Q.index: continue
        q = Q.loc[w, C11].to_numpy(float)
        if not np.isfinite(q).all() or q.sum() <= 0: continue
        rows.append(dict(group=T.at[n, "group"], **dist_metrics(q, T.loc[n, C11].to_numpy(float))))
    res["main"] = group_summary(rows) if rows else {}
    if raw:
        J = json.loads(Path(raw).read_text()); V12 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "silver", "white", "yellow"]
        rows = []
        for n in T.index:
            if n not in J: continue
            q = np.array([J[n][i] for i, c in enumerate(V12) if c != "silver"], float)
            if q.sum() <= 0: continue
            rows.append(dict(group=T.at[n, "group"], **dist_metrics(q, T.loc[n, C11].to_numpy(float))))
        res["decomp_raw12_no_silver"] = group_summary(rows) if rows else {}
    return res
def paik_check(models, P, link):
    T = load_coda(P["coda"]); lk = {n: link(n, "coda") for n in T.index}; out = []
    for lab, d in models:
        Q = pd.read_parquet(Path(d) / "paik/paik.parquet").set_index("item"); L = pd.read_parquet(Path(d) / "paik/paik_logprobs.parquet").set_index("item")
        main, best = [], []
        for n, w in lk.items():
            if w is None or w not in Q.index: continue
            r = T.loc[n, C11].to_numpy(float); q = Q.loc[w, C11].to_numpy(float)
            if not np.isfinite(q).all() or q.sum() <= 0: continue
            main.append(dict(group=T.at[n, "group"], **dist_metrics(q, r)))
            if w in L.index:
                cand = []
                for k in range(10):
                    lp = L.loc[w, [f"t{k}_{c}" for c in ["black", "blue", "brown", "gray", "green", "orange", "pink", "purple", "red", "white", "yellow"]]].to_numpy(float)
                    s = np.exp(lp - lp.max()); s = s / s.sum(); m = dist_metrics(s, r); cand.append((-(m["tau"] if np.isfinite(m["tau"]) else -9), k, m))
                best.append(dict(group=T.at[n, "group"], **sorted(cand)[0][2]))
        out.append(dict(model=lab, n_objects=len(T), n_linked=sum(w is not None for w in lk.values()),
                        main=group_summary(main) if main else {}, decomp_best_tau_template=group_summary(best) if best else {}))
    if not models: out.append(dict(model=None, n_objects=len(T), n_linked=sum(w is not None for w in lk.values())))
    return out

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
    rr = rathore_recycling(getattr(args, "rathore_bcp37", None), P["recycling"], link, P["recycling_data_test"] if Path(P["recycling"]) == HUMAN["recycling"] else None); js["rathore_recycling"] = rr if final else {k: v for k, v in rr.items() if k.startswith("n_")}
    rows.append(["Rathore 2020", "Sector+Category, fixed weights", "BCP-37 recycling, 6 concepts x 37 colours", "pooled Pearson r (Exp. 3)",
                 f"{PAPER['rathore']['recycling']['value']:.2f}", show(rr.get("pooled_r")), f"{rr['n_linked']}/{rr['n_concepts']}", rr.get("n_with_values", 0)])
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
    # --- Wang & Park ---
    Qw = pd.read_parquet(args.wp).set_index("word") if getattr(args, "wp", None) else None
    wn_ = wp_nrc(Qw, P, link); wr = wp_rathore(Qw, P, link); pw = PAPER["wp"]
    js["wp_nrc"] = wn_ if final else {k: v for k, v in wn_.items() if k.startswith("n_")}
    js["wp_rathore"] = wr if final else {k: v for k, v in wr.items() if k.startswith("n_")}
    g = lambda r, *ks: (lambda x: x)(r.get(ks[0], {}).get(ks[1]) if ks[0] in r else None)
    for lab, key, sub in (("main (11 colours)", "main", ""), ("decomposition: v1 value form", "decomp_v1_form", " (decomposition)"), ("extra: all NRC ∩ dictionary words", "extra_all_candidates", " (extra)")):
        if key == "extra_all_candidates":
            nn = (wn_.get(key) or {}).get("n_words", 0); words = "all"
        else: nn = (wn_.get(key) or {}).get("n_words", 0); words = f"{wn_['n_items']}/{wn_['n_words_v1']}"
        rows.append(["Wang & Park 2026", f"ours, {lab}", "NRC, paper's 100 words", "median per-colour AUC" + sub, f"{pw['nrc_auc_median']['value']:.2f}", show(g(wn_, key, "auc_median")), words, nn])
        rows.append(["Wang & Park 2026", f"ours, {lab}", "NRC, paper's 100 words", "chromatic top-3" + sub, f"{pw['nrc_top3_chromatic']['value']:.3f}", show(g(wn_, key, "top3_chromatic")), words, (wn_.get(key) or {}).get("n_chromatic", 0)])
    for lab, key in (("main (11 colours)", "main"), ("decomposition: v1 value form", "decomp_v1_form")):
        for m, pk in (("cos", "rathore_cos"), ("cos_chrom", "rathore_cos_chrom"), ("cos_achrom", "rathore_cos_achrom"), ("r", "rathore_r")):
            rows.append(["Wang & Park 2026", f"ours, {lab}", "Rathore 12 fruits (UW-58) + 6 materials (BCP-37)", {"cos": "mean cosine", "cos_chrom": "mean chromatic-block cosine", "cos_achrom": "mean achromatic-block cosine", "r": "mean per-concept Pearson r"}[m],
                         f"{pw[pk]['value']:.3f}", show(g(wr, key, m)), f"{wr['n_linked']}/{wr['n_concepts']}", (wr.get(key) or {}).get("n_scored", 0)])
    # --- ViComTe ---
    Qv = pd.read_parquet(args.vicomte).set_index("word") if getattr(args, "vicomte", None) else None
    vc = vicomte_check(Qv, getattr(args, "vicomte_raw", None), P, link); js["vicomte"] = vc if final else {k: v for k, v in vc.items() if k.startswith("n_")}; pv2 = PAPER["vicomte"]
    for lab, key in (("main (11 colours)", "main"), ("decomposition: released 12 colours without silver", "decomp_raw12_no_silver")):
        for grp in ("All", "Single", "Multi", "Any"):
            s = (vc.get(key) or {}).get(grp, {})
            val = f"{s['rho_mean']*100:.1f} ± {s['rho_sd']*100:.1f}" if final and s else (HIDDEN if not final else "–")
            rows.append(["Zhang 2022 (ViComTe)", f"ours, {lab}", f"CoDa, {grp}", "Spearman rho x100, mean ± SD", f"{pv2[grp][0]} ± {pv2[grp][1]} (n {pv2[grp][2]})", val, f"{vc['n_linked']}/{vc['n_objects']}", s.get("n", 0)])
        s = (vc.get(key) or {}).get("Single", {})
        rows.append(["Zhang 2022 (ViComTe)", f"ours, {lab}", "CoDa, Single", "Acc@1 %", f"{pv2['acc1_single']}", show(s.get("acc1", np.nan) * 100 if s else None, 1), f"{vc['n_linked']}/{vc['n_objects']}", s.get("n", 0)])
    # --- Paik ---
    pk = paik_check(getattr(args, "paik", []), P, link); js["paik"] = pk if final else [{k: v for k, v in m.items() if k in ("model", "n_objects", "n_linked")} for m in pk]; pp = PAPER["paik"]
    for m in pk:
        if m["model"] is None: continue
        for lab, key in (("main: 10 templates averaged", "main"), ("decomposition: best-tau template per object", "decomp_best_tau_template")):
            for grp in ("Single", "Multi", "Any"):
                s = (m.get(key) or {}).get(grp, {}); o = pp[grp]
                for met, unit in (("rho", "x100"), ("tau", "x100"), ("acc1", "%"), ("djs", "")):
                    if met == "acc1": paper, val = f"{o['acc1']}", show(s.get("acc1", np.nan) * 100 if s else None, 1)
                    else:
                        sc = 100 if unit == "x100" else 1; paper = f"{o[met][0]} ± {o[met][1]}"
                        val = (f"{s[met+'_mean']*sc:.{1 if sc == 100 else 2}f} ± {s[met+'_sd']*sc:.{1 if sc == 100 else 2}f}" if s else "–") if final else HIDDEN
                    rows.append(["Paik 2021", f"ours ({m['model']}), {lab}", f"CoDa, {grp}", f"{met} {unit}".strip(), paper, val, f"{m['n_linked']}/{m['n_objects']}", s.get("n", 0)])
    js["links_non_exact"] = [list(x) for x in sorted(set(map(tuple, log)))]
    hdr = ["paper", "method (re-run)", "data", "metric", "paper value", "our value", "concepts / words linked (of)", "n scored"]
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    cites = [f"- {v['cite']}" for g in ("mukherjee", "rathore") for v in PAPER[g].values() if isinstance(v, dict) and "cite" in v] + \
            [f"- {PAPER['hu']['cite']}", f"- {PAPER['ozbal']['cite']}"] + [f"- {v['cite']}" for v in PAPER['wp'].values()] + \
            [f"- {PAPER['vicomte']['cite']}", f"- {PAPER['paik']['cite']}"]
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
    ap.add_argument("--rathore-pre"); ap.add_argument("--rathore-bcp37", help="image/rathore_bcp37.py output (Exp. 3)"); ap.add_argument("--hu-dir")
    ap.add_argument("--ozbal-img"); ap.add_argument("--ozbal-mi"); ap.add_argument("--ozbal-lsa")
    ap.add_argument("--wp"); ap.add_argument("--vicomte"); ap.add_argument("--vicomte-raw")
    ap.add_argument("--paik", action="append", default=[], metavar="LABEL=DIR")
    ap.add_argument("--human", action="append", default=[], metavar="KEY=PATH", help="override a human-data path (tests)")
    a = ap.parse_args(argv)
    a.mukherjee = [tuple(x.split("=", 1)) for x in a.mukherjee]; a.paik = [tuple(x.split("=", 1)) for x in a.paik]; a.human = dict(x.split("=", 1) for x in a.human)
    txt, js = build(a); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "reproduce.md").write_text(txt); (out / "reproduce_numbers.json").write_text(json.dumps(js, default=float, indent=1))
    print(txt); print(f"wrote {out/'reproduce.md'}")
if __name__ == "__main__": main()
