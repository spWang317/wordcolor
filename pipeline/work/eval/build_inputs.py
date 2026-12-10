"""Build the reference-data inputs of score.py from the original files, with one set of rules for every
data set: published aggregates as they are (re-counted only for the human split-half scale), reference words linked to
the dictionary by rules.link (exact form → noun lemma, plural → singular; ambiguous → not linked); words
still not in the dictionary are dropped and counted.

Modes:
  --pilot   (default) pilot / fit halves only; test halves, data sets without halves and the Stroop file are left out
  --all     everything (only for the single frozen scoring run)
Output folder (argument --out, default work/eval/inputs_<mode>/): ref_*.parquet, stroop.parquet, norms.parquet,
colour_words.txt, input_log.json, name_links.csv. Values files (values_*.parquet) come from the dictionary build.
Prints counts only, never reference values."""
import os, json, re, sys, collections
from pathlib import Path
import numpy as np, pandas as pd, wn, wn.morphy

W = Path(__file__).resolve().parents[1]
MODE = "all" if "--all" in sys.argv else "pilot"
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else W / "eval" / f"inputs_{MODE}"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).parent)); from rules import C11, MODS, norm_name, basic_of, colour_shares, whole_object_question, strip_sense_tag, link as _link
def rcsv(f, **k): return pd.read_csv(f, keep_default_na=False, na_values=["", "NA", "NaN"], **k)   # "null" / "nan" / "none" stay words
LEX = set(pd.read_csv(W / "lexicon/lexicon_words.csv", keep_default_na=False).word)
LOG, LINKS = {}, []
def link(name, data): return _link(name, data, LEX, LINKS)
def attach(df, data, col="word"):
    """link every reference name; drop and count those not in the dictionary."""
    names = df[col].tolist(); w = [link(x, data) for x in names]
    df = df.assign(word=w, _exact=[norm_name(x) == y for x, y in zip(names, w)]); n_in = df.word.notna().sum()
    df = df[df.word.notna()].sort_values("_exact", ascending=False, kind="stable")
    dup = int(df.word.duplicated().sum()); df = df.drop_duplicates("word").drop(columns="_exact")   # two names → one word:
    LOG[data] = dict(in_file=len(names), linked=int(n_in), not_in_dictionary=int(len(names) - n_in),  # keep the exact form
                     same_word_dropped=dup)
    return df
def keep(df):
    """pilot mode keeps pilot / fit rows only."""
    return df if MODE == "all" else df[df.half.isin(["pilot", "fit"])]
def save(df, name): df.reset_index(drop=True).to_parquet(OUT / f"{name}.parquet")
def colour11(name):
    """a colour name → 11 shares by the narrow rule (rules.basic_of); None otherwise."""
    b = basic_of(name)
    if b is None: return None
    v = np.zeros(11); v[C11.index(b)] = 1; return v

# LUT for colour values (patch rule)
sys.path.insert(0, str(W / "lut")); import frozen as FZ                      # the one shared LUT reader · patch rule
lut = FZ.lut
def patch_rule(scores, patch_lut):
    """shared patch rule; a reference row with no positive score has no value (NaN), not "no colour"."""
    v = FZ.patch_rule(scores, patch_lut); return v if v.sum() > 0 else np.full(11, np.nan)

# ---------- Keha ----------
K = rcsv(W / "pilot/keha_counts.csv")
K["half"] = K.half.replace({"held_out": "test"}); K = attach(K, "keha")
cnt = K[C11].to_numpy(float)
save(keep(K.assign(mode="assoc", **{c: cnt[:, j] / cnt.sum(1) for j, c in enumerate(C11)})[["word", "half", "mode"] + C11]), "ref_dist_keha")
resp = [dict(resp=f"{w}_{i}", word=w, half=h, **{c: float(c == col) for c in C11})
        for w, h, row in zip(K.word, K.half, cnt.astype(int)) for col, n in zip(C11, row) for i in range(n)]
R = pd.DataFrame(resp); save(keep(R), "ref_resp_keha")
OSF = W / "pilot/ext/keha/osf_full/twqys-osfstorage-archive"
E1 = rcsv(OSF / "Experiment 1/dataexp1.csv"); E1 = attach(E1, "keha_strength")
half_of = dict(zip(K.word, K.half))
E1 = E1.assign(half=E1.word.map(half_of)).dropna(subset=["half"])
save(keep(E1.assign(mode="assoc", strength=E1["mean"])[["word", "half", "mode", "strength"]]), "ref_strength_keha")
if MODE == "all":                                   # Stroop values are opened only in the single frozen run
    supp = pd.concat(pd.read_excel(OSF / "Supplementary/Supplementary Sheets E - Exps 2_3 All 10 Lists.xlsx", sheet_name=None).values())
    supp = supp[supp.congruency.str.lower() == "congruent"].assign(w=lambda d: d.word.map(norm_name))
    cong = supp.groupby("w").color.agg(lambda s: s.str.lower().str.replace("gray", "grey").unique())
    assert (cong.map(len) == 1).all(), "a word has more than one congruent colour"
    e2 = rcsv(OSF / "Experiment 2/data_vs_non_data2.csv"); e3 = rcsv(OSF / "Experiment 3/data_vs_non_data3.csv")
    for e in (e2, e3): e["w"] = e.word.map(norm_name)
    S = e2[["w", "Semantic_Stroop_Effect", "Percentage_Agreement", "mean_Strength_of_Association"]].rename(
        columns={"Semantic_Stroop_Effect": "effect_exp2", "Percentage_Agreement": "human_top_share", "mean_Strength_of_Association": "human_strength"})
    S = S.merge(e3[["w", "Semantic_Stroop_Effect"]].rename(columns={"Semantic_Stroop_Effect": "effect_exp3"}), on="w", how="outer")
    S["congruent_colour"] = S.w.map(cong.map(lambda a: a[0]))
    assert S.congruent_colour.isin(C11).all(), "congruent colour missing or misspelt"
    S["word"] = [link(x, "keha_stroop") or norm_name(x) for x in S.w]     # Stroop rows stay even if not in the dictionary
    S["half"] = S.word.map(half_of); save(S.drop(columns="w"), "stroop")
    LOG["keha_stroop"] = dict(in_file=len(S), linked=int(S.word.isin(LEX).sum()), not_in_dictionary=int((~S.word.isin(LEX)).sum()))

# ---------- CoDa ----------
rows = [json.loads(l) for f in ["default_train", "default_validation", "default_test"] for l in open(W / f"ext/coda/{f}.jsonl")]
coda = pd.DataFrame([dict(name=r["ngram"], cid=r["class_id"], **dict(zip(C11, r["label"]))) for r in rows]).drop_duplicates("name")   # CoDa order = C11 order (gray = grey)
sp = rcsv(W / "ext/coda/coda_split.csv"); coda["half"] = coda.name.str.lower().map(dict(zip(sp.ngram.str.lower(), sp.half)))
coda = attach(coda, "coda", col="name")
save(keep(coda.assign(mode="ref")[["word", "half", "mode"] + C11]), "ref_dist_coda")
ann = pd.DataFrame([json.loads(l) for l in open(W / "ext/coda/raw_repo/annotations.jsonl")])
ann = ann[ann.included].rename(columns={"gray": "grey"})
ann = ann.merge(coda[["cid", "word", "half"]], left_on="class_id", right_on="cid", how="inner")
A = ann[C11].to_numpy(float); ok = A.sum(1) > 0
ann = ann[ok].assign(**{c: A[ok, j] / A[ok].sum(1) for j, c in enumerate(C11)}).assign(resp=lambda d: d.worker_id.astype(str))
save(keep(ann[["resp", "word", "half"] + C11]), "ref_resp_coda")

# ---------- Sutton ----------
syn = rcsv(W / "lut/data/synonyms_A1.csv"); syn = syn[syn.included]
SW = syn.set_index("name")[[f"bc_{c}" for c in C11]]; SW = SW.div(SW.sum(1), axis=0)
sutton11 = colour_shares                                                      # the one colour-name rule (eval/rules.py)
ss = rcsv(W / "ext/splits/sutton_split.csv"); sh = dict(zip(ss.word, ss.half))
SD = rcsv(W / "ext/sutton2016/sutton_11.csv").assign(half=lambda d: d.word.map(sh))
SD = attach(SD, "sutton"); save(keep(SD.assign(mode="assoc")[["word", "half", "mode"] + C11]), "ref_dist_sutton")
SL = rcsv(W / "ext/sutton2016/sutton_long.csv").assign(half=lambda d: d.word.map(sh))
SL["word"] = [link(x, "sutton_resp") for x in SL.word]; SL = SL.dropna(subset=["word"])
resp = []
for (w, h, name, f) in SL[["word", "half", "name", "freq"]].itertuples(index=False):
    v = sutton11(name)
    if v is None: continue
    resp += [dict(resp=f"{w}_{name}_{i}", word=w, half=h, **dict(zip(C11, v))) for i in range(int(f))]
save(keep(pd.DataFrame(resp)), "ref_resp_sutton")

# ---------- Jonauskaite (main sample = English survey, as the paper) ----------
if MODE == "all":
    sys.path.insert(0, str(W / "ext/jonauskaite2020")); from read_2w6gh import read_wide   # OSF 2w6gh, one row per participant
    J = read_wide(W / "ext/jonauskaite2020/osf_2w6gh/x/DATA.csv")
    J = J[J.lang == "en"]; EMO = sorted({c.split("_")[1] for c in J.columns if c.startswith("black_")})
    tq = SW.loc["turquoise"].to_numpy()
    dist, resp = [], []
    for e in EMO:
        X = (J[[f"{c}_{e}" for c in C11 + ["turquoise"]]] > 0).astype(float).where(J[[f"{c}_{e}" for c in C11 + ["turquoise"]]].notna())
        P = X[[f"{c}_{e}" for c in C11]].to_numpy() + np.outer(X[f"turquoise_{e}"].to_numpy(), tq)
        m = np.nanmean(P, 0); dist.append(dict(word=e, **dict(zip(C11, m / m.sum()))))
        for rid, p in zip(J.user, P):
            if np.isfinite(p).all() and p.sum() > 0: resp.append(dict(resp=str(rid), word=e, **dict(zip(C11, p / p.sum()))))
    JD = attach(pd.DataFrame(dist), "jonauskaite").assign(half="all", mode="assoc")
    save(JD[["word", "half", "mode"] + C11], "ref_dist_jonauskaite")
    JR = pd.DataFrame(resp); JR = JR[JR.word.isin(JD.word)].assign(half="all"); save(JR, "ref_resp_jonauskaite")
    # alternatives (Table 4): native English speakers; per country of origin; the intensity aggregation (parse_jonauskaite.py)
    jl = LOG["jonauskaite"]
    JS = json.loads((W / "ext/jonauskaite2020/samples.json").read_text())     # written by parse_jonauskaite.py: sample → participants
    for alt in ["en_native_prob"] + [f"{k}_prob" for k in JS["countries"]] + ["en_all_intensity"]:
        A = rcsv(W / f"ext/jonauskaite2020/jon_11_{alt}.csv"); A = attach(A.rename(columns={"word": "name"}), "jonauskaite", col="name")
        LOG[f"jonauskaite_alt_{alt}"] = LOG.pop("jonauskaite"); n0 = len(A); A = A.dropna(subset=C11)   # an emotion nobody of a small sample chose: no distribution
        LOG[f"jonauskaite_alt_{alt}"].update(no_distribution=int(n0 - len(A)))
        save(keep(A.assign(half="all", mode="assoc")[["word", "half", "mode"] + C11]), f"alt_dist_jonauskaite_{alt}")
    LOG["jonauskaite"] = dict(jl, participants=int(len(J)), samples=JS["n"], in_earlier_release=JS.get("earlier_release"))

# ---------- gpt-cca (Mukherjee 2026 human ratings; published means + respondent rows) ----------
if MODE == "all":
    G = W / "ext/gptcca/gpt-cca-main/data"
    coords = rcsv(G / "UW71coordinates_long.csv").sort_values("color_index")
    PL = lut(coords[["r255", "g255", "b255"]].to_numpy())                     # 71 × 11
    M = rcsv(G / "uw71_all_concept_ratings.csv", index_col=0)
    GD = pd.DataFrame([dict(word=c, **dict(zip(C11, patch_rule(M.loc[c].to_numpy(), PL)))) for c in M.index])
    GD = attach(GD, "gptcca").assign(half="all", mode="assoc"); save(GD[["word", "half", "mode"] + C11], "ref_dist_gptcca")
    raw = pd.concat([rcsv(G / f) for f in ["uw71_set1_redo_raw.csv", "uw71_set2_raw.csv", "uw71_set3_raw.csv"]])
    raw = raw.dropna(subset=["prompt", "color_index", "response"])
    resp = []                                    # "prompt" holds the concept name; "concept" is its category (authors' notebooks)
    for (sid, c), g in raw.groupby(["subject_id", "prompt"]):
        s = np.full(71, np.nan); s[g.color_index.astype(int).to_numpy()] = g.response.to_numpy()
        if np.isfinite(s).all():
            v = patch_rule(s, PL)
            if np.isfinite(v).all(): resp.append(dict(resp=str(sid), word=c, **dict(zip(C11, v))))
    GR = pd.DataFrame(resp); GR["word"] = [link(x, "gptcca_resp") for x in GR.word]
    save(GR.dropna(subset=["word"]).assign(half="all"), "ref_resp_gptcca")

# ---------- Özbal et al. 2011 gold standard (200 words; each annotator chose 1–3 of the 11 colours, per the paper; vote counts) ----------
# provided by C. Strapparava for this research; reference data only, not redistributed. No respondent rows → no
# human split-half scale for this set.
if MODE == "all":
    rows = []
    for line in (W / "ext/ozbal2011/GoldStandard.txt").read_text(encoding="utf-8").splitlines():
        left, right = line.split("::"); name = left.strip().rsplit(" ", 1)[0]
        v = dict.fromkeys(C11, 0.0)
        for part in right.strip().strip(";").split(";"):
            c, k = part.strip().rsplit(" ", 1); v[c.replace("gray", "grey")] += float(k)
        s = sum(v.values()); rows.append(dict(word=name, **{c: v[c] / s for c in C11}))
    OD = attach(pd.DataFrame(rows), "ozbal").assign(half="all", mode="assoc"); save(OD[["word", "half", "mode"] + C11], "ref_dist_ozbal")

# ---------- NRC (A) single-sense, (C) multi-sense pooled votes ----------
SRC = Path(os.environ.get("WC_NRC", str(Path(__file__).resolve().parents[1] / "ext/nrc/NRC-color-lexicon-senselevel-v0.92.txt")))   # NRC lexicon v0.92 (not redistributed; set WC_NRC to its location)
L = re.compile(r"^(?P<w>.+?)--(?P<s>.*?)\tColour=(?P<c>\S+)\tVotesForThisColour=(?P<v>\d+|None)\s+TotalVotesCast=(?P<n>\d+)\s*$")
recs = collections.defaultdict(lambda: collections.defaultdict(list))
for raw_line in SRC.read_text(encoding="utf-8", errors="replace").splitlines():
    m = L.match(raw_line)
    if m: recs[m["w"]][m["s"]].append((m["c"].lower().replace("gray", "grey"), 0 if m["v"] == "None" else int(m["v"])))
import hashlib
ns = rcsv(W / "ext/splits/nrc_split.csv"); nh = dict(zip(ns.word, ns.half))
def nrc_half(w):                                    # words not in the frozen split (added to the dictionary later): by hash
    return nh.get(w) or ("fit" if int(hashlib.sha256(w.encode()).hexdigest(), 16) % 2 == 0 else "test")
A_rows, C_rows, none_rows = [], [], []
for w, senses in recs.items():
    if len(senses) == 1:
        cols = [c for c, _ in next(iter(senses.values()))]
        if cols == ["none"]: none_rows.append(dict(name=w, none_flag=1))
        else: A_rows.append(dict(name=w, top="|".join(sorted(set(cols)))) ); none_rows.append(dict(name=w, none_flag=0))
    else:
        votes = collections.Counter()
        for r in senses.values():
            for c, v in r:
                if c != "none": votes[c] += v
        if votes:
            mx = max(votes.values()); C_rows.append(dict(name=w, top="|".join(sorted(c for c, v in votes.items() if v == mx))))
for rows_, name in [(A_rows, "nrc_A"), (C_rows, "nrc_C")]:
    D = attach(pd.DataFrame(rows_), name, col="name").assign(mode="assoc"); D["half"] = D.word.map(nrc_half)
    D = D[D.top.str.split("|").map(lambda t: all(c in C11 for c in t))]; save(keep(D[["word", "half", "mode", "top"]]), f"ref_top_{name}")
NA = attach(pd.DataFrame(none_rows), "nrc_A_none", col="name").assign(mode="assoc", half="all")
if MODE == "all": save(NA[["word", "half", "mode", "none_flag"]], "ref_strength_nrc")
LOG["nrc"] = dict(in_file=len(recs))

# ---------- SWOW (R100 balanced; narrow colour-name rule) ----------
if MODE == "all":
    SWOW = pd.read_csv(W / "ext/swow/SWOW-EN18/SWOW-EN.R100.20180827.csv", usecols=["cue", "R1", "R2", "R3"], keep_default_na=False,
                       na_values={"cue": [], "R1": ["NA"], "R2": ["NA"], "R3": ["NA"]})   # SWOW writes a missing response as "NA"
    agg = {}
    for cue, g in SWOW.groupby("cue"):
        rs = pd.concat([g.R1, g.R2, g.R3]).dropna().astype(str); vec = np.zeros(11); n_col = 0
        for r in rs:
            v = colour11(r)
            if v is not None: vec += v; n_col += 1
        agg[cue] = (vec, n_col, len(rs))
    T = pd.DataFrame([dict(name=c, ratio=nc / nt if nt else np.nan, top=("|".join(C11[k] for k in np.flatnonzero(v == v.max())) if nc else None)) for c, (v, nc, nt) in agg.items()])
    T = attach(T, "swow", col="name").assign(mode="assoc", half="all")
    save(T.dropna(subset=["top"])[["word", "half", "mode", "top"]], "ref_top_swow")
    save(T.rename(columns={"ratio": "strength"})[["word", "half", "mode", "strength"]], "ref_strength_swow")

# =====================================================================================================================
# Reference sets added by the inclusion rule for scoring data (all in the full build; half = "all")
# =====================================================================================================================
def top_of(counts):
    """dict colour → count  →  "a|b" (every colour with the largest count), or None when there is no colour count."""
    c = {k: v for k, v in counts.items() if v > 0}
    if not c: return None
    mx = max(c.values()); return "|".join(sorted(k for k, v in c.items() if v == mx))
def gate_log(data, words):
    G = set((W / "norms/estimate/gate_words.txt").read_text().split()); w = set(words)
    LOG[data].update(in_gate=len(w & G), outside_gate=len(w - G))
REF_MODE_WORDS = {}                                                             # data → linked words of referent-mode sets (→ referent word list)

if MODE == "all":
    # ---------- Memory Colors (Norlund et al. 2021): the majority colour of 11 annotators; items with 8+ agreeing ----------
    rows = [json.loads(l) for l in open(W / "ext/memory_colors_norlund2021/memory_colors.jsonl")]
    MC = pd.DataFrame(rows); n_all = len(MC)
    MC = MC[~MC.descriptor.str.contains("inside of|outside of")]                # a part of the object, not the object
    MC = MC.assign(name=MC["item"], top=MC["label"].str.lower().str.replace("gray", "grey"))
    assert MC.top.isin(C11).all()
    MC = attach(MC[["name", "top"]], "memcol", col="name").assign(half="all", mode="ref")
    LOG["memcol"].update(items=n_all, part_items_dropped=n_all - LOG["memcol"]["in_file"]); gate_log("memcol", MC.word)
    save(MC[["word", "half", "mode", "top"]], "ref_top_memcol"); REF_MODE_WORDS["memcol"] = sorted(MC.word)

    # ---------- Nadler et al. 2025, Study I: one of 12 colour words for each concept ("MOST resembles") ----------
    ND = pd.read_csv(W / "ext/nadler2025_color_metaphor/color_word_survey_loop_data.csv", dtype=str, keep_default_na=False, na_values=[""])
    qtext = ND.iloc[0]                                                          # row 0 = question text, row 1 = import id (Qualtrics)
    QCOL = {str(qtext[c]).rsplit(": ", 1)[-1]: c for c in ND.columns
            if "MOST resembles" in str(qtext[c]) and "[Field" not in str(qtext[c])}   # chosen by the question text: some
    assert len(QCOL) == 34, len(QCOL)                                           # column names have norm / opp swapped; "[Field-n]" = pseudowords
    IN_PERSON = {"CM012", "cm0021", "cm022", "CM023", "CM024", "cm026", "CM027", "CM028", "CM029", "CM030", "CM031", "CM032", "CM033",
                 "CM034", "CM035", "CM036", "CM038", "CMO39", "CM041", "CM037", "CM001", "CN002", "CM003", "CM004", "CM005", "CM006",
                 "CM007", "CM008", "CM009", "CM010", "CM011", "cm013", "CM014", "CM015", "CM016", "CM017", "CM018", "CM019", "CM020",
                 "CM025"}                                                       # the authors' notebook (Study I/color_word_survey_loop.ipynb, commit 282080dd), cell 3
    in_person = ND["ProlificID"].isin(IN_PERSON).to_numpy()                     # read in memory to drop these rows only; never stored or printed
    ND = ND.loc[~in_person, list(QCOL.values()) + [f"Ishihara plate {k}" for k in range(1, 14)]].iloc[2:].reset_index(drop=True)
    ISH = dict(zip(range(1, 14), [12, 8, 29, 5, 3, 15, 74, 6, 45, 5, 7, 16, 73]))
    def ishihara(row):                                                          # share of the plates answered with a whole number that are right
        ok = tot = 0
        for k, right in ISH.items():
            try: v = int(row[f"Ishihara plate {k}"])
            except (ValueError, TypeError): continue
            tot += 1; ok += (v == right)
        return ok / tot if tot else np.nan
    score = ND.apply(ishihara, axis=1).to_numpy()
    seeing = ND[np.isfinite(score) & (score > 0.99)].reset_index(drop=True)    # the notebook's "colorseeing" group
    N12 = C11 + ["turquoise"]; tq = SW.loc["turquoise"].to_numpy()
    dist, resp = [], []
    for term, col in QCOL.items():
        a = seeing[col].dropna().str.lower().str.replace("gray", "grey")
        assert a.isin(N12).all(), term
        P = np.stack([(a == c).to_numpy(float) for c in C11], 1) + np.outer((a == "turquoise").to_numpy(float), tq)
        dist.append(dict(name=term, n=len(a), **dict(zip(C11, P.mean(0)))))
        resp += [dict(resp=str(i), name=term, **dict(zip(C11, p))) for i, p in zip(a.index, P)]   # i = row number after the filters
    NDd = attach(pd.DataFrame(dist), "nadler", col="name").assign(half="all", mode="assoc")
    LOG["nadler"].update(rows_after_in_person=int(len(ND)), in_person_dropped=int(in_person.sum()), colour_seeing=int(len(seeing)),
                         answered_a_word_question=int(seeing[list(QCOL.values())].notna().any(axis=1).sum()),
                         answers_per_word_min=int(NDd.n.min()), answers_per_word_max=int(NDd.n.max()))
    save(NDd[["word", "half", "mode"] + C11], "ref_dist_nadler")
    NR = pd.DataFrame(resp); NR["word"] = NR.name.map(dict(zip(NDd.name, NDd.word)))
    save(NR.dropna(subset=["word"]).assign(half="all")[["resp", "word", "half"] + C11], "ref_resp_nadler")

    # ---------- Goodhew & Kidd 2017, Experiment 1B (non-synaesthetes): reports per colour category, Table 5 ----------
    GK = rcsv(W / "ext/goodhew_kidd2017/table5_nonsyn.csv")
    S18 = np.stack([colour_shares(c) for c in GK.columns[1:]])                  # 18 categories → 11 colours (every one converts)
    X = GK[GK.columns[1:]].to_numpy(float) @ S18
    GKd = pd.DataFrame(X / X.sum(1, keepdims=True), columns=C11).assign(name=GK.word)
    GKd = attach(GKd, "goodhew", col="name").assign(half="all", mode="assoc")
    GK_N = 24                                                                   # 25 non-synaesthetes, one removed (paper, section 3.1)
    GKd["strength"] = X.max(1)[GKd.index] / GK_N                                # reports of the top colour / participants
    LOG["goodhew"].update(reports=int(GK[GK.columns[1:]].to_numpy().sum()), participants=GK_N)
    save(GKd[["word", "half", "mode"] + C11], "ref_dist_goodhew"); save(GKd[["word", "half", "mode", "strength"]], "ref_strength_goodhew")

    # ---------- USF free association norms (Nelson, McEvoy & Schreiber): first response; narrow colour-name rule ----------
    rows = []
    for f in sorted((W / "ext/usf_norms").glob("Cue_Target_Pairs.*")):
        for line in f.read_text(encoding="latin-1").splitlines():
            q = [x.strip() for x in line.split(",")]
            if len(q) > 5 and q[:2] != ["CUE", "TARGET"] and q[0] != "" and not line.startswith("<"): rows.append(q[:5])   # the word "cue" is a cue too
    U = pd.DataFrame(rows, columns=["cue", "target", "normed", "G", "P"]).assign(G=lambda d: pd.to_numeric(d.G), P=lambda d: pd.to_numeric(d.P))
    assert (U.groupby("cue").G.nunique() == 1).all()                            # #G = people who answered the cue
    U["b"] = U.target.map(basic_of); agg = []
    for cue, g in U.groupby("cue", sort=True):
        c = g.dropna(subset=["b"]).groupby("b").P.sum().to_dict()
        agg.append(dict(name=cue, strength=sum(c.values()) / g.G.iloc[0], top=top_of(c)))
    UT = attach(pd.DataFrame(agg), "usf", col="name").assign(half="all", mode="assoc")
    LOG["usf"].update(cues_with_colour=int(UT.top.notna().sum()), listed_responses="given by two or more people")
    save(UT.dropna(subset=["top"])[["word", "half", "mode", "top"]], "ref_top_usf")
    save(UT[["word", "half", "mode", "strength"]], "ref_strength_usf")

    # ---------- ColorConceptBench (Ruan et al. 2026): the authors' UW-71 distribution per concept → patch rule ----------
    CB = W / "ext/colorconceptbench"
    lab = pd.read_csv(CB / "UW71lab.csv", header=None).to_numpy(float)
    assert np.abs(lab - coords[["L", "a", "b"]].to_numpy(float)).max() == 0     # the same 71 patches, in the same order, as gpt-cca → PL
    rows = []
    for f in sorted((CB / "uw71").glob("*/*_uw71_distribution.json")):
        j = json.loads(f.read_text()); v = patch_rule(np.asarray(j["uw71_distribution"], float), PL)
        rows.append(dict(name=j["concept"], category=f.parent.name, **dict(zip(C11, v))))
    CC = pd.DataFrame(rows); assert len(CC) == 1281, len(CC)
    no_val = int(CC[C11].isna().any(axis=1).sum()); CC = CC.dropna(subset=C11)
    CC = attach(CC, "ccb", col="name").assign(half="all", mode="ref")
    LOG["ccb"].update(no_value=no_val); gate_log("ccb", CC.word)
    save(CC[["word", "half", "mode"] + C11], "ref_dist_ccb"); REF_MODE_WORDS["ccb"] = sorted(CC.word)

    # ---------- ImageNetVC, colour questions about the whole object ----------
    IV = pd.read_csv(W / "ext/imagenetvc/color.csv", keep_default_na=False)
    IV = IV[[whole_object_question(c, q) for c, q in zip(IV.category, IV.question)]]
    def ivc_colours(a):                                                         # an answer → the top colour(s) of its 11 shares
        v = colour_shares(a); return None if v is None else [C11[k] for k in np.flatnonzero(v == v.max())]
    agg = []
    for cat, g in IV.groupby("category", sort=True):
        cols = [ivc_colours(a) for a in g.answer]; assert all(c is not None for c in cols), cat
        agg.append(dict(name=cat, top="|".join(sorted({c for cc in cols for c in cc}))))   # questions of one category that differ → every answer counts
    IVt = attach(pd.DataFrame(agg), "imagenetvc", col="name").assign(half="all", mode="ref")
    LOG["imagenetvc"].update(questions=int(len(IV)), categories=int(IV.category.nunique())); gate_log("imagenetvc", IVt.word)
    save(IVt[["word", "half", "mode", "top"]], "ref_top_imagenetvc"); REF_MODE_WORDS["imagenetvc"] = sorted(IVt.word)

    # ---------- feature production norms, one set per source: a basic colour name listed as a feature ----------
    def feature_norms(F, data):
        """F: concept, feature (a colour name or not), freq (people who listed it), n (people who saw the concept).
        Sense tags are stripped; two entries that are one word add up (frequencies and n)."""
        F = F.assign(concept=F.concept.map(strip_sense_tag), b=F.feature.map(basic_of))
        n = F.drop_duplicates(["concept", "entry", "n"]).groupby("concept").n.sum(); agg = []   # an entry normed twice: both groups
        for cpt, g in F.groupby("concept", sort=True):
            c = g.dropna(subset=["b"]).groupby("b").freq.sum().to_dict()
            agg.append(dict(name=cpt, strength=sum(c.values()) / n[cpt], top=top_of(c)))
        T = attach(pd.DataFrame(agg), data, col="name").assign(half="all", mode="ref")
        LOG[data].update(concepts_with_colour=int(T.top.notna().sum())); gate_log(data, T.dropna(subset=["top"]).word)   # gate counts: concepts with a colour
        save(T.dropna(subset=["top"])[["word", "half", "mode", "top"]], f"ref_top_{data}")
        save(T[["word", "half", "mode", "strength"]], f"ref_strength_{data}"); REF_MODE_WORDS[data] = sorted(T.dropna(subset=["top"]).word)
    MR = pd.read_csv(W / "ext/mcrae2005/x/McRae-BRM-InPress/CONCS_FEATS_concstats_brm.txt", sep="\t", keep_default_na=False)
    feature_norms(pd.DataFrame(dict(concept=MR.Concept, entry=MR.Concept, freq=pd.to_numeric(MR.Prod_Freq), n=30,   # 30 people per concept
                                    feature=[f[3:] if f.startswith("is_") else "" for f in MR.Feature])), "featnorms_mcrae")
    BU = pd.read_excel(W / "ext/buchanan2019/final_words_2017.xlsx", keep_default_na=False, na_values=[""])
    for src, data in [("b", "featnorms_buchanan"), ("v", "featnorms_vinson")]:  # the combined file's rows of each source; `feature` as listed
        g = BU[BU["where"] == src]
        feature_norms(pd.DataFrame(dict(concept=g.cue.astype(str), entry=g.cue.astype(str), feature=g.feature.astype(str),
                                        freq=pd.to_numeric(g.frequency_feature), n=pd.to_numeric(g.n))), data)

    # ---------- Binder et al. 2016: mean rating (0–6) of "having a characteristic or defining color"; nouns ----------
    BI = pd.read_excel(W / "ext/binder2016/r/WordSet1_Ratings.xlsx", keep_default_na=False, na_values=["", "na"])
    BI = BI[BI.WC == 1].assign(name=lambda d: d.Word.astype(str), strength=lambda d: pd.to_numeric(d.Color))
    BI = attach(BI[["name", "strength"]].dropna(), "binder", col="name").assign(half="all", mode="ref"); gate_log("binder", BI.word)
    save(BI[["word", "half", "mode", "strength"]], "ref_strength_binder")

    # referent-mode reference words (CoDa included): the referent word list reads this file
    REF_MODE_WORDS["coda"] = sorted(coda.word)
    (OUT / "ref_mode_words.json").write_text(json.dumps(REF_MODE_WORDS, indent=0))

# ---------- norms, colour names, logs ----------
bry = pd.read_excel(W / "norms/brysbaert2014_concreteness_ESM1.xlsx", keep_default_na=False, na_values=[""]); bry["word"] = bry.Word.astype(str).str.strip().str.lower()
sub = pd.read_excel(W / "ext/subtlexus/SUBTLEX-US frequency list with PoS and Zipf information.xlsx", keep_default_na=False, na_values=[""], usecols=["Word", "Zipf-value"])
sub["word"] = sub.Word.astype(str).str.strip().str.lower(); zipf = sub.drop_duplicates("word").set_index("word")["Zipf-value"]
ZIPF0 = np.log10(1 / ((51e6 + 74286) / 1e6)) + 3                                # Zipf of a word with count 0 (SUBTLEX-US size)
lexw = sorted(LEX); conc = bry.drop_duplicates("word").set_index("word")["Conc.M"]
pd.DataFrame({"word": lexw, "concreteness": conc.reindex(lexw).to_numpy(), "zipf": zipf.reindex(lexw).fillna(ZIPF0).to_numpy()}).to_parquet(OUT / "norms.parquet")
(OUT / "colour_words.txt").write_text("\n".join(C11 + ["gray"] + [f"{m} {c}" for m in sorted(MODS) for c in C11]) + "\n")
(OUT / "input_log.json").write_text(json.dumps(dict(mode=MODE, **LOG), indent=1))
pd.DataFrame(LINKS, columns=["data", "name", "dictionary_word", "rule"]).drop_duplicates().to_csv(OUT / "name_links.csv", index=False)
print(f"mode {MODE} → {OUT}"); print(json.dumps(LOG, indent=1)); print(f"name links (noun lemma / ambiguous / faulty singular): {len(set(LINKS))}")
