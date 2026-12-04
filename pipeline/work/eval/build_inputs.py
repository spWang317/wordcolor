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
sys.path.insert(0, str(Path(__file__).parent)); from rules import C11, MODS, norm_name, basic_of, colour_shares, link as _link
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
    J = pd.read_csv(W / "ext/jonauskaite2020/raw/888_ColourEmotion_30countries_Data_Wide_v1.0.csv", low_memory=False)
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
    for alt in ["en_native_prob", "gb_prob", "nz_prob", "us_prob", "en_all_intensity"]:
        A = rcsv(W / f"ext/jonauskaite2020/jon_11_{alt}.csv"); A = attach(A.rename(columns={"word": "name"}), "jonauskaite", col="name")
        LOG[f"jonauskaite_alt_{alt}"] = LOG.pop("jonauskaite")
        save(keep(A.assign(half="all", mode="assoc")[["word", "half", "mode"] + C11]), f"alt_dist_jonauskaite_{alt}")
    LOG["jonauskaite"] = jl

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
