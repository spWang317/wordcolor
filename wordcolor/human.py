"""Human data: published word–colour data sets, converted to the dictionary's 11 colours with the rules used when the
dictionary was scored. Only CoDa is distributed with the dictionary. Every other set stays with its publisher: you
download it once into the human-data folder (see `human_status()` for where from and where to), and it is read there.

Two kinds of set
  distribution sets  a share for each of the 11 colours per word, with the number of respondents (n)
  top-colour sets    NRC and SWOW give only the most frequent colour of a word. They are never averaged with the
                     distribution sets: read as a distribution they would say "100% that colour".
Names in a data set are linked to dictionary words by one rule: the exact form, else the single noun lemma that is a
dictionary word (plural → singular); a name with two candidates is not linked.
"""
import collections, hashlib, json, re
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd
from . import data as D
from .core import COLOURS, _jsd, resolve

C = COLOURS
SETS = {
 "coda": dict(label="CoDa (Paik et al., 2021)", mode="ref", kind="dist", get="bundled", folder="coda",
    where="https://github.com/nala-cub/coda", terms="Apache-2.0. Distributed with the dictionary, unchanged.",
    asked="rate how common each of the 11 colours is for the object",
    files={"default_train.jsonl": "72ed83901c3b38d72651758fc237610782e523268c7e9f17a803de88f533caf1",
           "default_validation.jsonl": "6a387349f66c7d04b3d3059e4d1e7d52aea16e251a53e80f18d495d1d0c5fc1e",
           "default_test.jsonl": "2e1271cb99f4d2989a32bcc9a4d39f01680c15523476dbf01f6cd19e3f14f8aa",
           "annotations.jsonl": "3cf9c4e85264712a907cf3a2947bf34a0016483b980e11c8cef5eec3a1aa5bd0"}),
 "keha": dict(label="Keha et al. (2026)", mode="assoc", kind="dist", get="download", folder="keha",
    where="https://osf.io/twqys/", terms="No licence statement on the OSF project (the article is CC BY 4.0).",
    asked="pick the one colour most associated with the word",
    how="From the OSF project, download Supplementary/Full_Item-Level_Data.xlsx.",
    files={"Full_Item-Level_Data.xlsx": "9d041fe97addcff88dc548dc7cbcf0b874367f3dc384eb9074320a770e06b425"}),
 "gptcca": dict(label="gpt-cca (Mukherjee et al., 2026)", mode="assoc", kind="dist", get="download", folder="gptcca",
    where="https://github.com/SchlossVRL/gpt-cca", terms="MIT for the code; the repository has no statement about the data.",
    asked="rate 71 colour patches for the concept (patches converted to the 11 colours with the dictionary's lookup table)",
    how="From the repository's data/ folder, download the five files listed.",
    files={"UW71coordinates_long.csv": "e76afa2076d5108adc75303cceecf76866083795891c810f4283a147d1056c0b",
           "uw71_all_concept_ratings.csv": "3402b25742dce02746592e9a5d027ba4fbb0d6b04e54759b9b46e1598435c7d6",
           "uw71_set1_redo_raw.csv": "1a41fc5c35b7fe8d45c1c836cf1317df784d592d30241adbb7a1e40d3dfceaf4",
           "uw71_set2_raw.csv": "55b3a477ef5051a2fe4e928a633ed55b81043924e2be7c7222460e9483a55f5a",
           "uw71_set3_raw.csv": "520528435bf5ece0ed64efc11ea2812896b13644184f4c4676b534b78211c358"}),
 "jonauskaite": dict(label="Jonauskaite et al. (2020)", mode="assoc", kind="dist", get="download", folder="jonauskaite",
    where="https://www.swissubase.ch/en/catalogue/studies/13018", terms="Academic research and teaching only; needs an account and agreement to the contract.",
    asked="choose the emotions that go with each colour term (turned round here: colours per emotion; English survey)",
    how="Download the data set and put the wide-format CSV here.",
    files={"888_ColourEmotion_30countries_Data_Wide_v1.0.csv": "b25257806512e4e7be52ee9a8505ac2fa4f06e24ddd7651105e5bca3a27a703b"}),
 "sutton": dict(label="Sutton & Altarriba (2016)", mode="assoc", kind="dist", get="download", folder="sutton",
    where="https://doi.org/10.3758/s13428-015-0598-8", terms="Published article (Springer); no open licence stated. The table is read from your copy of the PDF.",
    asked="name the first colour that comes to mind",
    how="Save the article PDF in the folder (Appendix 1, Table 6 is read from it; needs the package pymupdf).",
    files={"sutton2016.pdf": "cf010a4df25490fa465cd3a350e4bd01b9cb50d6a7a6d8c1f976737bd6db69a0"}),
 "nrc": dict(label="NRC Word–Colour Association Lexicon v0.92 (Mohammad, 2011)", mode="assoc", kind="top", get="download", folder="nrc",
    where="https://saifmohammad.com/WebPages/lexicons.html", terms="Free for research; commercial use by arrangement; do not redistribute.",
    asked="which colour is associated with this sense of the word (3–5 annotators per sense)",
    how="Request the lexicon on the page and put the sense-level file here.",
    files={"NRC-color-lexicon-senselevel-v0.92.txt": "bdebe20111070de146dda3ec58e09a50af44b2591d240c188a214e095b924899"}),
 "swow": dict(label="SWOW-EN (De Deyne et al., 2019)", mode="assoc", kind="top", get="download", folder="swow",
    where="https://smallworldofwords.org/en/project/research", terms="CC BY-NC-ND 3.0.",
    asked="free association: the first three words that come to mind (colour words among them are counted)",
    how="Download the English data (2018 release) and put the R100 file here.",
    files={"SWOW-EN.R100.20180827.csv": "d74cbb7fe857d7be49ea0109164eaa48d95bef6584fb760230ac8564cd0d5056"}),
}
DIST = [k for k, v in SETS.items() if v["kind"] == "dist"]; TOP = [k for k, v in SETS.items() if v["kind"] == "top"]
WHY_TOP_ONLY = ("NRC and SWOW are not averaged with the distribution sets: each gives only a word's most frequent colour "
                "(NRC: 3–5 annotators per sense; SWOW: the few colour words among free associations), so as a distribution "
                "they would read \"100% that colour\".")

class HumanDataMissing(RuntimeError): pass

def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def _dir(k):
    """A set that comes with the dictionary is read from the dictionary folder; the others from the human-data folder."""
    s = SETS[k]; return (D.data_dir() / "human" if s["get"] == "bundled" else D.human_dir()) / s["folder"]
def _same(k): return _sutton_same if k == "sutton" else None

def set_state(k, adopt=True):
    """present: every file is there and is the file the dictionary was scored with · different: a file is there under the
    expected name with other content (it is not used) · missing. With adopt, a downloaded file that has the expected
    content under another name, or inside an archive, is first given its expected name."""
    s = SETS[k]; d = _dir(k); same = _same(k)
    if adopt: D.adopt(d, s["files"], same)
    st = [D.file_state(d, f, h, (lambda q: same(q, f)) if same else None) for f, h in s["files"].items()]
    return "missing" if "missing" in st else "different" if "different" in st else "present"

def human_status(check_hash=True):
    """One row per data set: its state (present · missing · different), where to get it, under what terms, where to put it."""
    rows = []
    for k, s in SETS.items():
        rows.append(dict(dataset=k, label=s["label"], mode=s["mode"], kind=s["kind"], state=set_state(k), get=s["get"], where=s["where"],
                         terms=s["terms"], put_in=str(_dir(k)), files=", ".join(s["files"]), how=s.get("how", "")))
    return pd.DataFrame(rows)

def _need(k):
    s = SETS[k]; d = _dir(k); state = set_state(k)
    if state == "missing":
        miss = [f for f in s["files"] if not (d / f).exists()]
        raise HumanDataMissing(f"{s['label']} is not in the human-data folder (missing: {', '.join(miss)}).\n  Get it from: {s['where']}\n"
                               f"  Terms: {s['terms']}\n  Put it in: {d}\n  {s.get('how', '')}")
    if state == "different":
        raise HumanDataMissing(f"{s['label']}: a file in {d} is not the file the dictionary was scored with (its content differs), so it is not used.\n"
                               f"  Replace it with the file from: {s['where']}")
    return d

# ---------- shared rules (the same as the scoring inputs) ----------
MODS = {"light", "dark", "pale", "bright", "deep", "pastel", "dull", "muted", "vivid", "medium", "very", "faded",
        "dusty", "soft", "rich", "neon", "hot", "baby", "royal", "dirty"}
SPELL = {"caterpiller": "caterpillar", "hand granade": "hand grenade", "hippopatumus": "hippopotamus",
         "fireengine": "fire engine", "handgrenade": "hand grenade", "stopsign": "stop sign"}
def norm_name(s):
    s = re.sub(r"\s+", " ", str(s).replace("_", " ").strip().lower()); return SPELL.get(s, s)
def basic_of(name):
    """a colour name → basic colour: a basic name, or modifiers + a basic name ("dark blue"); else None."""
    t = norm_name(name).replace("gray", "grey").split()
    if len(t) == 1 and t[0] in C: return t[0]
    if len(t) >= 2 and t[-1] in C and all(x in MODS for x in t[:-1]): return t[-1]
    return None
@lru_cache(None)
def _names(): return pd.read_csv(D.check() / "colour_names.csv", keep_default_na=False).set_index("name")[C].astype(float)
def colour_shares(name):
    """a colour name → 11 shares: a basic colour, or a listed colour name split by its shares; else None."""
    b = basic_of(name)
    if b is not None:
        v = np.zeros(11); v[C.index(b)] = 1; return v
    n = norm_name(name).replace("gray", "grey"); T = _names()
    return T.loc[n].to_numpy() if n in T.index else None
def _one_hot(name):
    b = basic_of(name)
    if b is None: return None
    v = np.zeros(11); v[C.index(b)] = 1; return v
@lru_cache(None)
def _lex(): return frozenset(D.values("assoc").index)
_M = []
def link(name, data=""):
    """dictionary word or None."""
    s = norm_name(name); lex = _lex()
    if s in lex: return s
    if not _M:
        try:
            wn = D.wordnet(); import wn.morphy; _M.append(wn.morphy.Morphy(wn.Wordnet("oewn:2024")))
        except Exception as e:
            raise HumanDataMissing("Linking data-set names to dictionary words needs the package `wn` and Open English WordNet 2024:\n"
                                   "  pip install wn\n  python -m wn download oewn:2024") from e
    cands = sorted(c for c in _M[0](s, "n").get("n", set()) if c in lex and c != s)
    if len(cands) == 1: return cands[0]
    if len(cands) > 1 or data != "coda": return None
    for cand in [s[:-1] if s.endswith("e") else None, s + "s", s[:-2] + "f" if s.endswith("ve") else None]:   # CoDa's faulty singulars
        if cand and cand in lex: return cand
    return None
def attach(df, data, col="word"):
    """link every name; two names for one word: keep the exact form."""
    names = df[col].tolist(); w = [link(x, data) for x in names]
    df = df.assign(word=w, _exact=[norm_name(x) == y for x, y in zip(names, w)])
    df = df[df.word.notna()].sort_values("_exact", ascending=False, kind="stable")
    return df.drop_duplicates("word").drop(columns="_exact")
@lru_cache(None)
def _lut():
    from scipy.interpolate import RegularGridInterpolator
    z = np.load(D.check() / "lut_merged.npz"); g = z["grid"].astype(float)
    fs = [RegularGridInterpolator((g, g, g), z["probs"][..., k]) for k in range(11)]
    return lambda rgb: np.stack([f(np.asarray(rgb, float)) for f in fs], -1)
def _patch_rule(scores, patch_lut):
    s = np.clip(np.asarray(scores, float), 0, None); v = s @ patch_lut; tot = v.sum()
    return v / tot if tot > 0 else np.full(11, np.nan)                                  # no positive rating = no value
def _rcsv(f, **k): return pd.read_csv(f, keep_default_na=False, na_values=["", "NA", "NaN"], **k)

# ---------- converters: official files → (table of word + 11 shares + n) or (word, top colours) ----------
def _coda(d):
    rows = [json.loads(l) for f in ["default_train", "default_validation", "default_test"] for l in open(d / f"{f}.jsonl")]
    T = pd.DataFrame([dict(name=r["ngram"], cid=r["class_id"], **dict(zip(C, r["label"]))) for r in rows]).drop_duplicates("name")
    T = attach(T, "coda", col="name")
    ann = pd.DataFrame([json.loads(l) for l in open(d / "annotations.jsonl")]); ann = ann[ann.included].rename(columns={"gray": "grey"})
    ann = ann[ann[C].to_numpy(float).sum(1) > 0]; n = ann.groupby("class_id").worker_id.nunique()
    return T.assign(n=T.cid.map(n))[["word"] + C + ["n"]]
def _keha(d):
    t = pd.read_excel(d / "Full_Item-Level_Data.xlsx", sheet_name="Trials RGB+colors Associations", header=None)
    cols = [j for j in range(t.shape[1]) if str(t.iloc[1, j]).strip() == "Color" and str(t.iloc[1, j + 1]).strip() == "Rate"]
    def key(rgb):
        try: return tuple(int(float(x)) for x in rgb)
        except (TypeError, ValueError): return None
    seen = collections.defaultdict(collections.Counter)                                  # an RGB value → the colour name it usually carries
    for j in cols:
        blk = t.iloc[2:, [j, j + 3, j + 4, j + 5]].dropna()
        for name, *rgb in blk.itertuples(index=False):
            b = str(name).strip().lower().replace("gray", "grey")
            if b in C and key(rgb) is not None: seen[key(rgb)][b] += 1
    rgb_name = {k: v.most_common(1)[0][0] for k, v in seen.items()}
    rows = []
    for j in cols:
        blk = t.iloc[2:, [j, j + 3, j + 4, j + 5]].dropna(subset=[j]); cnt = collections.Counter()
        for name, *rgb in blk.itertuples(index=False):
            b = str(name).strip().lower().replace("gray", "grey")
            if b not in C: b = rgb_name.get(key(rgb))                                    # a mistyped name: the colour of its RGB
            if b: cnt[b] += 1
        n = sum(cnt.values()); rows.append(dict(word=str(t.iloc[0, j]), n=n, **{c: cnt[c] / n for c in C}))
    return attach(pd.DataFrame(rows), "keha")[["word"] + C + ["n"]]
def _gptcca(d):
    coords = _rcsv(d / "UW71coordinates_long.csv").sort_values("color_index"); PL = _lut()(coords[["r255", "g255", "b255"]].to_numpy())
    M = _rcsv(d / "uw71_all_concept_ratings.csv", index_col=0)
    T = attach(pd.DataFrame([dict(word=c, **dict(zip(C, _patch_rule(M.loc[c].to_numpy(), PL)))) for c in M.index]), "gptcca")
    raw = pd.concat([_rcsv(d / f, low_memory=False) for f in ["uw71_set1_redo_raw.csv", "uw71_set2_raw.csv", "uw71_set3_raw.csv"]]).dropna(subset=["prompt", "color_index", "response"])
    resp = []                                                                            # a respondent counts if all 71 patches are rated
    for (sid, c), g in raw.groupby(["subject_id", "prompt"]):
        sc = np.full(71, np.nan); sc[g.color_index.astype(int).to_numpy()] = g.response.to_numpy()
        if np.isfinite(sc).all() and np.isfinite(_patch_rule(sc, PL)).all(): resp.append((str(sid), link(c, "gptcca")))
    R = pd.DataFrame(resp, columns=["resp", "word"]).dropna(); n = R.groupby("word").resp.nunique()
    return T.assign(n=T.word.map(n))[["word"] + C + ["n"]]
def _jonauskaite(d):
    J = pd.read_csv(d / "888_ColourEmotion_30countries_Data_Wide_v1.0.csv", low_memory=False); J = J[J.lang == "en"]
    EMO = sorted({c.split("_")[1] for c in J.columns if c.startswith("black_")}); tq = _names().loc["turquoise"].to_numpy(); rows = []
    for e in EMO:
        cols = [f"{c}_{e}" for c in C + ["turquoise"]]; X = (J[cols] > 0).astype(float).where(J[cols].notna())
        P = X[cols[:11]].to_numpy() + np.outer(X[cols[11]].to_numpy(), tq); m = np.nanmean(P, 0)
        ok = np.isfinite(P).all(1) & (np.nan_to_num(P).sum(1) > 0)
        rows.append(dict(word=e, n=int(J.user[ok].nunique()), **dict(zip(C, m / m.sum()))))
    return attach(pd.DataFrame(rows), "jonauskaite")[["word"] + C + ["n"]]
def _sutton_rows(pdf):
    """Appendix 1, Table 6 of the article as rows (word, colour name, frequency)."""
    try: import fitz
    except ImportError as e: raise HumanDataMissing("Reading the Sutton & Altarriba table needs the package pymupdf: pip install pymupdf") from e
    doc = fitz.open(pdf); toks = []
    for i in range(6, 26): toks += [l.strip() for l in doc[i].get_text().split("\n") if l.strip()]
    s = toks.index("Table 6"); e = toks.index("Table 7") if "Table 7" in toks else len(toks); toks = toks[s:e]
    SKIP = {"Table 6", "(continued)", "Table 6 (continued)", "Word", "Color", "Freq", "%", "Appendix 1", "Appendix 2",
            "Color associations for the negative and positive emotion and", "emotion-laden words",
            "Negative Emotion", "Positive Emotion", "Negative Emotion-Laden", "Positive Emotion-Laden"}
    toks = [t for t in toks if t not in SKIP and not t.startswith("Table 6") and not t.startswith("Behav Res")
            and not (re.fullmatch(r"\d{3}", t) and 686 <= int(t) <= 728)]
    PCT = lambda t: re.fullmatch(r"\d+(\.\d+)? ?%", t) is not None; isint = lambda t: re.fullmatch(r"\d+", t) is not None
    rows, word, i = [], None, 0
    while i < len(toks):
        t = toks[i]
        if i + 2 < len(toks) and isint(toks[i + 1]) and (PCT(toks[i + 2]) or (isint(toks[i + 2]) and not isint(t))):
            rows.append((word, t.lower(), int(toks[i + 1]))); i += 3
        elif i + 3 < len(toks) and isint(toks[i + 2]) and PCT(toks[i + 3]): word = t.lower(); i += 1
        else: i += 1
    return pd.DataFrame(rows, columns=["word", "name", "freq"]).dropna()
SUTTON_TABLE = "890f584472bb92f19cf61294a1de65476a06c36bdf5c8e8f8f534194852515f3"          # sha256 of the table read from the article (rows as CSV)
def _sutton_table_sha(pdf): return hashlib.sha256(_sutton_rows(pdf).to_csv(index=False).encode()).hexdigest()
def _sutton_same(pdf, name=None):
    """Copies of the article's PDF differ in their bytes from one download to the next; a copy is the expected file if
    the table read from it is the table the dictionary was scored with."""
    try: import fitz
    except ImportError: return None                      # cannot be read yet (the package comes with the Setup step)
    try: return _sutton_table_sha(pdf) == SUTTON_TABLE
    except Exception: return False
def _sutton(d):
    L = _sutton_rows(d / "sutton2016.pdf"); out = []
    for w, g in L.groupby("word", sort=False):
        v = np.zeros(11); used = 0
        for name, f in zip(g.name, g.freq):
            m = colour_shares(name.strip())
            if m is not None: v += f * m; used += f
        if used: out.append(dict(word=w, n=used, **{c: v[k] / used for k, c in enumerate(C)}))
    return attach(pd.DataFrame(out), "sutton")[["word"] + C + ["n"]]
def _nrc(d):
    L = re.compile(r"^(?P<w>.+?)--(?P<s>.*?)\tColour=(?P<c>\S+)\tVotesForThisColour=(?P<v>\d+|None)\s+TotalVotesCast=(?P<n>\d+)\s*$")
    recs = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in (d / "NRC-color-lexicon-senselevel-v0.92.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        m = L.match(line)
        if m: recs[m["w"]][m["s"]].append((m["c"].lower().replace("gray", "grey"), 0 if m["v"] == "None" else int(m["v"])))
    one, many = [], []
    for w, senses in recs.items():
        if len(senses) == 1:
            cols = [c for c, _ in next(iter(senses.values()))]
            if cols != ["none"]: one.append(dict(name=w, top="|".join(sorted(set(cols))), senses="one"))
        else:
            votes = collections.Counter()
            for r in senses.values():
                for c, v in r:
                    if c != "none": votes[c] += v
            if votes:
                mx = max(votes.values()); many.append(dict(name=w, top="|".join(sorted(c for c, v in votes.items() if v == mx)), senses="several"))
    out = []
    for rows in (one, many):                                                             # linked separately, as in the scoring inputs
        T = attach(pd.DataFrame(rows), "nrc", col="name"); out.append(T[T.top.str.split("|").map(lambda t: all(c in C for c in t))])
    T = pd.concat(out); return T[~T.word.duplicated(keep="first")][["word", "top", "senses"]]
def _swow(d):
    S = pd.read_csv(d / "SWOW-EN.R100.20180827.csv", usecols=["cue", "R1", "R2", "R3"], keep_default_na=False,
                    na_values={"cue": [], "R1": ["NA"], "R2": ["NA"], "R3": ["NA"]})
    L = pd.concat([S[["cue", r]].rename(columns={r: "r"}) for r in ("R1", "R2", "R3")]).dropna()
    uniq = {r: basic_of(r) for r in L.r.astype(str).unique()}; L["b"] = L.r.astype(str).map(uniq); L = L.dropna(subset=["b"])
    cnt = L.groupby(["cue", "b"]).size().unstack(fill_value=0).reindex(columns=C, fill_value=0)
    top = cnt.apply(lambda v: "|".join(c for c in C if v[c] == v.max()), axis=1)
    cues = sorted(S.cue.unique())                                                        # every cue is linked, then those without a colour word dropped
    T = attach(pd.DataFrame({"name": cues, "top": top.reindex(cues).to_numpy(), "n": cnt.sum(axis=1).reindex(cues).to_numpy()}), "swow", col="name")
    return T.dropna(subset=["top"])[["word", "top", "n"]]
_CONV = dict(coda=_coda, keha=_keha, gptcca=_gptcca, jonauskaite=_jonauskaite, sutton=_sutton, nrc=_nrc, swow=_swow)

_LOADED = {}
def load(dataset):
    """The converted data set, indexed by dictionary word. Converted once per version of its files, of the dictionary and
    of this module, then kept in <human folder>/_converted."""
    from . import __version__
    if dataset not in SETS: raise ValueError(f"dataset={dataset!r}: use one of {', '.join(SETS)}")
    d = _need(dataset); s = SETS[dataset]
    stamp = hashlib.sha256(("".join(D.sha256_of(d / f) for f in s["files"]) + D.meta()["data_version"] + __version__).encode()).hexdigest()[:16]
    if (dataset, stamp) in _LOADED: return _LOADED[dataset, stamp]
    cache = D.human_dir() / "_converted" / f"{dataset}_{stamp}.parquet"
    if cache.exists(): T = pd.read_parquet(cache)
    else:
        T = D.in_wordnet_thread(_CONV[dataset], d).reset_index(drop=True)      # the converters link names through WordNet
        if s["mode"] == "ref": T = T[T.word.isin(D.values("ref").index)]
        T = T.set_index("word"); cache.parent.mkdir(parents=True, exist_ok=True); T.to_parquet(cache)
    for key in [x for x in _LOADED if x[0] == dataset]: del _LOADED[key]
    _LOADED[dataset, stamp] = T; return T
load.cache_clear = _LOADED.clear

def available(mode=None, kind=None):
    """data sets that are present (every file there, and the file the dictionary was scored with)."""
    return [k for k, s in SETS.items() if (mode is None or s["mode"] == D._mode(mode)) and (kind is None or s["kind"] == kind)
            and set_state(k) == "present"]

def check_dataset(dataset, mode):
    """dataset= names one distribution set of this mode that is present; anything else is an error, not a silent mix."""
    mode = D._mode(mode); ok = [k for k in DIST if SETS[k]["mode"] == mode]
    if dataset not in ok: raise ValueError(f"dataset={dataset!r}: for {'association' if mode == 'assoc' else 'referent'} mode use one of {', '.join(ok)}")
    _need(dataset); return dataset

def human_values(word, mode="assoc", dataset=None):
    """Everything the downloaded human data say about one word.
    → {"word", "sets": {name: {"dist": {colour: share}, "n": respondents}}, "mean": equal-weight mean of the distribution
       sets (or the one set named by dataset=), "top": {name: [colours]}, "top_colour": strongest colour of the mean}"""
    mode = D._mode(mode)
    if dataset: check_dataset(dataset, mode)
    w, _ = resolve(word); out = dict(word=w, mode=mode, sets={}, mean=None, top={}, top_colour=None)
    if w is None: return out
    for k in available(mode, "dist"):
        T = load(k)
        if w in T.index:
            r = T.loc[w]; out["sets"][k] = dict(dist={c: float(r[c]) for c in C}, n=None if pd.isna(r["n"]) else int(r["n"]))
    for k in available(mode, "top"):
        T = load(k)
        if w in T.index: out["top"][k] = str(T.loc[w, "top"]).split("|")
    use = [dataset] if dataset else list(out["sets"])
    vs = [np.array([out["sets"][k]["dist"][c] for c in C]) for k in use if k in out["sets"]]
    if vs:
        m = np.mean(vs, 0); out["mean"] = dict(zip(C, map(float, m))); out["top_colour"] = C[int(np.argmax(m))]
    return out

def agreement(p, q):
    """1 − Jensen–Shannon divergence (log base 2) between two 11-colour distributions given as dicts or arrays."""
    a = np.array([p[c] for c in C]) if isinstance(p, dict) else np.asarray(p, float)
    b = np.array([q[c] for c in C]) if isinstance(q, dict) else np.asarray(q, float)
    return float(1 - _jsd(a, b))

def join_human(table, dataset):
    """Add a human data set to a table that has a `word` column (e.g. from lookup_many): for a distribution set the
    columns <dataset>_<colour> and <dataset>_n; for NRC / SWOW the column <dataset>_top. Words the set lacks get NaN."""
    T = load(dataset); t = table.copy(); key = t["word"] if "word" in t else pd.Series(t.index, index=t.index)
    if SETS[dataset]["kind"] == "dist":
        for c in C + ["n"]: t[f"{dataset}_{c}"] = key.map(T[c]).to_numpy()
    else: t[f"{dataset}_top"] = key.map(T["top"]).to_numpy()
    return t
