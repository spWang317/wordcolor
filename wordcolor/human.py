"""Human data: published word–colour data sets, converted to the dictionary's 11 colours with the rules used when the
dictionary was scored. Seven sets come with the dictionary (CoDa, ColorConceptBench, ImageNetVC, Jonauskaite et al.,
Nadler et al., Goodhew & Kidd, Sutton & Altarriba). Every other set stays with its publisher: you download it once into
the human-data folder (see `human_status()` for where from and where to), and it is read there.

Three kinds of set
  distribution sets  a share for each of the 11 colours per word, with the number of respondents (n)
  top-colour sets    only the most frequent colour of a word (NRC, SWOW, USF, Memory Colors, ImageNetVC and the feature
                     norms). They are never averaged with the distribution sets: read as a distribution they would say
                     "100% that colour".
  rating sets        how strongly a word's referent has a colour of its own (Binder et al.: a mean rating, 0–6), with
                     no colour named. Shown on its own, never mixed with the other two kinds.
Names in a data set are linked to dictionary words by one rule: the exact form, else the single noun lemma that is a
dictionary word (plural → singular); a name with two candidates is not linked. Sets of referent mode keep the words
that have a referent value.
"""
import collections, hashlib, json, re
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd
from . import data as D
from .core import COLOURS, _jsd, resolve

C = COLOURS
USF_FILES = {"Cue_Target_Pairs.A-B": "8054e6d4f804b35ddc0c21ae76455ab07d3b8b0d2378dbe1242f0f20d1ea0655",
             "Cue_Target_Pairs.C": "443c30bd97b339ddc743e29dc922397716e4486295f089468d50726de3df5de0",
             "Cue_Target_Pairs.D-F": "fbeced5dcc487b673f618296c1d48efdd52a260e384f97a9757dc430dccc338c",
             "Cue_Target_Pairs.G-K": "7a956a7db5a61ad55dcb28c3f576f1174a3c9d253617f09a2c24021e73a5d9c3",
             "Cue_Target_Pairs.L-O": "3aabf55bc66b9bf510d04655effd261fa2420a6431677853169044b99f3135b1",
             "Cue_Target_Pairs.P-R": "2253c07c1c23e8e6d6c3f48a24007c7e63833e907f2292816879b4af08849dcd",
             "Cue_Target_Pairs.S": "6602d847dc99693ef598279c8da73649f11db491da2ec9db3c206d376bda232e",
             "Cue_Target_Pairs.T-Z": "39d492c5cb63cb2347987c58a9a328619870f649d97796a34b25bf214a191264"}
BUCHANAN = dict(where="https://github.com/doomlab/Word-Norms-2", terms="GPL-3.0 (the repository's licence).",
                how="From the repository's folder “4 analysis”, download “final words 2017.xlsx” (any file name will do).",
                files={"final_words_2017.xlsx": "6e1fc087986d5657684e190c2c04bd5a2c40f1d39b78eebb0ead8bb5e2225337"})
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
 "jonauskaite": dict(label="Jonauskaite et al. (2020) survey, extended data (Jonauskaite, 2023)", mode="assoc", kind="dist", get="bundled", folder="jonauskaite",
    where="https://osf.io/2w6gh", terms="CC BY 4.0 (Jonauskaite, 2023). Distributed with the dictionary: the English-survey rows and the columns the module reads.",
    asked="choose the emotions that go with each colour term (turned round here: colours per emotion; English survey)",
    files={"jonauskaite2023_english.csv": "62d0ed14470674c47418d37985c290fbfd6e2f16029b591b6093f510cb7defbc"}),
 "sutton": dict(label="Sutton & Altarriba (2016)", mode="assoc", kind="dist", get="bundled", folder="sutton",
    where="https://doi.org/10.3758/s13428-015-0598-8", terms="Numbers of Appendix 1, Table 6 of the article, distributed with the dictionary; the article is not (no open licence stated by the publisher).",
    asked="name the first colour that comes to mind",
    files={"sutton2016_table6.csv": "890f584472bb92f19cf61294a1de65476a06c36bdf5c8e8f8f534194852515f3"}),
 "nadler": dict(label="Nadler et al. (2025)", mode="assoc", kind="dist", get="bundled", folder="nadler",
    where="https://github.com/eonadler/color-metaphor", terms="CC0 1.0. Distributed with the dictionary as a table of answer counts made from the published responses.",
    asked="choose which of 12 colour words most resembles the concept (people with normal colour vision; turquoise split over the 11 colours)",
    files={"nadler2025_study1_counts.csv": "2355cab8c357065b6242576c943d86a21b2d2d8747565c433e1204f6bddab4a4"}),
 "goodhew": dict(label="Goodhew & Kidd (2017)", mode="assoc", kind="dist", get="bundled", folder="goodhew",
    where="https://doi.org/10.1016/j.actpsy.2016.12.008", terms="Numbers of Table 5 of the article, distributed with the dictionary; the article is not.",
    asked="report the colour of each concept word (non-synaesthetes; 18 colour categories converted to the 11 colours; n = the 24 participants)",
    files={"table5_nonsyn.csv": "7b593e04aa1a8fbad8039e4fd09788dbe25163885bfd07a925979492b9d0b334"}),
 "ccb": dict(label="ColorConceptBench (Ruan et al., 2026)", mode="ref", kind="dist", get="bundled", folder="ccb",
    where="https://huggingface.co/datasets/ColorConceptBench/ColorConceptBench", terms="CC BY 4.0. Distributed with the dictionary (the per-concept files gathered into one table).",
    asked="designers coloured images of the concept; the colours over 71 patches, converted to the 11 colours with the dictionary's lookup table",
    files={"ccb_uw71_distributions.csv": "cd895343f3f86d87281d1a2c64f5e71be398775f2898bd3560b82f69e948efce",
           "UW71lab.csv": "7f53629e46acbd906ed8d7765e7e6004bfeff4b3d13cc45c61c0dc25ea456b01",
           "uw71_patch_colours.csv": "39035508dfabb691b63a95a9a960a19343b254552190ca2cacabe2018ffc0157"}),
 "nrc": dict(label="NRC Word–Colour Association Lexicon v0.92 (Mohammad, 2011)", short="NRC", mode="assoc", kind="top", get="download", folder="nrc",
    where="https://saifmohammad.com/WebPages/lexicons.html", terms="Free for research; commercial use by arrangement; do not redistribute.",
    asked="which colour is associated with this sense of the word (3–5 annotators per sense)",
    how="Request the lexicon on the page and put the sense-level file here.",
    files={"NRC-color-lexicon-senselevel-v0.92.txt": "bdebe20111070de146dda3ec58e09a50af44b2591d240c188a214e095b924899"}),
 "swow": dict(label="SWOW-EN (De Deyne et al., 2019)", mode="assoc", kind="top", get="download", folder="swow",
    where="https://smallworldofwords.org/en/project/research", terms="CC BY-NC-ND 3.0.",
    asked="free association: the first three words that come to mind (colour words among them are counted)",
    how="Download the English data (2018 release) and put the R100 file here.",
    files={"SWOW-EN.R100.20180827.csv": "d74cbb7fe857d7be49ea0109164eaa48d95bef6584fb760230ac8564cd0d5056"}),
 "usf": dict(label="USF free association norms (Nelson et al., 2004)", short="USF", mode="assoc", kind="top", get="download", folder="usf",
    where="http://w3.usf.edu/FreeAssociation/", terms="Copyright Nelson, McEvoy & Schreiber; cite the norms. Not redistributed.",
    asked="free association: the first word that comes to mind (colour words among the responses given by two or more people are counted)",
    how="From Appendix A, save the eight files Cue_Target_Pairs.A-B to Cue_Target_Pairs.T-Z under those names.",
    files=USF_FILES),
 "imagenetvc": dict(label="ImageNetVC (Xia et al., 2023)", mode="ref", kind="top", get="bundled", folder="imagenetvc",
    where="https://huggingface.co/datasets/hemingkx/ImageNetVC", terms="CC BY 4.0. Distributed with the dictionary: color.csv of the authors' Hugging Face copy, unchanged (the same rows as in their GitHub repository).",
    asked="the answer to a question about the colour of the whole object",
    files={"color.csv": "bfaed031a4ad68daeba21676771c7bf300019e5461f9155a36be528ff1e00a3d"}),
 "memcol": dict(label="Memory Colors (Norlund et al., 2021)", mode="ref", kind="top", get="download", folder="memcol",
    where="https://github.com/lovhag/measure-visual-commonsense-knowledge", terms="The repository has no licence statement. Not redistributed.",
    asked="the typical colour of the object (the colour most of 11 annotators chose; items about the inside or outside of an object are left out)",
    how="From the repository, download memory_colors/data/memory_colors.jsonl.",
    files={"memory_colors.jsonl": "e5e3bd2993bf5a464066f9f46f6bfeb73ab8b969d7d5d52a6689fc7a56e0364b"}),
 "featnorms_mcrae": dict(label="McRae et al. (2005) feature norms", short="McRae et al.", mode="ref", kind="top", get="download", folder="mcrae",
    where="https://doi.org/10.3758/BF03192726", terms="Psychonomic Society archive: non-commercial use by researchers and educators; cite the article and the norms. Not redistributed.",
    asked="list the features of the concept (30 people per concept; basic colour names listed as a feature are counted)",
    how="Download the norms archived with the article (a zip of tab-delimited files); put the zip, or CONCS_FEATS_concstats_brm.txt from it, here.",
    files={"CONCS_FEATS_concstats_brm.txt": "fe796831232b164635c258095749320665c18c40186778e8d8baf4b0c4cdba23"}),
 "featnorms_buchanan": dict(label="Buchanan et al. (2019) feature norms", short="Buchanan et al.", mode="ref", kind="top", get="download", folder="buchanan",
    asked="list the features of the concept (basic colour names listed as a feature are counted; the combined file's own rows)", **BUCHANAN),
 "featnorms_vinson": dict(label="Vinson & Vigliocco (2008) feature norms", short="Vinson & Vigliocco", mode="ref", kind="top", get="download", folder="buchanan",
    asked="list the features of the concept (basic colour names listed as a feature are counted; the Vinson & Vigliocco rows of the Buchanan et al. combined file)", **BUCHANAN),
 "binder": dict(label="Binder et al. (2016)", mode="ref", kind="strength", get="download", folder="binder",
    where="https://www.neuro.mcw.edu/?p=609", terms="No licence statement; cite the article in full. Not redistributed.",
    asked="rate how much the thing has a characteristic or defining colour (0–6; nouns)",
    how="Download word_ratings.zip; put the zip, or WordSet1_Ratings.xlsx from it, here.",
    files={"WordSet1_Ratings.xlsx": "5e19eea9883e65a1f64c1b7f8b7cdb86131cc8dc6c861ec8f0e959d17df53a2c"}),
}
DIST = [k for k, v in SETS.items() if v["kind"] == "dist"]; TOP = [k for k, v in SETS.items() if v["kind"] == "top"]
STRENGTH = [k for k, v in SETS.items() if v["kind"] == "strength"]
def short(k): return SETS[k].get("short", SETS[k]["label"].split(" (")[0])
WHY_TOP_ONLY = ("The top-colour sets (" + ", ".join(short(k) for k in TOP) + ") are not averaged "
                "with the distribution sets: each gives only a word's most frequent colour, without the shares of the other colours, "
                "so as a distribution it would read \"100% that colour\".")
WHY_RATING = ("Binder et al. asked how much a word's referent has a characteristic or defining colour (0–6) without naming a "
              "colour, so the rating is shown on its own and is not mixed with the colour data.")

class HumanDataMissing(RuntimeError): pass

def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def _dir(k):
    """A set that comes with the dictionary is read from the dictionary folder; the others from the human-data folder."""
    s = SETS[k]; return (D.data_dir() / "human" if s["get"] == "bundled" else D.human_dir()) / s["folder"]

def set_state(k, adopt=True):
    """present: every file is there and is the file the dictionary was scored with · different: a file is there under the
    expected name with other content (it is not used) · missing. With adopt, a downloaded file that has the expected
    content under another name, or inside an archive, is first given its expected name."""
    s = SETS[k]; d = _dir(k)
    if adopt: D.adopt(d, s["files"])
    st = [D.file_state(d, f, h) for f, h in s["files"].items()]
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
         "fireengine": "fire engine", "handgrenade": "hand grenade", "stopsign": "stop sign", "lady bug": "ladybug"}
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
def top_of(counts):
    """{colour: count} → "a|b": every colour with the largest positive count, in alphabetical order; None without one."""
    c = {k: v for k, v in counts.items() if v > 0}
    if not c: return None
    mx = max(c.values()); return "|".join(sorted(k for k, v in c.items() if v == mx))
IVC_FUNCTION_WORDS = frozenset("""what is are the a an of color colors colour colours this most common main general usual
usually typical typically predominant predominantly dominant primary overall mostly generally in on""".split())
def whole_object_question(category, question):
    """ImageNetVC: the question, in lower case with "what's" written out, has the category name (singular or with
    -s / -es) not followed by a possessive, and every other word is in IVC_FUNCTION_WORDS."""
    s = str(question).lower().replace("’", "'").replace("what's", "what is"); c = str(category).lower()
    if c not in s: return False
    s = re.sub(r" X (e?s)\b", " X ", s.replace(c, " X "))
    if re.search(r"X\s*'\s*s?\b|X\s*s'", s): return False
    return all(w in IVC_FUNCTION_WORDS for w in re.findall(r"[a-z']+|X", s) if w != "X")
def strip_sense_tag(name):
    """a concept name with a tag that only picks out a sense ("bat_(animal)") → the word."""
    return re.sub(r"_\(.*\)$", "", str(name))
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

# ---------- converters: official files → (word + 11 shares + n) · (word + top colours) · (word + rating) ----------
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
def _jonauskaite_wide(path):
    """the English-survey file (one row per participant × colour term: resp, colour, the 20 emotion ratings, 0 = not
    chosen, 1–5 = intensity) → one row per participant: resp and <colour>_<emotion>."""
    d = pd.read_csv(path, low_memory=False); emo = list(d.columns[d.columns.get_loc("colour") + 1:])
    assert not d.duplicated(["resp", "colour"]).any()
    w = d.pivot(index="resp", columns="colour", values=emo); w.columns = [f"{c}_{e}" for e, c in w.columns]
    return w.reset_index()
def _jonauskaite(d):
    J = _jonauskaite_wide(d / "jonauskaite2023_english.csv")
    EMO = sorted({c.split("_")[1] for c in J.columns if c.startswith("black_")}); tq = _names().loc["turquoise"].to_numpy(); rows = []
    for e in EMO:
        cols = [f"{c}_{e}" for c in C + ["turquoise"]]; X = (J[cols] > 0).astype(float).where(J[cols].notna())
        P = X[cols[:11]].to_numpy() + np.outer(X[cols[11]].to_numpy(), tq); m = np.nanmean(P, 0)
        ok = np.isfinite(P).all(1) & (np.nan_to_num(P).sum(1) > 0)
        rows.append(dict(word=e, n=int(J.resp[ok].nunique()), **dict(zip(C, m / m.sum()))))
    return attach(pd.DataFrame(rows), "jonauskaite")[["word"] + C + ["n"]]
def _nadler(d):
    T = _rcsv(d / "nadler2025_study1_counts.csv"); tq = _names().loc["turquoise"].to_numpy()
    X = T[C].to_numpy(float) + np.outer(T.turquoise.to_numpy(float), tq)
    T = pd.DataFrame(X / T.n.to_numpy(float)[:, None], columns=C).assign(name=T.concept, n=T.n)
    return attach(T, "nadler", col="name")[["word"] + C + ["n"]]
GOODHEW_N = 24                                                                           # 25 non-synaesthetes, one removed (the article, section 3.1)
def _goodhew(d):
    GK = _rcsv(d / "table5_nonsyn.csv"); cats = list(GK.columns[1:]); S = [colour_shares(c) for c in cats]
    assert all(v is not None for v in S), "a colour category of the table has no colour"
    X = GK[cats].to_numpy(float) @ np.stack(S)
    T = pd.DataFrame(X / X.sum(1, keepdims=True), columns=C).assign(name=GK.word, n=GOODHEW_N)
    return attach(T, "goodhew", col="name")[["word"] + C + ["n"]]
def _ccb(d):
    PL = _rcsv(d / "uw71_patch_colours.csv").sort_values("patch")[C].to_numpy(float)   # 71 patches × 11 colours (the dictionary's lookup table)
    assert PL.shape == (71, 11); T = _rcsv(d / "ccb_uw71_distributions.csv")
    V = np.stack([_patch_rule(p, PL) for p in T[[f"p{k:02d}" for k in range(71)]].to_numpy(float)])
    T = pd.DataFrame(V, columns=C).assign(name=T.concept).dropna(subset=C)               # no positive share = no value
    return attach(T, "ccb", col="name").assign(n=np.nan)[["word"] + C + ["n"]]
def _sutton(d):
    L = pd.read_csv(d / "sutton2016_table6.csv", keep_default_na=False, na_values=[], dtype={"word": str, "name": str}); out = []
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
def _usf(d):
    rows = []
    for f in USF_FILES:
        for line in (d / f).read_text(encoding="latin-1").splitlines():
            q = [x.strip() for x in line.split(",")]
            if len(q) > 5 and q[:2] != ["CUE", "TARGET"] and q[0] != "" and not line.startswith("<"): rows.append(q[:5])   # the word "cue" is a cue too
    U = pd.DataFrame(rows, columns=["cue", "target", "normed", "G", "P"]).assign(G=lambda t: pd.to_numeric(t.G), P=lambda t: pd.to_numeric(t.P))
    assert (U.groupby("cue").G.nunique() == 1).all()                                     # #G = people who answered the cue
    U["b"] = U.target.map(basic_of); agg = []
    for cue, g in U.groupby("cue", sort=True):
        agg.append(dict(name=cue, top=top_of(g.dropna(subset=["b"]).groupby("b").P.sum().to_dict())))
    return attach(pd.DataFrame(agg), "usf", col="name").dropna(subset=["top"])[["word", "top"]]   # every cue is linked, then those without a colour dropped
def _memcol(d):
    MC = pd.DataFrame([json.loads(l) for l in open(d / "memory_colors.jsonl")])
    MC = MC[~MC.descriptor.str.contains("inside of|outside of")]                         # a part of the object, not the object
    MC = MC.assign(name=MC["item"], top=MC["label"].str.lower().str.replace("gray", "grey")); assert MC.top.isin(C).all()
    return attach(MC[["name", "top"]], "memcol", col="name")[["word", "top"]]
def _imagenetvc(d):
    IV = pd.read_csv(d / "color.csv", keep_default_na=False)
    IV = IV[[whole_object_question(c, q) for c, q in zip(IV.category, IV.question)]]
    def colours(a):                                                                      # an answer → the colour(s) with its largest share
        v = colour_shares(a); return None if v is None else [C[k] for k in np.flatnonzero(v == v.max())]
    agg = []
    for cat, g in IV.groupby("category", sort=True):
        cols = [colours(a) for a in g.answer]; assert all(c is not None for c in cols), "an answer has no colour"
        agg.append(dict(name=cat, top="|".join(sorted({c for cc in cols for c in cc}))))   # differing answers of one category all count
    return attach(pd.DataFrame(agg), "imagenetvc", col="name")[["word", "top"]]
def _feature_norms(F, data):
    """F: concept, entry, feature (a colour name or not), freq (people who listed it), n (people who saw the concept).
    Sense tags are dropped; two entries that are one word add up (frequencies and people)."""
    F = F.assign(concept=F.concept.map(strip_sense_tag), b=F.feature.map(basic_of))
    n = F.drop_duplicates(["concept", "entry", "n"]).groupby("concept").n.sum(); agg = []
    for cpt, g in F.groupby("concept", sort=True):
        c = g.dropna(subset=["b"]).groupby("b").freq.sum().to_dict()
        agg.append(dict(name=cpt, top=top_of(c), people=n[cpt]))
    return attach(pd.DataFrame(agg), data, col="name").dropna(subset=["top"]).rename(columns={"people": "n"})[["word", "top", "n"]]
def _mcrae(d):
    MR = pd.read_csv(d / "CONCS_FEATS_concstats_brm.txt", sep="\t", keep_default_na=False)
    return _feature_norms(pd.DataFrame(dict(concept=MR.Concept, entry=MR.Concept, freq=pd.to_numeric(MR.Prod_Freq), n=30,   # 30 people per concept
                                            feature=[f[3:] if f.startswith("is_") else "" for f in MR.Feature])), "featnorms_mcrae")
def _buchanan_rows(d, src, data):
    BU = pd.read_excel(d / "final_words_2017.xlsx", keep_default_na=False, na_values=[""]); g = BU[BU["where"] == src]
    return _feature_norms(pd.DataFrame(dict(concept=g.cue.astype(str), entry=g.cue.astype(str), feature=g.feature.astype(str),
                                            freq=pd.to_numeric(g.frequency_feature), n=pd.to_numeric(g.n))), data)
def _buchanan(d): return _buchanan_rows(d, "b", "featnorms_buchanan")                    # the combined file's rows of each source
def _vinson(d): return _buchanan_rows(d, "v", "featnorms_vinson")
def _binder(d):
    BI = pd.read_excel(d / "WordSet1_Ratings.xlsx", keep_default_na=False, na_values=["", "na"])
    BI = BI[BI.WC == 1].assign(name=lambda t: t.Word.astype(str), rating=lambda t: pd.to_numeric(t.Color))   # nouns
    return attach(BI[["name", "rating"]].dropna(), "binder", col="name")[["word", "rating"]]
_CONV = dict(coda=_coda, keha=_keha, gptcca=_gptcca, jonauskaite=_jonauskaite, sutton=_sutton, nadler=_nadler, goodhew=_goodhew, ccb=_ccb,
             nrc=_nrc, swow=_swow, usf=_usf, imagenetvc=_imagenetvc, memcol=_memcol, featnorms_mcrae=_mcrae, featnorms_buchanan=_buchanan,
             featnorms_vinson=_vinson, binder=_binder)
_RULES = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()                       # a change of these rules converts again

_LOADED = {}
def load(dataset):
    """The converted data set, indexed by dictionary word. Converted once per version of its files, of the dictionary and
    of these rules, then kept in <human folder>/_converted."""
    from . import __version__
    if dataset not in SETS: raise ValueError(f"dataset={dataset!r}: use one of {', '.join(SETS)}")
    d = _need(dataset); s = SETS[dataset]
    stamp = hashlib.sha256(("".join(D.sha256_of(d / f) for f in s["files"]) + D.meta()["data_version"] + __version__ + _RULES).encode()).hexdigest()[:16]
    if (dataset, stamp) in _LOADED: return _LOADED[dataset, stamp]
    cache = D.human_dir() / "_converted" / f"{dataset}_{stamp}.parquet"
    if cache.exists(): T = pd.read_parquet(cache)
    else:
        T = D.in_wordnet_thread(_CONV[dataset], d).reset_index(drop=True)      # the converters link names through WordNet
        if s["mode"] == "ref": T = T[T.word.isin(D.values("ref").index)]      # referent mode: words with a referent value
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
    """Everything the human data present here say about one word.
    → {"word", "sets": {name: {"dist": {colour: share}, "n": respondents}}, "mean": equal-weight mean of the distribution
       sets (or the one set named by dataset=), "top": {name: [colours]}, "top_colour": strongest colour of the mean,
       "strength": {name: rating}} — strength holds Binder et al.'s mean colour rating (0–6), never mixed with the rest"""
    mode = D._mode(mode)
    if dataset: check_dataset(dataset, mode)
    w, _ = resolve(word); out = dict(word=w, mode=mode, sets={}, mean=None, top={}, top_colour=None, strength={})
    if w is None: return out
    for k in available(mode, "dist"):
        T = load(k)
        if w in T.index:
            r = T.loc[w]; out["sets"][k] = dict(dist={c: float(r[c]) for c in C}, n=None if pd.isna(r["n"]) else int(r["n"]))
    for k in available(mode, "top"):
        T = load(k)
        if w in T.index: out["top"][k] = str(T.loc[w, "top"]).split("|")
    for k in available(mode, "strength"):
        T = load(k)
        if w in T.index: out["strength"][k] = float(T.loc[w, "rating"])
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
    columns <dataset>_<colour> and <dataset>_n; for a top-colour set the column <dataset>_top; for Binder et al. the
    column binder_colour_rating. Words the set lacks get NaN."""
    T = load(dataset); t = table.copy(); key = t["word"] if "word" in t else pd.Series(t.index, index=t.index); kind = SETS[dataset]["kind"]
    if kind == "dist":
        for c in C + ["n"]: t[f"{dataset}_{c}"] = key.map(T[c]).to_numpy()
    elif kind == "top": t[f"{dataset}_top"] = key.map(T["top"]).to_numpy()
    else: t[f"{dataset}_colour_rating"] = key.map(T["rating"]).to_numpy()
    return t
