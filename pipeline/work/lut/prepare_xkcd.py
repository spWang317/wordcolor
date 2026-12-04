"""Filter xkcd, split by user_key (A1 40 / A2 20 / B1 20 / B2 20), seal B1/B2,
sex-balanced weights, name -> basic rules, synonym ranking on A1 only.
Outputs (work/lut/data/): A1.parquet, A2.parquet, sealed/B1.parquet, sealed/B2.parquet (+ SHA256 in SEALED.txt),
synonyms_A1.csv, prepare_log.md (every exclusion count)."""
import hashlib, re, sqlite3
from pathlib import Path
import numpy as np, pandas as pd
from skimage.color import rgb2lab

HERE = Path(__file__).parent; DB = HERE / "ext" / "xkcd.db"; OUT = HERE / "data"; (OUT / "sealed").mkdir(parents=True, exist_ok=True)
SEED = 20261016
BASIC = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
MODS = {"light", "dark", "pale", "bright", "deep", "pastel", "dull", "muted", "vivid", "medium", "very", "faded",
        "dusty", "soft", "rich", "neon", "hot", "baby", "royal", "dirty"}
MIN_SESSIONS, R_RATIO, MIN_BC, BIN = 50, 2.0, 0.3, 5.0
log = ["# prepare_xkcd log (generated)", ""]
def note(k, v): log.append(f"- {k}: {v:,}" if isinstance(v, (int, np.integer)) else f"- {k}: {v}"); print(log[-1])

con = sqlite3.connect(DB)
u = pd.read_sql("select id, user_key, language, monitor, colorblind, ychrom, spamprob from users", con)
note("sessions (all)", len(u))
u["lang"] = u.language.fillna("").str.strip().str.lower()
keep = u.lang.eq("english"); note("excluded: language not English (incl. missing)", int((~keep).sum())); u = u[keep]
keep = ~u.colorblind.eq(1); note("excluded: colour-blind reported", int((~keep).sum())); u = u[keep]
keep = u.spamprob.le(0.5); note("excluded: spam score > 0.5 or missing", int((~keep).sum())); u = u[keep]
keep = u.ychrom.isin([0, 1]); note("excluded: sex (ychrom) missing", int((~keep).sum())); u = u[keep]
note("sessions kept", len(u)); note("user_keys kept", u.user_key.nunique())

# split by user_key, stratified by sex x monitor (attributes of the user's first session)
first = u.sort_values("id").groupby("user_key").first()
first["stratum"] = first.ychrom.astype(int).astype(str) + "_" + first.monitor.fillna("none").astype(str)
rng = np.random.default_rng(SEED); assign = {}
for _, g in first.groupby("stratum"):
    keys = g.index.to_numpy().copy(); rng.shuffle(keys); n = len(keys)
    cuts = np.round(np.cumsum([0.4, 0.2, 0.2]) * n).astype(int)
    for part, ks in zip(["A1", "A2", "B1", "B2"], np.split(keys, cuts)):
        for k in ks: assign[k] = part
u["part"] = u.user_key.map(assign)

a = pd.read_sql("select user_id, r, g, b, colorname from answers", con)
note("answers (all)", len(a))
a = a.merge(u[["id", "ychrom", "part"]], left_on="user_id", right_on="id").drop(columns="id")
note("answers in kept sessions", len(a))
n0 = a.colorname.fillna("").str.lower().str.strip().str.replace(r"[-_]", " ", regex=True).str.replace(r"\s+", " ", regex=True)
n0 = n0.str.replace(r"\bgray\b", "grey", regex=True)
ok = n0.str.fullmatch(r"[a-z ]+") & n0.ne("")
note("excluded answers: empty or non-letter characters", int((~ok).sum())); a = a[ok].assign(name=n0[ok])

def rule(name):
    t = name.split(); bas = [x for x in t if x in BASIC]
    if len(bas) >= 2 or any(x.endswith("ish") for x in t): return None, "multi_basic_or_ish"
    if len(t) == 1 and t[0] in BASIC: return t[0], "basic"
    if len(t) >= 2 and t[-1] in BASIC and all(x in MODS for x in t[:-1]): return t[-1], "modifier_basic"
    if len(t) == 1: return None, "single_word_other"
    return None, "other_phrase"
names = pd.Series(a.name.unique()); m = names.map(rule)
rmap = dict(zip(names, m.map(lambda x: x[0]))); kmap = dict(zip(names, m.map(lambda x: x[1])))
a["basic"] = a.name.map(rmap); a["kind"] = a.name.map(kmap)
for part, g in a.groupby("part"):
    note(f"{part}: answers by name kind", g.kind.value_counts().to_dict())

# sex-balanced weights within each part: each sex contributes half of the part's total weight
a["w"] = 0.0
for part, g in a.groupby("part"):
    for s, gs in g.groupby("ychrom"): a.loc[gs.index, "w"] = 0.5 / len(gs)
lab = rgb2lab((a[["r", "g", "b"]].to_numpy(float) / 255).reshape(-1, 1, 3)).reshape(-1, 3)
a["L"], a["A"], a["B"] = lab[:, 0], lab[:, 1], lab[:, 2]

cols = ["user_id", "r", "g", "b", "L", "A", "B", "name", "basic", "kind", "ychrom", "w"]
sealed = []
for part in ["A1", "A2", "B1", "B2"]:
    f = (OUT / "sealed" / f"{part}.parquet") if part.startswith("B") else OUT / f"{part}.parquet"
    if part.startswith("B") and f.exists(): continue          # sealed once; never rewritten
    a.loc[a.part == part, cols].to_parquet(f, index=False)
    if part.startswith("B"): sealed.append(f"{part}.parquet  sha256={hashlib.sha256(f.read_bytes()).hexdigest()}  rows={int((a.part == part).sum())}")
if sealed: (OUT / "sealed" / "SEALED.txt").write_text("Sealed 2026-10-16. Held-out xkcd parts; not opened (the table is built from all parts and tested on other surveys).\n" + "\n".join(sealed) + "\n")

# synonym weights on A1 only: no ratio threshold.
# A response named n counts toward basic c with weight = overlap(n, c) (Bhattacharyya coefficient of Lab histograms).
# Inclusion is statistical: candidates used by >= 20 sessions; kept if the session-bootstrap standard error of every
# overlap is <= 0.05 (stable estimate). Typos are removed: within edit distance 2 of a basic term whose overlap is
# the name's largest, or (not in the system word list) within distance 2 of a dictionary-word candidate with the same top colour.
A1 = a[a.part == "A1"]
def hist(df, w=None):
    k = np.floor(df[["L", "A", "B"]].to_numpy() / BIN).astype(int)
    s = pd.Series(df.w.to_numpy() if w is None else w).groupby([k[:, 0], k[:, 1], k[:, 2]]).sum()
    return s / s.sum()
H = {c: hist(A1[A1.basic == c]) for c in BASIC}
def bcv(h): return np.array([float(np.sqrt(h.mul(H[c], fill_value=0).clip(lower=0)).sum()) for c in BASIC])
def dl(x, y):
    d = np.zeros((len(x) + 1, len(y) + 1), int); d[:, 0] = range(len(x) + 1); d[0, :] = range(len(y) + 1)
    for i in range(1, len(x) + 1):
        for j in range(1, len(y) + 1):
            d[i, j] = min(d[i-1, j] + 1, d[i, j-1] + 1, d[i-1, j-1] + (x[i-1] != y[j-1]))
            if i > 1 and j > 1 and x[i-1] == y[j-2] and x[i-2] == y[j-1]: d[i, j] = min(d[i, j], d[i-2, j-2] + 1)
    return d[-1, -1]
WORDS = {w.strip().lower() for w in open("/usr/share/dict/words")}
cand = A1[A1.kind == "single_word_other"]
sess = cand.groupby("name").user_id.nunique().sort_values(ascending=False)
rng_b = np.random.default_rng(SEED); rows = []
for name in sess[sess >= 20].index:
    g = cand[cand.name == name]; bc = bcv(hist(g))
    users = g.user_id.unique(); bs = []
    for _ in range(100):
        pick = pd.Series(rng_b.choice(users, len(users))).value_counts()
        ww = g.w.to_numpy() * g.user_id.map(pick).fillna(0).to_numpy()
        if ww.sum() > 0: bs.append(bcv(hist(g, ww)))
    se = np.std(bs, axis=0).max()
    rows.append(dict(name=name, sessions=int(sess[name]), se=se, top=BASIC[int(bc.argmax())], **{f"bc_{c}": v for c, v in zip(BASIC, bc)}))
syn = pd.DataFrame(rows)
def typo(r):
    if any(0 < dl(r["name"], b) <= 2 and r["top"] == b for b in BASIC): return "typo_of_basic"
    if r["name"] not in WORDS:
        for q in syn[(syn.name != r["name"]) & (syn.top == r["top"])].name:
            if q in WORDS and dl(r["name"], q) <= 2: return f"typo_of_{q}"
    return ""
syn["typo"] = syn.apply(typo, axis=1)
syn["included"] = (syn.se <= 0.05) & (syn.typo == "")
syn.sort_values("sessions", ascending=False).to_csv(OUT / "synonyms_A1.csv", index=False)
note("synonym candidates (single word, >= 20 sessions in A1)", len(syn))
note("excluded: typo", int((syn.typo != "").sum())); note("excluded: unstable (bootstrap SE > 0.05)", int(((syn.se > 0.05) & (syn.typo == "")).sum()))
note("synonyms included", int(syn.included.sum()))
# screenshot queries: per basic, the basic term + up to 5 included synonyms whose top colour is that basic, by overlap
q = [dict(basic=c, query=c, weight=1.0) for c in BASIC]
for c in BASIC:
    g = syn[syn.included & (syn.top == c)].sort_values(f"bc_{c}", ascending=False).head(5)
    q += [dict(basic=c, query=r["name"], weight=r[f"bc_{c}"]) for _, r in g.iterrows()]
pd.DataFrame(q).to_csv(OUT / "screenshot_queries.csv", index=False); note("screenshot queries", len(q))
(OUT / "prepare_log.md").write_text("\n".join(log) + "\n")
