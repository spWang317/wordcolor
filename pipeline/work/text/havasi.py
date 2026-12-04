"""Havasi, Speer & Holmgren 2010, "Automated Color Selection Using Semantic Knowledge" (AAAI FS-10-02) — Colorizer.
Text group, association mode. Page numbers = PDF pages 1–6 of references/pdf/havasi2010_color.pdf (printed 40–45).

The method as published (kept):
  1. Colour observations per concept (pp.2–3), all stored as CIE Lab points:
       NodeBox   word–colour pairs of the 11 basic colours; each pair = one observation at that colour's saturated Lab point.
       ConceptNet  every HasProperty assertion whose target is one of those colours = one observation for the source concept.
       xkcd      every answer (name, RGB): concepts are extracted from the NAME ("lemon yellow" → lemon, yellow; "swimming pool"
                 kept as one concept; "clouds" → cloud) and each concept gets the answer's RGB as an observation. A concept
                 has a colour from the survey only if it is matched to ≥ 3 survey answers (p.3); concepts that have ConceptNet
                 / NodeBox colours always have a colour. All observations of a concept are pooled.
  2. Colour centroid of a concept (p.4): component-wise median in Lab, then the actual observation nearest to that point
     (Euclidean in Lab). One colour per concept.
  3. A word / phrase with a colour of its own → its centroid (p.4: "simply return the centroid").
     Otherwise (p.4–5): spectral association over ConceptNet. C = symmetric concept×concept matrix with the assertion weight in
     both entries, scaled so rows and columns are unit vectors; C ≈ V Λ V^T from the k largest eigenvalues; V' = V e^{Λ/2},
     V'' = V' with unit rows; association of a query vector x = V'' (V''^T x). Query = all concepts found in the word
     ("orange peel" → orange peel, orange, peel), each 1. Nearest-neighbour smoother: the ten concepts with known colours and
     highest association, weighted average of their (centroid) colours with the association as weight → one colour.
  4. Output = ONE RGB colour per word (the paper outputs a single colour, p.5 "only generates single colours"). Our last step
     (shared by all methods): frozen.lut(rgb) → 11 shares. Nothing else is turned into weights; the ten neighbours only produce
     the one colour, as in the paper.
  "No value": the word has no concept in ConceptNet, or no neighbour with a positive association (NaN row).
  The paper's evaluation (leave-200-concepts-out), the "colorfulness" score and the text/poem application are not part of
  the colour-for-a-word method and are not implemented.

Changes to the published method:
  data   ConceptNet 5.7.0 (CC BY-SA 4.0), only the assertions of the OMCS dataset (/d/conceptnet/4/en): the paper's 2010 ConceptNet is
       built from Open Mind Common Sense (p.1–2), so this is the nearest free same-kind material. One filter line in read_conceptnet.
       NodeBox colour lists: the Shoebot copy of the NodeBox Colors library, lib/colors/context/<colour>.txt (11 files incl. black,
       comma-separated words, GPL-2; ~90 words per colour as the paper says, p.2). Put in work/ext/nodebox/context/.
  last step  final RGB → frozen.lut.
  fills  where the paper is silent (page = where it is silent):
     L1  (not a fill) p.2 lists ten colour names but says "eleven": the NodeBox files are 11 (black included) = the source says it.
     L2  p.3 "saturated green": no RGB given → for each basic colour, the colour centroid (p.4 rule) of the survey answers named
         exactly that colour (saturated_lab); no external standard is brought in.
     L3  p.3 stop words and word-ending rule are not specified → fixed short English stop list (STOP) and noun plural stripping
         by WordNet Morphy (OEWN 2024, the same Morphy as eval/rules.py); longest concept = 2 words.
     L4  p.4 ("largest eigenvalues", no k) → k = 100 largest algebraic eigenvalues (eigsh 'LA'); dense eigh for small graphs.
     L5  p.4 "scale it so that its rows and columns are unit vectors", no procedure given; exact unit rows do not exist for this
         graph (a hub with two or more degree-1 neighbours cannot have all of them at norm 1) → authors' public code:
         Speer's divisi2 (commonsense/divisi2 @47c6a11, examples.spreading_activation = assoc.normalize_all()) divides every
         entry by sqrt(‖row_i‖₂ · ‖col_j‖₂) of the unscaled matrix, once.
     L11 p.3–4 which concepts enter C: not stated → authors' public code: divisi2 network.conceptnet_assoc builds the
         association matrix from the 3-core of the concept graph (prune: networkx core number ≥ 3) → we keep the 3-core.
     L6  p.4 repeated assertions between the same two concepts → weights summed; self-loops dropped; negated relations
         (Not…) kept like any other assertion (the paper says "an assertion"); the 'ExternalURL' relation is not concept–concept.
     L7  p.5 smoother: ten concepts by association; negative / zero association cannot be a weight → only positive ones are kept;
         none → no value. The average is taken in Lab (the space the paper works in, p.3), then Lab → sRGB, clipped to 0–255.
     L8  p.5 query weights: every concept found in the word gets 1.
     L9  p.3 "color description … at specific points": a ConceptNet / NodeBox colour counts as one observation per assertion / pair
         (NodeBox pair = one; ConceptNet weights are not used as multiplicities).
     L10 p.3 a concept found in a phrase must exist in ConceptNet ("extract concept names" with ConceptNet): concept = a node of the
         association matrix; NodeBox words not in ConceptNet are kept under their own (normalised) name.
  xkcd input: the paper uses the first survey version (random RGB colours), all answers, no filter described (p.3). We read every
  answer of work/lut/ext/xkcd.db (3.4 M answers; the paper says "over 2.3 million"), with NO filter — not the cleaned A1/A2 tables
  that the lookup table is built from (those filters belong to the table, not to this method).

Usage (server or local; all heavy steps resumable by file):
  python havasi.py cn  --assertions conceptnet-assertions-5.7.0.csv.gz --out DIR        # English edges → DIR/edges.parquet
  python havasi.py run --cn DIR --nodebox FILE [--out OUT] [--k 100] [--words FILE]      # model → OUT/assoc/txt__havasi.parquet
                       (also OUT/havasi_rgb.parquet: the colour before the lookup table, one RGB per word)
  python havasi.py q   --out OUT --qout QOUT                                            # OUT/havasi_rgb.parquet → table → QOUT/assoc/txt__havasi.parquet
                       (the table step alone, with the table selected by WC_LUT: lookup-table alternatives)
NodeBox: --nodebox work/ext/nodebox/context (the 11 <colour>.txt word lists).  --words default = dictionary (lexicon_words.csv).

DOWNLOADS NEEDED (nothing was downloaded by this script or by its tests):
  1. ConceptNet 5.7.0 assertions: https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz
     licence CC BY-SA 4.0, ~475 MB gz (~9 GB unpacked, streamed; never unpacked to disk).
  2. NodeBox colour word lists: github.com/shoebot/shoebot, lib/colors/context/{black,blue,brown,green,grey,orange,pink,purple,red,
     white,yellow}.txt, GPL-2 (LICENSE.txt in the folder), ~1 KB each → work/ext/nodebox/context/ (record the commit hash).
  3. (already local) xkcd survey: work/lut/ext/xkcd.db — no download.
  4. (already local) OEWN 2024 for Morphy through the `wn` package (rules.py already needs it).
"""
import argparse, gzip, re, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
C11 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
# L2: the survey centroid of each basic colour name (see saturated_lab)
STOP = set("a an the of in on at to for with and or but by from as is are was were be been it its this that these those "
           "into onto over under up down out off than then very".split())          # L3
MIN_SURVEY = 3                                                                      # p.3
N_NEIGHBOURS = 10                                                                   # p.4
MAX_WORDS = 2                                                                       # L3

# ---------------------------------------------------------------- colour space (sRGB D65, as skimage.rgb2lab)
_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])
_D = 6 / 29

def rgb2lab(rgb):
    """RGB 0–255 (…×3) → Lab."""
    c = np.asarray(rgb, float) / 255
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    t = (lin @ _M.T) / _WHITE
    f = np.where(t > _D ** 3, np.cbrt(t), t / (3 * _D ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)

def lab2rgb(lab):
    """Lab → RGB 0–255 (…×3), clipped to the sRGB gamut (L7)."""
    lab = np.asarray(lab, float); fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    t = np.where(f > _D, f ** 3, 3 * _D ** 2 * (f - 4 / 29)) * _WHITE
    lin = np.clip(t @ np.linalg.inv(_M).T, 0, 1)
    c = np.where(lin > 0.0031308, 1.055 * lin ** (1 / 2.4) - 0.055, 12.92 * lin)
    return np.clip(c * 255, 0, 255)

def saturated_lab(survey):
    """L2: the Lab point of 'saturated <colour>' (p.3) = the colour centroid (p.4 rule) of the survey answers named exactly that
    basic colour. Colours with no such answer are left out."""
    nm = survey.name.astype(str).str.strip().str.lower(); out = {}
    for c in C11:
        s = survey[nm == c]
        if len(s): out[c] = centroid(rgb2lab(s[["r", "g", "b"]].to_numpy(float)))
    return out

# ---------------------------------------------------------------- concept extraction (p.3, L3 · L10)
_MORPHY = []
def noun_lemma(tok):
    """plural → singular by WordNet Morphy (nouns only, as eval/rules.link)."""
    if not _MORPHY:
        import wn, wn.morphy
        _MORPHY.append(wn.morphy.Morphy(wn.Wordnet("oewn:2024")))
    c = sorted(_MORPHY[0](tok, "n").get("n", set()))
    return tok if (not c or tok in c) else c[0]

def norm_phrase(text, lemma=noun_lemma):
    """the whole phrase normalised (stop words out, word endings): the key of a concept's own colour."""
    return " ".join(lemma(t) for t in re.findall(r"[a-z]+", str(text).lower()) if t not in STOP)

def extract_concepts(text, vocab=None, lemma=noun_lemma, max_words=MAX_WORDS):
    """Concept names found in a phrase: tokens → stop words out → word endings normalised → every run of 1..max_words adjacent
    tokens that is a concept of `vocab` (vocab None = no check; then only the whole phrase). Order kept, duplicates removed."""
    toks = [lemma(t) for t in re.findall(r"[a-z]+", str(text).lower()) if t not in STOP]
    if not toks: return []
    if vocab is None: return [" ".join(toks)]
    out = []
    for n in range(1, max_words + 1):
        for i in range(len(toks) - n + 1):
            g = " ".join(toks[i:i + n])
            if g in vocab and g not in out: out.append(g)
    return out

# ---------------------------------------------------------------- ConceptNet
def concept_term(uri):
    """/c/en/ice_cream/n/... → 'ice cream'; None if not English."""
    p = uri.split("/")
    return p[3].replace("_", " ").lower() if len(p) > 3 and p[2] == "en" else None

def read_conceptnet(path, out):
    """Stream conceptnet-assertions-5.7.0.csv.gz → English–English edges (start, rel, end, weight) as parquet."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); rows = []
    w_re = re.compile(r'"weight":\s*([0-9.eE+-]+)')
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            _, rel, s, e, js = line.rstrip("\n").split("\t", 4)
            if not (s.startswith("/c/en/") and e.startswith("/c/en/")): continue
            a, b = concept_term(s), concept_term(e)
            if '"dataset": "/d/conceptnet/4/en"' not in js: continue            # OMCS-sourced assertions only (data choice above)
            m = w_re.search(js)
            rows.append((a, rel.rsplit("/", 1)[-1], b, float(m.group(1)) if m else 1.0))
    df = pd.DataFrame(rows, columns=["start", "rel", "end", "weight"])
    df.to_parquet(out / "edges.parquet", index=False)
    print(f"ConceptNet English edges: {len(df):,}, concepts {len(set(df.start) | set(df.end)):,}", flush=True)
    return df

def association_matrix(edges):
    """edges (start, end, weight) → (scipy csr symmetric C, concept list). Duplicates summed, self-loops dropped (L6)."""
    import scipy.sparse as sp
    e = edges[edges.start != edges.end]
    names = sorted(set(e.start) | set(e.end)); ix = {n: i for i, n in enumerate(names)}
    a = e.start.map(ix).to_numpy(); b = e.end.map(ix).to_numpy(); w = e.weight.to_numpy(float)
    n = len(names)
    C = sp.coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    return C, names

def normalize_all(C):
    """L5, divisi2 SparseMatrix.normalize_all: C_ij / sqrt(‖row_i‖ ‖col_j‖), norms of the unscaled C (symmetric C: col = row)."""
    import scipy.sparse as sp
    r = np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()); d = np.where(r > 0, 1 / np.sqrt(np.where(r > 0, r, 1)), 0.0)
    return (sp.diags(d) @ C @ sp.diags(d)).tocsr()

def core3(edges, k=3):
    """L11, divisi2 network.prune(cutoff=3): keep edges whose both ends are in the k-core (distinct neighbours, no self-loops)."""
    e = edges[edges.start != edges.end]
    nb = {}
    for a, b in zip(e.start, e.end): nb.setdefault(a, set()).add(b); nb.setdefault(b, set()).add(a)
    drop = [n for n, s in nb.items() if len(s) < k]
    while drop:
        n = drop.pop()
        if n not in nb: continue
        for m in nb.pop(n):
            if m in nb:
                nb[m].discard(n)
                if len(nb[m]) == k - 1: drop.append(m)
    return e[e.start.isin(nb) & e.end.isin(nb)]

def spectral_factor(C, k=100):
    """V'' (rows unit): V' = V e^{Λ/2}, rows of V' normalised (p.4). k largest algebraic eigenvalues (L4)."""
    n = C.shape[0]
    if n <= max(k + 1, 400):
        lam, V = np.linalg.eigh(C.toarray()); lam, V = lam[::-1][:k], V[:, ::-1][:, :k]
    else:
        from scipy.sparse.linalg import eigsh
        lam, V = eigsh(C, k=k, which="LA")
    Vp = V * np.exp(lam / 2)
    nr = np.linalg.norm(Vp, axis=1, keepdims=True)
    return Vp / np.where(nr > 0, nr, 1)

# ---------------------------------------------------------------- colour knowledge
def load_nodebox(path):
    """NodeBox Colors library word lists (Shoebot copy lib/colors/context/<colour>.txt, comma-separated words) → [(word, colour)].
    `path` = the context directory; the file name is the colour."""
    pairs = []
    for f in sorted(Path(path).glob("*.txt")):
        c = f.stem.lower()
        if c not in C11: continue
        pairs += [(w.strip().lower(), c) for w in re.split(r"[,\n]", f.read_text(encoding="utf-8")) if w.strip()]
    return pairs

def collect_observations(vocab, conceptnet_edges, nodebox_pairs, survey, sat, lemma=noun_lemma):
    """concept → list of Lab points; also the survey count per concept.
    survey: DataFrame with columns name, r, g, b. Returns (obs: dict[str, list[ndarray n×3]], n_survey: dict)."""
    obs, n_survey = {}, {}
    def add(c, arr): obs.setdefault(c, []).append(np.atleast_2d(arr))
    # ConceptNet HasProperty → colour (p.3)
    if conceptnet_edges is not None:
        hp = conceptnet_edges[(conceptnet_edges.rel == "HasProperty") & conceptnet_edges.end.isin(sat)]
        for s, e in zip(hp.start, hp.end): add(s, sat[e])
    # NodeBox pairs, words normalised to ConceptNet concepts if possible (L10)
    for w, c in nodebox_pairs: add(norm_phrase(w, lemma), sat[c])
    # xkcd answers: concepts of the name
    if survey is not None and len(survey):
        names = survey.name.unique()
        cmap = {n: extract_concepts(n, vocab, lemma) for n in names}
        s = survey[["name", "r", "g", "b"]].copy(); s["concept"] = s.name.map(cmap)
        s = s.explode("concept").dropna(subset=["concept"])
        lab = rgb2lab(s[["r", "g", "b"]].to_numpy(float))
        for c, idx in s.reset_index(drop=True).groupby("concept").indices.items():
            add(c, lab[idx]); n_survey[c] = len(idx)
    return {c: np.vstack(v) for c, v in obs.items()}, n_survey

def centroid(points):
    """p.4: component-wise median, then the observation nearest to it (Euclidean Lab; first on ties)."""
    p = np.asarray(points, float); m = np.median(p, 0)
    return p[np.argmin(((p - m) ** 2).sum(1))]

def colour_table(obs, n_survey, conceptnet_edges, nodebox_pairs, vocab, lemma, sat):
    """concepts that have a colour → centroid (Lab). Survey-only concepts need ≥ MIN_SURVEY answers (p.3)."""
    external = set(conceptnet_edges[(conceptnet_edges.rel == "HasProperty") & conceptnet_edges.end.isin(sat)].start) if conceptnet_edges is not None else set()
    external |= {norm_phrase(w, lemma) for w, _ in nodebox_pairs}
    keep = [c for c in obs if c in external or n_survey.get(c, 0) >= MIN_SURVEY]
    return {c: centroid(obs[c]) for c in keep}

# ---------------------------------------------------------------- Colorizer
class Colorizer:
    def __init__(self, edges, nodebox_pairs, survey, k=100, lemma=noun_lemma, log=print):
        C, self.names = association_matrix(core3(edges)); self.ix = {n: i for i, n in enumerate(self.names)}
        self.vocab = set(edges.start) | set(edges.end); self.lemma = lemma   # all concepts carry colours; only the 3-core enters C (L11)
        Cs = normalize_all(C); log(f"matrix (3-core) {C.shape[0]:,} concepts, {C.nnz:,} entries")
        self.V = spectral_factor(Cs, k); log(f"spectral factor k={self.V.shape[1]}")
        self.sat = saturated_lab(survey)
        obs, nsv = collect_observations(self.vocab, edges, nodebox_pairs, survey, self.sat, lemma)
        self.centroids = colour_table(obs, nsv, edges, nodebox_pairs, self.vocab, lemma, self.sat)
        log(f"concepts with a colour: {len(self.centroids):,} (of which in the matrix: {sum(c in self.ix for c in self.centroids):,})")
        kn = [c for c in self.centroids if c in self.ix]                      # neighbours must be in the matrix
        self.kn_names = kn; self.kn_idx = np.array([self.ix[c] for c in kn], int)
        self.kn_lab = np.array([self.centroids[c] for c in kn]) if kn else np.zeros((0, 3))
        self.kn_V = self.V[self.kn_idx] if kn else np.zeros((0, self.V.shape[1]))

    def colour(self, word):
        """→ (rgb ndarray(3) or None, how, n_neighbours). how ∈ centroid | interp | no concept | no neighbour."""
        key = norm_phrase(word, self.lemma)
        if key in self.centroids: return lab2rgb(self.centroids[key]), "centroid", 0       # p.4 first rule
        cs = [c for c in extract_concepts(word, self.vocab, self.lemma) if c in self.ix]
        if not cs: return None, "no concept", 0
        x = self.V[[self.ix[c] for c in cs]].sum(0)                                         # V''^T · (1 per concept), L8
        score = self.kn_V @ x if len(self.kn_V) else np.zeros(0)
        top = np.argsort(-score, kind="stable")[:N_NEIGHBOURS]; top = top[score[top] > 0]  # L7
        if len(top) == 0: return None, "no neighbour", 0
        w = score[top]; lab = (w[:, None] * self.kn_lab[top]).sum(0) / w.sum()
        return lab2rgb(lab), "interp", len(top)

    def run(self, words):
        rgb = np.full((len(words), 3), np.nan); how = []; nn = []
        for i, w in enumerate(words):
            c, h, n = self.colour(w); how.append(h); nn.append(n)
            if c is not None: rgb[i] = c
        return rgb, how, nn

# ---------------------------------------------------------------- CLI
def load_survey(db):
    """Every answer (name, r, g, b) of the first xkcd survey version (random RGB), unfiltered as in the paper (p.3).
    NOT the cleaned A1/A2 tables the lookup table is built from."""
    import sqlite3
    con = sqlite3.connect(db)
    return pd.read_sql("select colorname as name, r, g, b from answers where colorname is not null", con)

def to_q(rgb):
    """RGB → 11 shares through the frozen LUT; NaN rows stay NaN (no value)."""
    sys.path.insert(0, str(HERE.parent / "lut")); import frozen
    ok = np.isfinite(rgb).all(1); q = np.full((len(rgb), 11), np.nan)
    if ok.any(): q[ok] = frozen.lut(rgb[ok])
    return q

def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("cn"); a.add_argument("--assertions", required=True); a.add_argument("--out", required=True)
    r = sub.add_parser("run"); r.add_argument("--cn", required=True); r.add_argument("--nodebox"); r.add_argument("--out", default=str(HERE / "out"))
    r.add_argument("--k", type=int, default=100); r.add_argument("--words"); r.add_argument("--survey", default=str(HERE.parent / "lut/ext/xkcd.db"))
    q = sub.add_parser("q"); q.add_argument("--out", required=True); q.add_argument("--qout", required=True)
    args = ap.parse_args()
    if args.cmd == "cn": read_conceptnet(args.assertions, args.out); return
    from text_common import dictionary_words, write_q
    if args.cmd == "q":
        d = pd.read_parquet(Path(args.out) / "havasi_rgb.parquet")
        write_q(args.qout, "assoc", "havasi", d.word.tolist(), to_q(d[["r", "g", "b"]].to_numpy(float)), info=dict(d["how"].value_counts())); return
    words = Path(args.words).read_text().split("\n") if args.words else dictionary_words()
    words = [w for w in words if w]
    edges = pd.read_parquet(Path(args.cn) / "edges.parquet")
    nb = load_nodebox(args.nodebox) if args.nodebox else []
    if not nb: print("WARNING: no NodeBox list given — differs from the paper (p.2)")
    col = Colorizer(edges, nb, load_survey(args.survey), k=args.k)
    rgb, how, nn = col.run(words)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(word=words, r=rgb[:, 0], g=rgb[:, 1], b=rgb[:, 2], how=how, n_neighbours=nn)).to_parquet(out / "havasi_rgb.parquet", index=False)
    write_q(out, "assoc", "havasi", words, to_q(rgb), info=dict(pd.Series(how).value_counts()))

if __name__ == "__main__": main()
