"""Özbal et al. 2011 LSA on the British National Corpus (BNC, document = one text, no weighting, 400 dimensions —
the dimension from the same authors' 2010 BNC setting). Term-by-document count matrix → truncated SVD → term vectors;
the value of a word = cosine with each of the 11 colour-name vectors; negative cosines → 0; shares.
"No value" = the word is not in the BNC vocabulary; all cosines ≤ 0 = no signal.
Input: the BNC XML Edition folder (Texts/**/*.xml, <w> elements). Tokens: the text of <w>, lower-cased, alphabetic only,
gray and grey stay separate tokens; the colour vectors use "grey" (Özbal's colour list). CPU only (no GPU).
Usage: python lsa_bnc.py --bnc /path/to/BNC/Texts --out OUT [--dims 400] [--seed 20261019]"""
import argparse, re, sys, time, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy import sparse
sys.path.insert(0, str(Path(__file__).parent))
from text_common import C11, words_for, write_q, normalise   # noqa: E402

ALPHA = re.compile(r"^[a-z]+$")

def tokens(xml_path):
    for _, el in ET.iterparse(xml_path, events=("end",)):
        if el.tag == "w" and el.text:
            t = el.text.strip().lower()
            if ALPHA.match(t): yield t
        el.clear()

def build(bnc, dims, seed):
    files = sorted(Path(bnc).rglob("*.xml")); vocab = {}; rows, cols, vals = [], [], []
    for j, f in enumerate(files):
        c = {}
        for t in tokens(f):
            i = vocab.setdefault(t, len(vocab)); c[i] = c.get(i, 0) + 1
        rows += list(c); cols += [j] * len(c); vals += list(c.values())
        if j % 500 == 0: print(f"{j}/{len(files)} texts, vocabulary {len(vocab):,}", flush=True)
    X = sparse.csr_matrix((np.array(vals, float), (rows, cols)), shape=(len(vocab), len(files)))   # terms × documents, raw counts
    from sklearn.decomposition import TruncatedSVD
    k = min(dims, min(X.shape) - 1)
    svd = TruncatedSVD(n_components=k, algorithm="randomized", n_iter=7, random_state=seed)
    T = svd.fit_transform(X)                                                   # term vectors (U·Σ)
    return vocab, T, dict(texts=len(files), vocabulary=len(vocab), dims=k)

def scores(vocab, T, words):
    nrm = np.linalg.norm(T, axis=1, keepdims=True); Tn = T / np.where(nrm > 0, nrm, 1)
    cidx = [vocab.get(c) for c in C11]
    if any(i is None for i in cidx): sys.exit(f"colour names missing from the BNC vocabulary: {[c for c, i in zip(C11, cidx) if i is None]}")
    Cv = Tn[cidx]; q = np.full((len(words), 11), np.nan)
    for r, w in enumerate(words):
        i = vocab.get(w)
        if i is not None: q[r] = np.clip(Tn[i] @ Cv.T, 0, None)
    return np.where(np.isfinite(q).all(1, keepdims=True), normalise(np.nan_to_num(q)), np.nan)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bnc", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--dims", type=int, default=400); ap.add_argument("--seed", type=int, default=20261019)
    a = ap.parse_args(); t0 = time.time()
    vocab, T, info = build(a.bnc, a.dims, a.seed); words = words_for("assoc")
    info["minutes"] = round((time.time() - t0) / 60, 1)
    write_q(a.out, "assoc", "ozbal_lsa", words, scores(vocab, T, words), info)
