"""Runs the pipeline's own text methods for a given list of words (a separate process: the pipeline code is imported
unchanged, with its word list replaced by the words asked for). Prints JSON: {study: {"q": {word: [11 numbers] | null}} | {"error": text}}.

    python _pipeline_text.py <pipeline work folder> <n-gram tables folder> <mode> <study,study,...> <word> [<word> ...]
    python _pipeline_text.py countability <pipeline work folder> <n-gram tables folder> <out.tsv> <word> [<word> ...]
    python _pipeline_text.py lsa <pipeline work folder> <BNC Texts folder> <cache folder> <word> [<word> ...]
Quasimodo and ViComTe read WORDCOLOR_REF_TABLES/quasimodo_hascolor.tsv and vicomte_color-dist.jsonl instead of the n-gram tables."""
import json, os, sys
from pathlib import Path

def countability(work, tables, out, words):
    """Paik's countability table (word, plural, many_plural, much_singular) for the words asked for: the pipeline's
    text/countability.py with its word list replaced."""
    sys.path.insert(0, str(Path(work) / "text"))
    import countability as K
    K.referent_words = lambda: list(words); K.main(tables, out)

def lsa(work, bnc, cache, words):
    """Özbal's LSA value for the words asked for, from the user's own copy of the British National Corpus: the
    pipeline's text/lsa_bnc.py (build → scores), unchanged. The term vectors (about 1 GB) are kept in `cache` after the
    first run, which reads the whole corpus (some minutes)."""
    import numpy as np
    sys.path.insert(0, str(Path(work) / "text")); import lsa_bnc as L
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True); n = sum(1 for _ in Path(bnc).rglob("*.xml")); sig = cache / "lsa.json"
    if sig.is_file() and json.loads(sig.read_text()) == dict(texts=n, dims=400, seed=20261019) and (cache / "T.npy").is_file():
        vocab = json.loads((cache / "vocab.json").read_text()); T = np.load(cache / "T.npy", mmap_mode="r")
    else:
        vocab, T, info = L.build(bnc, 400, 20261019)                           # the dictionary's settings (lsa_bnc.py defaults)
        np.save(cache / "T.npy", T); (cache / "vocab.json").write_text(json.dumps(vocab)); sig.write_text(json.dumps(dict(texts=n, dims=400, seed=20261019)))
    q = L.scores(vocab, np.asarray(T), list(words))
    sys.stdout.write("\n@@RESULT@@" + json.dumps({"ozbal_lsa": {"q": {w: (None if not np.isfinite(q[i]).all() else [float(x) for x in q[i]]) for i, w in enumerate(words)}}}))

def main():
    if sys.argv[1] == "lsa": return lsa(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    if sys.argv[1] == "countability": return countability(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    work, tables, mode, studies, words = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5:]
    sys.path.insert(0, str(work / "text")); sys.path.insert(0, str(work / "eval"))
    import numpy as np
    import studies as S
    S.words_for = lambda m: list(words)                    # the methods compute "the words of the mode": here, the words asked for
    ref = os.environ.get("WORDCOLOR_REF_TABLES", "")           # the two fixed tables of referent mode are read from their own files
    FILES = {"quasimodo": os.path.join(ref, "quasimodo_hascolor.tsv"), "vicomte": os.path.join(ref, "vicomte_color-dist.jsonl")}
    out = {}
    for name in studies:
        try:
            ws, q, _ = getattr(S, name)(FILES[name] if name in FILES else tables); q = np.asarray(q, float)
            out[name] = {"q": {w: (None if not np.isfinite(q[i]).all() else [float(x) for x in q[i]]) for i, w in enumerate(ws)}}
        except BaseException as e:                         # a missing material stops one method, not the others
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    sys.stdout.write("\n@@RESULT@@" + json.dumps(out))

if __name__ == "__main__": main()
