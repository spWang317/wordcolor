"""The referent gate for words outside the dictionary, with the pipeline's own rule and estimator (a separate process:
the pipeline's label rule is imported unchanged; the estimator's fitted models are the ones the dictionary was built with).

  labels    ① noun and ③ physical entity from the data (SUBTLEX-US part-of-speech counts, Open English WordNet 2024),
            the joint label and the route: data (decided by the labels), est_phys (noun, ③ unknown → P(③ | noun)),
            est_noun_phys (① unknown → P(①∧③)).
  estimate  visual strength and the route's probability from the estimator: six sentence-embedding models (stage A:
            one fitted model per embedding and target) and the answers of three language models to the two rating
            questions, combined by the fitted stage-B models; the gate = visual ≥ its cut-off and (the joint label, or
            the route's probability ≥ its cut-off). The visual strength here is the estimate; a word that has a
            Lancaster rating is given that rating by the caller (extra.gate) instead. A word whose joint label is
            False is outside the gate whatever its visual strength, and needs no estimate.

    python _pipeline_gate.py labels   <pipeline work folder> <SUBTLEX-US file> <word> [<word> ...]
    python _pipeline_gate.py estimate <pipeline work folder> <SUBTLEX-US file> <estimator folder> <answers.json> <word> [...]
answers.json = {model name: {word: {"vis_expected": x, "phys_p_yes": y}}} (the three models of the estimator).
Prints JSON after @@RESULT@@."""
import json, os, sys, tempfile
from pathlib import Path

EMB = {"MiniLM": "sentence-transformers/all-MiniLM-L6-v2", "mpnet": "sentence-transformers/all-mpnet-base-v2",
       "bge-base": "BAAI/bge-base-en-v1.5", "bge-large": "BAAI/bge-large-en-v1.5", "e5-large": "intfloat/e5-large-v2"}   # as the estimator was fitted
ROUTE = {"est_phys": "p3", "est_noun_phys": "pj"}

def labels(work, subtlex, words):
    sys.path.insert(0, str(Path(work) / "norms" / "estimate"))
    if os.environ.get("WORDCOLOR_WN"):
        import wn; wn.config.data_directory = os.path.expanduser(os.environ["WORDCOLOR_WN"])
    import labels_io as LI
    import shutil
    t = Path(tempfile.mkdtemp()); d = t / "ext" / "subtlexus"; d.mkdir(parents=True)          # the rule reads the file at <work>/ext/subtlexus/
    f = d / "SUBTLEX-US frequency list with PoS and Zipf information.xlsx"
    try: os.symlink(Path(subtlex).resolve(), f)
    except OSError: shutil.copyfile(subtlex, f)                                               # where links are not allowed (Windows)
    LI.E = t / "norms" / "estimate"; out = {}
    try:
        for w in words:
            n, ns, p, ps = LI.label_word(w); j = False if n is False else (p if n is True else None)           # build_labels.py
            out[w] = dict(noun=n, noun_source=ns, phys=p, phys_source=ps, joint=j, route="data" if j is not None else ("est_phys" if n is True else "est_noun_phys"))
    finally: shutil.rmtree(t, ignore_errors=True)
    return out

def needs(models):
    """what the estimator step needs in this Python, checked before any language model is asked → list of what is missing"""
    miss = []
    try:
        import joblib, sklearn, sentence_transformers, torch  # noqa: F401
        want = json.loads((Path(models) / "estimator_meta.json").read_text())["sklearn"] if (Path(models) / "estimator_meta.json").is_file() else joblib.load(Path(models) / "stageB.joblib")["meta"]["sklearn"]
        if sklearn.__version__ != want: miss.append(f"scikit-learn {want} (the estimator was fitted with it; this Python has {sklearn.__version__})")
    except ImportError as e: miss.append(f"the estimator's packages (scikit-learn, joblib, sentence-transformers, torch): {e}")
    return miss

def embed(k, words):
    import numpy as np, torch
    from sentence_transformers import SentenceTransformer
    if k == "concat": return np.hstack([embed("bge-large", words), embed("e5-large", words)])
    m = SentenceTransformer(EMB[k], device="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    return m.encode([("query: " + w) if k.startswith("e5") else w for w in words], batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

def estimate(models, answers, words, lab):
    """→ {word: {visual, cut_v, p, cut_p, gate}} for the words that need the estimator (joint is not False)"""
    import numpy as np, joblib, sklearn
    B = joblib.load(Path(models) / "stageB.joblib"); meta, fitted = B["meta"], B["fitted"]
    if sklearn.__version__ != meta["sklearn"]: raise SystemExit(f"the estimator was fitted with scikit-learn {meta['sklearn']}; this Python has {sklearn.__version__}")
    ws = [w for w in words if lab[w]["joint"] is not False]; out = {w: dict(gate=False, basis="data") for w in words if lab[w]["joint"] is False}
    if not ws: return out
    A = {}; _E = {}
    def emb1(k):
        if k not in _E: _E[k] = np.hstack([emb1("bge-large"), emb1("e5-large")]) if k == "concat" else embed(k, ws)
        return _E[k]
    for k in dict.fromkeys(e for r in meta["routes"].values() for e in r["embeddings"]):
        X = emb1(k); M = joblib.load(Path(models) / f"stageA_{k}.joblib")["models"]
        A[k] = dict(v=M["vis"].predict(X), p3=M["p3"].predict_proba(X)[:, 1], pj=M["pj"].predict_proba(X)[:, 1])
    short = {m.split("/")[-1]: v for m, v in answers.items()}
    for i, w in enumerate(ws):
        r = ROUTE.get(lab[w]["route"], "p3"); R = meta["routes"][r]                           # the visual estimate does not depend on the route (same features, same fit); checked below
        miss = [m for m in R["llms"] if w not in short.get(m, {})]
        if miss: raise SystemExit(f"no answer for '{w}' from: {', '.join(miss)}")
        def vis(rr):
            RR = meta["routes"][rr]; return float(fitted[rr]["visual"].predict(np.array([[A[e]["v"][i] for e in RR["embeddings"]] + [short[m][w]["vis_expected"] for m in RR["llms"]]]))[0])
        v = vis(r); o = dict(visual=v, cut_v=R["cut_v"], route=lab[w]["route"])
        if lab[w]["route"] == "data": o.update(gate=bool(v >= R["cut_v"]), basis="data, visual strength estimated")   # joint is True here
        else:
            p = float(fitted[r]["physical"].predict_proba(np.array([[A[e][r][i] for e in R["embeddings"]] + [short[m][w]["phys_p_yes"] for m in R["llms"]]]))[0, 1])
            o.update(p=p, cut_p=R["cut_p"], gate=bool(v >= R["cut_v"] and p >= R["cut_p"]), basis=lab[w]["route"])
        out[w] = o
    return out

if __name__ == "__main__":
    cmd, work, sub = sys.argv[1:4]
    if cmd == "needs": res = needs(sub)                                                        # python _pipeline_gate.py needs - <estimator folder>
    elif cmd == "labels": res = labels(work, sub, sys.argv[4:])
    else:
        lab = labels(work, sub, sys.argv[6:]); res = dict(labels=lab, gate=estimate(sys.argv[4], json.load(open(sys.argv[5])), sys.argv[6:], lab))
    sys.stdout.write("\n@@RESULT@@" + json.dumps(res))
