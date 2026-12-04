"""Stage A (local): embedding-only search, chosen by 5-fold CV inside the 80% training part only.
Held-out words are predicted with the refitted best settings and SAVED, but NOT scored here
(scored once, later, in search_combine.py).
Targets: visual strength (regression, every training word) and two physical routes (classification):
  p3 = P(③ | noun)  — trained on training nouns whose ③ is known (route "est_phys": noun known from data, ③ unknown)
  pj = P(①∧③)       — trained on training words whose ①∧③ is known, non-nouns included (route "est_noun_phys")
Embeddings: MiniLM, mpnet, bge-base, bge-large, e5-large (+ concat of bge-large and e5-large); cached to emb_cache/.
Visual models: ridge (alpha by inner CV) · Nyström RBF (gamma 0.5/1/2, 1,500 comps) + ridge · hist. gradient boosting
(lr 0.05/0.1) · MLP (256, alpha 1e-4/1e-3, early stopping). Physical: logistic (C by inner CV) · Nyström + logistic ·
hist. gradient boosting · MLP — same grids, fitted separately for each route.
Per embedding: visual model with best CV r, each route's physical model with best CV AUC; gate F1 of each route on
out-of-fold predictions. Cut-offs by one rule (calibrated share): the visual cut-off makes the share of training words
predicted ≥ cut equal the true share ≥ 3.5; each route's probability cut-off makes the share predicted positive equal the
true positive share among that route's training words.
Outputs: search_embed.md (CV table), search_embed_oof.npz (out-of-fold + all-word predictions of each embedding's best
models, labels_sha), estimator_models/stageA_<embedding>.joblib (refit models)."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, joblib, sklearn
from sklearn.linear_model import RidgeCV, LogisticRegressionCV
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sentence_transformers import SentenceTransformer
import torch

OUT = Path(__file__).parent; C = OUT / "emb_cache"; C.mkdir(exist_ok=True); M = OUT / "estimator_models"; M.mkdir(exist_ok=True)
SEED, TH = 20261019, 3.5
sys.path.insert(0, str(OUT)); from labels_io import read_labels, known, true
L = read_labels(); LSHA = hashlib.sha256((OUT / "all_labels.csv").read_bytes()).hexdigest()
fs = json.load(open(OUT / "llm_input_all/fewshot.json")); few = {w for w, _ in fs["visual"]} | {w for w, _ in fs["physical"]}
y = L["Visual.mean"].to_numpy(); nn = true(L.noun); pk = known(L.phys); pt = true(L.phys); jk = known(L.joint); jt = true(L.joint)
tr = (~L.test.to_numpy(bool)) & ~L.word.isin(few).to_numpy()
ROUTE = {"p3": (tr & nn & pk, pt), "pj": (tr & jk, jt)}          # training words and target of each route
EMB = {"MiniLM": "sentence-transformers/all-MiniLM-L6-v2", "mpnet": "sentence-transformers/all-mpnet-base-v2",
       "bge-base": "BAAI/bge-base-en-v1.5", "bge-large": "BAAI/bge-large-en-v1.5", "e5-large": "intfloat/e5-large-v2"}
dev = "mps" if torch.backends.mps.is_available() else "cpu"
def emb(k):
    """embeddings for L.word; the cache stores its own word order (<k>_words.txt; a cache without that file
    follows the word order of all_labels_wn30.csv). Words missing from the cache are encoded and appended."""
    f = C / f"{k}.npy"; fw = C / f"{k}_words.txt"
    if f.exists():
        order = fw.read_text().split("\n") if fw.exists() else pd.read_csv(OUT / "all_labels_wn30.csv", keep_default_na=False).word.tolist()
        X = np.load(f); idx = pd.Index(order).get_indexer(L.word)
        if (idx < 0).any():
            new = L.word[idx < 0].tolist(); m = SentenceTransformer(EMB[k], device=dev)
            Xn = m.encode([("query: " + w) if k.startswith("e5") else w for w in new], batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            X = np.vstack([X, Xn]); order = list(order) + new; np.save(f, X); fw.write_text("\n".join(order))
            idx = pd.Index(order).get_indexer(L.word)
        return X[idx]
    m = SentenceTransformer(EMB[k], device=dev); texts = [("query: " + w) if k.startswith("e5") else w for w in L.word]
    X = m.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    np.save(f, X); fw.write_text("\n".join(L.word)); return X
VIS = {"ridge": lambda: RidgeCV(alphas=np.logspace(-1, 3, 9)),
       **{f"nys-g{g}": (lambda g=g: make_pipeline(Nystroem(gamma=g, n_components=1500, random_state=SEED), RidgeCV(alphas=np.logspace(-1, 3, 9)))) for g in (0.5, 1, 2)},
       **{f"hgb-lr{lr}": (lambda lr=lr: HistGradientBoostingRegressor(learning_rate=lr, max_iter=400, early_stopping=True, random_state=SEED)) for lr in (0.05, 0.1)},
       **{f"mlp-a{a}": (lambda a=a: MLPRegressor(hidden_layer_sizes=(256,), alpha=a, early_stopping=True, max_iter=200, random_state=SEED)) for a in (1e-4, 1e-3)}}
PHY = {"logit": lambda: LogisticRegressionCV(Cs=8, cv=3, max_iter=3000, scoring="roc_auc"),
       **{f"nys-g{g}": (lambda g=g: make_pipeline(Nystroem(gamma=g, n_components=1500, random_state=SEED), LogisticRegressionCV(Cs=6, cv=3, max_iter=3000, scoring="roc_auc"))) for g in (0.5, 1, 2)},
       **{f"hgb-lr{lr}": (lambda lr=lr: HistGradientBoostingClassifier(learning_rate=lr, max_iter=400, early_stopping=True, random_state=SEED)) for lr in (0.05, 0.1)},
       **{f"mlp-a{a}": (lambda a=a: MLPClassifier(hidden_layer_sizes=(256,), alpha=a, early_stopping=True, max_iter=200, random_state=SEED)) for a in (1e-4, 1e-3)}}
itr = np.where(tr)[0]
kf = list(KFold(5, shuffle=True, random_state=SEED).split(itr))
RI = {r: np.where(m)[0] for r, (m, _) in ROUTE.items()}
RF = {r: list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(RI[r], ROUTE[r][1][RI[r]])) for r in ROUTE}
def oof_vis(X, make):
    o = np.full(len(L), np.nan)
    for a, b in kf: o[itr[b]] = make().fit(X[itr[a]], y[itr[a]]).predict(X[itr[b]])
    return o
def oof_phy(X, make, r):
    o = np.full(len(L), np.nan); idx, t = RI[r], ROUTE[r][1]
    for a, b in RF[r]: o[idx[b]] = make().fit(X[idx[a]], t[idx[a]]).predict_proba(X[idx[b]])[:, 1]
    return o
def cal(pred, truth):
    """cut-off giving the same share of positives as the truth (one rule for visual and probability cut-offs)."""
    return float(np.quantile(pred, 1 - np.mean(truth)))
def gate_f1(v, p, cv, cp, idx, t):
    g = (y[idx] >= TH) & t[idx]; gh = (v[idx] >= cv) & (p[idx] >= cp); tp = np.sum(g & gh)
    pr, rc = tp / max(gh.sum(), 1), tp / max(g.sum(), 1); return 2 * pr * rc / max(pr + rc, 1e-9), pr, rc
rows, keep = [], {}
log = open(OUT / "search_embed.log", "a"); print(f"== start {time.ctime()} labels {LSHA[:16]}", file=log, flush=True)
for k in list(EMB) + ["concat"]:
    X = np.hstack([emb("bge-large"), emb("e5-large")]) if k == "concat" else emb(k)
    vres = {}
    for n, mk in VIS.items():
        t0 = time.time(); o = oof_vis(X, mk); vres[n] = (np.corrcoef(o[itr], y[itr])[0, 1], o)
        print(f"{k} vis {n} r={vres[n][0]:.4f} ({time.time()-t0:.0f}s)", file=log, flush=True)
    bv = max(vres, key=lambda n: vres[n][0]); ov = vres[bv][1]; cv = cal(ov[itr], y[itr] >= TH)
    row = dict(embedding=k, vis_model=bv, vis_r=vres[bv][0], cut_v=cv); store = dict(oof_v=ov); models = {"vis": VIS[bv]().fit(X[itr], y[itr])}
    store["all_v"] = models["vis"].predict(X)
    for r, (_, t) in ROUTE.items():
        pres = {}
        for n, mk in PHY.items():
            t0 = time.time(); o = oof_phy(X, mk, r); pres[n] = (roc_auc_score(t[RI[r]], o[RI[r]]), o)
            print(f"{k} {r} {n} auc={pres[n][0]:.4f} ({time.time()-t0:.0f}s)", file=log, flush=True)
        bp = max(pres, key=lambda n: pres[n][0]); op = pres[bp][1]; cp = cal(op[RI[r]], t[RI[r]])
        f1, pr, rc = gate_f1(ov, op, cv, cp, RI[r], t)
        models[r] = PHY[bp]().fit(X[RI[r]], t[RI[r]]); store[f"oof_{r}"] = op; store[f"all_{r}"] = models[r].predict_proba(X)[:, 1]
        row.update({f"{r}_model": bp, f"{r}_auc": pres[bp][0], f"{r}_cut": cp, f"{r}_f1": f1, f"{r}_prec": pr, f"{r}_rec": rc,
                    f"{r}_all": " ".join(f"{n}:{v[0]:.3f}" for n, v in pres.items())})
    row["vis_all"] = " ".join(f"{n}:{v[0]:.3f}" for n, v in vres.items())
    keep[k] = store; rows.append(row); print(row, file=log, flush=True)
    joblib.dump(dict(models=models, embedding=k, sklearn=sklearn.__version__, labels_sha=LSHA), M / f"stageA_{k}.joblib")
    np.savez_compressed(OUT / "search_embed_oof.npz", labels_sha=np.array(LSHA), embeddings=np.array(list(keep)),
                        **{f"{e}__{f}": v for e, d_ in keep.items() for f, v in d_.items()})
r = pd.DataFrame(rows)
out = ["# Stage A — embedding-only search, 5-fold CV inside the training 80% (generated by search_embed.py)", "",
       f"Labels sha256 {LSHA[:16]}. Training words {int(tr.sum()):,}; route p3 = P(③ | noun) trained on {len(RI['p3']):,} nouns with ③ known; "
       f"route pj = P(①∧③) trained on {len(RI['pj']):,} words with ①∧③ known. Few-shot words excluded. Held-out not scored here.", "",
       "| embedding | visual model | CV r | p3 model | AUC | gate F1 (p3) | pj model | AUC | gate F1 (pj) |", "|---|---|---|---|---|---|---|---|---|"]
out += [f"| {x.embedding} | {x.vis_model} | {x.vis_r:.3f} | {x.p3_model} | {x.p3_auc:.3f} | {x.p3_f1:.3f} | {x.pj_model} | {x.pj_auc:.3f} | {x.pj_f1:.3f} |" for x in r.itertuples()]
out += ["", "All candidates (CV r / AUC):", ""] + [f"- {x.embedding}: visual {x.vis_all}; p3 {x.p3_all}; pj {x.pj_all}" for x in r.itertuples()]
(OUT / "search_embed.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
print(f"== done {time.ctime()}", file=log, flush=True)
