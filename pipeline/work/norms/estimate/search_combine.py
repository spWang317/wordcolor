"""Stage B: combine embedding and open-LLM estimates; choose ONLY by 5-fold CV inside the training 80%, then score the
held-out 20% ONCE with the chosen settings.
Two routes, each chosen on its own (data are never overridden by an estimate):
  p3 = P(③ | noun) for words whose noun status is known from data and ③ is not (gate basis "est_phys");
  pj = P(①∧③)      for words whose noun status is unknown (gate basis "est_noun_phys").
Inputs: search_embed_oof.npz (stage A; must carry the sha256 of the current all_labels.csv and all six embeddings), LLM
answers per model (server; visual = expected digit 0-5, physical = P(yes) to "As a noun, does 'X' refer to a physical
entity …", the same wording for every word; files llm_all_ / llm_add_ / llm_add2_ / llm_physall_<model>.csv together
cover every dictionary word).
Candidate feature sets (each with a visual part and a physical part): emb_best (best embedding of stage A for the route,
by gate F1 then r), emb_all, llm_all, emb_best + one LLM, emb_best + all LLMs, emb_all + all LLMs. Combiners: linear
(ridge / logistic) vs hist. gradient boosting. Cut-offs by one rule (calibrated share, inside training). Selection per
route: highest CV gate F1; only an exact tie is broken by visual r.
Held-out, scored once, one block per route: visual r, physical AUC, and gate F1 / precision / recall / accuracy under
two readings of the same predictions — module (visual estimated) and dictionary (visual = Lancaster). Pre-declared extra
line (route pj): held-out words absent from SUBTLEX-US whose ①∧③ is known (stand-in for words without part-of-speech
evidence). Nothing here is used to choose.
Outputs: search_combine.md, estimates_all.csv (v3_est, p3_est, vj_est, pj_est for every dictionary word),
estimates_out_of_sample.csv (training words: out-of-fold; held-out: refit), estimator_meta.json (choices, cut-offs,
labels sha), estimator_models/stageB.joblib (fitted combiners)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib, sklearn
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).parent; SEED, TH = 20261019, 3.5; M = OUT / "estimator_models"
sys.path.insert(0, str(OUT)); from labels_io import read_labels, known, true
L = read_labels(); LSHA = hashlib.sha256((OUT / "all_labels.csv").read_bytes()).hexdigest()
fs = json.load(open(OUT / "llm_input_all/fewshot.json")); few = {w for w, _ in fs["visual"]} | {w for w, _ in fs["physical"]}
y = L["Visual.mean"].to_numpy(); nn = true(L.noun); pk = known(L.phys); pt = true(L.phys); jk = known(L.joint); jt = true(L.joint)
isfew = L.word.isin(few).to_numpy(); tr = ~L.test.to_numpy(bool) & ~isfew; te = L.test.to_numpy(bool) & ~isfew
ROUTE = {"p3": (nn & pk, pt), "pj": (jk, jt)}                    # words with a known target, and the target, per route
EMB6 = {"MiniLM", "mpnet", "bge-base", "bge-large", "e5-large", "concat"}

Z = np.load(OUT / "search_embed_oof.npz")
if "labels_sha" not in Z.files or str(Z["labels_sha"]) != LSHA:
    sys.exit("stage A output was not made from the current all_labels.csv — run search_embed.py first")
EMB = sorted(str(e) for e in Z["embeddings"])
if set(EMB) != EMB6: sys.exit(f"stage A output is incomplete: {EMB}")

def rd(p): return pd.read_csv(p, keep_default_na=False, na_values=[""]).set_index("word")
def llm_table(p):
    """one LLM's answers for every dictionary word: the first run (llm_all_), then frog / grape (llm_add2_, re-asked because
    stray spaces made their first answers unreadable) for both questions, then physical answers from the follow-up runs (llm_add_, llm_physall_)."""
    t = rd(p)
    add2 = p.with_name(p.name.replace("llm_all_", "llm_add2_"))
    if add2.exists(): t = pd.concat([t, rd(add2).drop(index=t.index, errors="ignore")])
    for pre in ("llm_add_", "llm_physall_"):
        f = p.with_name(p.name.replace("llm_all_", pre))
        if f.exists(): t["phys_p_yes"] = t.phys_p_yes.fillna(rd(f).phys_p_yes)
    return t.reindex(L.word)
LLM = {p.stem.replace("llm_all_", ""): llm_table(p) for p in sorted(OUT.glob("llm_all_*.csv"))}
if len(LLM) != 3: sys.exit(f"expected 3 LLMs, found {list(LLM)}")
missing = {m: int(LLM[m].phys_p_yes.isna().sum() + LLM[m].vis_expected.isna().sum()) for m in LLM}
if any(missing.values()): sys.exit(f"dictionary words without an LLM answer: {missing} (run run_llms_physall_server.sh first)")

def cal(pred, truth): return float(np.quantile(pred, 1 - np.mean(truth)))
def gate(v, p, cv, cp, idx, t, lancaster=False):
    g = (y[idx] >= TH) & t[idx]; gh = ((y[idx] >= TH) if lancaster else (v[idx] >= cv)) & (p[idx] >= cp); tp = np.sum(g & gh)
    pr, rc = tp / max(gh.sum(), 1), tp / max(g.sum(), 1)
    return dict(f1=2 * pr * rc / max(pr + rc, 1e-9), prec=pr, rec=rc, acc=float(np.mean(gh == g)), n=len(idx), pos=int(g.sum()))
itr = np.where(tr)[0]
RI = {r: np.where(tr & m)[0] for r, (m, _) in ROUTE.items()}
def a_score(e, r):   # stage A ranking for the route: its own gate F1, then r
    ov, op = Z[f"{e}__oof_v"], Z[f"{e}__oof_{r}"]; t = ROUTE[r][1]
    cv, cp = cal(ov[itr], y[itr] >= TH), cal(op[RI[r]], t[RI[r]])
    return gate(ov, op, cv, cp, RI[r], t)["f1"], np.corrcoef(ov[itr], y[itr])[0, 1]
BEST = {r: max(EMB, key=lambda e: a_score(e, r)) for r in ROUTE}

def feats(embs, llms, r, train_side):
    """visual and physical (route r) feature matrices. train_side=True: embedding columns are out-of-fold predictions
    (training words); False: predictions of the stage-A model refit on all training words."""
    kv, kp = ("oof_v", f"oof_{r}") if train_side else ("all_v", f"all_{r}")
    V = [Z[f"{e}__{kv}"] for e in embs] + [LLM[m].vis_expected.to_numpy(float) for m in llms]
    P = [Z[f"{e}__{kp}"] for e in embs] + [LLM[m].phys_p_yes.to_numpy(float) for m in llms]
    return np.column_stack(V), np.column_stack(P)
def sets(r):
    S = {"emb_best": ([BEST[r]], []), "emb_all": (EMB, []), "llm_all": ([], list(LLM))}
    for m in LLM: S[f"emb_best+{m}"] = ([BEST[r]], [m])
    S["emb_best+llm_all"] = ([BEST[r]], list(LLM)); S["emb_all+llm_all"] = (EMB, list(LLM)); return S
COMB = {"linear": (lambda: RidgeCV(alphas=np.logspace(-3, 3, 13)), lambda: LogisticRegression(max_iter=3000)),
        "hgb": (lambda: HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, early_stopping=True, random_state=SEED),
                lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, early_stopping=True, random_state=SEED))}
kf = list(KFold(5, shuffle=True, random_state=SEED + 1).split(itr))

R, PICK, OOF = [], {}, {}
for r, (_, t) in ROUTE.items():
    idx = RI[r]; skf = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 1).split(idx, t[idx]))
    for sname, (embs, llms) in sets(r).items():
        V, P = feats(embs, llms, r, True)
        for cname, (mv, mp) in COMB.items():
            ov = np.full(len(L), np.nan); op = np.full(len(L), np.nan)
            for a, b in kf: ov[itr[b]] = mv().fit(V[itr[a]], y[itr[a]]).predict(V[itr[b]])
            for a, b in skf: op[idx[b]] = mp().fit(P[idx[a]], t[idx[a]]).predict_proba(P[idx[b]])[:, 1]
            cv, cp = cal(ov[itr], y[itr] >= TH), cal(op[idx], t[idx]); g = gate(ov, op, cv, cp, idx, t)
            OOF[(r, sname, cname)] = (ov, op)
            R.append(dict(route=r, features=sname, combiner=cname, r=np.corrcoef(ov[itr], y[itr])[0, 1], auc=roc_auc_score(t[idx], op[idx]),
                          cut_v=cv, cut_p=cp, f1=g["f1"], prec=g["prec"], rec=g["rec"]))
R = pd.DataFrame(R)
for r in ROUTE:
    q = R[R.route == r]; top = q[q.f1 == q.f1.max()]; PICK[r] = top.loc[top.r.idxmax()]
if "--dry" in sys.argv:   # code check: CV table only, held-out untouched
    print(R.round(3).to_string(), "\n", {r: (p.features, p.combiner) for r, p in PICK.items()}); sys.exit()

# held-out: refit each route's chosen combiners on all training words (embedding = out-of-fold features), apply to all
sub = set(pd.read_excel(OUT.parents[1] / "ext/subtlexus/SUBTLEX-US frequency list with PoS and Zipf information.xlsx", dtype=str,
                        keep_default_na=False, usecols=["Word"]).fillna("").Word.str.strip().str.lower())
nosub = ~L.word.isin(sub).to_numpy()
est, oos, meta, held, fitted = {"word": L.word}, {"word": L.word}, {"labels_sha": LSHA, "sklearn": sklearn.__version__, "routes": {}}, [], {}
for r, (m, t) in ROUTE.items():
    p = PICK[r]; embs, llms = sets(r)[p.features]; mv, mp = COMB[p.combiner]
    Vtr, Ptr = feats(embs, llms, r, True); Vall, Pall = feats(embs, llms, r, False)
    fv = mv().fit(Vtr[itr], y[itr]); fp = mp().fit(Ptr[RI[r]], t[RI[r]]); fitted[r] = dict(visual=fv, physical=fp)
    ev, ep = fv.predict(Vall), fp.predict_proba(Pall)[:, 1]
    k = "3" if r == "p3" else "j"; est[f"v{k}_est"] = ev; est[f"{r}_est"] = ep
    ov, op = OOF[(r, p.features, p.combiner)]
    oos[f"v{k}_oos"] = np.where(tr, ov, np.where(te, ev, np.nan)); oos[f"{r}_oos"] = np.where(tr & m, op, np.where(te, ep, np.nan))
    meta["routes"][r] = dict(features=p.features, embeddings=list(embs), llms=list(llms), combiner=p.combiner, cut_v=float(p.cut_v), cut_p=float(p.cut_p))
    ite = np.where(te & m)[0]
    for name, ix in [("all held-out", ite)] + ([("stand-in: absent from SUBTLEX-US", np.where(te & m & nosub)[0])] if r == "pj" else []):
        gm, gd = gate(ev, ep, p.cut_v, p.cut_p, ix, t), gate(ev, ep, p.cut_v, p.cut_p, ix, t, lancaster=True)
        held.append(dict(route=r, words=name, n=gm["n"], pos=gm["pos"], r=np.corrcoef(ev[np.where(te)[0]], y[te])[0, 1] if name == "all held-out" else np.nan,
                         auc=roc_auc_score(t[ix], ep[ix]), **{f"mod_{a}": gm[a] for a in ("f1", "prec", "rec", "acc")},
                         **{f"dic_{a}": gd[a] for a in ("f1", "prec", "rec", "acc")}))
pd.DataFrame(est).to_csv(OUT / "estimates_all.csv", index=False); pd.DataFrame(oos).to_csv(OUT / "estimates_out_of_sample.csv", index=False)
(OUT / "estimator_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
joblib.dump(dict(fitted=fitted, meta=meta), M / "stageB.joblib")
H = pd.DataFrame(held)
out = ["# Stage B — combination search, 5-fold CV inside the training 80% (generated by search_combine.py)", "",
       f"Labels sha256 {LSHA[:16]}. Training words {int(tr.sum()):,}: route p3 {len(RI['p3']):,} (nouns, ③ known), route pj {len(RI['pj']):,} (①∧③ known); "
       f"held-out {int(te.sum()):,}; few-shot words excluded from both. Embeddings: {', '.join(EMB)} (best per route: {BEST}). LLMs: {', '.join(LLM)}.", "",
       "| route | features | combiner | CV visual r | CV AUC | visual cut | probability cut | CV gate F1 | precision | recall |", "|---|---|---|---|---|---|---|---|---|---|"]
out += [f"| {x.route} | {x.features} | {x.combiner} | {x.r:.3f} | {x.auc:.3f} | {x.cut_v:.3f} | {x.cut_p:.3f} | {x.f1:.3f} | {x.prec:.3f} | {x.rec:.3f} |"
        for x in R.sort_values(["route", "f1"], ascending=[True, False]).itertuples()]
out += [""] + [f"**Chosen for {r} (training CV only): {p.features}, {p.combiner}, visual cut {p.cut_v:.3f}, probability cut {p.cut_p:.3f}.**" for r, p in PICK.items()]
out += ["", "**Held-out, scored once** (module = visual estimated; dictionary = visual from Lancaster):", "",
        "| route | words | n | positives | visual r | AUC | module F1 | precision | recall | accuracy | dictionary F1 | precision | recall | accuracy |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
out += [f"| {x.route} | {x.words} | {x.n:,} | {x.pos:,} | {'' if np.isnan(x.r) else f'{x.r:.3f}'} | {x.auc:.3f} | {x.mod_f1:.3f} | {x.mod_prec:.3f} | {x.mod_rec:.3f} | {x.mod_acc:.3f} | "
        f"{x.dic_f1:.3f} | {x.dic_prec:.3f} | {x.dic_rec:.3f} | {x.dic_acc:.3f} |" for x in H.itertuples()]
out += ["", f"estimates_all.csv sha256 {hashlib.sha256((OUT / 'estimates_all.csv').read_bytes()).hexdigest()[:16]}"]
(OUT / "search_combine.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
