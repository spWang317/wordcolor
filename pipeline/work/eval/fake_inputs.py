"""Dry run for score.py: writes FAKE inputs in the standard formats (no real values, no locked data are read).
Planted signals so the direction of every analysis can be checked by eye in the report:
  - each word has a hidden "true" human distribution; groups / studies are noisy copies (img least noisy, llm most);
    merged = equal-weight mix -> merged should agree better than most single studies;
  - words with high hidden distinctness get high S, high human strength, high U and better agreement;
  - abstract words (low concreteness) get noisier values -> B2 concreteness coefficient should favour concrete words;
  - Stroop effect grows with our share of the congruent colour; senses: sense value is closer to the sense colour.
Run: python3 fake_inputs.py <out folder>  then  python3 score.py <out folder> --boot 200"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
C11 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
STUDIES = {"img": ["screenshot", "rathore", "ozbalimg", "lindner"], "txt": ["setlur", "ozballsa", "mohammad"], "llm": ["zhang", "mukherjee"]}
REF_STUDIES = {"img": ["gencolor"], "txt": ["grefenstette", "ozbalmi", "quasimodo", "vicomte"], "llm": ["paik"]}
rng = np.random.default_rng(7); out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
N = 3000; words = [f"w{i:05d}" for i in range(N)]
conc = rng.uniform(1, 5, N); zipf = rng.uniform(1.5, 6.5, N); dist = rng.beta(2, 3, N)          # hidden distinctness 0-1
def dirich(alpha): return rng.dirichlet(alpha)
true = np.array([dirich(np.full(11, 0.3) + 8 * d * (np.arange(11) == rng.integers(11))) for d in dist])
def noisy(P, k):                                   # k = noise level; abstract words noisier
    out = []
    for p, c in zip(P, conc):
        a = p * (60 / k) * (0.5 + c / 5) + 0.05; out.append(rng.dirichlet(a))
    return np.array(out)
def write_values(variant, mode, studies, shift=0.0):
    cols = {"word": words}; groups = {}
    for g, ss in studies.items():
        k = {"img": 1.0, "txt": 1.6, "llm": 2.2}[g] + shift; S_ = []
        for s in ss:
            P = noisy(true, k); miss = rng.random(N) < (0.3 if s in ("mohammad", "setlur", "quasimodo") else 0.05)
            P[miss] = np.nan; S_.append(P)
            for j, c in enumerate(C11): cols[f"s_{s}_{c}"] = P[:, j]
        G = np.nanmean(np.stack(S_), 0) * (0.5 + dist[:, None]); groups[g] = G
        for j, c in enumerate(C11): cols[f"g_{g}_{c}"] = G[:, j]
    M = np.nanmean(np.stack([groups[g] / groups[g].sum(1, keepdims=True) for g in groups]), 0)
    for j, c in enumerate(C11): cols[f"m_{c}"] = M[:, j]
    cols["n_groups"] = np.sum([np.isfinite(groups[g]).all(1) for g in groups], 0)
    cols["U"] = np.clip(0.4 + 0.5 * dist + rng.normal(0, 0.08, N), 0, 1); cols["S"] = 4 * dist - 1 + rng.normal(0, 0.5, N)
    if variant == "nobaseline": cols["U"] = cols["S"] = np.full(N, np.nan)       # no baseline → no B · m0 → no S (E1)
    pd.DataFrame(cols).to_parquet(out / f"values_{variant}_{mode}.parquet")
write_values("main", "assoc", STUDIES); write_values("main", "ref", REF_STUDIES)
write_values("nobaseline", "assoc", STUDIES, shift=0.6); write_values("nobaseline", "ref", REF_STUDIES, shift=0.6)
def counts(P, n):
    return np.array([rng.multinomial(n, p) for p in P])
def dist_ref(name, idx, n_resp, halves, mode):
    C = counts(true[idx], n_resp); df = pd.DataFrame(C / C.sum(1, keepdims=True), columns=C11)
    df.insert(0, "word", [words[i] for i in idx]); df["half"] = halves; df["mode"] = mode
    df.to_parquet(out / f"ref_dist_{name}.parquet")
    rows = [dict(resp=k, word=words[i], **{c: float(j == ci) for j, c in enumerate(C11)}) for i, row in zip(idx, C) for ci, k_n in enumerate(row) for k in range(k_n) for j in [ci]]
    pd.DataFrame(rows).to_parquet(out / f"ref_resp_{name}.parquet")
pick = lambda k, lo=0: rng.choice(np.arange(lo, N), k, replace=False)
ki = pick(143); dist_ref("keha", ki, 120, np.where(np.arange(143) < 71, "pilot", "test"), "assoc")
si = pick(158); dist_ref("sutton", si, 100, np.where(np.arange(158) < 79, "fit", "test"), "assoc")
ci = pick(521); dist_ref("coda", ci, 30, np.where(np.arange(521) < 261, "pilot", "test"), "ref")
gi = pick(70); dist_ref("gptcca", gi, 40, np.full(70, "all"), "assoc")
ji = pick(20); dfj = pd.DataFrame(true[ji], columns=C11); dfj.insert(0, "word", [words[i] for i in ji]); dfj["half"] = "all"; dfj["mode"] = "assoc"
dfj.to_parquet(out / "ref_dist_jonauskaite.parquet")
resp = [dict(resp=r, word=words[i], **dict(zip(C11, rng.dirichlet(true[i] * 5 + 0.2)))) for r in range(60) for i in ji]
pd.DataFrame(resp).to_parquet(out / "ref_resp_jonauskaite.parquet")
ni = pick(2000); tops = ["|".join(C11[j] for j in np.flatnonzero(c == c.max())) for c in counts(true[ni], 4)]
T = pd.DataFrame({"word": [words[i] for i in ni], "half": np.where(np.arange(2000) % 2 == 0, "fit", "test"), "mode": "assoc", "top": tops})
T.iloc[:1500].to_parquet(out / "ref_top_nrc_A.parquet"); T.iloc[1500:].to_parquet(out / "ref_top_nrc_C.parquet")
wi = pick(800); tops = ["|".join(C11[j] for j in np.flatnonzero(c == c.max())) for c in counts(true[wi], 6)]
pd.DataFrame({"word": [words[i] for i in wi], "half": "all", "mode": "assoc", "top": tops}).to_parquet(out / "ref_top_swow.parquet")
strength = lambda idx: 30 + 60 * dist[idx] + rng.normal(0, 8, len(idx))
pd.DataFrame({"word": [words[i] for i in ki], "half": np.where(np.arange(143) < 71, "pilot", "test"), "mode": "assoc", "strength": strength(ki)}).to_parquet(out / "ref_strength_keha.parquet")
pd.DataFrame({"word": [words[i] for i in wi], "half": "all", "mode": "assoc", "strength": dist[wi] * 0.2 + rng.normal(0, 0.03, len(wi))}).to_parquet(out / "ref_strength_swow.parquet")
pd.DataFrame({"word": [words[i] for i in ni], "half": "all", "mode": "assoc", "none_flag": (rng.random(2000) > dist[ni]).astype(int)}).to_parquet(out / "ref_strength_nrc.parquet")
cong = [C11[int(np.argmax(true[i]))] for i in ki]
M = pd.read_parquet(out / "values_main_assoc.parquet").set_index("word")
ours = np.array([M.loc[words[i], f"m_{c}"] for i, c in zip(ki, cong)])
pd.DataFrame({"word": [words[i] for i in ki], "half": np.where(np.arange(143) < 71, "pilot", "test"), "congruent_colour": cong,
              "effect_exp2": 20 + 60 * ours + rng.normal(0, 10, 143), "effect_exp3": 20 + 60 * ours + rng.normal(0, 10, 143),
              "human_strength": strength(ki), "human_top_share": true[ki].max(1)}).to_parquet(out / "stroop.parquet")
sw = pick(331); rows = []
for i in sw:
    for k in range(2):
        col = rng.integers(11); p = rng.dirichlet(np.full(11, 0.4) + 6 * (np.arange(11) == col))
        rows.append(dict(word=words[i], sense=f"s{k}", top=C11[col], **{f"m_{c}": v for c, v in zip(C11, p)}))
pd.DataFrame(rows).to_parquet(out / "senses.parquet")
pd.DataFrame({"word": words, "concreteness": conc, "zipf": zipf}).to_parquet(out / "norms.parquet")
(out / "colour_words.txt").write_text("\n".join(words[:15]))
# new-format sets: referent-mode top colour, distributions without respondent rows, strength only
def top_ref(name, idx, mode, n=6):
    tops = ["|".join(C11[j] for j in np.flatnonzero(c == c.max())) for c in counts(true[idx], n)]
    pd.DataFrame({"word": [words[i] for i in idx], "half": "all", "mode": mode, "top": tops}).to_parquet(out / f"ref_top_{name}.parquet")
def dist_only(name, idx, mode, n=25):
    C = counts(true[idx], n); df = pd.DataFrame(C / C.sum(1, keepdims=True), columns=C11)
    df.insert(0, "word", [words[i] for i in idx]); df["half"] = "all"; df["mode"] = mode; df.to_parquet(out / f"ref_dist_{name}.parquet")
def strength_ref(name, idx, mode):
    pd.DataFrame({"word": [words[i] for i in idx], "half": "all", "mode": mode, "strength": dist[idx] + rng.normal(0, 0.15, len(idx))}).to_parquet(out / f"ref_strength_{name}.parquet")
top_ref("memcol", pick(90), "ref"); top_ref("imagenetvc", pick(100), "ref"); top_ref("usf", ui := pick(560), "assoc")
strength_ref("usf", np.concatenate([ui, pick(300)]), "assoc")
for src in ["mcrae", "buchanan", "vinson"]:
    fi = pick(220); top_ref(f"featnorms_{src}", fi[:120], "ref"); strength_ref(f"featnorms_{src}", fi, "ref")
dist_only("ccb", pick(200), "ref"); dist_only("goodhew", gh := pick(24), "assoc"); strength_ref("goodhew", gh, "assoc")
dist_ref("nadler", pick(28), 300, np.full(28, "all"), "assoc"); strength_ref("binder", pick(230), "ref")
# the referent gate: published referent values for the gate words only (the first half of the words); refall = every computed
# referent word (the gate and the reference-set words outside it); gate files of different sizes
GATE = words[: N // 2]; (out / "gates").mkdir(exist_ok=True)
for variant in ["main", "nobaseline"]:
    Vr = pd.read_parquet(out / f"values_{variant}_ref.parquet")
    if variant == "main": Vr.to_parquet(out / "refall_main.parquet")
    Vr[Vr.word.isin(GATE)].to_parquet(out / f"values_{variant}_ref.parquet")
(out / "gates/gate_words.txt").write_text("\n".join(GATE) + "\n")
(out / "gates/gate_alt_th33.txt").write_text("\n".join(words[: N // 2 + 300]) + "\n")
(out / "gates/gate_alt_th40.txt").write_text("\n".join(words[: N // 4]) + "\n")
# reference-data alternatives: a noisier Jonauskaite aggregate under another name
dfa = dfj.copy(); dfa[C11] = np.array([rng.dirichlet(np.maximum(r, 1e-3) * 20) for r in dfa[C11].to_numpy(float)]); dfa.to_parquet(out / "alt_dist_jonauskaite_en_native_prob.parquet")
import json; (out / "input_log.json").write_text(json.dumps({"keha": {"in_file": 143, "not_in_dictionary": 3}, "coda": {"in_file": 521, "not_in_dictionary": 70}, "nrc": {"in_file": 14182, "not_in_dictionary": 1882}}))
print(f"fake inputs written to {out}")
