"""Build the module's dictionary files from the merged values (read only; computation code is imported, not changed).

Reads   work/merged_main/values_main_<mode>.parquet, merge_log.json, work/studies/<mode>/*.parquet,
        work/norms/estimate/gate_decisions.csv, capture_pkg/words.txt, NLTK English stop words
Writes  data/values_<mode>.parquet   word, order, n_groups, S, U, z_<group>, m_<colour>, g_<group>_<colour> (+ basis, referent)
        data/methods_<mode>.parquet  word, r_<method>_<colour>: each method's value before the final normalisation
                                     (baseline removed, divided by m0; mean over the method's models). NaN = no value
        data/meta.json, data/lut_merged.npz, data/colour_names.csv, data/human/coda/ (CoDa, Apache-2.0),
        data/MANIFEST.sha256
Checks  group mean of the method values equals the stored group values; the stored rows equal merged_main.
Run     python3 build_data.py"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; W = HERE.parent; V2 = W.parent; OUT = HERE / "data"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(W / "merge")); import merge as MG
C11, GROUPS = MG.C11, MG.GROUPS
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
LOG = json.loads((W / "merged_main/merge_log.json").read_text())
gate = pd.read_csv(W / "norms/estimate/gate_decisions.csv", keep_default_na=False).set_index("word")
capture = {w: i for i, w in enumerate((V2 / "capture_pkg/words.txt").read_text().split())}
meta = dict(colours=C11, groups=GROUPS, n_baseline=MG.NBASE, modes={}, sources={})

for mode in ("assoc", "ref"):
    src = W / f"merged_main/values_main_{mode}.parquet"; V = pd.read_parquet(src); meta["sources"][src.name] = sha(src)
    files = sorted((W / f"studies/{mode}").glob("*.parquet")); units = {}
    for f in files:
        g, study = f.stem.split("__")[:2]; meta["sources"][f"studies/{mode}/{f.name}"] = sha(f)
        units.setdefault((g, study), []).append((f.stem, pd.read_parquet(f).set_index("word")[C11].astype(float)))
    words = sorted(set().union(*[set(q.index) for qs in units.values() for _, q in qs]))
    order = MG.baseline_order(mode, set(words)); R = {}; UNITS = {}
    for (g, s), qs in units.items():                                                   # the same steps as merge.merge
        rs = []
        for name, q in qs:
            r, lg = MG.unit_residual(q.reindex(words), order, "main"); rs.append(r)
            assert abs(lg["m0"] - LOG[f"main_{mode}"][name]["m0"]) < 1e-12, name
            # the unit's baseline B at full precision (the merge log rounds it) and its scale m0: what a word computed
            # later needs to be put on the same scale as the dictionary's words
            B = q.reindex(words).loc[MG.baseline_words(q.reindex(words), order)].to_numpy(float).mean(0)
            assert np.allclose(B.round(5), lg["B"], atol=1e-12) and np.allclose(r.loc[words[:50]].to_numpy(float), ((q.reindex(words).loc[words[:50]] - B).clip(lower=0) / lg["m0"]).to_numpy(float), equal_nan=True, rtol=0, atol=0)
            UNITS[name] = dict(group=g, study=s, B=B.tolist(), m0=lg["m0"])
        R[(g, s)] = pd.concat(rs).groupby(level=0).mean().reindex(words)
    keep = V.word.tolist(); assert set(keep) <= set(words)
    M = pd.concat([pd.DataFrame({"word": keep})] + [r.loc[keep, C11].set_axis([f"r_{s}_{c}" for c in C11], axis=1).reset_index(drop=True)
                                                    for (g, s), r in R.items()], axis=1)
    for g in GROUPS:                                                                   # check: group value = mean of its methods
        rs = [R[k].loc[keep] for k in R if k[0] == g]
        G = pd.concat(rs).groupby(level=0).mean().reindex(keep).to_numpy(float)
        assert np.allclose(G, V[[f"g_{g}_{c}" for c in C11]].to_numpy(float), equal_nan=True, rtol=0, atol=1e-12), (mode, g)
    cols = ["word", "n_groups", "S", "U"] + [f"z_{g}" for g in GROUPS] + [f"m_{c}" for c in C11] + [f"g_{g}_{c}" for g in GROUPS for c in C11]
    D = V[cols].copy(); D.insert(1, "order", [capture[w] for w in D.word])           # capture order = baseline order
    if mode == "ref":
        D["basis"] = gate.basis.reindex(D.word).to_numpy()                             # how the referent gate was decided
        assert D.basis.notna().all() and gate.gate.reindex(D.word).astype(str).eq("True").all()
    D.to_parquet(OUT / f"values_{mode}.parquet", index=False); M.to_parquet(OUT / f"methods_{mode}.parquet", index=False)
    meta["modes"][mode] = dict(n_words=len(D), methods={s: g for (g, s) in R}, models={s: [n.split("__")[2] for n, _ in qs if n.count("__") == 2] for (g, s), qs in units.items()},
                               S_baseline=LOG[f"main_{mode}"]["_S"], units=UNITS)
    print(mode, D.shape, M.shape, "methods", len(R))

# files the human-data converters need: the colour-naming lookup table (gpt-cca patches), the colour-name list
# (Sutton's free colour names, Jonauskaite's turquoise), and CoDa itself (Apache-2.0, redistributed unchanged)
import shutil
shutil.copy(W / "lut/data/lut_merged.npz", OUT / "lut_merged.npz")
assert sha(OUT / "lut_merged.npz") == json.loads((W / "design/spec/frozen.json").read_text())["lut_merged.npz_sha256"]
syn = pd.read_csv(W / "lut/data/synonyms_A1.csv", keep_default_na=False); syn = syn[syn.included.astype(str) == "True"]
SW = syn.set_index("name")[[f"bc_{c}" for c in C11]].astype(float); SW = SW.div(SW.sum(1), axis=0).set_axis(C11, axis=1)
SW.reset_index().to_csv(OUT / "colour_names.csv", index=False, float_format="%.10g")
(OUT / "human/coda").mkdir(parents=True, exist_ok=True)
for f in ["default_train.jsonl", "default_validation.jsonl", "default_test.jsonl", "raw_repo/annotations.jsonl", "raw_repo/LICENSE"]:
    shutil.copy(W / "ext/coda" / f, OUT / "human/coda" / Path(f).name)
(OUT / "human/coda/NOTICE").write_text(
    "CoDa (Paik, Aroca-Ouellette, Roncone & Kann, 2021), licensed under the Apache License, Version 2.0 (see LICENSE).\n\n"
    "Files, unchanged:\n"
    "  default_train.jsonl, default_validation.jsonl, default_test.jsonl — the \"default\" configuration of the CoDa data set\n"
    "      as distributed on the Hugging Face Hub (data set name: coda)\n"
    "  annotations.jsonl, LICENSE — from the authors' repository, https://github.com/nala-cub/coda\n\n"
    "The module converts these files on the user's computer (object names are linked to dictionary words; ratings are\n"
    "turned into shares over the 11 colours). The public page shows the converted values.\n")

meta["built"] = pd.Timestamp.now().strftime("%Y-%m-%d"); meta["data_version"] = "0.1.0.dev"
(OUT / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
names = ["values_assoc.parquet", "values_ref.parquet", "methods_assoc.parquet", "methods_ref.parquet", "meta.json", "lut_merged.npz", "colour_names.csv"]
names += [n for n in ["senses_assoc.parquet"] if (OUT / n).exists()]      # written by build_senses.py (run it again after this script: it uses B · m0 of meta.json)
(OUT / "MANIFEST.sha256").write_text("".join(f"{sha(OUT / n)}  {n}\n" for n in names))
for n in names: print(f"{(OUT / n).stat().st_size / 1e6:6.1f} MB  {n}")
