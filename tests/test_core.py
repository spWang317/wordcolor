"""Basic tier: lookup equals the released table; recombination equals the merging code run on the reduced set of
methods; S and U recomputed from the method values equal the stored ones."""
import os, sys
import numpy as np, pandas as pd, pytest
import wordcolor as wc
from wordcolor import core, data as D
C = wc.COLOURS

@pytest.fixture(scope="module")
def MG(work):
    sys.path.insert(0, str(work / "merge")); import merge; return merge

@pytest.mark.parametrize("mode", ["assoc", "ref"])
def test_lookup_equals_released_table(work, mode):
    V = pd.read_parquet(work / f"merged_main/values_main_{mode}.parquet").set_index("word")
    rng = np.random.default_rng(1); ws = list(rng.choice(V.index, 300, replace=False))
    T = wc.lookup_many(ws, mode).set_index("word")
    assert np.allclose(T[C].to_numpy(float), V.loc[ws, [f"m_{c}" for c in C]].to_numpy(float), equal_nan=True, atol=0, rtol=0)
    for col in ("S", "U"): assert np.allclose(T[col].to_numpy(float), V.loc[ws, col].to_numpy(float), equal_nan=True, atol=0, rtol=0)
    for w in ws[:40]:
        v = wc.lookup(w, mode, detail=True); r = V.loc[w]
        assert v.n_groups == r.n_groups and (v.S is None) == bool(np.isnan(r.S))
        if v: assert abs(sum(v.dist.values()) - 1) < 1e-12 and v.top == C[int(np.argmax(r[[f"m_{c}" for c in C]].to_numpy(float)))]

def reduced(work, tmp, mode, drop):
    """the study folder without the dropped methods / groups (links)."""
    d = tmp / mode; d.mkdir(parents=True)
    for f in sorted((work / f"studies/{mode}").glob("*.parquet")):
        g, s = f.stem.split("__")[:2]
        if g in drop or s in drop: continue
        os.symlink(f, d / f.name)
    return tmp

CASES = [("assoc", ["llm"]), ("assoc", ["img"]), ("assoc", ["img", "txt"]), ("assoc", ["compsyn", "zhang", "havasi"]), ("assoc", ["txt", "screenshot"]),
         ("ref", ["txt"]), ("ref", ["gencolor"]), ("ref", ["img", "llm"]), ("ref", ["quasimodo", "screenshot"])]
@pytest.mark.parametrize("mode,drop", CASES)
def test_exclude_equals_merging_code(work, MG, tmp_path, mode, drop):
    want, _ = MG.merge(reduced(work, tmp_path, mode, drop), mode); want = want.set_index("word")
    got = wc.table(mode, exclude=drop); want = want.reindex(got.index)
    assert want.n_groups.notna().all() or mode == "assoc"
    cols = ["n_groups", "S", "U"] + [f"m_{c}" for c in C] + [f"z_{g}" for g in wc.GROUPS if f"z_{g}" in want] + [f"g_{g}_{c}" for g in wc.GROUPS for c in C if f"g_{g}_{c}" in want]
    w = want[cols].to_numpy(float); g = got[cols].to_numpy(float)
    w = np.where(want.n_groups.isna().to_numpy()[:, None], np.where(np.array([c == "n_groups" for c in cols]), 0, np.nan), w)   # word absent from the reduced run = no value
    assert np.allclose(g, w, equal_nan=True, rtol=0, atol=1e-9), np.nanmax(np.abs(g - w))

@pytest.mark.parametrize("mode", ["assoc", "ref"])
def test_S_U_recomputed_from_method_values(mode):
    allm = sorted(wc.methods(mode)); keep = frozenset(allm)
    core._combined.cache_clear(); V = D.values(mode)
    orig = core.methods; core.methods = lambda m="assoc": {**orig(m), "_": "none"}       # force the recombination path
    try: T = core._combined(mode, keep)
    finally: core.methods = orig; core._combined.cache_clear()
    assert T is not V
    for col in ["S", "U", "n_groups"] + [f"m_{c}" for c in C] + [f"z_{g}" for g in wc.GROUPS]:
        assert np.allclose(T[col].to_numpy(float), V[col].to_numpy(float), equal_nan=True, rtol=0, atol=1e-9), col

def test_sources_is_the_complement_of_exclude():
    a = wc.lookup("ocean", exclude="llm"); b = wc.lookup("ocean", sources=["img", "txt"]); assert a.dist == b.dist and a.S == b.S
    with pytest.raises(ValueError): wc.lookup("ocean", exclude="llm", sources="img")
    with pytest.raises(ValueError): wc.lookup("ocean", exclude="nosuch")
    with pytest.raises(ValueError): wc.lookup("ocean", exclude=["img", "txt", "llm"])

def test_statuses_and_spelling():
    assert wc.lookup("qqqzzz").status == "not_in_dictionary" and not wc.lookup("qqqzzz")
    assert wc.lookup("justice", "ref").status == "no_referent_value"
    v = wc.lookup("Colour"); assert v.word == "color" and v.spelling_changed and v.query == "Colour"
    assert wc.lookup("grey").word == "grey" and not wc.lookup("grey").spelling_changed
    assert wc.lookup("banana", "ref").basis in ("data", "est_phys", "est_noun_phys")
    v = wc.lookup("banana", detail=True); assert set(v.groups) == set(wc.GROUPS) and set(v.methods) == set(wc.methods("assoc"))
    assert 0 <= v.S_pct <= 100 and 0 <= v.U_pct <= 100

def test_data_files_are_hash_checked(tmp_path, monkeypatch):
    import shutil
    for f in D.FILES + ["MANIFEST.sha256"]: shutil.copy(D.data_dir() / f, tmp_path / f) if f in ("meta.json", "stopwords.txt", "MANIFEST.sha256", "colour_names.csv") else os.symlink(D.data_dir() / f, tmp_path / f)
    (tmp_path / "stopwords.txt").write_text("changed\n"); monkeypatch.setenv("WORDCOLOR_DATA", str(tmp_path)); D.check.cache_clear()
    with pytest.raises(D.DataMissing): D.check()
    monkeypatch.delenv("WORDCOLOR_DATA"); D.check.cache_clear(); D.check()
