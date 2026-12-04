"""Human data converters: from the official files to the same tables as the scoring inputs (work/ref_inputs).
Runs only where the official files are held; compares, never prints, the values."""
import numpy as np, pandas as pd, pytest
import wordcolor as wc
from wordcolor import human as H, data as D
C = wc.COLOURS

def have(folder, k): return all((folder / k / f).exists() for f in H.SETS[k]["files"])

@pytest.mark.parametrize("k", ["coda", "keha", "gptcca", "jonauskaite", "sutton"])
def test_distribution_sets_equal_scoring_inputs(work, human_folder, k):
    if not have(human_folder, k): pytest.skip("official file not held here")
    want = pd.read_parquet(work / f"ref_inputs/ref_dist_{k}.parquet").drop_duplicates("word").set_index("word")
    if k == "coda": want = want[want.index.isin(D.values("ref").index)]
    got = H.load(k)
    assert set(got.index) == set(want.index), (len(got), len(want), len(set(got.index) ^ set(want.index)))
    assert np.allclose(got.loc[want.index, C].to_numpy(float), want[C].to_numpy(float), rtol=0, atol=1e-9)
    f = work / f"ref_inputs/ref_resp_{k}.parquet"                                        # respondents per word
    if k == "keha":                                                                      # the scoring input numbers Keha rows per colour: use the count table
        kc = pd.read_csv(work / "pilot/keha_counts.csv"); kc["w"] = [H.link(x) for x in kc.word]; kc = kc.dropna(subset=["w"])
        assert (got.loc[kc.w, "n"].to_numpy(float) == kc.n.to_numpy(float)).all(); return
    if f.exists() and k != "sutton":
        n = pd.read_parquet(f, columns=["resp", "word"]).groupby("word").resp.nunique().reindex(want.index)
        ok = n.notna(); assert (got.loc[want.index[ok], "n"].to_numpy(float) == n[ok].to_numpy(float)).all()

def test_top_colour_sets_equal_scoring_inputs(work, human_folder):
    if have(human_folder, "nrc"):
        got = H.load("nrc")
        for name, tag in (("A", "one"), ("C", "several")):
            want = pd.read_parquet(work / f"ref_inputs/ref_top_nrc_{name}.parquet").set_index("word").top
            g = got[got.senses == tag].top
            if name == "C": want = want[~want.index.isin(got[got.senses == "one"].index)]   # a word in both keeps its one-sense row
            assert set(g.index) == set(want.index) and (g.reindex(want.index) == want).all()
    if have(human_folder, "swow"):
        want = pd.read_parquet(work / "ref_inputs/ref_top_swow.parquet").set_index("word").top; got = H.load("swow").top
        assert set(got.index) == set(want.index) and (got.reindex(want.index) == want).all()

def test_status_join_and_prefer_human(human_folder):
    st = H.human_status(check_hash=True).set_index("dataset"); assert st.loc["coda", "state"] == "present" and set(st.index) == set(H.SETS)
    assert not (st.state == "different file").any()
    t = wc.join_human(wc.lookup_many(["banana", "sky", "justice"], "ref"), "coda")
    assert {"coda_red", "coda_n"} <= set(t.columns) and abs(t.loc[0, [f"coda_{c}" for c in C]].astype(float).sum() - 1) < 1e-6
    v = wc.lookup("banana", "ref", prefer="human"); assert v.source == "human" and v.S is None and v.status == "ok" and abs(sum(v.dist.values()) - 1) < 1e-6
    assert 0 <= v.human["agreement_with_computed"] <= 1 and v.human["sets"]["coda"]["n"] > 0
    w = wc.lookup("justice", "ref", prefer="human"); assert w.status == "no_human_data" and w.dist is None     # no computed value in its place
    if have(human_folder, "keha") and have(human_folder, "nrc"):
        h = wc.human_values("apple"); assert "keha" in h["sets"] and h["mean"] is not None and isinstance(h["top"].get("nrc", []), list)
        one = wc.lookup("apple", prefer="human", dataset="keha"); assert one.dist == h["sets"]["keha"]["dist"]

def test_missing_set_says_where_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setenv("WORDCOLOR_HUMAN", str(tmp_path)); H.load.cache_clear()
    with pytest.raises(H.HumanDataMissing) as e: H.load("nrc")
    assert "saifmohammad.com" in str(e.value) and str(tmp_path) in str(e.value)
    with pytest.raises(H.HumanDataMissing): wc.lookup("apple", prefer="human")
    H.load.cache_clear()

def test_conversion_works_from_any_thread(tmp_path, monkeypatch):
    """the screen's server converts a data set in whichever request thread asks first; WordNet's connection must not care"""
    import shutil, threading
    from wordcolor import data as D, human as H
    src = D.human_dir() / "coda"
    if not src.exists(): pytest.skip("CoDa is not on this computer")
    monkeypatch.setenv("WORDCOLOR_HUMAN", str(tmp_path)); shutil.copytree(src, tmp_path / "coda")
    H._M.clear(); out = []
    def work():
        try: out.append(H.load("coda").shape)
        except Exception as e: out.append(e)
    for _ in range(2):
        t = threading.Thread(target=work); t.start(); t.join()
        for f in (tmp_path / "_converted").glob("*"): f.unlink()                    # convert again in the next thread
    assert all(isinstance(x, tuple) for x in out), out
