"""Human data converters: from the official files to the same tables as the scoring inputs (work/ref_inputs).
Runs only where the official files are held; compares, never prints, the values."""
import numpy as np, pandas as pd, pytest
import wordcolor as wc
from wordcolor import human as H, data as D
C = wc.COLOURS

def have(k): return all((H._dir(k) / f).exists() for f in H.SETS[k]["files"])
def gate(T, k):
    """referent-mode sets keep the words with a referent value, as the module does"""
    return T[T.index.isin(D.values("ref").index)] if H.SETS[k]["mode"] == "ref" else T

@pytest.mark.parametrize("k", H.DIST)
def test_distribution_sets_equal_scoring_inputs(work, human_folder, k):
    if not have(k): pytest.skip("official file not held here")
    want = gate(pd.read_parquet(work / f"ref_inputs/ref_dist_{k}.parquet").drop_duplicates("word").set_index("word"), k)
    got = H.load(k)
    assert len(want) > 0 and set(got.index) == set(want.index), (len(got), len(want), len(set(got.index) ^ set(want.index)))
    ok = bool(np.allclose(got.loc[want.index, C].to_numpy(float), want[C].to_numpy(float), rtol=0, atol=1e-9)); assert ok, "shares differ"
    f = work / f"ref_inputs/ref_resp_{k}.parquet"                                        # respondents per word
    if k == "keha":                                                                      # the scoring input numbers Keha rows per colour: use the count table
        kc = pd.read_csv(work / "pilot/keha_counts.csv"); kc["w"] = [H.link(x) for x in kc.word]; kc = kc.dropna(subset=["w"])
        ok = bool((got.loc[kc.w, "n"].to_numpy(float) == kc.n.to_numpy(float)).all()); assert ok, "respondent counts differ"; return
    if k == "goodhew": ok = bool((got.n == H.GOODHEW_N).all()); assert ok, "n differs"; return                       # the article's participants (no respondent rows)
    if k == "ccb": ok = bool(got.n.isna().all()); assert ok, "n given"; return          # no respondent count in the release
    if f.exists() and k != "sutton":
        n = pd.read_parquet(f, columns=["resp", "word"]).groupby("word").resp.nunique().reindex(want.index)
        ok = bool(n.notna().all() and (got.loc[want.index, "n"].to_numpy(float) == n.to_numpy(float)).all()); assert ok, "respondent counts differ"

def test_nrc_equals_scoring_inputs(work, human_folder):
    if not have("nrc"): pytest.skip("official file not held here")
    got = H.load("nrc")
    for name, tag in (("A", "one"), ("C", "several")):
        want = pd.read_parquet(work / f"ref_inputs/ref_top_nrc_{name}.parquet").set_index("word").top
        g = got[got.senses == tag].top
        if name == "C": want = want[~want.index.isin(got[got.senses == "one"].index)]   # a word in both keeps its one-sense row
        ok = bool(set(g.index) == set(want.index) and (g.reindex(want.index) == want).all()); assert ok, f"NRC {name}: top colours differ"

@pytest.mark.parametrize("k", [k for k in H.TOP if k != "nrc"])
def test_top_colour_sets_equal_scoring_inputs(work, human_folder, k):
    if not have(k): pytest.skip("official file not held here")
    want = gate(pd.read_parquet(work / f"ref_inputs/ref_top_{k}.parquet").set_index("word"), k).top; got = H.load(k).top
    ok = bool(len(want) > 0 and set(got.index) == set(want.index) and (got.reindex(want.index) == want).all()); assert ok, "top colours differ"

def test_binder_equals_scoring_inputs(work, human_folder):
    if not have("binder"): pytest.skip("official file not held here")
    want = gate(pd.read_parquet(work / "ref_inputs/ref_strength_binder.parquet").set_index("word"), "binder").strength; got = H.load("binder").rating
    ok = bool(len(want) > 0 and set(got.index) == set(want.index) and np.allclose(got.reindex(want.index).to_numpy(float), want.to_numpy(float), rtol=0, atol=0))
    assert ok, "ratings differ"

def test_bundled_sets_are_present():
    for k, s in H.SETS.items():
        if s["get"] == "bundled": assert H.set_state(k) == "present", k
        assert (H._dir(k).parent / s["folder"] / "NOTICE").exists() or s["get"] != "bundled", k

def test_status_join_and_prefer_human(human_folder):
    st = H.human_status(check_hash=True).set_index("dataset"); assert set(st.index) == set(H.SETS) and len(H.SETS) == 17
    assert (st[st["get"] == "bundled"].state == "present").all() and not (st.state == "different").any()
    t = wc.join_human(wc.lookup_many(["banana", "sky", "justice"], "ref"), "coda")
    ok = bool({"coda_red", "coda_n"} <= set(t.columns) and abs(t.loc[0, [f"coda_{c}" for c in C]].astype(float).sum() - 1) < 1e-6); assert ok, "join_human columns"
    v = wc.lookup("banana", "ref", prefer="human"); ok = bool(v.source == "human" and v.S is None and v.status == "ok" and abs(sum(v.dist.values()) - 1) < 1e-6)
    assert ok, "prefer=human"; ok = bool(0 <= v.human["agreement_with_computed"] <= 1 and v.human["sets"]["coda"]["n"] > 0); assert ok, "agreement or n"
    w = wc.lookup("justice", "ref", prefer="human"); assert w.status == "no_human_data" and w.dist is None     # no computed value in its place
    if have("keha") and have("nrc"):
        h = wc.human_values("apple"); assert "keha" in h["sets"] and h["mean"] is not None and isinstance(h["top"].get("nrc", []), list)
        one = wc.lookup("apple", prefer="human", dataset="keha"); ok = bool(one.dist == h["sets"]["keha"]["dist"]); assert ok, "dataset=keha"
    if have("binder"):
        r = wc.human_values("banana", "ref")
        ok = bool(set(r["strength"]) == {"binder"} and 0 <= r["strength"]["binder"] <= 6 and "binder" not in r["sets"] and "binder" not in r["top"]); assert ok, "binder strength"
        t = wc.join_human(wc.lookup_many(["banana", "justice"], "ref"), "binder"); ok = bool("binder_colour_rating" in t and t.binder_colour_rating.notna().sum() >= 1); assert ok, "binder column"
    for k in [k for k in H.TOP if have(k)]:
        t = wc.join_human(wc.lookup_many(["banana"], H.SETS[k]["mode"]), k); assert f"{k}_top" in t

@pytest.mark.parametrize("k", [k for k, s in H.SETS.items() if s["get"] != "bundled"])
def test_missing_set_says_where_to_get_it(tmp_path, monkeypatch, k):
    monkeypatch.setenv("WORDCOLOR_HUMAN", str(tmp_path)); H.load.cache_clear()
    with pytest.raises(H.HumanDataMissing) as e: H.load(k)
    s = H.SETS[k]; msg = str(e.value)
    assert s["where"] in msg and s["terms"] in msg and str(tmp_path / s["folder"]) in msg and next(iter(s["files"])) in msg
    H.load.cache_clear()

def test_prefer_human_without_downloads(tmp_path, monkeypatch):
    """with nothing downloaded, the sets that come with the dictionary still answer"""
    monkeypatch.setenv("WORDCOLOR_HUMAN", str(tmp_path)); H.load.cache_clear()
    assert set(H.available()) == {k for k, s in H.SETS.items() if s["get"] == "bundled"}
    with pytest.raises(H.HumanDataMissing): H.load("nrc")
    H.load.cache_clear()

def test_conversion_works_from_any_thread(tmp_path, monkeypatch):
    """the screen's server converts a data set in whichever request thread asks first; WordNet's connection must not care"""
    import threading
    monkeypatch.setenv("WORDCOLOR_HUMAN", str(tmp_path)); H.load.cache_clear()            # converted tables go to the empty folder
    H._M.clear(); out = []
    def work():
        try: out.append(H.load("coda").shape)
        except Exception as e: out.append(e)
    for _ in range(2):
        t = threading.Thread(target=work); t.start(); t.join(); H.load.cache_clear()
        for f in (tmp_path / "_converted").glob("*"): f.unlink()                    # convert again in the next thread
    assert all(isinstance(x, tuple) for x in out), out
