import pytest
from pathlib import Path
"""Words outside the dictionary: the pipeline's methods run for the word asked for, and the result is put on the
dictionary's scale. The checks use dictionary words as if they were new: the answer must be the dictionary's."""
import os, types
import numpy as np, pandas as pd, pytest
import wordcolor as wc
from wordcolor import data as D, extra as X
from wordcolor.core import COLOURS as C

@pytest.fixture(autouse=True)
def _own_folder(tmp_path, monkeypatch):
    """values computed in a test are kept in the test's own folder, never among the user's"""
    monkeypatch.setattr(X, "work_dir", lambda: tmp_path / "computed")

@pytest.fixture
def pipeline():
    """tests that run the pipeline's code (the repository's pipeline/ folder, or WORDCOLOR_PIPELINE)"""
    if X.pipeline_dir() is None: pytest.skip("the pipeline code is not on this computer")
    return X.pipeline_dir()

def test_baselines_recorded_with_the_dictionary_give_the_stored_method_values(work):
    """q − B, clipped, / m0 with the recorded B and m0 = the method values the dictionary holds (every unit, both modes)"""
    for mode in ("assoc", "ref"):
        R = D.method_values(mode); units = D.meta()["modes"][mode]["units"]; words = list(R.index[:400]) + list(R.index[-400:])
        by_study = {}
        for name, u in units.items():
            q = pd.read_parquet(work / f"studies/{mode}/{name}.parquet").set_index("word")[C].astype(float).reindex(words)
            r = np.stack([np.full(11, np.nan) if not np.isfinite(q.loc[w]).all() else X.residual(mode, name, q.loc[w].to_numpy()) for w in words])
            by_study.setdefault(u["study"], []).append(r)
        for s, rs in by_study.items():
            A = np.stack(rs); has = np.isfinite(A).all(2); k = has.sum(0)
            got = np.where(k[:, None] > 0, np.where(has[..., None], A, 0).sum(0) / np.maximum(k, 1)[:, None], np.nan)
            want = R.loc[words, [f"r_{s}_{c}" for c in C]].to_numpy(float)
            assert np.allclose(got, want, equal_nan=True, rtol=0, atol=1e-12), (mode, s)

@pytest.mark.parametrize("mode,keep", [("assoc", ["setlur", "mohammad"]), ("assoc", None), ("assoc", ["zhang", "lindner", "setlur"]), ("ref", ["grefenstette", "ozbal_mi"]), ("ref", None)])
def test_combining_one_word_equals_the_recombined_table(mode, keep):
    """a dictionary word's stored method values, combined as a new word's would be = its row in the table recombined from the same methods"""
    keep = sorted(wc.methods(mode)) if keep is None else keep; R = D.method_values(mode); T = wc.table(mode, sources=keep)
    rng = np.random.default_rng(3); words = list(rng.choice(R.index, 60, replace=False))
    for w in words:
        sr = {m: (lambda v: None if not np.isfinite(v).all() else v)(R.loc[w, [f"r_{m}_{c}" for c in C]].to_numpy(float)) for m in keep}
        c = X.combine(mode, sr); row = T.loc[w]
        assert c["n_groups"] == int(row["n_groups"])
        for key in ("S", "U"):
            a, b = c[key], row[key]; assert (a is None and not np.isfinite(b)) or abs(a - b) < 1e-9, (w, key, a, b)
        m = row[[f"m_{x}" for x in C]].to_numpy(float)
        if c["dist"] is None: assert not np.isfinite(m).all()
        else: assert np.allclose([c["dist"][x] for x in C], m, atol=1e-12)

def test_text_methods_for_a_word_asked_for(work, monkeypatch):
    """the pipeline's text methods, run for a few words only, give the dictionary's own values for dictionary words;
    a word outside the dictionary gets a value, a status and the note of what took part"""
    tables = work / "runs_server/ngram_full/tables"
    if not (tables / "tables_meta.json").is_file(): pytest.skip("the n-gram count tables are not on this computer")
    monkeypatch.setenv("WORDCOLOR_PIPELINE", str(work)); monkeypatch.setenv("WORDCOLOR_NGRAM", str(tables))
    assert [r["ready"] for r in X.capabilities() if r["group"] == "txt"] == [True, True]
    monkeypatch.setattr(X, "_image_state", lambda: ([], ["not in this test"], []))            # the text group alone
    monkeypatch.setattr(X, "_own_state", lambda: ([], []))                                    # … and of it, the methods that read the count tables (the others have their own check: text_newword_check/)
    res = X._run_text(["apple", "jealousy", "durian"], "assoc", X.NGRAM_STUDIES["assoc"]); R = D.method_values("assoc")
    for s in X.NGRAM_STUDIES["assoc"]:
        for w in ("apple", "jealousy"):
            got = X.residual("assoc", f"txt__{s}", res[s]["q"][w]); want = R.loc[w, [f"r_{s}_{c}" for c in C]].to_numpy(float)
            assert (got is None and not np.isfinite(want).all()) or np.allclose(got, want, atol=1e-12), (s, w)
    v = X.compute("durian"); assert v.source == "computed_here" and v.word == "durian" and v.status in ("ok", "no_signal", "no_value")
    assert set(v.methods_used) <= set(X.NGRAM_STUDIES["assoc"]) and v.n_groups <= 1 and "of 1 groups (txt)" in v.message
    assert X.compute("apple").source == "computed"                       # a dictionary word comes from the dictionary

def test_without_the_extra_parts_the_answer_says_what_is_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("WORDCOLOR_PIPELINE", str(tmp_path)); monkeypatch.setenv("WORDCOLOR_NGRAM", str(tmp_path))
    monkeypatch.setattr(X, "pipeline_dir", lambda: None)
    assert not any(r["ready"] for r in X.capabilities())
    with pytest.raises(X.ExtraMissing, match="pipeline"): X.compute("durian")
    assert wc.lookup("durian").status == "not_in_dictionary"

def test_image_step_reads_the_tables_the_pipeline_writes(tmp_path, monkeypatch):
    """the image runner calls the pipeline's steps in order and reads its tables; here the steps are stand-ins that
    write what the real ones write (the real capture opens a browser and is not part of the test run)"""
    calls = []
    def fake_step(args, cwd, what):
        calls.append(str(args[0]) + (" " + str(args[1]) if str(args[0]) == "lin2013.py" else ""))
        if str(args[0]) == "capture.py":
            s = tmp_path / "computed/image/shots/aa"; s.mkdir(parents=True, exist_ok=True); (s / "new_word.json").write_text("{}")
        if str(args[0]) == "to_q.py":
            out = tmp_path / "computed/image/studies/assoc"; out.mkdir(parents=True, exist_ok=True)
            for s, row in (("screenshot", [1] + [0] * 10), ("ozbal", [0.5, 0.5] + [0] * 9), ("lin2013", [np.nan] * 11)):
                pd.DataFrame([["new_word"] + row], columns=["word"] + C).to_parquet(out / f"img__{s}.parquet")
    monkeypatch.setattr(X, "_step", fake_step); monkeypatch.setattr(X, "work_dir", lambda: tmp_path / "computed")
    monkeypatch.setattr(X, "pipeline_dir", lambda: tmp_path)
    r = X._run_image(["new word"], ["screenshot", "ozbal", "lin2013", "compsyn", "lindner"])
    assert [c.split("/")[-1] for c in calls] == ["capture.py", "extract.py", "lin2013.py hist", "lin2013.py p", "compsyn_method.py", "_pipeline_lindner.py", "to_q.py"]
    assert r["screenshot"]["q"]["new word"][0] == 1 and r["lin2013"]["q"]["new word"] is None and "error" in r["compsyn"]

def test_image_step_reports_a_page_that_was_not_captured(tmp_path, monkeypatch):
    """the capture step can stop without an error (low disk, a block page): a word without a captured page is marked as
    not run for the page methods (not "no value"), and the capture's reason is kept in the log and the note"""
    def fake_step(args, cwd, what):
        if str(args[0]) == "capture.py":
            s = tmp_path / "computed/image/shots/aa"; s.mkdir(parents=True, exist_ok=True); (s / "one.json").write_text("{}")
            return types.SimpleNamespace(stdout="STORAGE PROBLEM: less than 8 GB free\n", stderr="")
        if str(args[0]) == "to_q.py":
            out = tmp_path / "computed/image/studies/assoc"; out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([["one"] + [1] + [0] * 10], columns=["word"] + C).to_parquet(out / "img__screenshot.parquet")
        if str(args[0]) == "color2vec.py": raise RuntimeError("the Color2Vec step did not finish: test")
    monkeypatch.setattr(X, "_step", fake_step); monkeypatch.setattr(X, "work_dir", lambda: tmp_path / "computed")
    monkeypatch.setattr(X, "pipeline_dir", lambda: tmp_path); monkeypatch.setattr(X, "color2vec_tf", lambda: tmp_path / "tf.json")
    (tmp_path / "tf.json").write_text('{"bandwidth": 20.0}')
    r = X._run_image(["two"], ["screenshot"])
    assert r["screenshot"] == {"q": {}, "not_run": ["two"]} and "STORAGE PROBLEM" in r["_capture"]["why"]
    r = X._run_image(["one", "two"], ["screenshot", "color2vec"])
    assert r["screenshot"]["not_run"] == ["two"] and r["screenshot"]["q"]["one"][0] == 1 and "error" in r["color2vec"]
    assert "STORAGE PROBLEM" in (tmp_path / "computed/image/capture_log.txt").read_text()

def test_a_word_with_no_method_run_does_not_stop_the_others(monkeypatch):
    """among several words, one with no method run gets no value; the other words are still computed"""
    R = D.method_values("assoc"); r = np.array([R.loc["apple", f"r_setlur_{c}"] for c in C])
    caps = [dict(group="txt", mode="assoc", ready=False, missing=["x"], methods=[], notes=[]),
            dict(group="img", mode="assoc", ready=True, missing=[], methods=["screenshot"], notes=[]),
            dict(group="llm", mode="assoc", ready=False, missing=["x"], methods=[], notes=[])]
    monkeypatch.setattr(X, "capabilities", lambda: caps); monkeypatch.setattr(X, "_keep", lambda *a: None)
    monkeypatch.setattr(X, "_run_image", lambda ws, ms, p=None: {"screenshot": {"q": {"qqa": list(np.full(11, 1 / 11))}, "not_run": ["qqb"]},
                                                                  "_capture": {"missing": ["qqb"], "why": "test"}})
    out = X.compute_many(["qqa", "qqb"])
    assert set(out) == {"qqa"} and "screenshot" in out["qqa"].methods_used and "no method was run for qqb" in out["qqa"].message

def test_message_counts_methods_with_a_value():
    """the note names the methods that gave a value, apart from those that were run"""
    R = D.method_values("assoc"); w = "apple"; U = D.meta()["modes"]["assoc"]["units"]
    r = np.array([R.loc[w, f"r_setlur_{c}"] for c in C]) if np.isfinite([R.loc[w, f"r_setlur_{c}"] for c in C]).all() else np.zeros(11)
    v, _ = X._value("x", "assoc", {"setlur": r, "mohammad": None}, "Computed on this computer")
    assert "with 2 methods of 1 groups" in v.message and "and 1 methods (setlur)" in v.message

def test_language_model_tables_reproduce_the_dictionary(monkeypatch):
    """the families' tables of a dictionary word, put through the new-word path, give the stored method values"""
    R = D.method_values("assoc"); U = D.meta()["modes"]["assoc"]["units"]; w = "apple"
    q = lambda u: (np.array([R.loc[w, f"r_{u.split('__')[1]}_{c}"] for c in C]))            # stored study value
    fake = {f: {s: {w: None} for s in X.LLM_STUDIES} for f in X.LLM_FAMILIES}
    assert X.llm_studies(fake, [w])["zhang"][w] is None
    r = np.full(11, 0.05); res = {f: {s: {w: list(np.asarray(U[f"llm__{s}__{f}"]["B"]) + r * U[f"llm__{s}__{f}"]["m0"])} for s in X.LLM_STUDIES} for f in X.LLM_FAMILIES}
    out = X.llm_studies(res, [w]); assert np.allclose(out["zhang"][w], r) and np.allclose(out["mukherjee"][w], r)
    res["olmo"]["zhang"][w] = None; assert np.allclose(X.llm_studies(res, [w])["zhang"][w], r)          # a family without a value is left out

def test_language_model_runner_fills_full_prompts(tmp_path, pipeline):
    """the runner, with the pipeline's mock engine: a new word is asked inside a full 85-item prompt"""
    import subprocess, sys, os, json
    pipe = X.pipeline_dir()
    r = subprocess.run([sys.executable, str(Path(X.__file__).with_name("_pipeline_llm.py")), "run", str(pipe), str(tmp_path), "qwen", "quokka", "apple"],
                       capture_output=True, text=True, env=dict(os.environ, WORDCOLOR_LLM_ENGINE="mock", WORDCOLOR_LLM_K="2"))
    if "No module named" in r.stderr: pytest.skip("the pipeline's packages are not in this Python")
    res = json.loads(r.stdout.split("@@RESULT@@", 1)[1]); items = pd.read_csv(tmp_path / "items_zhang.csv")
    assert len(items) == 85 and list(items.id[:2]) == ["quokka", "apple"] and items.id.is_unique
    assert set(res["qwen"]) == {"zhang", "mukherjee"} and len(res["qwen"]["zhang"]["quokka"]) == 11

def test_text_profile_counts_words_computed_here(tmp_path, monkeypatch):
    """a word outside the dictionary that was computed on this computer is counted in a text profile when asked for"""
    import json, wordcolor as wc
    monkeypatch.setattr(X, "work_dir", lambda: tmp_path)
    try: base = wc.text_profile("The zzyzzx is here.")
    except Exception as e: pytest.skip(f"text backend: {e}")
    assert "zzyzzx" in base.out_of_dictionary
    raw = [0.0] * 11; raw[C.index("pink")] = 5.0
    f = X._file("zzyzzx", "assoc"); f.parent.mkdir(parents=True); f.write_text(json.dumps(dict(word="zzyzzx", raw=raw, n_groups=2, computed_on="2026-12-04")))
    assert wc.text_profile("The zzyzzx is here.").profile == base.profile                      # default: dictionary words only
    p = wc.text_profile("The zzyzzx is here.", computed_words="stored")
    assert p.top == "pink" and "zzyzzx" not in p.out_of_dictionary and p.tokens.computed_here.sum() == 1
    with pytest.raises(ValueError): wc.text_profile("The zzyzzx is here.", computed_words="stored", exclude=["img"])

def test_stored_sense_values_are_those_of_the_validation_run(pipeline):
    """a sense value kept with the dictionary = the value the sense-selection check used (score_input/senses.parquet)"""
    f = Path(X.pipeline_dir()) / "score_input" / "senses.parquet"
    if not f.is_file() or X._stored_senses() is None: pytest.skip("the validation table or the sense file is not here")
    S = pd.read_parquet(f); S = S[S.kind == "sense"].sample(40, random_state=3)
    for r in S.itertuples():
        v = X.sense_value(r.word, r.sense); assert v["where"] == "dictionary" and v["n_groups"] == 2
        assert np.allclose([v["dist"][c] for c in C], [getattr(r, f"m_{c}") for c in C], atol=1e-12)

def test_senses_and_a_sense_without_a_hypernym(monkeypatch):
    cs = X.senses("bank"); assert cs[0]["number"] == 1 and cs[0]["query"] == "bank slope" and all(c["synset"].startswith("oewn-") for c in cs)
    assert X.sense_value("bank", 1) is None                                                  # nothing stored, nothing computed
    with pytest.raises(ValueError): X.sense_value("bank", 999)
    monkeypatch.setattr(X, "senses", lambda w: [dict(number=1, synset="oewn-0-n", pos="n", definition="d", query="bank")])
    monkeypatch.setattr(X, "_run_image", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no capture for a query that is the word")))
    v = X.compute_sense("bank", 1); w = wc.lookup("bank", sources=[m for m, g in wc.core.methods("assoc").items() if g == "img"])
    assert v["where"] == "computed_here" and np.allclose([v["dist"][c] for c in C], [w.dist[c] for c in C])
    assert X.sense_value("bank", 1)["computed_on"]

def test_lindner_reference_gives_the_pipelines_z(tmp_path):
    """the z of a capture from the reference file = the z from the tile data the file was made of (a small made-up set)"""
    import sys
    sys.path.insert(0, str(Path(X.__file__).parent)); import _pipeline_lindner as PL
    rng = np.random.default_rng(1); NB = 4096
    def tiles(n):
        t = np.repeat(np.arange(n), 6); b = rng.integers(0, 40, len(t)); v = rng.integers(1, 9, len(t)).astype(np.float32) / 8
        return dict(tile_n=np.r_[np.ones(n - 1), 0].astype(int), hsv_t=t, hsv_b=b, hsv_v=v)
    main = [tiles(5) for _ in range(6)]; q = tiles(4); f = tmp_path / "q.npz"; np.savez(f, **q)
    ok = [m["tile_n"][m["hsv_t"]] > 0 for m in main]; B = np.concatenate([m["hsv_b"][o] for m, o in zip(main, ok)]); V = np.concatenate([m["hsv_v"][o] for m, o in zip(main, ok)])
    o = np.lexsort((V, B)); np.save(tmp_path / "lindner_ref_values.npy", V[o]); np.save(tmp_path / "lindner_ref_cuts.npy", np.concatenate([[0], np.cumsum(np.bincount(B, minlength=NB))]))
    Nc = sum(int((m["tile_n"] > 0).sum()) for m in main); (tmp_path / "lindner_ref.json").write_text('{"tiles": %d}' % Nc)
    Z, Nq = PL.query_z(tmp_path, [f]); nq = 3; N = Nc + nq; okq = q["tile_n"][q["hsv_t"]] > 0
    for b in (0, 7, 39, 100):                                                  # rank sum of the capture's tiles among all tiles, ties averaged
        from scipy.stats import rankdata
        pool = np.zeros(Nc + nq); pool[:len(V[B == b])] = V[B == b]; x = q["hsv_v"][okq & (q["hsv_b"] == b)]; t = q["hsv_t"][okq & (q["hsv_b"] == b)]
        mine = np.zeros(nq); np.add.at(mine, t, x); pool[Nc:] = mine
        if len(x) != len(set(t)): continue                                     # a tile with two entries in a bin does not occur in real data
        T = rankdata(pool)[Nc:].sum(); z = (T - nq * (N + 1) / 2) / np.sqrt(nq * Nc * (N + 1) / 12)
        assert abs(Z[0, b] - z) < 1e-5

def test_language_model_batched_way_writes_the_loops_files(tmp_path, pipeline):
    """tests/llm_equivalence.py: one repeat at a time and the batched way give identical files; resume; no model load when finished"""
    import subprocess, sys
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("llm_equivalence.py")), str(X.pipeline_dir()), str(tmp_path)], capture_output=True, text=True)
    if "No module named" in r.stderr: pytest.skip("the pipeline's packages are not in this Python")
    assert "EQUIVALENT" in r.stdout, r.stderr[-800:]

def test_model_removal_and_reasons(tmp_path, monkeypatch):
    """removing a model takes the large files its snapshot links to in the cache's shared folder, and nothing of another
    model; what stops a family (no room, GPU in use, licence) is said in a sentence — no network, no model"""
    import sys
    sys.path.insert(0, str(Path(X.__file__).parent)); import _pipeline_llm as P
    pytest.importorskip("huggingface_hub"); monkeypatch.setattr(P, "_cache", lambda: tmp_path)
    for repo, blob in (("a/b", "41/aaa"), ("c/d", "7e/bbb")):
        d = P.model_dir(repo) / "snapshots" / "rev"; d.mkdir(parents=True); f = tmp_path / "blobs" / blob; f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("weights"); (f.parent / (f.name + ".lock")).write_text(""); (d / "model.safetensors").symlink_to(f)
        (P.model_dir(repo) / "blobs").mkdir(); (P.model_dir(repo) / "blobs" / "s").write_text("{}"); (d / "config.json").symlink_to(P.model_dir(repo) / "blobs" / "s")
    assert P.have_model("a/b", "rev") and P.drop("a/b") > 0
    assert not P.model_dir("a/b").exists() and not list((tmp_path / "blobs" / "41").iterdir()) and (tmp_path / "blobs" / "7e" / "bbb").exists() and P.have_model("c/d", "rev")
    e = P.model_dir("e/f") / "snapshots" / "rev"; e.mkdir(parents=True); (e / "tokenizer.json").symlink_to(tmp_path / "blobs" / "7e" / "bbb")       # a file two models share
    P.drop("e/f"); assert (tmp_path / "blobs" / "7e" / "bbb").exists() and P.have_model("c/d", "rev") and not P.ours("c/d")
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: None); P.fetch("g/h", "rev"); assert P.ours("g/h")                    # a model the runner brings in is marked
    P.fetch("c/d", "rev"); assert not P.ours("c/d")                                                                                              # one that was here is not
    monkeypatch.setattr(P, "need_gb", lambda *a: 16.0); monkeypatch.setattr(P.shutil, "disk_usage", lambda p: type("U", (), {"free": 7 * 2**30})())
    assert "needs 16 GB and 7 GB are free" in P.ready(None, "x/y", "rev")
    monkeypatch.setattr(P, "need_gb", lambda *a: (_ for _ in ()).throw(type("GatedRepoError", (Exception,), {})("403"))); assert "accepted its licence" in P.ready(None, "x/y", "rev")
    monkeypatch.setattr(P, "gpu_used_mib", lambda: 40000); monkeypatch.setattr("time.sleep", lambda s: None); assert "MiB in use" in P.ready(None, "c/d", "rev")
    monkeypatch.setattr(P, "gpu_used_mib", lambda: 3); assert P.ready(None, "c/d", "rev") is None

def test_sense_from_a_context_with_the_mock_models(monkeypatch, pipeline):
    """the whole path of a context: candidates asked with both methods, the families' scores combined into a choice,
    the chosen sense's value kept — with the pipeline's mock engine (its answers mean nothing; the path is what is tested)"""
    import sys
    monkeypatch.setenv("WORDCOLOR_LLM_ENGINE", "mock"); monkeypatch.setenv("WORDCOLOR_LLM_K", "3"); monkeypatch.setenv("WORDCOLOR_LLM_PYTHON", sys.executable)
    caps = [dict(group=g, mode="assoc", methods=X.LLM_STUDIES if g == "llm" else [], ready=g == "llm", missing=[] if g == "llm" else ["not in this test"], notes=[]) for g in ("txt", "img", "llm")]
    monkeypatch.setattr(X, "capabilities", lambda: caps)
    with pytest.raises(ValueError): X.compute_sense("bank")
    try: v = X.compute_sense("bank", context="We walked along the river bank.")
    except RuntimeError as e:
        if "No module named" in str(e): pytest.skip("the pipeline's packages are not in this Python")
        raise
    if v["where"] in ("name", "no_senses"): assert v["sense"] is None and v["choice"]["chosen"] in ("name", "")
    else:
        ids = [c["synset"] for c in X.senses("bank")]; assert v["choice"]["chosen"] == ids[v["sense"] - 1] and v["word"] == f"bank|{v['choice']['chosen']}"
        assert v["n_groups"] == 1 and set(v["methods_used"]) == set(X.LLM_STUDIES) and X.sense_value("bank", v["sense"])["where"] == "computed_here"
    w = X.compute_sense("bank", sense=2); assert w["sense"] == 2 and set(w["methods_used"]) == set(X.LLM_STUDIES) and "choice" not in w

def test_a_word_without_wordnet_senses_runs_nothing(monkeypatch):
    monkeypatch.setattr(X, "_run_llm", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no model for a word without senses")))
    monkeypatch.setattr(X, "senses", lambda w: [])
    v = X.compute_sense("zzyzzx", context="The zzyzzx is here."); assert v["where"] == "no_senses" and v["sense"] is None
    with pytest.raises(ValueError): X.compute_sense("bank", context="12.5")

def test_referent_table_methods_give_the_stored_values(work):
    """Quasimodo and ViComTe read from the module's small tables = the stored method values (500 referent words)"""
    if not X.ref_tables(): pytest.skip("the referent tables are not on this computer")
    for s in ("quasimodo", "vicomte"):
        T = pd.read_parquet(work / f"studies/ref/txt__{s}.parquet").set_index("word")[C].astype(float); ws = list(T.index[::11][:500])
        q = X._run_text(ws, "ref", [s])[s]["q"]
        for w in ws:
            b = T.loc[w].to_numpy()
            if q[w] is None: assert not np.isfinite(b).all(), (s, w)
            else: assert np.array_equal(np.array(q[w]), b), (s, w)

def test_gate_labels_of_dictionary_words_are_the_dictionary_s(work):
    if not X._subtlex(): pytest.skip("SUBTLEX-US is not in the norms folder")
    L = pd.read_csv(work / "norms/estimate/all_labels.csv", dtype=str, keep_default_na=False).set_index("word"); ws = list(L.index[::600])
    lab = X._gate_call("labels", X.pipeline_dir(), X._subtlex(), *ws); tri = lambda x: "" if x is None else str(x)
    for w in ws: assert (tri(lab[w]["noun"]), tri(lab[w]["phys"]), tri(lab[w]["joint"]), lab[w]["route"]) == tuple(L.loc[w, ["noun", "phys", "joint", "route"]]), w

def test_a_word_outside_the_gate_has_no_referent_value(monkeypatch, pipeline):
    monkeypatch.setattr(X, "gate", lambda ws, progress=None: {w: dict(gate=False, basis="data") for w in ws})
    v = X.compute_many(["zzunseeable"], "ref")["zzunseeable"]
    assert v.status == "no_referent_value" and v.dist is None and v.basis == "data" and X.computed("zzunseeable", "ref")["status"] == "no_referent_value"

def test_gate_not_checked_gives_no_referent_value(monkeypatch, pipeline):
    monkeypatch.setattr(X, "gate", lambda ws, progress=None: {w: dict(gate=None, basis=None, why="no GPU") for w in ws})
    monkeypatch.setattr(X, "_run_text", lambda ws, mode, ms: {"grefenstette": {"q": {w: [1 / 11] * 10 + [1 / 11 + .3] for w in ws}}})
    v = X.compute_many(["zzthing"], "ref")["zzthing"]
    assert v.mode == "ref" and v.status == "gate_unknown" and v.dist is None and "could not be checked" in v.message and "no GPU" in v.message

def test_text2colors_from_the_module_s_generator_gives_the_stored_values(work, tmp_path):
    """the trained generator with the vocabulary-only files = the stored method values (dictionary words asked as if new)"""
    import subprocess, sys
    if not X.t2c_ref() or not X._torch_python(): pytest.skip("the Text2Colors generator or torch is not on this computer")
    T = pd.read_parquet(work / "studies/assoc/img__text2colors.parquet").set_index("word")[C].astype(float); ws = list(T.index[::61][:300]); wf = tmp_path / "w.txt"; wf.write_text("\n".join(ws) + "\n")
    for a in (["generate", "--run", X.t2c_ref(), "--words", wf, "--out", tmp_path / "pre", "--device", "cpu"], ["table", "--pre", tmp_path / "pre", "--out", tmp_path / "t.parquet"]):
        assert subprocess.run([sys.executable, "text2colors_run.py", *map(str, a)], cwd=str(work / "image"), capture_output=True).returncode == 0
    A = pd.read_parquet(tmp_path / "t.parquet").set_index("word")[C].astype(float).reindex(ws)
    assert np.array_equal(A.to_numpy(), T.loc[ws].to_numpy(), equal_nan=True) and np.isfinite(A.to_numpy()).all(1).sum() > 5
