"""The one-step setup: files are fetched into the folder the module reads, progress is reported, a wrong file is refused."""
import functools, http.server, threading, time
from pathlib import Path
import pytest
from wordcolor import data as D, setup as S
from wordcolor.human import SETS

REAL = D.human_dir() / "keha" / "Full_Item-Level_Data.xlsx"

@pytest.fixture
def web(tmp_path):
    root = tmp_path / "web"; root.mkdir()
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h); threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield root, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()

def test_plan_rows():
    rows = S.plan(); assert [r["key"] for r in rows] == ["packages", "model", "stopwords", "wordnet", *SETS, "norm_concreteness", "norm_zipf", "norm_sensorimotor"]
    assert set(S.SOURCES) == {"keha", "gptcca"}                                           # the only human data fetched automatically
    assert {r["key"] for r in rows if not r["auto"]} == set(SETS) - set(S.SOURCES)            # the rest: distributed with the dictionary, or by hand
    assert all(r["state"] == "present" for r in rows if r.get("bundled"))
    assert all(r["state"] in ("present", "missing") and r["into"] for r in rows)
    assert all(set(S.SOURCES[k]) == set(SETS[k]["files"]) for k in S.SOURCES)

@pytest.mark.skipif(not REAL.exists(), reason="the Keha file is not on this computer")
def test_fetch_places_file_and_reports_progress(web, tmp_path, monkeypatch):
    root, url = web; (root / "k.xlsx").write_bytes(REAL.read_bytes()); n = REAL.stat().st_size
    monkeypatch.setenv("WORDCOLOR_HUMAN", str(tmp_path / "human")); monkeypatch.setitem(S.SOURCES, "keha", {REAL.name: (url + "/k.xlsx", n)})
    assert [r for r in S.plan() if r["key"] == "keha"][0]["state"] == "missing"
    assert S.run({"keha"}, wait=True); s = S.JOB.snapshot()
    assert s["finished"] and not s["running"] and not s["errors"] and s["done"] == n
    got = tmp_path / "human" / "keha" / REAL.name; assert got.read_bytes() == REAL.read_bytes()
    assert [r for r in S.plan() if r["key"] == "keha"][0]["state"] == "present"
    assert S.run({"keha"}, wait=True) and S.JOB.snapshot()["n"] == 0            # nothing left to do

def test_wrong_file_is_refused(web, tmp_path, monkeypatch):
    root, url = web; (root / "k.xlsx").write_bytes(b"not the file")
    monkeypatch.setenv("WORDCOLOR_HUMAN", str(tmp_path / "human")); monkeypatch.setitem(S.SOURCES, "keha", {"Full_Item-Level_Data.xlsx": (url + "/k.xlsx", 12)})
    S.run({"keha"}, wait=True); s = S.JOB.snapshot()
    assert "keha" in s["errors"] and "content differs" in s["errors"]["keha"]
    assert not list((tmp_path / "human" / "keha").glob("*"))

def test_eta_while_running(monkeypatch):
    S.JOB.reset(); S.JOB.items = [dict(key="a", label="A", bytes=10_000_000, est_s=5), dict(key="b", label="B", bytes=None, est_s=60)]
    S.JOB.running = True; S.JOB.i = 0; S.JOB.total = 10_000_000; S.JOB.phase = "downloading"; S.JOB.rate = 1_000_000; S.JOB.done = 4_000_000
    assert S.JOB.snapshot()["eta_s"] == 6 + 5 + 60
    S.JOB.reset()

def test_norm_from_zip(web, tmp_path, monkeypatch):
    import hashlib, zipfile
    from wordcolor import norms as N
    root, url = web; body = b"the norm file"; z = root / "n.zip"
    with zipfile.ZipFile(z, "w") as zf: zf.writestr("readme.txt", "x"); zf.writestr("any name.xlsx", body)
    monkeypatch.setattr(N, "norms_dir", lambda: tmp_path / "norms")
    monkeypatch.setitem(S.NORM_SOURCES, "zipf", (url + "/n.zip", z.stat().st_size, True))
    monkeypatch.setitem(N.NORMS, "zipf", {**N.NORMS["zipf"], "sha256": hashlib.sha256(body).hexdigest()})
    S.run({"norm_zipf"}, wait=True); assert not S.JOB.snapshot()["errors"]
    assert (tmp_path / "norms" / N.NORMS["zipf"]["file"]).read_bytes() == body
    monkeypatch.setitem(S.NORM_SOURCES, "concreteness", (url + "/n.zip", 1, False))
    monkeypatch.setitem(N.NORMS, "concreteness", {**N.NORMS["concreteness"], "sha256": "0" * 64})
    S.run({"norm_concreteness"}, wait=True); assert "norm_concreteness" in S.JOB.snapshot()["errors"]
    assert not (tmp_path / "norms" / N.NORMS["concreteness"]["file"]).exists()

def test_open_folder_only_known_keys(tmp_path, monkeypatch):
    calls = []; monkeypatch.setattr(S.subprocess, "Popen", lambda a: calls.append(a)); monkeypatch.setattr(S.os, "startfile", lambda a: calls.append(a), raising=False)
    monkeypatch.setenv("WORDCOLOR_HUMAN", str(tmp_path / "human"))
    d = S.open_folder("nrc"); assert d == str(tmp_path / "human" / "nrc") and (tmp_path / "human" / "nrc").is_dir() and len(calls) == 1
    for bad in ("packages", "../..", "/etc"):
        with pytest.raises(KeyError): S.open_folder(bad)

def test_downloaded_file_is_recognised_under_any_name(tmp_path):
    import hashlib
    d = tmp_path / "set"; d.mkdir(); body = b"the data"; sha = hashlib.sha256(body).hexdigest()
    (d / "download (1).csv").write_bytes(body); (d / "other.csv").write_bytes(b"something else"); (d / "notes.txt").write_text("x")
    assert D.adopt(d, {"expected.csv": sha}) == [("download (1).csv", "expected.csv")] and (d / "expected.csv").read_bytes() == body
    assert D.adopt(d, {"expected.csv": sha}) == [] and (d / "other.csv").exists()   # already there: nothing is touched

def test_a_file_with_other_content_is_never_taken(tmp_path):
    """the only file of the right type in the folder, a file inside an archive under the expected name, a sibling file of a
    multi-file set: none of them becomes the expected file unless its content is the expected content."""
    import hashlib, io, tarfile, zipfile
    e = tmp_path / "pdf"; e.mkdir(); (e / "my_notes.pdf").write_bytes(b"an unrelated file")
    assert D.adopt(e, {"sutton2016.pdf": "0" * 64}) == [] and (e / "my_notes.pdf").exists() and not (e / "sutton2016.pdf").exists()
    t = tmp_path / "t"; t.mkdir()
    with tarfile.open(t / "swow.tar.gz", "w:gz") as tf:
        i = tarfile.TarInfo("data/SWOW.csv"); b2 = b"a later edition"; i.size = len(b2); tf.addfile(i, io.BytesIO(b2))
    assert D.adopt(t, {"SWOW.csv": "0" * 64}) == [] and not (t / "SWOW.csv").exists()
    g = tmp_path / "g"; g.mkdir(); s3 = b"set three"; (g / "set2.csv").write_bytes(b"set two"); (g / "download.csv").write_bytes(s3)
    files = {"set1.csv": hashlib.sha256(b"set one").hexdigest(), "set2.csv": hashlib.sha256(b"set two").hexdigest(), "set3.csv": hashlib.sha256(s3).hexdigest()}
    assert D.adopt(g, files) == [("download.csv", "set3.csv")] and not (g / "set1.csv").exists()
    assert D.file_state(g, "set1.csv", files["set1.csv"]) == "missing" and D.file_state(g, "set3.csv", files["set3.csv"]) == "present"
    (g / "set1.csv").write_bytes(b"something else"); assert D.file_state(g, "set1.csv", files["set1.csv"]) == "different"
    assert D.adopt(g, files, same=lambda q, name: q.read_bytes() == b"accepted by content") == []
    (g / "x.csv").write_bytes(b"accepted by content"); (g / "set1.csv").unlink()
    assert D.adopt(g, files, same=lambda q, name: q.read_bytes() == b"accepted by content") == [("x.csv", "set1.csv")]

def test_a_different_file_is_shown_refused_and_replaced(web, tmp_path, monkeypatch):
    """a file under the expected name with other content: the state is "different", it is not converted, and the
    download puts the expected file there, keeping the other one beside it"""
    from wordcolor import human as H
    root, url = web
    if not REAL.exists(): pytest.skip("the Keha file is not on this computer")
    (root / "k.xlsx").write_bytes(REAL.read_bytes()); n = REAL.stat().st_size
    monkeypatch.setenv("WORDCOLOR_HUMAN", str(tmp_path / "human")); monkeypatch.setitem(S.SOURCES, "keha", {REAL.name: (url + "/k.xlsx", n)})
    (tmp_path / "human" / "keha").mkdir(parents=True); (tmp_path / "human" / "keha" / REAL.name).write_bytes(b"not the published file")
    assert H.set_state("keha") == "different" and "keha" not in H.available("assoc")
    assert [r["state"] for r in S.plan() if r["key"] == "keha"] == ["different"]
    with pytest.raises(H.HumanDataMissing, match="content differs"): H.load("keha")
    with pytest.raises(H.HumanDataMissing): H.human_values("apple", dataset="keha")
    S.run({"keha"}, wait=True); assert not S.JOB.snapshot()["errors"] and H.set_state("keha") == "present"
    assert (tmp_path / "human" / "keha" / (REAL.name + ".different")).read_bytes() == b"not the published file"

def test_dataset_must_be_a_distribution_set_of_the_mode():
    import wordcolor as wc
    from wordcolor import human as H
    with pytest.raises(ValueError, match="referent"): H.human_values("apple", mode="ref", dataset="keha")
    with pytest.raises(ValueError): H.human_values("apple", mode="assoc", dataset="nrc")
    with pytest.raises(ValueError, match="referent"): wc.text_profile("The apple is red.", mode="ref", prefer="human", dataset="keha", nlp=lambda t: None)

def test_two_starts_do_not_both_run(monkeypatch):
    import threading
    gate = threading.Event(); calls = []
    def slow_plan(): calls.append(1); gate.wait(5); return []
    monkeypatch.setattr(S, "plan", slow_plan); out = []
    a = threading.Thread(target=lambda: out.append(S.run(wait=True))); a.start()
    while not calls: pass
    assert S.run(wait=True) is False                                  # the first is still planning
    gate.set(); a.join(); assert out == [True] and len(calls) == 1; S.JOB.reset()

def test_file_is_taken_out_of_an_archive(tmp_path):
    import hashlib, zipfile
    body = b"sense-level lexicon"; sha = hashlib.sha256(body).hexdigest()
    d = tmp_path / "z"; d.mkdir()
    with zipfile.ZipFile(d / "NRC-download.zip", "w") as z:
        z.writestr("readme.txt", "x"); z.writestr("__MACOSX/._lex.txt", "junk"); z.writestr("NRC/other.txt", "not it"); z.writestr("NRC/renamed by publisher.txt", body)
    assert D.adopt(d, {"lexicon.txt": sha}) == [("NRC-download.zip", "lexicon.txt")] and (d / "lexicon.txt").read_bytes() == body
    assert (d / "NRC-download.zip").exists() and not list(d.glob("*.part"))          # the archive is left as it was

def test_function_word_list_is_fetched_not_bundled(web, tmp_path, monkeypatch):
    """the list is not among the dictionary files; setup fetches it and keeps it only if it is the expected list"""
    import zipfile
    from wordcolor import text as T
    assert "stopwords.txt" not in D.FILES and not (D.data_dir() / "stopwords.txt").exists()
    root, url = web; real = D.stopwords_file().read_text(); dest = tmp_path / "fetched" / "list.txt"
    monkeypatch.setattr(D, "stopwords_file", lambda: dest); D.stopwords.cache_clear()
    with pytest.raises(D.DataMissing): D.stopwords()
    with pytest.raises(T.TextBackendMissing): T.classify("The sky is blue.", nlp=lambda t: [])
    with zipfile.ZipFile(root / "wrong.zip", "w") as z: z.writestr("stopwords/english", "the\na\n")
    monkeypatch.setattr(S, "STOPWORDS_URL", url + "/wrong.zip"); S.run({"stopwords"}, wait=True)
    assert "stopwords" in S.JOB.snapshot()["errors"] and not dest.exists()
    with zipfile.ZipFile(root / "right.zip", "w") as z: z.writestr("stopwords/english", "\n".join(reversed(real.split())) + "\n")   # the publisher's own order
    monkeypatch.setattr(S, "STOPWORDS_URL", url + "/right.zip"); S.run({"stopwords"}, wait=True)
    assert not S.JOB.snapshot()["errors"] and dest.read_text() == real and "the" in D.stopwords()
    D.stopwords.cache_clear()

def test_havasi_parts_unpack_where_the_method_reads_them(tmp_path, monkeypatch):
    """the ConceptNet edges and the NodeBox lists come as two archive files under their own licences; unpacked, they sit
    where the Havasi method looks for them, and each part counts as in place on its own"""
    import io, tarfile
    from wordcolor import full as F, extra as X
    assert {"conceptnet", "nodebox"} <= set(F.PARTS) and not any(d.startswith("havasi_ref") for d in F.PARTS["small"][3])
    def tar(name, members):
        p = tmp_path / f"{name}.tar"
        with tarfile.open(p, "w") as t:
            for m, data in members.items():
                ti = tarfile.TarInfo(f"{name}/{m}"); ti.size = len(data); t.addfile(ti, io.BytesIO(data))
        return p
    full = tmp_path / "full"; monkeypatch.setattr(F, "full_dir", lambda: full)
    F._unpack(tar("cwcd_compute_conceptnet", {"havasi_ref/edges.parquet": b"x", "havasi_ref/CONCEPTNET-LICENSE.txt": b"l"}), full)
    st = F.state(); assert st["conceptnet"] and not st["nodebox"]
    F._unpack(tar("cwcd_compute_nodebox", {"havasi_ref/nodebox/red.txt": b"apple", "havasi_ref/nodebox/LICENSE.txt": b"l"}), full)
    assert F.state()["nodebox"]
    (full / "havasi_ref/xkcd.db").write_bytes(b""); monkeypatch.setenv("WORDCOLOR_HAVASI", str(full / "havasi_ref"))
    assert X.havasi_ref() == (full / "havasi_ref", full / "havasi_ref/nodebox", full / "havasi_ref/xkcd.db")
