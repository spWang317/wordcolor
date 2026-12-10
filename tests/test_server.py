"""The local screen: every file the page asks for is served and decodes to the dictionary values."""
import base64, json, urllib.request
import numpy as np, pytest
import wordcolor as wc
from wordcolor import data as D, server as S
C = wc.COLOURS

@pytest.fixture(scope="module")
def srv(human_folder):
    s = wc.serve(port=_free_port(), open_browser=False, block=False); yield s; s.shutdown(); s.server_close()
def _free_port():
    import socket
    with socket.socket() as k: k.bind(("127.0.0.1", 0)); return k.getsockname()[1]
def post(srv, path, body, headers=None, raw=None):
    h = {"Content-Type": "application/json", "Origin": srv.url.rstrip("/")} if headers is None else headers
    return urllib.request.urlopen(urllib.request.Request(srv.url + path, data=raw if raw is not None else json.dumps(body).encode(), headers=h), timeout=60)
def status_of(call):
    try: return call().status
    except urllib.error.HTTPError as e: return e.code
def get(srv, path): return json.loads(urllib.request.urlopen(srv.url + path, timeout=60).read())
def f32(b): return np.frombuffer(base64.b64decode(b), "<f4")

def test_page_and_core(srv):
    html = urllib.request.urlopen(srv.url).read().decode(); assert "Word Colour Profile" in html and 'id="setup"' in html
    r = get(srv, "core.json"); V = D.values("assoc"); assert r["words"] == V.index.tolist() and r["colours"] == C
    m = f32(r["assoc"]["m"]).reshape(-1, 11); assert np.allclose(m, np.nan_to_num(V[[f"m_{c}" for c in C]].to_numpy(float)), atol=1e-7)
    R = D.values("ref"); assert [r["words"][i] for i in r["ref"]["rows"]] == R.index.tolist() and len(r["ref"]["basis"]) == len(R)

@pytest.mark.parametrize("mode", ["assoc", "ref"])
def test_methods(srv, mode):
    r = get(srv, f"methods_{mode}.json"); n = len(D.values(mode)); k = len(r["studies"]); assert set(r["studies"]) == set(wc.methods(mode))
    q = f32(r["q"]).reshape(n, k, 11); has = np.frombuffer(base64.b64decode(r["has"]), np.uint8).reshape(n, k).astype(bool)
    assert np.allclose(q.sum(2)[has], 1, atol=1e-5) and (q.sum(2)[~has] == 0).all()

def test_text_human_status(srv):
    t = get(srv, "text.json"); assert len(t["assoc"]) == len(D.values("assoc")) and "the" in t["stop"]
    h = get(srv, "human.json"); assert "coda" in h["dist"] and h["dist"]["coda"]["bundled"] and not h["errors"]
    q = f32(h["dist"]["coda"]["q"]).reshape(-1, 11); ok = bool(np.allclose(q.sum(1), 1, atol=1e-5)); assert ok, "shares do not sum to 1"
    H = wc.human; here = set(H.available())                                               # every present set is on the page, in its own part
    assert {k for k in here if k in H.DIST} == set(h["dist"]) and {k for k in here if k in H.STRENGTH} == set(h["rating"])
    assert {k for k in here if k in H.TOP} == {next(k for k in H.SETS if t == k or t.startswith(k + "_")) for t in h["top"]}
    assert h["why_top_only"] == H.WHY_TOP_ONLY and all(len(x["v"]) == len(x["words"]) for x in h["rating"].values())
    s = get(srv, "api/status"); assert {r["dataset"] for r in s["human"]} == set(wc.human.SETS) and s["extra_tier"]["ok"] is False
    with pytest.raises(urllib.error.HTTPError): urllib.request.urlopen(srv.url + "nope")

def test_tokens_endpoint(srv, monkeypatch):
    from tests.test_text import fake_nlp
    from wordcolor import text as T
    monkeypatch.setitem(T._NLP, T.SPACY_MODEL, fake_nlp)
    o = json.loads(post(srv, "api/tokens", {"text": "The bananas were yellow. Zxqv ran.", "mode": "ref"}).read()); assert len(o["sentences"]) == 2
    kinds = {t[3] or "-": t[2] for s in o["sentences"] for t in s["toks"]}; assert kinds["banana"] == "w" and kinds["yellow"] == "x"

def test_page_defines_every_function_it_calls():
    """a function removed from the page by mistake stops the page at start-up without any server error"""
    import re
    from wordcolor.server import WEB
    js = (WEB / "index.html").read_text()
    defined = set(re.findall(r"function\s+([A-Za-z_$][\w$]*)\s*\(", js)) | set(re.findall(r"(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>", js)) \
        | set(re.findall(r",([A-Za-z_$][\w$]*)=(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)=>", js))
    for f in ["loadHuman", "loadMethods", "setupOpen", "setupClose", "setupFill", "planFill", "jobShow", "pollStart", "analyse", "show", "setView"]:
        assert f in defined, f

def test_only_this_computer_and_only_the_page_itself(srv, monkeypatch):
    """A page on another site can make the browser send requests here. A request that names another host (a domain made
    to point at 127.0.0.1) is refused whatever it asks for; a POST is accepted only from the page itself, as JSON."""
    from wordcolor import setup as SU
    started = []; monkeypatch.setattr(SU, "run", lambda *a, **k: started.append(a) or True)
    monkeypatch.setattr(SU, "open_folder", lambda k: started.append(k) or "x")
    port = srv.url.rstrip("/").rsplit(":", 1)[1]; other = {"Host": f"evil.example:{port}"}
    def get_as(path, headers): return urllib.request.urlopen(urllib.request.Request(srv.url + path, headers=headers), timeout=30)
    for path in ("", "human.json", "api/status", "api/setup", "core.json"):
        assert status_of(lambda: get_as(path, other)) == 403, path
    assert status_of(lambda: get_as("api/status", {"Host": f"localhost:{port}"})) == 200
    good = {"Content-Type": "application/json", "Origin": srv.url.rstrip("/")}
    assert status_of(lambda: post(srv, "api/setup", {}, {**good, "Host": f"evil.example:{port}", "Origin": f"http://evil.example:{port}"})) == 403
    assert status_of(lambda: post(srv, "api/setup", {}, {"Content-Type": "application/json"})) == 403                       # no Origin
    assert status_of(lambda: post(srv, "api/setup", {}, {**good, "Origin": "http://evil.example"})) == 403
    assert status_of(lambda: post(srv, "api/open", {"key": "nrc"}, {**good, "Content-Type": "text/plain"})) == 415
    assert status_of(lambda: post(srv, "api/setup", {}, good, raw=b"x" * 70_000)) == 413
    assert started == []
    assert status_of(lambda: post(srv, "api/setup", {"keys": ["keha"]})) == 200 and len(started) == 1

def test_screen_counts_equal_text_profile(srv, monkeypatch):
    """The Text tab counts content words and counted words from the server's tokens; the counts are those of text_profile."""
    from tests.test_text import fake_nlp
    from wordcolor import text as T
    monkeypatch.setitem(T._NLP, T.SPACY_MODEL, fake_nlp)
    text = "The bananas were yellow. Zxqv ran. The banana loved lemons."
    for mode in ("assoc", "ref"):
        o = json.loads(post(srv, "api/tokens", {"text": text, "mode": mode}).read()); strength = get(srv, "text.json")[mode]
        idx = {w: i for i, w in enumerate(D.values("assoc").index)}; content = used = 0
        for sen in o["sentences"]:
            for a, b, kind, word, left_out in sen["toks"]:
                if kind in ("p", "x"): continue                      # the page's rule: punctuation, function words and (referent mode) non-nouns are not content
                content += 1
                if kind == "w" and word in idx and (strength[idx[word]] or 0) > 0: used += 1
        p = wc.text_profile(text, mode); assert (content, used) == (p.n_content, p.n_counted), mode

def test_page_script_parses():
    """the page is one script; a slip in it (an inline comment swallowing the rest of a line) stops the whole page"""
    import shutil, subprocess, tempfile
    from wordcolor.server import WEB
    node = shutil.which("node")
    if not node: pytest.skip("node is not installed")
    js = (WEB / "index.html").read_text().split("<script>")[1].split("</script>")[0]
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f: f.write(js)
    r = subprocess.run([node, "--check", f.name], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-400:]
