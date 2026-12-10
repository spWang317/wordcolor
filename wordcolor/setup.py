"""One step that fetches what the module needs beyond the dictionary and puts each piece where the module looks for it,
reporting progress and the time left.

    wordcolor setup            everything that can be fetched automatically
    wordcolor setup --list     what is installed, what would be fetched, and how large it is

Fetched automatically: the Python packages for text analysis and human data, the spaCy model, Open English WordNet, the
two human data sets it fetches (gpt-cca, Keha et al.) and the three word norms. Each
data file is checked against the hash of the file the dictionary was built or scored with. The other human data sets that
are not distributed with the dictionary stay manual (an account, a request form, an agreement, or a page to save from):
`wordcolor human` lists them."""
import hashlib, importlib, importlib.util, os, re, subprocess, sys, threading, time, urllib.error, urllib.request
from . import data as D

UA = {"User-Agent": "wordcolor-setup"}
PACKAGES = [("spacy", "spacy>=3.8,<3.9"), ("spacy_curated_transformers", "spacy-curated-transformers"), ("wn", "wn>=0.9"),
            ("scipy", "scipy>=1.10"), ("openpyxl", "openpyxl>=3.1"), ("matplotlib", "matplotlib>=3.7")]
MODEL, MODEL_FALLBACK, MODEL_BYTES = "en_core_web_trf", "3.8.0", 457_000_000
WORDNET, WORDNET_BYTES = "oewn:2024", 13_000_000
STOPWORDS_URL, STOPWORDS_BYTES = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/stopwords.zip", 37_733
SOURCES = {  # human data with a direct download at the publisher: file → (address, bytes)
 "gptcca": {f: (f"https://raw.githubusercontent.com/SchlossVRL/gpt-cca/main/data/{f}", n) for f, n in
            [("UW71coordinates_long.csv", 7441), ("uw71_all_concept_ratings.csv", 85272), ("uw71_set1_redo_raw.csv", 14602741),
             ("uw71_set2_raw.csv", 9054742), ("uw71_set3_raw.csv", 9565396)]},
 "keha": {"Full_Item-Level_Data.xlsx": ("https://osf.io/download/9z8nk/", 1833204)},
}

NORM_SOURCES = {  # word norms: address, bytes, taken out of a zip? (the expected sha256 is in norms.NORMS)
 "concreteness": ("https://static-content.springer.com/esm/art%3A10.3758%2Fs13428-013-0403-5/MediaObjects/13428_2013_403_MOESM1_ESM.xlsx", 2198394, False),
 "zipf": ("https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus/subtlexus1.zip", 10496316, True),
 "sensorimotor": ("https://osf.io/download/48wsc/", 17196336, False),
}

def _has(mod):
    importlib.invalidate_caches(); return importlib.util.find_spec(mod) is not None
def _missing_packages(): return [spec for mod, spec in PACKAGES if not _has(mod)]
def _wordnet_ok():
    if not _has("wn"): return False
    try:                                                  # read wn's database directly: wn's own connection belongs to one thread
        import sqlite3; wn = D.wordnet(); db = wn.config.database_path
        if not db.exists(): return False
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try: return any(f"{i}:{v}" == WORDNET for i, v in con.execute("select id, version from lexicons"))
        finally: con.close()
    except Exception: return False
def plan():
    """One row per piece. section: module · human · norms. state: present · missing · different (a file is there under the
    expected name with other content; it is not used). auto: fetched by run(); the others need an account, a request or
    an agreement at the publisher and are listed with where to get them and the folder to put them in."""
    from .human import SETS, set_state, _dir
    from .norms import NORMS, norms_dir, norm_state
    miss = _missing_packages()
    def row(**k): return dict(dict(detail="", link="", terms="", files="", how="", auto=True), **k)
    rows = [
        row(key="packages", section="module", label="Python packages", why="text analysis, human data, plots", bytes=None, est_s=180,
            state="present" if not miss else "missing", detail=", ".join(re.split(r"[<>=]", m)[0] for m in miss), into="this Python environment"),
        row(key="model", section="module", label=f"spaCy model {MODEL}", why="text analysis (sentences, base forms, parts of speech)", bytes=MODEL_BYTES, est_s=40,
            state="present" if _has(MODEL) else "missing", into="this Python environment"),
        row(key="stopwords", section="module", label="Function-word list (NLTK stop words)", why="text analysis: the words left out of a text", bytes=STOPWORDS_BYTES, est_s=1,
            state=D.file_state(D.stopwords_file().parent, D.stopwords_file().name, D.STOPWORDS_SHA256), link="https://github.com/nltk/nltk_data",
            terms="no licence stated by its publisher; fetched from it, not distributed with the dictionary", into=str(D.stopwords_file().parent)),
        row(key="wordnet", section="module", label=f"Open English WordNet ({WORDNET})", why="linking the names in human data to dictionary words", bytes=WORDNET_BYTES, est_s=90,
            state="present" if _wordnet_ok() else "missing", into="the wn data folder"),
    ]
    for k, s in SETS.items():
        auto = k in SOURCES
        rows.append(row(key=k, section="human", label=s["label"], why=("association" if s["mode"] == "assoc" else "referent") + " · " + {"dist": "distribution", "top": "top colour only", "strength": "colour rating only"}[s["kind"]],
                        bytes=sum(n for _, n in SOURCES[k].values()) if k in SOURCES else None, est_s=2, state=set_state(k), auto=auto,
                        bundled=s["get"] == "bundled", link=s["where"], terms=s["terms"], how="" if auto else s.get("how", ""), files=", ".join(s["files"]), into=str(_dir(k))))
    for k, s in NORMS.items():
        rows.append(row(key="norm_" + k, section="norms", label=s["label"], why={"concreteness": "how concrete a word is", "zipf": "how frequent a word is", "sensorimotor": "how strongly a word involves each sense and action"}[k], bytes=NORM_SOURCES[k][1], est_s=2,
                        state=norm_state(k), link=s["where"].split(" ")[0], terms=s["terms"], files=s["file"], into=str(norms_dir())))
    return rows

class _Job:
    """Progress of one run, read by the command line and by the screen."""
    def __init__(self):
        self.lock = threading.Lock(); self.reset()
    def reset(self):
        self.running = False; self.finished = False; self.items = []; self.i = -1; self.phase = ""; self.done = 0; self.total = 0
        self.errors = {}; self.log = []; self.t0 = None; self.t_item = time.time(); self._marks = []; self.rate = None
    def add(self, n):
        with self.lock:
            self.done += n; now = time.time(); self._marks.append((now, self.done))
            self._marks = [m for m in self._marks if now - m[0] <= 10] or self._marks[-1:]
            a, b = self._marks[0], self._marks[-1]
            if b[0] - a[0] > 1: self.rate = (b[1] - a[1]) / (b[0] - a[0])
    def snapshot(self):
        with self.lock:
            eta = None
            if self.running and self.i >= 0:
                later = self.items[self.i + 1:]; here = self.items[self.i]
                left_b = sum(x["bytes"] or 0 for x in later) + (max(self.total - self.done, 0) if self.phase != "installing" else 0)
                eta = left_b / (self.rate or 5e6) + here["est_s"] + sum(x["est_s"] for x in later)
            w = [(x["bytes"] or 0) / 5e6 + x["est_s"] for x in self.items]          # each step's share of the bar: its expected time
            here = self.items[self.i] if self.running and 0 <= self.i < len(self.items) else None
            if here is None: part = 0
            elif here["bytes"] and self.phase != "installing": part = min(self.done / (self.total or here["bytes"]), 1) * 0.9
            elif here["bytes"]: part = 0.95                                              # downloaded, being installed
            else: part = min((time.time() - self.t_item) / max(here["est_s"], 1), 0.95)  # no size reported: by expected time
            frac = 1.0 if self.finished else (sum(w[:self.i]) + w[self.i] * part) / sum(w) if self.running and self.i >= 0 and sum(w) else 0.0
            cur = self.items[self.i] if 0 <= self.i < len(self.items) else None
            return dict(running=self.running, finished=self.finished, n=len(self.items), i=self.i, key=cur and cur["key"], label=cur and cur["label"],
                        phase=self.phase, frac=round(frac, 4), done=self.done, total=self.total, rate=self.rate, eta_s=None if eta is None else round(eta),
                        errors=dict(self.errors), log=self.log[-6:])
JOB = _Job()

def _tls():
    """Certificate checking for the downloads. Some Python installations have no certificate store of their own (the
    python.org build on macOS until its Install Certificates step is run); the bundle that comes with pip is used then."""
    import ssl
    ctx = ssl.create_default_context()
    if not ctx.cert_store_stats().get("x509_ca"):
        for mod in ("certifi", "pip._vendor.certifi"):
            try: ctx = ssl.create_default_context(cafile=importlib.import_module(mod).where()); break
            except Exception: continue
    return ctx

def _public_lookup(host):
    """The address of a download host from a public resolver (DNS over HTTPS: Cloudflare, then Google). Used only when
    this computer's own name server cannot find the host — some name servers fail on names that publishers' storage
    services use — and never when a proxy is configured. Only the host name is sent."""
    import json
    px = urllib.request.getproxies()
    if px.get("https") or px.get("all"): return None
    for q in (f"https://cloudflare-dns.com/dns-query?name={host}&type=A", f"https://dns.google/resolve?name={host}&type=A"):
        try:
            with urllib.request.urlopen(urllib.request.Request(q, headers={**UA, "Accept": "application/dns-json"}), timeout=15, context=_tls()) as r:
                ips = [a["data"] for a in json.load(r).get("Answer", []) if a.get("type") == 1]
            if ips: return ips[0]
        except Exception: continue
    return None

def _open(url):
    """urlopen; if a host on the way cannot be found by this computer's name server, follow the redirects by hand and
    reach that host at the address a public resolver gives. The connection is still checked against the host's certificate."""
    import http.client, socket; from urllib.parse import urljoin, urlsplit
    try: return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60, context=_tls())
    except urllib.error.HTTPError: raise
    except urllib.error.URLError as e:
        if not isinstance(getattr(e, "reason", None), socket.gaierror): raise
        first = e
    class Pinned(http.client.HTTPSConnection):
        def __init__(self, host, port, ip): super().__init__(host, port, timeout=60, context=_tls()); self._ip = ip
        def connect(self): self.sock = self._context.wrap_socket(socket.create_connection((self._ip, self.port), self.timeout), server_hostname=self.host)
    for _ in range(8):
        u = urlsplit(url); port = u.port or 443
        if u.scheme != "https": raise first
        try: ip = socket.getaddrinfo(u.hostname, port, socket.AF_INET)[0][4][0]
        except socket.gaierror: ip = _public_lookup(u.hostname)
        if not ip: raise first
        c = Pinned(u.hostname, port, ip); c.request("GET", (u.path or "/") + ("?" + u.query if u.query else ""), headers=UA); r = c.getresponse()
        if r.status in (301, 302, 303, 307, 308) and r.headers.get("Location"): url = urljoin(url, r.headers["Location"]); r.read(); c.close(); continue
        if r.status != 200: raise RuntimeError(f"HTTP {r.status} from {u.hostname}")
        return r
    raise first

def _fetch(url, dest, sha=None):
    """Stream url → dest (through a .part file); the file is kept only if its hash is the expected one. A connection
    that fails is tried again; a refusal by the server (HTTP 4xx) or a wrong file is not."""
    import http.client
    dest.parent.mkdir(parents=True, exist_ok=True); part = dest.with_name(dest.name + ".part"); h = hashlib.sha256()
    try:
        for attempt in range(3):
            h = hashlib.sha256(); got = 0
            try:
                with _open(url) as r, open(part, "wb") as f:
                    n = r.headers.get("Content-Length")
                    if n and JOB.total == 0: JOB.total = int(n)
                    for b in iter(lambda: r.read(1 << 16), b""): f.write(b); h.update(b); got += len(b); JOB.add(len(b))
                break
            except (OSError, http.client.HTTPException, RuntimeError) as e:
                JOB.add(-got); refused = isinstance(e, RuntimeError) or (isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500)
                if attempt == 2 or refused: raise RuntimeError(f"{dest.name}: could not be downloaded ({getattr(e, 'reason', e)}). Check the connection and press the button again.") from e
                time.sleep(2 * (attempt + 1))
        if sha and h.hexdigest() != sha:
            raise RuntimeError(f"{dest.name}: the downloaded file is not the expected one (its content differs); nothing was kept.")
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)

def _pip(*args):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-q", *args], capture_output=True, text=True)
    if r.returncode: raise RuntimeError("pip: " + (r.stderr.strip().splitlines() or ["failed"])[-1])
    importlib.invalidate_caches()

def _do_packages(): JOB.phase = "installing"; _pip(*_missing_packages())
def _do_model():
    if not _has("spacy"): raise RuntimeError("spaCy is not installed (the Python packages step failed).")
    import tempfile; from pathlib import Path; from spacy import about
    try:
        from spacy.cli.download import get_compatibility, get_version; v = get_version(MODEL, get_compatibility())
    except BaseException: v = MODEL_FALLBACK                       # spaCy exits the process when the table cannot be read
    with tempfile.TemporaryDirectory() as t:
        whl = Path(t) / f"{MODEL}-{v}-py3-none-any.whl"; JOB.phase = "downloading"; JOB.total = 0
        _fetch(f"{about.__download_url__}/{MODEL}-{v}/{whl.name}", whl); JOB.phase = "installing"; _pip("--no-deps", str(whl))
def _do_wordnet():
    wn = D.wordnet(); import wn.util
    class P(wn.util.ProgressHandler):
        def update(self, n=1, force=False):
            self.kwargs["count"] += n
            if self.kwargs.get("unit") in (" bytes", "bytes", "B"): JOB.total = max(JOB.total, int(self.kwargs.get("total") or 0)); JOB.add(n)
            else: JOB.phase = "installing"
    JOB.phase = "downloading"; JOB.total = 0; D.in_wordnet_thread(wn.download, WORDNET, progress_handler=P)
def _do_stopwords():
    import tempfile, zipfile; from pathlib import Path
    JOB.phase = "downloading"; JOB.total = STOPWORDS_BYTES; dest = D.stopwords_file()
    if D.file_state(dest.parent, dest.name, D.STOPWORDS_SHA256) == "different": _aside(dest)
    with tempfile.TemporaryDirectory() as t:
        z = Path(t) / "stopwords.zip"; _fetch(STOPWORDS_URL, z)
        with zipfile.ZipFile(z) as zf: text = "\n".join(sorted(zf.read("stopwords/english").decode().split())) + "\n"
    if hashlib.sha256(text.encode()).hexdigest() != D.STOPWORDS_SHA256:
        raise RuntimeError("the function-word list at its publisher is not the list the dictionary was built with; nothing was kept.")
    dest.parent.mkdir(parents=True, exist_ok=True); dest.write_text(text); D.stopwords.cache_clear() if hasattr(D.stopwords, "cache_clear") else None

def _aside(f):
    """A file with other content under the expected name is not deleted: it is moved to <name>.different."""
    if not f.exists(): return
    to = f.with_name(f.name + ".different"); n = 1
    while to.exists(): n += 1; to = f.with_name(f"{f.name}.different-{n}")
    os.replace(f, to)

def _do_human(k):
    from .human import SETS, _dir
    s = SETS[k]; d = _dir(k); JOB.phase = "downloading"; JOB.total = sum(n for _, n in SOURCES[k].values())
    for f, (url, n) in SOURCES[k].items():
        state = D.file_state(d, f, s["files"][f])
        if state == "present": JOB.add(n); continue
        if state == "different": _aside(d / f)
        _fetch(url, d / f, s["files"][f])

def _do_norm(k):
    import tempfile; from pathlib import Path
    from .norms import NORMS, norms_dir
    url, n, zipped = NORM_SOURCES[k]; sha = NORMS[k]["sha256"]; dest = norms_dir() / NORMS[k]["file"]; JOB.phase = "downloading"; JOB.total = n
    if D.file_state(norms_dir(), NORMS[k]["file"], sha) == "different": _aside(dest)
    if not zipped: return _fetch(url, dest, sha)
    with tempfile.TemporaryDirectory() as t:
        z = Path(t) / "norm.zip"; _fetch(url, z); JOB.phase = "installing"; dest.parent.mkdir(parents=True, exist_ok=True)
        if D._from_archive(z, NORMS[k]["file"], sha, dest): return
    raise RuntimeError(f"{NORMS[k]['file']}: the archive does not hold the expected file (its content differs); nothing was kept.")

def run(keys=None, wait=True):
    """Fetch and install the pieces that are missing or different (all, or the keys given). wait=False runs in the
    background; read JOB.snapshot(). Returns False if a run is already under way."""
    with JOB.lock:
        if JOB.running: return False
        JOB.reset(); JOB.running = True
    try: todo = [r for r in plan() if r["auto"] and r["state"] != "present" and (keys is None or r["key"] in keys)]
    except Exception:
        with JOB.lock: JOB.running = False
        raise
    JOB.items = todo; JOB.t0 = time.time()
    def work():
        for i, it in enumerate(todo):
            with JOB.lock: JOB.i = i; JOB.done = 0; JOB.total = it["bytes"] or 0; JOB._marks = []; JOB.phase = "starting"; JOB.t_item = time.time()
            try: {"packages": _do_packages, "model": _do_model, "stopwords": _do_stopwords, "wordnet": _do_wordnet}.get(it["key"], lambda: _do_norm(it["key"][5:]) if it["key"].startswith("norm_") else _do_human(it["key"]))()
            except Exception as e:
                msg = str(e) + (f" You can also get it from {it['link']} and put it in {it['into']}." if it.get("link") else "")
                JOB.errors[it["key"]] = msg; JOB.log.append(f"{it['label']}: {msg}")
            else: JOB.log.append(f"{it['label']}: done")
        with JOB.lock: JOB.running = False; JOB.finished = True
    if wait: work()
    else: threading.Thread(target=work, daemon=True).start()
    return True

def _mb(n): return f"{n / 1e6:,.0f} MB" if n >= 1e6 else f"{n / 1e3:,.0f} kB"
def _dur(s): return "under a minute" if s < 60 else f"about {round(s / 60)} min"

def main(list_only=False, keys=None):
    rows = plan()
    for r in rows:
        st = r["state"] if r["state"] in ("present", "different") or r["auto"] else "manual"
        print(f"[{st:^8}] {r['label']}" + ("" if st == "present" else f"   {r['link']} → {r['into']}" if st == "manual" else f"   {_mb(r['bytes']) if r['bytes'] else 'size not reported'} → {r['into']}"))
    todo = [r for r in rows if r["auto"] and r["state"] != "present" and (keys is None or r["key"] in keys)]
    if list_only or not todo:
        if not todo: print("Nothing to fetch.")
        return 0
    run(keys, wait=False)
    while True:
        s = JOB.snapshot()
        if s["label"]:
            part = f"{_mb(s['done'])} of {_mb(s['total'])}" if s["total"] and s["phase"] == "downloading" else s["phase"]
            sys.stderr.write(f"\r  {s['i'] + 1}/{s['n']} {s['label']}: {part}" + (f" · {_dur(s['eta_s'])} left" if s["eta_s"] is not None else "") + " " * 12)
        if s["finished"]: break
        time.sleep(0.5)
    sys.stderr.write("\n"); s = JOB.snapshot()
    for k, e in s["errors"].items(): print(f"FAILED {k}: {e}")
    print("Done." if not s["errors"] else "Finished with errors; run `wordcolor setup` again to retry the failed pieces.")
    return 1 if s["errors"] else 0

def open_folder(key):
    """Open the folder a human data set or a norm goes into, in the system's file browser (the folder is made if absent)."""
    import platform; from pathlib import Path
    row = next((r for r in plan() if r["key"] == key and r["section"] != "module"), None)
    if row is None: raise KeyError(key)
    d = Path(row["into"]); d.mkdir(parents=True, exist_ok=True); sysname = platform.system()
    if sysname == "Windows": os.startfile(str(d))
    else: subprocess.Popen(["open" if sysname == "Darwin" else "xdg-open", str(d)])
    return str(d)
