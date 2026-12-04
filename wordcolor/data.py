"""Where the dictionary files are, and reading them (hash-checked once per process)."""
import hashlib, json, os
from functools import lru_cache
from pathlib import Path
import pandas as pd

FILES = ["values_assoc.parquet", "values_ref.parquet", "methods_assoc.parquet", "methods_ref.parquet", "meta.json", "lut_merged.npz", "colour_names.csv"]

def data_dir():
    """WORDCOLOR_DATA if set; else a `data` folder beside the package (source checkout); else ~/.wordcolor/data."""
    env = os.environ.get("WORDCOLOR_DATA")
    if env: return Path(env).expanduser()
    near = Path(__file__).resolve().parent.parent / "data"
    return near if (near / "meta.json").exists() else Path.home() / ".wordcolor" / "data"

def human_dir():
    """Folder for human data the user downloads: WORDCOLOR_HUMAN, else <data folder>/human."""
    env = os.environ.get("WORDCOLOR_HUMAN")
    return Path(env).expanduser() if env else data_dir() / "human"

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

_SHA = {}
def sha256_of(p):
    """sha256 of a file, remembered for as long as the file's size and modification time stay the same."""
    p = Path(p); st = p.stat(); key = (str(p), st.st_size, st.st_mtime_ns)
    if _SHA.get(str(p), (None,))[0] != key: _SHA[str(p)] = (key, sha256(p))
    return _SHA[str(p)][1]

def file_state(folder, name, sha, same=None):
    """present: the file is there and is the expected file · different: a file of that name is there with other content ·
    missing. `same(path)` may accept a file whose bytes differ but whose content is the expected one (a PDF, say); when it
    cannot tell yet (it returns None) the file counts as missing until it can."""
    f = Path(folder) / name
    if not f.exists(): return "missing"
    if sha256_of(f) == sha: return "present"
    ok = same(f) if same is not None else False
    return "present" if ok else "missing" if ok is None else "different"

def _from_archive(arc, name, sha, dest):
    """Take the expected file out of a zip or tar archive: only the member whose content is the expected one."""
    import shutil, tarfile, zipfile
    ext = Path(name).suffix.lower(); tmp = dest.with_name(dest.name + ".part")
    def pick(members, opener):
        for m in members:
            if Path(m).suffix.lower() != ext or Path(m).name.startswith("."): continue
            h = hashlib.sha256()
            with opener(m) as f:
                for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
            if h.hexdigest() != sha: continue
            with opener(m) as f, open(tmp, "wb") as out: shutil.copyfileobj(f, out)
            os.replace(tmp, dest); return True
        return False
    try:
        if zipfile.is_zipfile(arc):
            with zipfile.ZipFile(arc) as z: return pick([i.filename for i in z.infolist() if not i.is_dir()], z.open)
        if tarfile.is_tarfile(arc):
            with tarfile.open(arc) as t: return pick([m.name for m in t.getmembers() if m.isfile()], t.extractfile)
    except Exception: pass
    finally:
        if tmp.exists(): tmp.unlink()
    return False

def adopt(folder, files, same=None):
    """A downloaded file keeps whatever name the publisher or the browser gave it, and may still be inside the archive it
    came in. For each expected file that is absent: a file of the same type in the folder whose content is the expected
    one (same sha256, or accepted by `same(path, name)`) is given the expected name; else the expected file is taken out
    of a zip or tar archive in the folder if a member has the expected sha256. A file with other content is never
    touched. files: {expected name: sha256}. Returns [(source name, expected name)]."""
    folder = Path(folder); done = []
    if not folder.is_dir(): return done
    for name, sha in files.items():
        if (folder / name).exists(): continue
        ext = Path(name).suffix.lower()
        plain = [q for q in sorted(folder.iterdir()) if q.is_file() and not q.name.startswith(".") and q.name not in files and not q.name.endswith((".part", ".different"))]
        hit = next((q for q in plain if q.suffix.lower() == ext and (sha256_of(q) == sha or (same is not None and same(q, name)))), None)
        if hit is not None: hit.rename(folder / name); done.append((hit.name, name)); continue
        arc = next((q for q in plain if q.suffix.lower() in (".zip", ".gz", ".tgz", ".tar", ".bz2", ".xz") and _from_archive(q, name, sha, folder / name)), None)
        if arc is not None: done.append((arc.name, name))
    return done

def wordnet():
    """The `wn` package, reading and writing its data in WORDCOLOR_WN if that is set (else wn's own folder, ~/.wn_data)."""
    import wn
    env = os.environ.get("WORDCOLOR_WN")
    if env and str(wn.config.data_directory) != str(Path(env).expanduser()): wn.config.data_directory = Path(env).expanduser()
    return wn

_WN = []
def in_wordnet_thread(fn, *a, **k):
    """Run fn in the one thread that owns wn's database connection (sqlite connections belong to the thread that made
    them, and the screen's server answers each request in a new thread). Calls from that thread run directly."""
    import concurrent.futures, threading
    if not _WN: _WN.append(concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="wordcolor-wn"))
    if threading.current_thread().name.startswith("wordcolor-wn"): return fn(*a, **k)
    return _WN[0].submit(fn, *a, **k).result()

STOPWORDS_SHA256 = "5cb3b9dd23c8f9dac2e8ad1bb653c21d2bbaf7bef8790ca4286c54b0398ab3a8"   # the sorted English list, one word per line
def stopwords_file(): return data_dir() / "fetched" / "nltk_stopwords_english.txt"

class DataMissing(RuntimeError): pass

@lru_cache(None)
def check():
    """Every dictionary file is present and is the file named in MANIFEST.sha256. Returns the folder."""
    d = data_dir(); man = d / "MANIFEST.sha256"
    if not man.exists():
        raise DataMissing(f"The dictionary files are not in {d}. Download them from the archive named in the README and "
                          f"unpack them there, or set WORDCOLOR_DATA to their folder.")
    want = dict(reversed(l.split("  ", 1)) for l in man.read_text().splitlines() if l.strip())
    for n in FILES:
        if not (d / n).exists(): raise DataMissing(f"{n} is missing from {d}.")
        if hashlib.sha256((d / n).read_bytes()).hexdigest() != want.get(n):
            raise DataMissing(f"{n} in {d} is not the released file (hash differs). Download it again.")
    return d

@lru_cache(None)
def meta(): return json.loads((check() / "meta.json").read_text())

@lru_cache(None)
def values(mode): return pd.read_parquet(check() / f"values_{_mode(mode)}.parquet").set_index("word")

@lru_cache(None)
def method_values(mode): return pd.read_parquet(check() / f"methods_{_mode(mode)}.parquet").set_index("word")

@lru_cache(None)
def stopwords():
    """The function words left out of a text: the English stop-word list of NLTK. Its publisher states no licence for it,
    so it is not distributed with the dictionary; the Setup step fetches it (it must be the list the dictionary was
    built with)."""
    f = stopwords_file()
    if not f.exists() or sha256_of(f) != STOPWORDS_SHA256:
        raise DataMissing("The function-word list (NLTK stop words) is not installed. Press “Download and install” in the Setup panel, or run  wordcolor setup")
    return frozenset(f.read_text().split())

def _mode(mode):
    m = {"assoc": "assoc", "association": "assoc", "ref": "ref", "referent": "ref"}.get(str(mode).lower())
    if m is None: raise ValueError(f"mode={mode!r}: use 'assoc' (association) or 'ref' (referent)")
    return m
