"""The files the module needs to compute words that are not in the dictionary (wordcolor.extra), fetched from the
archive record and put where the module looks for them (<data folder>/full/).

    wordcolor setup --full                     everything below
    wordcolor setup --full small,lindner       only the parts named

  small        count tables, the two referent-mode tables, the referent gate's estimator, the Hu and Text2Colors models
               (0.7 GB)
  conceptnet   the English ConceptNet 5.7 edges the Havasi method reads (3 MB; CC BY-SA 4.0, with its licence and notice)
  nodebox      the NodeBox colour word lists the Havasi method reads (40 kB; GPL v2, with its licence and notice)
  lindner      the reference statistics of the Lindner method (2.8 GB)
  word2color   the ten Word2Color models (4.6 GB)
  survey       the xkcd colour-survey answers the Havasi method reads: fetched from its publisher (84 MB) and turned into
               the database the method opens — it is not part of the archive

Each archive file is checked against its sha256 before anything is unpacked. Parts already in place are left alone."""
import hashlib, shutil, sqlite3, tarfile, tempfile
from pathlib import Path
from . import data as D
from . import setup as S

RECORD = "24863829"                                              # the archive record (https://doi.org/10.5281/zenodo.24863829)
BASE = f"https://zenodo.org/records/{RECORD}/files/"
PARTS = {  # part → (file, sha256, bytes, what it brings under full/)
 "small": ("cwcd_compute_small.tar", "23ceceec788ef4f539b4afb07b13e647e83e3c4c11ece2007105db4da8630498", 728248320, ["ngram_tables", "ref_tables", "gate_estimator", "hu_ref", "t2c_ref"]),
 "conceptnet": ("cwcd_compute_conceptnet.tar", "0b094996542599669555c7dd632650a6a5bd2010feeea2811c11d2572690ae40", 3031040, ["havasi_ref/edges.parquet"]),
 "nodebox": ("cwcd_compute_nodebox.tar", "fb2c0b352aa01a139d3a97a8f8b3d922637be939953214e0249b29ea6d1f73e1", 40960, ["havasi_ref/nodebox/red.txt"]),
 "lindner": ("cwcd_compute_lindner.tar", "5d9708c4106acf22ac0b860a1acb7ede24e0519374bade07cac355bcf7a54539", 2974791680, ["lindner_ref"]),
 "word2color": ("cwcd_compute_word2color.tar", "64f0fc7fc311f747ef2864b3158d6e694dbf38e4675da81da09914fcb53231da", 4926894080, ["w2c"]),
}
SURVEY = ("https://xkcd.com/color/colorsurvey.tar.gz", "50dc1887038e80467cd6aafde27926c0e048d99235588666daef3324f05f86ce", 87650895)

def full_dir(): return D.data_dir() / "full"
def state():
    """{part: True when what it brings is in place (a file, or a folder that is not empty)}"""
    def here(p): return p.is_file() or (p.is_dir() and any(p.iterdir()))
    f = full_dir(); st = {k: all(here(f / d) for d in v[3]) for k, v in PARTS.items()}
    st["survey"] = (f / "havasi_ref" / "xkcd.db").is_file(); return st

def _unpack(tar, dest):
    """members are <archive name>/<folder>/…: the first component is dropped; nothing is written outside dest"""
    dest = dest.resolve(); dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar) as t:
        for m in t:
            rel = Path(*Path(m.name).parts[1:]); out = (dest / rel).resolve()
            if not m.isfile() or dest not in out.parents: continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with t.extractfile(m) as src, open(out, "wb") as f: shutil.copyfileobj(src, f)

def fetch(parts=None, say=print):
    """Fetch and unpack the parts named (default: all that are missing). → {part: "in place" | "fetched" | the reason it failed}"""
    want = list(parts or list(PARTS) + ["survey"]); st = state(); res = {}
    for k in want:
        if k not in PARTS and k != "survey": res[k] = "not a part: " + ", ".join(list(PARTS) + ["survey"]); continue
        if st.get(k): res[k] = "in place"; continue
        try:
            with tempfile.TemporaryDirectory(dir=str(D.data_dir())) as tmp:
                if k == "survey":
                    url, sha, n = SURVEY; say(f"survey: fetching the colour-survey answers from xkcd.com ({n / 1e6:.0f} MB)")
                    S.JOB.total = n; S._fetch(url, Path(tmp) / "colorsurvey.tar.gz", sha)
                    with tarfile.open(Path(tmp) / "colorsurvey.tar.gz") as t: dump = t.extractfile(next(m for m in t if m.name.endswith("mainsurvey_sqldump.txt"))).read().decode("utf-8", "replace")
                    db = full_dir() / "havasi_ref" / "xkcd.db"; db.parent.mkdir(parents=True, exist_ok=True); part = db.with_name("xkcd.db.part"); part.unlink(missing_ok=True)
                    con = sqlite3.connect(part); con.executescript(dump); con.commit(); con.close(); part.replace(db)
                else:
                    name, sha, n, _ = PARTS[k]; say(f"{k}: fetching {name} ({n / 2**30:.1f} GB)")
                    S.JOB.total = n; S._fetch(BASE + name + "?download=1", Path(tmp) / name, sha); say(f"{k}: unpacking"); _unpack(Path(tmp) / name, full_dir())
            res[k] = "fetched"
        except Exception as e:
            res[k] = str(e) + (" — the archive record may not be published yet" if "404" in str(e) or "403" in str(e) else
                               " — the archive record holds another version of this file than this module expects" if "content differs" in str(e) else "")
    return res

def main(parts=None):
    st = state(); print("in place:", ", ".join(k for k, v in st.items() if v) or "nothing"); res = fetch(parts)
    for k, v in res.items(): print(f"{k}: {v}")
    return 0 if all(v in ("in place", "fetched") for v in res.values()) else 1
