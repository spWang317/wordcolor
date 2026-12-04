"""Server job: one streaming pass over Google Books Ngram v3 English (version 20200217, CC BY 3.0) that keeps only what the
text methods need. Raw shards are never stored: each shard is streamed,
filtered and reduced to a small part file; its compressed bytes are hashed on the fly.

Kept (years 1920–2006; tokens = alphabetic, POS-tagged tokens skipped, lower-cased and merged; gray and grey kept as separate
colour tokens — each study uses its own spelling):
  2-grams  colour pairs   (word, colour, order wc|cw, distance 1, count 1920–2006)        → Grefenstette, Özbal MI, Mohammad
           wc per year    (word, colour, year, count) for "<word> <colour>"               → Setlur (per-year NPMI)
           many / much    (quant, word, count 1920–2006) for "many <w>" and "much <w>"     → Paik countability
  3/4/5-grams end pairs   (word, colour, order, distance n−1, count): first and last token, one a colour, the other a word
                                                                                           → Mohammad (window ≤ 4)
  1-grams  every word     (word, count 1920–2006)                                         → presence ("no value" vs
                                                                                              "no signal"), MI denominators
           per year       (word, year, count) for colours and every word that has a wc pair → Setlur denominators
  totalcounts-1           (year, match_count, page_count, volume_count)                    → Setlur N_y
Order of passes: 2-grams first (they define the per-year 1-gram word set), then 1-grams, then 3/4/5-grams.

Usage (server, project folder only):
  python ngram_pass.py OUT --pass 2 [--workers 8]      then  --pass 1  then  --pass 3 --pass 4 --pass 5
  python ngram_pass.py OUT --plan                      (prints shard counts; fetches the official export lists)
Resumable: a shard is finished when parts/<shard>.done exists (written after the part file, with sha256 and line count).
Disk guard: stops before a shard if less than --min-free-gb is free in OUT. Uses no GPU."""
import argparse, gzip, hashlib, io, json, os, re, shutil, sys, time, urllib.request
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

VERSION = "20200217"
BASE = f"http://storage.googleapis.com/books/ngrams/books/{VERSION}/eng/"
KNOWN = {1: 24, 2: 589}                                   # shard counts confirmed by the pilot run
COLOURS = {"red", "green", "blue", "yellow", "black", "white", "grey", "gray", "orange", "purple", "pink", "brown",
           "beige", "ivory", "silver", "copper", "gold", "golden", "bronze", "striped"}   # + Grefenstette 2005's list (p.85)
WORD = re.compile(r"^[A-Za-z]+$")
Y0, Y1 = 1920, 2006

def shard_names(n, base=BASE):
    """official shard file names for order n: from the export list page, else the pilot-confirmed count."""
    try:
        html = urllib.request.urlopen(base + f"eng-{n}-ngrams_exports.html", timeout=60).read().decode("utf-8", "replace")
        names = sorted(set(re.findall(rf"\b({n}-\d{{5}}-of-\d{{5}})\.gz", html)))
        if names: return names
    except Exception:
        pass
    if n in KNOWN: return [f"{n}-{i:05d}-of-{KNOWN[n]:05d}" for i in range(KNOWN[n])]
    raise SystemExit(f"could not list the {n}-gram shards from {base} — check the export page")

class HashReader(io.RawIOBase):
    """wraps a response; hashes the compressed bytes as they pass."""
    def __init__(self, raw): self.raw, self.h, self.n = raw, hashlib.sha256(), 0
    def readable(self): return True
    def readinto(self, b):
        data = self.raw.read(len(b))
        if not data: return 0
        self.h.update(data); self.n += len(data); b[:len(data)] = data; return len(data)

def years(fields):
    """per-year counts within 1920–2006 from 'year,match_count,volume_count' fields."""
    for f in fields:
        y, m, _ = f.split(",")
        y = int(y)
        if Y0 <= y <= Y1: yield y, int(m)

def work(job):
    n, name, outdir, base, wc_words_file = job
    out = Path(outdir) / "parts"; part = out / f"{name}.tsv"; done = out / f"{name}.done"
    if done.exists(): return name, "skip"
    wc_words = set(Path(wc_words_file).read_text().split()) if (n == 1 and wc_words_file) else set()
    acc = defaultdict(int)
    for attempt in range(6):
        try:
            hr = HashReader(urllib.request.urlopen(base + name + ".gz", timeout=300))
            text = io.TextIOWrapper(gzip.GzipFile(fileobj=io.BufferedReader(hr, 1 << 20)), encoding="utf-8", errors="replace")
            acc.clear(); lines = 0
            for line in text:
                lines += 1
                ng, *fields = line.rstrip("\n").split("\t")
                toks = ng.split(" ")
                if len(toks) != n or not all(WORD.match(t) for t in (toks[0], toks[-1])): continue
                if n == 1:
                    w = toks[0].lower()
                    yc = list(years(fields))
                    if not yc: continue
                    acc[("U", w)] += sum(m for _, m in yc)
                    if w in wc_words or toks[0].lower() in COLOURS:
                        for y, m in yc: acc[("UY", w, str(y))] += m
                    continue
                if n == 2 and not WORD.match(toks[1]): continue
                a, b = toks[0].lower(), toks[-1].lower()
                yc = list(years(fields))
                if not yc: continue
                tot = sum(m for _, m in yc)
                if n == 2 and a in ("many", "much"): acc[("Q", a, b)] += tot
                # a pair counts for the word at either end whenever the other end is a colour (both, if both are colours:
                # "red green" is red→green for the word "red" and green←red for the word "green")
                if b in COLOURS:
                    acc[("P", a, b, "wc", str(n - 1))] += tot
                    if n == 2:
                        for y, m in yc: acc[("WY", a, b, str(y))] += m
                if a in COLOURS:
                    acc[("P", b, a, "cw", str(n - 1))] += tot
            break
        except Exception as e:
            if attempt == 5: raise
            time.sleep(30 * (attempt + 1))
    tmp = part.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        for k, v in acc.items(): fh.write("\t".join(k) + f"\t{v}\n")
        fh.flush(); os.fsync(fh.fileno())
    tmp.replace(part)
    done.write_text(json.dumps(dict(shard=name, url=base + name + ".gz", sha256=hr.h.hexdigest(), bytes=hr.n, lines=lines,
                                    rows=len(acc), finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))))
    return name, "ok"

def wc_word_set(outdir):
    """words that have a "<word> <colour>" pair in the finished 2-gram parts (needed before the 1-gram pass)."""
    s = set()
    for p in sorted((Path(outdir) / "parts").glob("2-*.tsv")):
        for line in open(p):
            k = line.split("\t")
            if k[0] == "WY": s.add(k[1])
    f = Path(outdir) / "wc_words.txt"; f.write_text("\n".join(sorted(s)) + "\n"); return f

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("outdir"); ap.add_argument("--pass", dest="passes", type=int, action="append", default=[])
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--min-free-gb", type=float, default=15)
    ap.add_argument("--plan", action="store_true"); ap.add_argument("--base", default=BASE)
    a = ap.parse_args(); out = Path(a.outdir); (out / "parts").mkdir(parents=True, exist_ok=True)
    lock = out / "pass.lock"
    if a.plan:
        for n in (1, 2, 3, 4, 5): print(n, len(shard_names(n, a.base)), "shards")
        sys.exit()
    if lock.exists(): sys.exit(f"{lock} exists — another pass is running (delete it only if none is)")
    lock.write_text(str(os.getpid()))
    try:
        meta = out / "pass_meta.json"
        if not meta.exists(): meta.write_text(json.dumps(dict(version=VERSION, base=a.base, years=[Y0, Y1], created=time.strftime("%Y-%m-%dT%H:%M:%S%z"))))
        for n in a.passes:
            if n == 1 and not list((out / "parts").glob("2-*.done")): sys.exit("run --pass 2 before --pass 1 (the per-year 1-gram set comes from it)")
            wcf = str(wc_word_set(out)) if n == 1 else None
            names = shard_names(n, a.base)
            todo = [(n, nm, str(out), a.base, wcf) for nm in names if not (out / "parts" / f"{nm}.done").exists()]
            print(f"pass {n}: {len(names)} shards, {len(todo)} to do", flush=True); t0 = time.time()
            with get_context("fork").Pool(a.workers) as pool:
                for k, (nm, st) in enumerate(pool.imap_unordered(work, todo), 1):
                    free = shutil.disk_usage(out).free / 1e9
                    print(f"[{n}] {k}/{len(todo)} {nm} {st} {(time.time() - t0) / 60:.0f} min, free {free:.0f} GB", flush=True)
                    if free < a.min_free_gb: pool.terminate(); sys.exit(f"stopping: only {free:.0f} GB free")
        if not (out / "totalcounts-1.txt").exists():
            urllib.request.urlretrieve(a.base + "totalcounts-1", out / "totalcounts-1.txt")
    finally:
        lock.unlink(missing_ok=True)
