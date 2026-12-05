"""Runs the pipeline's own language-model methods (association mode: Zhang, Mukherjee) for a given list of words, on a
computer with a GPU. The pipeline code is imported unchanged; only its item list is the words asked for.

Zhang's prompt holds 85 items, and a dictionary word was answered among 84 other dictionary words. A new word is
therefore placed in a full prompt as well: the list is filled up to a multiple of 85 with dictionary words (members of
the dictionary run's first prompt); the loop's fixed permutation then gives every item its place in the prompt, the
same place in every repeat. Mukherjee asks one word at a time, so only the new words are asked.

Zhang's loop asks one repeat per generate call. In the dictionary run a repeat is hundreds of prompts; for a handful of
words it is one prompt, and 300 calls of one prompt take hours. The loop is therefore run twice, unchanged: once with
an engine that only writes down what the loop asks (into a scratch folder), and once with an engine that answers from
what the model generated for those written-down requests, many at a time. Prompts, seeds, settings and the files
written are the loop's own.

One process per model family (the model is loaded once for both methods). The answers become 11-colour tables through
the pipeline's to_q functions; `collect` prints JSON: {family: {study: {word: [11 numbers] | null}} | {"error": text}}.

    python _pipeline_llm.py run     <pipeline work folder> <out folder> <family,family,...> <word> [<word> ...]
    python _pipeline_llm.py prepare <pipeline work folder> <out folder> <word> [<word> ...]       (item lists only)
    python _pipeline_llm.py family  <pipeline work folder> <out folder> <family>                  (one family's answers)
    python _pipeline_llm.py collect <pipeline work folder> <out folder> <family,family,...> <word> [<word> ...]
`run` handles one family at a time: it checks the free disk space and the GPU, downloads the model at its pinned version
if it is not in the Hugging Face cache, asks, and then removes the model again — only a model it downloaded itself
(its cache folder carries a marker file, so a model left by a run that was stopped is removed by the run that finishes
the family; a file another cached model also links to is kept; WORDCOLOR_LLM_KEEP_MODELS=1 keeps the models). What stops a family is written to <out>/<family>.log and reported by collect.
Word senses (WORDCOLOR_LLM_SENSES = a JSON file [{"word": …, "context": … or null}, …]): every candidate sense of
each word is asked with the same two methods, and for the entries with a context each family scores the candidates
(the pipeline's sense_select.score); collect combines the families' scores into the choice (sense_select.combine).
A family whose answers are complete in the out folder is not asked again, and its model is not loaded. Answers already
in the out folder are used only if they were asked with the same item lists (checked before the model is loaded).
Environment: WORDCOLOR_LLM_ENGINE (default: the pipeline's default, vLLM), WORDCOLOR_LLM_K (default 300, the
dictionary's number of repeats), WORDCOLOR_LLM_TOGETHER (prompts per generate call, default 100), CUDA_VISIBLE_DEVICES."""
import argparse, contextlib, gzip, json, os, shutil, signal, subprocess, sys, tempfile
from pathlib import Path

def _pipeline(work):
    os.environ.setdefault("WC_MIN_FREE_GB", "3")       # the pipeline's free-disk rule is 10 GB, set for runs that write many GB; these runs write a few MB beside a 16 GB model
    llm = Path(work) / "llm"; os.chdir(llm); sys.path.insert(0, str(llm))
    if os.environ.get("WORDCOLOR_WN"):                 # the module's own WordNet folder, when it has one
        try:
            import wn; wn.config.data_directory = Path(os.environ["WORDCOLOR_WN"]).expanduser()
        except ImportError: pass
    import common as C
    return llm, C

TASKS = [("zhang", "mukherjee", ""), ("zhang_senses", "mukherjee_senses", "_senses")]      # (Zhang folder, Mukherjee folder, item-file suffix): words, word senses

def _senses_asked():
    """[{"word": …, "context": … or null}] from the JSON file named by WORDCOLOR_LLM_SENSES (none when it is not set)"""
    f = os.environ.get("WORDCOLOR_LLM_SENSES"); return json.loads(Path(f).read_text()) if f else []

def _items(out, name):
    import pandas as pd
    f = out / name; return pd.read_csv(f, keep_default_na=False, dtype=str) if f.is_file() else pd.DataFrame({"id": [], "text": []})

def prepare(work, out, words):
    """Item lists. Words: Zhang's list filled to full prompts with dictionary words; Mukherjee's = the words.
    Senses (WORDCOLOR_LLM_SENSES): every candidate sense of the words named, as the pipeline's sense items
    ("word|synset" asked as "word (definition)"); Zhang's list filled to full prompts with sense items of the dictionary
    run's first sense prompt; and, for the entries with a context, the rows the sense scoring reads."""
    import pandas as pd
    llm, C = _pipeline(work); import zhang as Z
    out.mkdir(parents=True, exist_ok=True)
    def fill(ids, texts, pool_ids, pool_texts):
        first = [i for i in Z.batches(pool_ids, 0)[0]]; have = set(ids); add = [i for i in first if pool_ids[i] not in have][:(-len(ids)) % Z.BATCH]
        return pd.DataFrame({"id": ids + [pool_ids[i] for i in add], "text": texts + [pool_texts[i] for i in add]})
    lex = C.lexicon()
    (fill(words, words, lex, lex) if words else pd.DataFrame({"id": [], "text": []})).to_csv(out / "items_zhang.csv", index=False)
    pd.DataFrame({"id": words, "text": words}).to_csv(out / "items_mukherjee.csv", index=False)
    asked = _senses_asked(); empty = pd.DataFrame({"id": [], "text": []})
    if not asked:
        for n in ("items_zhang_senses.csv", "items_mukherjee_senses.csv"): empty.to_csv(out / n, index=False)
        pd.DataFrame(columns=["word", "clue", "n_candidates"]).to_csv(out / "items_sense.csv", index=False); return
    import sense_select as SS
    ws = list(dict.fromkeys(a["word"] for a in asked)); ids, texts = [], []
    for w in ws:
        for syn in SS.candidates(w): ids.append(f"{w}|{syn.id}"); texts.append(f"{w} ({syn.definition()})")
    pool = pd.read_csv(llm / "sense_all_items.csv", keep_default_na=False, dtype=str)
    (fill(ids, texts, pool["id"].tolist(), pool["text"].tolist()) if ids else empty).to_csv(out / "items_zhang_senses.csv", index=False)
    pd.DataFrame({"id": ids, "text": texts}).to_csv(out / "items_mukherjee_senses.csv", index=False)
    rows = [dict(word=a["word"], clue=a["context"], n_candidates=len(SS.candidates(a["word"]))) for a in asked if a.get("context")]
    pd.DataFrame(rows, columns=["word", "clue", "n_candidates"]).drop_duplicates(["word", "clue"]).to_csv(out / "items_sense.csv", index=False)

class Writing:
    """first pass: the loop's requests are written down in order; nothing is generated"""
    def __init__(self, real): self.real, self.asked = real, []
    def __getattr__(self, name): return getattr(self.real, name)
    def generate(self, prompts, temperature, top_p, max_tokens, seeds):
        self.asked += [(p, int(s), temperature, top_p, max_tokens) for p, s in zip(prompts, seeds)]
        return [""] * len(prompts), [0] * len(prompts), ["stop"] * len(prompts)

class Answering:
    """second pass: a request the loop makes is answered from what the model generated; on the first request not yet
    generated, the written-down requests from that one on are generated, `together` at a time"""
    def __init__(self, real, asked, together): self.real, self.asked, self.n, self.have = real, asked, together, {}
    def __getattr__(self, name): return getattr(self.real, name)
    def generate(self, prompts, temperature, top_p, max_tokens, seeds):
        keys = [(p, int(s), temperature, top_p, max_tokens) for p, s in zip(prompts, seeds)]
        for k in keys:
            if k in self.have: continue
            i = self.asked.index(k); todo = [a for a in self.asked[i:] if a not in self.have][:self.n]      # a request the first pass did not see stops here
            same = [a for a in todo if a[2:] == k[2:]]
            txt, ntok, fin = self.real.generate([a[0] for a in same], temperature, top_p, max_tokens, [a[1] for a in same])
            self.have.update(zip(same, zip(txt, ntok, fin)))
        r = [self.have[k] for k in keys]; return [x[0] for x in r], [x[1] for x in r], [x[2] for x in r]

def check_existing(C, Z, out, fam, k):
    """answers already in the folder must have been asked with the item lists of this run (the frozen run configuration
    holds only the list's path and length)"""
    import pandas as pd
    for zname, mname, suf in TASKS:
        ids = _items(out, f"items_zhang{suf}.csv")["id"].tolist(); want = [[ids[i] for i in g] for g in Z.batches(ids, 0)] if ids else []
        for r in range(k):
            f = out / fam / zname / f"rep_{r:03d}.parquet"
            if not C.done(f): continue
            with gzip.open(out / fam / zname / f"rep_{r:03d}.raw.jsonl.gz", "rt") as g: got = [json.loads(l)["items"] for l in g]
            if got != want: raise SystemExit(f"STOP: {f.parent} holds answers asked with other items (repeat {r}) — move that folder away and start again")
        cf = out / fam / zname / "config.json"                                        # the loop itself compares it only after the model is loaded
        if cf.is_file():
            old = json.loads(cf.read_text()); now = dict(items=str(out / f"items_zhang{suf}.csv"), n_items=len(ids), k=k)
            diff = {a: (old.get(a), b) for a, b in now.items() if old.get(a) != b}
            if diff: raise SystemExit(f"STOP: {cf} was written by a run with other settings {diff} — move that folder away and start again")
        mi = _items(out, f"items_mukherjee{suf}.csv")["id"].tolist()
        for f in sorted((out / fam / mname).glob("part_*.parquet")):
            if C.done(f) and pd.read_parquet(f)["item"].tolist() != mi[int(f.stem[5:]) * 2000:][:2000]:
                raise SystemExit(f"STOP: {f.parent} holds answers asked with other items — move that folder away and start again")

def _scored(out, fam):
    """the sense scoring of this family is there for exactly the rows asked"""
    import pandas as pd
    want = pd.read_csv(out / "items_sense.csv", keep_default_na=False, dtype=str); f = out / fam / "sense" / "sense_probs.csv"
    if not len(want): return True
    if not f.is_file(): return False
    got = pd.read_csv(f, keep_default_na=False, dtype=str); return got[["word", "clue"]].values.tolist() == want[["word", "clue"]].values.tolist()

def complete(C, M, out, fam, k):
    for zname, mname, suf in TASKS:
        n = len(_items(out, f"items_mukherjee{suf}.csv"))
        if not n: continue
        if not all(C.done(out / fam / zname / f"rep_{r:03d}.parquet") for r in range(k)): return False
        if not all(C.done(out / fam / mname / f"part_{p:04d}.parquet") for p in range(-(-n // M.PART))): return False
    return _scored(out, fam)

def zhang_batched(C, Z, real, items, zdir, k, together, base, label):
    """the pipeline's Zhang loop, unchanged, in two passes (see the top of this file)"""
    import pandas as pd
    ask = dict(items=str(items), k=k, **base); zdir.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="first_pass_", dir=zdir.parent))             # on the disk the answers go to
    try:
        left = [r for r in range(k) if not C.done(zdir / f"rep_{r:03d}.parquet")]
        for r in set(range(k)) - set(left): shutil.copy(str(zdir / f"rep_{r:03d}.parquet") + ".done", scratch)   # finished repeats are skipped in the first pass too
        W = Writing(real); C.engine = lambda *a: W
        with open(os.devnull, "w") as null, contextlib.redirect_stdout(null): Z.run(argparse.Namespace(out=str(scratch), **ask))   # its per-repeat lines say "0 valid answers"
    finally: shutil.rmtree(scratch, ignore_errors=True)
    assert len(W.asked) == len(left) * (len(pd.read_csv(items)) // Z.BATCH), "the first pass did not see every unfinished repeat"
    print(f"{label}: {len(left)} repeats to ask, {len(W.asked)} prompts, {together} per generate call (the seconds printed per repeat are those of its whole call)", flush=True)
    A = Answering(real, W.asked, together); C.engine = lambda *a: A; Z.run(argparse.Namespace(out=str(zdir), **ask)); C.engine = lambda *a: real

def family(work, out, fam):
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))                           # a plain kill ends Python normally, so the engine's own process is shut down too
    llm, C = _pipeline(work); import zhang as Z, mukherjee as M
    repo = C.FAMILIES[fam]["instruct"]; rev = json.loads(C.PINS.read_text())[repo]
    kind = os.environ.get("WORDCOLOR_LLM_ENGINE") or C.default_engine()               # as the methods' own command lines do
    k = int(os.environ.get("WORDCOLOR_LLM_K", 300)); together = max(1, int(os.environ.get("WORDCOLOR_LLM_TOGETHER", 100))); assert M.PART == 2000
    check_existing(C, Z, out, fam, k)
    if complete(C, M, out, fam, k): print(f"{fam}: answers already complete", flush=True); return
    for zname, mname, suf in TASKS:
        for d in (out / fam / zname, out / fam / mname):
            if d.is_dir(): C.clean_claims(d)                                         # units claimed by a run that was stopped
    real = C.engine(kind, repo, rev); C.engine = lambda *a: real                      # one model load for everything this family is asked
    base = dict(model=repo, revision=rev, engine=kind, format_check=0)
    if not _scored(out, fam):
        import sense_select as SS
        SS.score(argparse.Namespace(out=str(out / fam / "sense"), items=str(out / "items_sense.csv"), limit=None, **base))
        print(f"{fam}: senses scored for {len(_items(out, 'items_sense.csv'))} word–context rows", flush=True)
    for zname, mname, suf in TASKS:
        if not len(_items(out, f"items_mukherjee{suf}.csv")): continue
        zhang_batched(C, Z, real, out / f"items_zhang{suf}.csv", out / fam / zname, k, together, base, f"{fam} {zname}")
        M.run(argparse.Namespace(out=str(out / fam / mname), items=str(out / f"items_mukherjee{suf}.csv"), **base))
    if not complete(C, M, out, fam, k): raise SystemExit(f"STOP: {fam}: not every repeat / part was finished")
    print(f"{fam}: complete", flush=True)

def collect(work, out, fams, words):
    """→ result.json: per family the 11-colour tables of the words ("zhang", "mukherjee") and of the sense items
    ("zhang_senses", "mukherjee_senses", keyed "word|synset"); under "_senses" the candidates of each word asked and, for
    the rows with a context, the choice (the pipeline's sense_select.combine over the families)."""
    llm, C = _pipeline(work); import numpy as np, pandas as pd, to_q as T, mukherjee as M; res = {}; k = int(os.environ.get("WORDCOLOR_LLM_K", 300))
    sids = _items(out, "items_mukherjee_senses.csv")["id"].tolist(); table = lambda q, keys: {w: (None if w not in q.index or not np.isfinite(q.loc[w]).all() else [float(x) for x in q.loc[w]]) for w in keys}
    for fam in fams:
        try:
            if not complete(C, M, out, fam, k): raise RuntimeError(f"the answers of {fam} are not complete ({k} repeats and every part are needed)" + _why(out, fam))
            res[fam] = {}
            for (zname, mname, suf), keys in zip(TASKS, (words, sids)):
                if not keys: continue
                for name, f in ((zname, T.zhang_q), (mname, T.mukherjee_q)): res[fam][name] = table(f(out / fam / name)[0].set_index("word")[C.C11], keys)
        except BaseException as e: res[fam] = {"error": f"{type(e).__name__}: {e}"}
    if sids:
        S = {"candidates": {}, "choices": []}; its = _items(out, "items_mukherjee_senses.csv")
        for i, t in zip(its["id"], its["text"]): w, syn = i.split("|"); S["candidates"].setdefault(w, []).append(dict(synset=syn, text=t))
        try:
            if len(pd.read_csv(out / "items_sense.csv")) and not any("error" in res[f] for f in fams):
                import sense_select as SS
                with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
                    SS.combine(argparse.Namespace(runs=[str(out / f / "sense") for f in fams], out=str(out / "sense_choice"), all_items=str(out / "items_mukherjee_senses.csv")))
                ch = pd.read_csv(out / "sense_choice" / "sense_choices.csv", keep_default_na=False, dtype=str)
                S["choices"] = [dict(word=r["word"], context=r["clue"], chosen=r["chosen"], **{c: r.get(c, "") for c in ("note", "chosen_number", "mean_prob", "per_model", "models_agree", "image_query", "definition")}) for r in ch.to_dict("records")]
        except BaseException as e: S["error"] = f"{type(e).__name__}: {e}"
        S["probs"] = {}
        for f in fams:
            g = out / f / "sense" / "sense_probs.csv"
            if g.is_file(): S["probs"][f] = pd.read_csv(g, keep_default_na=False, dtype=str).to_dict("records")
        res["_senses"] = S
    (out / "result.json").write_text(json.dumps(res)); sys.stdout.write("\n@@RESULT@@" + json.dumps(res))

# ---------- models: disk, GPU, download, removal ----------
PATTERNS = ["*.json", "*.safetensors", "tokenizer*", "*.model", "*.tiktoken", "*.txt"]; SKIP = ["original/*"]; MARGIN_GB = 3
def _cache():
    from huggingface_hub import constants
    return Path(constants.HF_HUB_CACHE)
def model_dir(repo): return _cache() / ("models--" + repo.replace("/", "--"))
def have_model(repo, rev):
    s = model_dir(repo) / "snapshots" / rev; idx = s / "model.safetensors.index.json"
    if not (s / "config.json").exists(): return False
    need = set(json.loads(idx.read_text())["weight_map"].values()) if idx.exists() else {"model.safetensors"}
    return all((s / f).exists() for f in need)
def need_gb(repo, rev):
    """size of the files that would be downloaded (the weights are nearly all of it)"""
    from fnmatch import fnmatch
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    return sum(x.size or 0 for x in info.siblings if any(fnmatch(x.rfilename, p) for p in PATTERNS) and not x.rfilename.startswith("original/")) / 2**30
def gpu_used_mib():
    """memory in use on the GPU the models will run on (None when nvidia-smi gives no reading)"""
    dev = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    try: return int(subprocess.run(["nvidia-smi", "-i", dev, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout.split()[0])
    except Exception: return None
MARK = ".downloaded_by_wordcolor"
def ours(repo): return (model_dir(repo) / MARK).is_file()
def on_disk_gb(repo):
    """what this model already has in the cache (a download that was stopped continues from there)"""
    d = model_dir(repo); seen = set()
    for l in (d.rglob("*") if d.is_dir() else []):
        try: t = l.resolve()
        except OSError: continue
        if t.is_file(): seen.add(t)
    return sum(t.stat().st_size for t in seen) / 2**30
def fetch(repo, rev):
    from huggingface_hub import snapshot_download
    d = model_dir(repo)
    if not any(f.exists() for f in d.glob("snapshots/*/*.safetensors")):             # only a model whose weights were not here before (a link whose file is gone is not a weight)
        d.mkdir(parents=True, exist_ok=True); (d / MARK).write_text("this model was downloaded by wordcolor and is removed after use\n")
    snapshot_download(repo, revision=rev, allow_patterns=PATTERNS, ignore_patterns=SKIP)
def drop(repo):
    """remove one model from the cache: first the files its snapshot links point to in the cache's shared blobs folder
    (where newer versions of the downloader keep large files), then the model's own folder"""
    d = model_dir(repo); store = (_cache() / "blobs").resolve(); n = 0; others = set()
    for o in _cache().glob("models--*"):                                              # a file another cached model links to stays
        if o != d: others |= {l.resolve() for l in (o / "snapshots").rglob("*") if l.is_symlink()}
    for l in ((d / "snapshots").rglob("*") if (d / "snapshots").is_dir() else []):
        if l.is_symlink():
            t = l.resolve()
            if store in t.parents and t.is_file() and t not in others:
                n += t.stat().st_size
                for f in t.parent.glob(t.name + "*"): f.unlink()
    n += sum(f.stat().st_size for f in d.rglob("*") if f.is_file() and not f.is_symlink()) if d.is_dir() else 0
    shutil.rmtree(d, ignore_errors=True); return n / 2**30

def _net(repo, e, what):
    if "gated" in type(e).__name__.lower() or "401" in str(e) or "403" in str(e):
        return f"{repo} needs a Hugging Face account that has accepted its licence: open https://huggingface.co/{repo}, accept, then log in on this computer (hf auth login)"
    return f"{repo} could not be {what} ({type(e).__name__}: {str(e)[:200]})"

def ready(C, repo, rev):
    """None when the family can be asked now, else the reason in a sentence. Downloads the model when it is missing."""
    import time
    if not have_model(repo, rev):
        try: need = need_gb(repo, rev)
        except Exception as e: return _net(repo, e, "reached on Hugging Face")
        _cache().mkdir(parents=True, exist_ok=True); free = shutil.disk_usage(_cache()).free / 2**30; need = max(need - on_disk_gb(repo), 0)
        if free < need + MARGIN_GB: return f"{repo} needs {need:.0f} GB and {free:.0f} GB are free under {_cache()} (models are downloaded one at a time and removed after use)"
        print(f"downloading {repo}@{rev[:8]} ({need:.0f} GB, {free:.0f} GB free)", flush=True)
        try: fetch(repo, rev)
        except Exception as e: return _net(repo, e, "downloaded")
        if not have_model(repo, rev): return f"{repo} was downloaded but its files are not complete under {model_dir(repo)}"
    for _ in range(13):                                                              # a model that has just ended may need some seconds to give the card back
        u = gpu_used_mib()
        if u is None or u < 4000: return None
        time.sleep(5)
    return f"the GPU already has {u} MiB in use (another program, or a model process left by a run that was stopped: look for VLLM::EngineCore)"

def _why(out, fam):
    f = out / f"{fam}.log"; lines = [l for l in f.read_text(errors="replace").splitlines() if l.strip()] if f.is_file() else []
    return f" — last line of {f.name}: {lines[-1][:300]}" if lines else ""

def run(work, out, fams, words):
    import fcntl
    out.mkdir(parents=True, exist_ok=True); lock = open(out / ".running", "w")       # one run per out folder; the lock ends with the process
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: raise SystemExit(f"another run is already working in {out}: wait for it to finish, or stop it first")
    prepare(work, out, words); llm, C = _pipeline(work); import mukherjee as M
    k = int(os.environ.get("WORDCOLOR_LLM_K", 300)); mock = os.environ.get("WORDCOLOR_LLM_ENGINE") == "mock"
    for fam in fams:
        repo = C.FAMILIES[fam]["instruct"]; rev = json.loads(C.PINS.read_text())[repo]; log = out / f"{fam}.log"
        if complete(C, M, out, fam, k):
            if not mock and ours(repo) and not os.environ.get("WORDCOLOR_LLM_KEEP_MODELS"): print(f"{repo}: {drop(repo):.0f} GB removed from the cache (left by an earlier run)", flush=True)
            continue
        why = None if mock else ready(C, repo, rev)
        if why: log.write_text(why + "\n")
        else:
            with open(log, "w") as f:
                p = subprocess.Popen([sys.executable, __file__, "family", str(work), str(out), fam], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
                try: p.wait()
                except BaseException:                                                # interrupted: end Python and the model's own process together
                    for sig in (signal.SIGTERM, signal.SIGKILL):
                        try: os.killpg(p.pid, sig); p.wait(timeout=20); break
                        except Exception: pass
                    raise
        done = why is None and complete(C, M, out, fam, k)
        print(f"{fam}: " + ("complete" if done else "NOT complete — " + (why or f"see {log}")), flush=True)
        if done and not mock and ours(repo) and not os.environ.get("WORDCOLOR_LLM_KEEP_MODELS"): print(f"{repo}: {drop(repo):.0f} GB removed from the cache", flush=True)   # a model whose family did not finish stays for the next try
    subprocess.run([sys.executable, __file__, "collect", str(work), str(out), ",".join(fams), *words], check=True)

if __name__ == "__main__":
    cmd, work, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
    if cmd == "family": family(work, out, sys.argv[4])
    elif cmd == "prepare": prepare(work, out, sys.argv[4:])
    elif cmd == "collect": collect(work, out, sys.argv[4].split(","), sys.argv[5:])
    else: run(work, out, sys.argv[4].split(","), sys.argv[5:])
