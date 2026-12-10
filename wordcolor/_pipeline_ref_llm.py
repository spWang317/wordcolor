"""Referent mode on a GPU, for words outside the dictionary — the two steps that load language models:

  gate   the three models of the gate estimator answer its two rating questions for each word (visual strength 0–5 as
         the expected digit; P(yes) to the physical-entity question): the pipeline's norms/estimate/llm_norms.py, run
         unchanged, with its word list replaced. Models: Qwen2.5-7B-Instruct, OLMo-2-1124-7B-Instruct,
         Qwen2.5-14B-Instruct, at the versions the dictionary's estimator answers came from (design/spec/frozen.json,
         estimator_llm_server_snapshots; OLMo's is the colour methods' pinned version, the hub's only version at that run).
  paik   Paik et al. (2021): the pipeline's llm/paik.py, unchanged, with the three base models at their pinned
         versions; <out>/countability.tsv (the pipeline's countability rule for these words) must be there.

Models are handled as in _pipeline_llm.py: one at a time, disk and GPU checked first, downloaded when missing, removed
after use when this module downloaded them. A model whose answers are complete in <out> is not loaded again. A model
whose step did not finish stays for the next try, unless WORDCOLOR_LLM_DROP_FAILED=1 (then it is removed too, so that
the steps after it still have the disk).

    python _pipeline_ref_llm.py gate <pipeline work folder> <out folder> <word> [<word> ...]
    python _pipeline_ref_llm.py paik <pipeline work folder> <out folder> <family,family,...> <word> [<word> ...]
    python _pipeline_ref_llm.py gencolor <pipeline work folder> <out folder> <word> [<word> ...]     (GenColor: SD3 Medium, Grounding DINO, SAM at the pinned versions)
    python _pipeline_ref_llm.py gencolor_q <pipeline work folder> <gencolor folder> <word> [...]     (no GPU: the files → 11 shares)
Prints JSON after @@RESULT@@: gate → {"answers": {model: {word: {vis_expected, phys_p_yes}}}, "errors": {model: text}};
paik → {family: {"paik": {word: [11 numbers] | null}} | {"error": text}}."""
import argparse, fcntl, json, os, signal, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _pipeline_llm as L

GATE = ["Qwen/Qwen2.5-7B-Instruct", "allenai/OLMo-2-1124-7B-Instruct", "Qwen/Qwen2.5-14B-Instruct"]
MOCK = lambda: os.environ.get("WORDCOLOR_LLM_ENGINE") == "mock"
KEEP = lambda: bool(os.environ.get("WORDCOLOR_LLM_KEEP_MODELS"))

def _lock(out):
    out.mkdir(parents=True, exist_ok=True); f = open(out / ".running", "w")
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: raise SystemExit(f"another run is already working in {out}: wait for it to finish, or stop it first")
    return f

def with_model(C, repo, rev, log, cmd, cwd, done):
    """run cmd with the model on this computer → None when its output is complete, else the reason"""
    if done():
        if not MOCK() and L.ours(repo) and not KEEP(): print(f"{repo}: {L.drop(repo):.0f} GB removed from the cache (left by an earlier run)", flush=True)
        return None
    why = None if MOCK() else L.ready(C, repo, rev)
    if why:
        log.write_text(why + "\n")
        if os.environ.get("WORDCOLOR_LLM_DROP_FAILED") and L.ours(repo) and not KEEP(): print(f"{repo}: {L.drop(repo):.0f} GB removed from the cache (its download or check did not finish)", flush=True)
        return why
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try: p.wait()
        except BaseException:                                                        # interrupted: end the step and the model's own process together
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try: os.killpg(p.pid, sig); p.wait(timeout=20); break
                except Exception: pass
            raise
    ok = done(); print(f"{repo}: " + ("complete" if ok else f"NOT complete — see {log}"), flush=True)
    if (ok or os.environ.get("WORDCOLOR_LLM_DROP_FAILED")) and not MOCK() and L.ours(repo) and not KEEP(): print(f"{repo}: {L.drop(repo):.0f} GB removed from the cache", flush=True)
    if ok: return None
    lines = [l for l in log.read_text(errors="replace").splitlines() if l.strip()]
    return f"the step with {repo} did not finish" + (f" — last line of {log.name}: {lines[-1][:300]}" if lines else "")

def _table(csv):
    import pandas as pd
    return pd.read_csv(csv, keep_default_na=False, na_values=[""], dtype={"word": str}).drop_duplicates("word").set_index("word") if Path(csv).is_file() else None

def gate(work, out, words):
    lock = _lock(out); llm, C = L._pipeline(work); import pandas as pd
    est = Path(work) / "norms" / "estimate"; inp = out / "gate_inp"; inp.mkdir(exist_ok=True)
    pd.DataFrame({"word": words, "noun": True}).to_csv(inp / "heldout_words.csv", index=False)            # noun = True: both questions are asked for every word
    (inp / "fewshot.json").write_text((est / "llm_input_all" / "fewshot.json").read_text())
    pins = json.loads(C.PINS.read_text()); res = dict(answers={}, errors={})
    fz = json.loads((Path(work) / "design" / "spec" / "frozen.json").read_text()).get("estimator_llm_server_snapshots", {})
    pins = {**pins, **{r: v for r, v in fz.items() if len(v) == 40 and all(c in "0123456789abcdef" for c in v)}}           # a recorded version; a note in its place is not one
    lack = [r for r in GATE if r not in pins]
    if lack and not MOCK(): raise SystemExit(f"no recorded version for {lack} (design/spec/frozen.json, llm/pins.json)")
    (out / "gate_pins.json").write_text(json.dumps({r: pins.get(r) for r in GATE}, indent=1))
    for repo in GATE:
        tag = repo.split("/")[-1]; csv = out / f"gate_{tag}.csv"
        def done():
            t = _table(csv); return t is not None and all(w in t.index for w in words) and t.loc[words, ["vis_expected", "phys_p_yes"]].notna().all().all()
        try:
            rev = pins.get(repo) or "mock"
            if MOCK() and not done():                                                # flow test without a model: fixed answers
                pd.DataFrame(dict(word=words, vis_expected=[2.0 + (len(w) % 3) for w in words], vis_argmax=2, phys_p_yes=[0.9 if len(w) % 2 else 0.1 for w in words], model=repo)).to_csv(csv, index=False)
            snap = L.model_dir(repo) / "snapshots" / rev
            why = with_model(C, repo, rev, out / f"gate_{tag}.log", [sys.executable, "llm_norms.py", "--model", str(snap), "--inp", str(inp), "--out", str(csv), "--batch", "32"], str(est), done)
        except BaseException as e:
            if isinstance(e, (KeyboardInterrupt, SystemExit)): raise
            why = L._net(repo, e, "reached on Hugging Face")
        if why: res["errors"][tag] = why
        else: t = _table(csv); res["answers"][tag] = {w: dict(vis_expected=float(t.at[w, "vis_expected"]), phys_p_yes=float(t.at[w, "phys_p_yes"])) for w in words}
    (out / "gate_result.json").write_text(json.dumps(res)); sys.stdout.write("\n@@RESULT@@" + json.dumps(res))

def paikfam(work, out, fam):
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))                           # a plain kill ends Python normally, so the engine's own process is shut down too
    llm, C = L._pipeline(work); import paik as P
    repo = C.FAMILIES[fam]["base"]; rev = json.loads(C.PINS.read_text())[repo]
    P.run(argparse.Namespace(model=repo, revision=rev, out=str(out / fam / "paik"), words=str(out / "paik_words.txt"), countability=str(out / "countability.tsv"),
                             engine=os.environ.get("WORDCOLOR_LLM_ENGINE") or C.default_engine()))

def paik(work, out, fams, words):
    lock = _lock(out); llm, C = L._pipeline(work); import numpy as np, to_q as T
    if not (out / "countability.tsv").is_file(): raise SystemExit(f"{out / 'countability.tsv'} is missing")
    C.write_atomic(out / "paik_words.txt", "\n".join(words) + "\n"); res = {}
    for fam in fams:
        repo = C.FAMILIES[fam]["base"]; f = out / fam / "paik" / "paik.parquet"
        try:
            import pandas as pd
            same = lambda: C.done(f) and set(pd.read_parquet(f)["item"]) == set(words)                    # answers of another word list are not this request's
            if C.done(f) and not same(): import shutil; shutil.rmtree(out / fam / "paik")
            why = with_model(C, repo, json.loads(C.PINS.read_text())[repo], out / f"paik_{fam}.log", [sys.executable, __file__, "paikfam", str(work), str(out), fam], None, same)
            if why: raise RuntimeError(why)
            q = T.paik_q(out / fam / "paik").set_index("word")[C.C11]
            res[fam] = {"paik": {w: (None if w not in q.index or not np.isfinite(q.loc[w]).all() else [float(x) for x in q.loc[w]]) for w in words}}
        except BaseException as e:
            if isinstance(e, (KeyboardInterrupt, SystemExit)): raise
            res[fam] = {"error": f"{type(e).__name__}: {e}"}
    (out / "paik_result.json").write_text(json.dumps(res)); sys.stdout.write("\n@@RESULT@@" + json.dumps(res))

# ---------- GenColor (image generation; the pipeline's image/gencolor.py, unchanged) ----------
GC_MODELS = ["stabilityai/stable-diffusion-3-medium-diffusers", "IDEA-Research/grounding-dino-tiny", "facebook/sam-vit-huge"]
GC_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*"]; GC_SKIP = ["*.fp16.*", "*fp16*", "sd3_medium*"]   # what from_pretrained reads; no half-precision duplicates

def _gc_pins(work):
    d = json.loads((Path(work) / "design" / "spec" / "frozen.json").read_text())
    def find(o):                                                                     # the block that holds the three GenColor models
        if isinstance(o, dict):
            if "stabilityai/stable-diffusion-3-medium-diffusers" in o: return o
            for v in o.values():
                r = find(v)
                if r: return r
    return find(d)

def _gc_have(repo, rev):
    s = L.model_dir(repo) / "snapshots" / rev
    return (s / "model_index.json").exists() or (s / "config.json").exists()

def _gc_ready(repo, rev):
    """None when the model is on this computer at its pinned version (downloaded when missing), else the reason"""
    import shutil
    from fnmatch import fnmatch
    if not (_gc_have(repo, rev) and (L.model_dir(repo) / f".complete_{rev[:8]}").exists()):
        try:
            from huggingface_hub import HfApi, snapshot_download
            info = HfApi().model_info(repo, revision=rev, files_metadata=True)
            need = sum(x.size or 0 for x in info.siblings if any(fnmatch(x.rfilename, q) or fnmatch(x.rfilename.split("/")[-1], q) for q in GC_PATTERNS)
                       and not any(fnmatch(x.rfilename.split("/")[-1], q) for q in GC_SKIP)) / 2**30
        except Exception as e: return L._net(repo, e, "reached on Hugging Face")
        L._cache().mkdir(parents=True, exist_ok=True); free = shutil.disk_usage(L._cache()).free / 2**30; need = max(need - L.on_disk_gb(repo), 0)
        if free < need + L.MARGIN_GB: return f"{repo} needs {need:.0f} GB and {free:.0f} GB are free under {L._cache()}"
        print(f"downloading {repo}@{rev[:8]} ({need:.0f} GB, {free:.0f} GB free)", flush=True); d = L.model_dir(repo)
        if not (d / "snapshots").is_dir(): d.mkdir(parents=True, exist_ok=True); (d / L.MARK).write_text("this model was downloaded by wordcolor and is removed after use\n")
        try: snapshot_download(repo, revision=rev, allow_patterns=GC_PATTERNS, ignore_patterns=GC_SKIP)
        except Exception as e: return L._net(repo, e, "downloaded")
        (d / f".complete_{rev[:8]}").write_text("")
    ref = L.model_dir(repo) / "refs" / "main"                                        # gencolor.py names the models without a version: the name is pointed at the pinned one
    if not ref.exists() or ref.read_text().strip() != rev: ref.parent.mkdir(parents=True, exist_ok=True); ref.write_text(rev)
    return None

def gencolor(work, out, words):
    """→ <out>/gencolor/<2 hex>/<word>.npz as the pipeline writes them (50 images per word; words already there are skipped)"""
    import time
    lock = _lock(out); llm, C = L._pipeline(work); sys.path.insert(0, str(Path(work) / "image")); import imgcore as I
    wf = out / "gencolor_words.txt"; C.write_atomic(wf, "\n".join(w.replace(" ", "_") for w in words) + "\n"); gd = out / "gencolor"; log = out / "gencolor.log"
    done = lambda: all(I.out_path(gd, w.replace(" ", "_")).exists() for w in words); pins = _gc_pins(work); res = {}
    try:
        if not done():
            if MOCK(): raise RuntimeError("GenColor has no mock: it needs the image models")
            for repo in GC_MODELS:
                why = _gc_ready(repo, pins[repo])
                if why: raise RuntimeError(why)
            for _ in range(13):
                u = L.gpu_used_mib()
                if u is None or u < 4000: break
                time.sleep(5)
            else: raise RuntimeError(f"the GPU already has {u} MiB in use")
            with open(log, "w") as f:
                p = subprocess.Popen([sys.executable, "gencolor.py", "--words", str(wf), "--out", str(gd)], cwd=str(Path(work) / "image"), stdout=f, stderr=subprocess.STDOUT,
                                     start_new_session=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
                try: p.wait()
                except BaseException:
                    for sig in (signal.SIGTERM, signal.SIGKILL):
                        try: os.killpg(p.pid, sig); p.wait(timeout=20); break
                        except Exception: pass
                    raise
            if not done():
                lines = [l for l in log.read_text(errors="replace").splitlines() if l.strip()]
                raise RuntimeError("the image step did not finish" + (f" — last line of {log.name}: {lines[-1][:300]}" if lines else ""))
        if not MOCK() and not KEEP():
            for repo in GC_MODELS:
                if L.ours(repo): print(f"{repo}: {L.drop(repo):.0f} GB removed from the cache", flush=True)
        res = dict(folder=str(gd))
    except BaseException as e:
        if isinstance(e, (KeyboardInterrupt, SystemExit)): raise
        res = dict(error=f"{type(e).__name__}: {e}")
        if os.environ.get("WORDCOLOR_LLM_DROP_FAILED") and not MOCK() and not KEEP():
            for repo in GC_MODELS:
                if L.ours(repo): print(f"{repo}: {L.drop(repo):.0f} GB removed from the cache (the step did not finish)", flush=True)
    sys.stdout.write("\n@@RESULT@@" + json.dumps(res))

def gencolor_q(work, folder, words):
    """the 11 shares of each word from its GenColor file, as the pipeline's to_q.py does (palette → table shares)"""
    import numpy as np
    sys.path.insert(0, str(Path(work) / "image")); os.chdir(Path(work) / "image"); import imgcore as I, gencolor as G; res = {}
    for w in words:
        f = I.out_path(folder, w.replace(" ", "_"))
        if not f.exists(): res[w] = None; continue
        q, state, _ = G.word_q(np.load(f))                                   # the pipeline's rule: no mask → no value; no group → no signal (zeros)
        res[w] = [float(x) for x in np.asarray(q, float).reshape(-1)] if state != "no_value" else None
    sys.stdout.write("\n@@RESULT@@" + json.dumps(res))

if __name__ == "__main__":
    cmd, work, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
    if cmd == "paikfam": paikfam(work, out, sys.argv[4])
    elif cmd == "gate": gate(work, out, sys.argv[4:])
    elif cmd == "gencolor": gencolor(work, out, sys.argv[4:])
    elif cmd == "gencolor_q": gencolor_q(work, out, sys.argv[4:])
    else: paik(work, out, sys.argv[4].split(","), sys.argv[5:])
