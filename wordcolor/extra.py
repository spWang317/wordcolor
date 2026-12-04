"""Words that are not in the dictionary: computing a value on this computer, on the dictionary's own scale.

The methods are run by the pipeline code itself (the `pipeline/work` folder of the repository), unchanged; this module
only passes it the word, and combines what comes back the way the dictionary was combined: each method's distribution
minus that method's baseline, divided by its scale (both recorded with the dictionary), methods averaged within a
group, groups averaged with the same weight. A word is computed with the methods this computer can run. That set of
methods defines the scale: S is read against the dictionary's words recombined from the same methods, so the value sits
where `lookup(word, sources=<those methods>)` would put a dictionary word.

Connected so far — association mode: the text methods that read the n-gram count tables (Setlur, Özbal MI, Mohammad)
and the image methods that read one captured result page (screenshot, Özbal, Rathore, Lin, comp-syn); referent mode:
Grefenstette. With a GPU, association mode also runs the language-model methods (Zhang, Mukherjee; three model
families). The other image methods, referent-mode images and language models, and sense selection are not connected yet."""
import json, os, shutil, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
from . import data as D
from .core import COLOURS, GROUPS, Value, _group_baseline, _jsd, _pct, methods, resolve

NGRAM_STUDIES = {"assoc": ["setlur", "ozbal_mi", "mohammad"], "ref": ["grefenstette"]}
LLM_STUDIES = ["zhang", "mukherjee"]; LLM_FAMILIES = ["qwen", "olmo", "llama"]   # association mode; a study = the mean of the three families
PAGE_STUDIES = ["screenshot", "ozbal", "rathore", "lin2013", "compsyn", "lindner"]    # association mode, from one captured result page
CHROME = ["/Applications/Google Chrome.app", "/usr/bin/google-chrome", "/usr/bin/chromium", "C:/Program Files/Google/Chrome/Application/chrome.exe"]
class ExtraMissing(RuntimeError): pass

def pipeline_dir():
    """The pipeline's `work` folder: WORDCOLOR_PIPELINE, else `pipeline/work` beside the package (a clone of the repository)."""
    here = Path(__file__).resolve().parent.parent
    for d in ([Path(os.environ["WORDCOLOR_PIPELINE"]).expanduser()] if os.environ.get("WORDCOLOR_PIPELINE") else []) + [here / "pipeline" / "work", here.parent]:
        if (d / "text" / "studies.py").is_file() and (d / "merge" / "merge.py").is_file(): return d.resolve()
    return None

def ngram_tables():
    """The word × colour count tables of the text group: WORDCOLOR_NGRAM, else <data folder>/full/ngram_tables."""
    d = Path(os.environ["WORDCOLOR_NGRAM"]).expanduser() if os.environ.get("WORDCOLOR_NGRAM") else D.data_dir() / "full" / "ngram_tables"
    return d if (d / "tables_meta.json").is_file() else None

def lindner_ref():
    """The folder of the Lindner reference (every dictionary tile's colour-bin shares, about 3 GB; build_lindner_ref.py,
    or the archive): WORDCOLOR_LINDNER_REF, else <data>/full/lindner_ref. None when it is not there."""
    d = Path(os.environ.get("WORDCOLOR_LINDNER_REF") or D.data_dir() / "full" / "lindner_ref")
    return d if all((d / n).is_file() for n in ("lindner_ref_values.npy", "lindner_ref_cuts.npy", "lindner_ref.json")) else None

def pipeline_python():
    """The Python that runs the pipeline's image steps (it needs selenium, Pillow, scikit-image, matplotlib, scipy):
    WORDCOLOR_PIPELINE_PYTHON, else the Python the module runs in."""
    return os.environ.get("WORDCOLOR_PIPELINE_PYTHON") or sys.executable

def llm_python():
    """The Python that runs the language-model steps (it needs vLLM): WORDCOLOR_LLM_PYTHON, else the pipeline Python."""
    return os.environ.get("WORDCOLOR_LLM_PYTHON") or pipeline_python()

def _llm_state():
    """what is missing for the language-model group on this computer"""
    pipe = pipeline_dir()
    if not pipe: return ["the pipeline code (the repository's pipeline/ folder)"]
    miss = []
    if not shutil.which("nvidia-smi"): miss.append("a GPU (NVIDIA, about 24 GB of memory)")
    if not (pipe / "llm" / "pins.json").is_file(): miss.append("the pinned model versions (pipeline/work/llm/pins.json)")
    if not (pipe / "ext/gptcca/gpt-cca-main/data/UW71coordinates_long.csv").is_file(): miss.append("the UW-71 colour list of gpt-cca (pipeline/work/ext/gptcca/gpt-cca-main/data/UW71coordinates_long.csv)")
    if not miss:
        r = subprocess.run([llm_python(), "-c", "import vllm, pandas, pyarrow, scipy, huggingface_hub as h, shutil, json; from huggingface_hub import constants as c; "
                            "import os; os.makedirs(c.HF_HUB_CACHE, exist_ok=True); print(json.dumps(dict(token=bool(h.get_token()), free=shutil.disk_usage(c.HF_HUB_CACHE).free / 2**30, cache=c.HF_HUB_CACHE)))"],
                           capture_output=True, text=True)
        if r.returncode: miss.append("vLLM in the Python that runs the models (WORDCOLOR_LLM_PYTHON)")
        else:
            st = json.loads(r.stdout.strip().splitlines()[-1])
            if not st["token"]: miss.append("a Hugging Face login (hf auth login) with an account that has accepted the licence of meta-llama/Llama-3.1-8B-Instruct")
            if st["free"] < 20: miss.append(f"about 20 GB of free disk space under {st['cache']} ({st['free']:.0f} GB free; models are downloaded one at a time, 16 GB each, and removed after use)")
    return miss

def _run_llm(words, progress=None, senses=None):
    """The language-model methods for words and / or word senses; every family has to finish.
    senses: [{"word": …, "context": … or None}] — every candidate sense of each word is asked, and with a context the
    families choose the sense. → {"words": {study: {word: r~ | None}}, "senses": {study: {"word|synset": r~ | None}},
    "choices": [{word, context, chosen (a synset id, "name", or "" = no WordNet senses), …}]}"""
    import hashlib
    pipe = pipeline_dir(); say = progress or (lambda *_: None); senses = senses or []
    key = json.dumps([list(words), senses], sort_keys=True)
    W = work_dir() / "llm" / hashlib.sha1(key.encode()).hexdigest()[:12]                # the same request → the same folder: a run that was stopped continues
    W.mkdir(parents=True, exist_ok=True); env = dict(os.environ); env.pop("WORDCOLOR_LLM_SENSES", None)
    if senses: (W / "senses.json").write_text(json.dumps(senses)); env["WORDCOLOR_LLM_SENSES"] = str(W / "senses.json")
    say("asking the language models (three families, one after the other; a model not on this computer is downloaded first, about 16 GB each)")
    r = subprocess.run([llm_python(), str(Path(__file__).with_name("_pipeline_llm.py")), "run", str(pipe), str(W), ",".join(LLM_FAMILIES), *words],
                       capture_output=True, text=True, env=env)
    if "@@RESULT@@" not in r.stdout: raise RuntimeError("the language-model step did not finish: " + (r.stderr.strip().splitlines() or ["no output"])[-1])
    res = json.loads(r.stdout.split("@@RESULT@@", 1)[1]); bad = [f for f in LLM_FAMILIES if "error" in res.get(f, {"error": 1})]
    if bad: raise RuntimeError("; ".join(res[f]["error"] for f in bad if f in res) or "a model family is missing")
    S = res.get("_senses", {})
    if S.get("error"): raise RuntimeError("the sense choice did not finish: " + S["error"])
    ids = [f"{w}|{c['synset']}" for w, cs in S.get("candidates", {}).items() for c in cs]
    return dict(words=llm_studies(res, words) if words else {}, senses=llm_studies(res, ids, suffix="_senses") if ids else {}, choices=S.get("choices", []))

def llm_studies(res, words, mode="assoc", suffix=""):
    """the families' 11-colour tables → per study and word, the mean over families of r~ (a family without a value for
    the word is left out of the mean, as in the dictionary; no family with a value → None)"""
    out = {}
    for s in LLM_STUDIES:
        out[s] = {}
        for w in words:
            rs = [residual(mode, f"llm__{s}__{f}", res[f][s + suffix].get(w)) for f in LLM_FAMILIES]; rs = [x for x in rs if x is not None]
            out[s][w] = np.mean(rs, 0) if rs else None
    return out

def work_dir():
    """Where captures and what is computed from them are kept on this computer (never part of the dictionary files)."""
    return D.data_dir() / "computed"

def _image_state():
    """(methods that can run, what is missing for the group, notes on methods left out)"""
    pipe = pipeline_dir(); miss, notes = [], []
    if not pipe: return [], ["the pipeline code (the repository's pipeline/ folder)"], []
    if not (pipe.parent / "capture_pkg" / "capture.py").is_file(): miss.append("the capture scripts (pipeline/capture_pkg)")
    if not any(Path(c).exists() for c in CHROME) and not shutil.which("google-chrome") and not shutil.which("chromium"): miss.append("Google Chrome")
    r = subprocess.run([pipeline_python(), "-c", "import selenium, PIL, skimage, matplotlib, scipy, pandas, pyarrow"], capture_output=True, text=True)
    if r.returncode: miss.append("Python packages for the image steps (" + (r.stderr.strip().splitlines() or ["?"])[-1].replace("ModuleNotFoundError: ", "") + ")")
    ok = ["screenshot", "ozbal"]
    need = {"rathore": ["ext/parraga/ColourCategorisation", "ext/gptcca/gpt-cca-main/experiments/data/uw58.json"], "lin2013": ["ext/c3/c3_data.json"], "compsyn": ["ext/compsyn/comp-syn"]}
    if not (pipe / "ext/parraga/ColourCategorisation").exists(): miss.append("the Parraga colour categorisation (pipeline/work/ext/parraga) — the extraction step stops without it")
    for m, paths in need.items():
        lack = [q for q in paths if not (pipe / q).exists()]
        if lack: notes.append(f"{m}: needs " + ", ".join(lack))
        else: ok.append(m)
    if lindner_ref(): ok.append("lindner")
    else: notes.append("lindner: needs the reference of all dictionary tiles (about 3 GB, from the archive)")
    return ([m for m in PAGE_STUDIES if m in ok] if not miss else []), miss, notes

def capabilities():
    """What this computer can compute for a new word: one row per group and mode — the methods that can run, what is
    missing, and which methods of the group are left out."""
    pipe, tables = pipeline_dir(), ngram_tables(); rows = []
    for mode in ("assoc", "ref"):
        miss = ([] if pipe else ["the pipeline code (the repository's pipeline/ folder)"]) + ([] if tables else ["the n-gram count tables (232 MB, from the archive)"])
        rows.append(dict(group="txt", mode=mode, methods=NGRAM_STUDIES[mode] if not miss else [], ready=not miss, missing=miss, notes=[]))
        if mode == "assoc":
            ms, miss, notes = _image_state(); rows.append(dict(group="img", mode=mode, methods=ms, ready=bool(ms), missing=miss, notes=notes))
        else: rows.append(dict(group="img", mode=mode, methods=[], ready=False, missing=["not connected yet"], notes=[]))
        if mode == "assoc":
            miss = _llm_state(); rows.append(dict(group="llm", mode=mode, methods=LLM_STUDIES if not miss else [], ready=not miss, missing=miss, notes=[]))
        else: rows.append(dict(group="llm", mode=mode, methods=[], ready=False, missing=["not connected yet"], notes=[]))
    return rows

def _step(args, cwd, what):
    r = subprocess.run([pipeline_python(), *map(str, args)], cwd=str(cwd), capture_output=True, text=True)
    if r.returncode: raise RuntimeError(f"{what} did not finish: " + ((r.stderr or r.stdout).strip().splitlines() or ["no output"])[-1])

def _run_image(words, studies, progress=None):
    """Capture one result page per word (words already captured are not captured again), run the pipeline's image steps
    on the captures, and return {study: {word: [11 numbers] | None}}. The captures stay in work_dir()/image/shots."""
    import pandas as pd
    pipe = pipeline_dir(); img = pipe / "image"; cap = pipe.parent / "capture_pkg"; W = work_dir() / "image"; W.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda *_: None)
    say("capturing the result page" + ("s" if len(words) > 1 else "")); _step(["capture.py", "--words", ",".join(w.replace(" ", "_") for w in words), "--out", W / "shots"], cap, "the capture")
    say("reading the page"); _step(["extract.py", "--roots", W / "shots", "--out", W / "pre", "--workers", 2], img, "the extraction")
    args = ["to_q.py", "--pre", W / "pre", "--out", W / "studies"]
    if "lin2013" in studies:
        _step(["lin2013.py", "hist", "--roots", W / "shots", "--out", W / "pre_lin", "--workers", 2], img, "the Lin et al. step")
        _step(["lin2013.py", "p", "--pre", W / "pre_lin", "--model", pipe / "ext/c3/c3_data.json", "--out", W / "lin.parquet"], img, "the Lin et al. step"); args += ["--lin", W / "lin.parquet"]
    if "compsyn" in studies:
        _step(["compsyn_method.py", "--roots", W / "shots", "--out", W / "pre_compsyn", "--workers", 2], img, "the comp-syn step"); args += ["--compsyn", W / "pre_compsyn"]
    if "lindner" in studies:
        say("ranking the page's colours against the dictionary's (Lindner)")
        _step([Path(__file__).with_name("_pipeline_lindner.py"), pipe, lindner_ref(), W / "pre", W / "lindner", *[w.replace(" ", "_") for w in words]], img, "the Lindner step")
        args += ["--lindner", W / "lindner"]
    say("turning colours into the 11 colour terms"); _step(args, img, "the table step"); out = {}
    for s in studies:
        f = W / "studies" / "assoc" / f"img__{s}.parquet"
        if not f.is_file(): out[s] = {"error": "the step wrote no table"}; continue
        T = pd.read_parquet(f).set_index("word")[COLOURS].astype(float)
        out[s] = {"q": {w: (None if w.replace(" ", "_") not in T.index or not np.isfinite(T.loc[w.replace(" ", "_")]).all() else [float(x) for x in T.loc[w.replace(" ", "_")]]) for w in words}}
    return out

def _run_text(words, mode, studies):
    pipe, tables = pipeline_dir(), ngram_tables()
    if not pipe or not tables: raise ExtraMissing("Computing a new word with the text group needs " + " and ".join(capabilities()[0]["missing"]) + ".")
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("_pipeline_text.py")), str(pipe), str(tables), mode, ",".join(studies), *words],
                       capture_output=True, text=True)
    if "@@RESULT@@" not in r.stdout: raise RuntimeError("the pipeline's text step did not finish: " + (r.stderr.strip().splitlines() or ["no output"])[-1])
    return json.loads(r.stdout.split("@@RESULT@@", 1)[1])

def residual(mode, unit, q):
    """One method's distribution for a word → r~: baseline removed, on the method's scale. None (no value) stays None."""
    if q is None: return None
    u = D.meta()["modes"][mode]["units"][unit]; return np.clip(np.asarray(q, float) - np.asarray(u["B"]), 0, None) / u["m0"]

def combine(mode, study_r):
    """{method: r~ (11 numbers) or None (the method has no value for the word)} → the word's value among the dictionary
    words recombined from the same methods: shares, S, U, groups. The methods given are the ones that were run."""
    keep = frozenset(study_r); allm = methods(mode); unknown = keep - set(allm)
    if unknown or not keep: raise ValueError(f"not methods of {mode} mode: {sorted(unknown)}" if unknown else "no method was run")
    base = _group_baseline(mode, keep); G = {}
    for g in GROUPS:
        ms = [m for m in sorted(keep) if allm[m] == g]
        if not ms: continue
        vs = [np.asarray(study_r[m], float) for m in ms if study_r[m] is not None]
        G[g] = np.mean(vs, 0) if vs else None                              # None: the group has no value for the word
    present = [g for g in G if G[g] is not None]; n = len(present)
    out = dict(n_groups=n, S=None, U=None, dist=None, raw=None, groups={g: None for g in G}, methods_used=tuple(sorted(keep)))
    if not n: return dict(out, status="no_value")
    Z = {g: (float(G[g].sum()) - base[g][0]) / base[g][1] for g in present if base[g][1] > 0}   # a group whose baseline words all have the same total has no scale
    out["S"] = float(sum(Z.values()) / np.sqrt(len(Z))) if Z else None
    out["groups"].update({g: {"z": Z.get(g), "value": dict(zip(COLOURS, map(float, G[g])))} for g in present})
    sig = [g for g in present if G[g].sum() > 0]
    if len(sig) >= 2:
        sh = {g: G[g] / G[g].sum() for g in sig}; out["U"] = float(np.mean([1 - _jsd(sh[a], sh[b]) for i, a in enumerate(sig) for b in sig[i + 1:]]))
    mean = np.sum([G[g] for g in present], 0) / n; out["raw"] = [float(x) for x in mean]      # the value before it is made to sum to 1
    if mean.sum() <= 0: return dict(out, status="no_signal")
    return dict(out, status="ok", dist=dict(zip(COLOURS, map(float, mean / mean.sum()))))

def _norm(word): return " ".join(str(word).strip().lower().split())

def compute_many(words, mode="assoc", progress=None):
    """The values of several words that are not in the dictionary, each group run once for all of them, with the groups
    and methods this computer can run (capabilities()). → {word: Value}. Dictionary words are left out (use lookup).
    progress: an optional function called with a short text at each step."""
    mode = D._mode(mode); ws = list(dict.fromkeys(_norm(w) for w in words if resolve(w)[0] is None and _norm(w)))
    if not ws: return {}
    caps = {r["group"]: r for r in capabilities() if r["mode"] == mode}; study_r, notes = {}, []; say = progress or (lambda *_: None)
    if not any(r["ready"] for r in caps.values()):
        raise ExtraMissing("Nothing can be computed on this computer yet. Missing: " + "; ".join(f"{g}: {', '.join(r['missing'])}" for g, r in caps.items()))
    for g, run in (("txt", lambda ms: _run_text(ws, mode, ms)), ("img", lambda ms: _run_image(ws, ms, progress))):
        r = caps[g]
        if not r["ready"]: notes.append(f"{g} group not run ({'; '.join(r['missing'])})"); continue
        if g == "txt": say("looking the word" + ("s" if len(ws) > 1 else "") + " up in the book counts")
        try: res = run(r["methods"])
        except Exception as e: notes.append(f"{g} group not run ({e})"); continue
        for s, o in res.items():
            if "error" in o: notes.append(f"{s}: not run ({o['error']})"); continue
            study_r[s] = {w: residual(mode, f"{g}__{s}", o["q"].get(w)) for w in ws}
        notes += r["notes"]
    r = caps["llm"]
    if r["ready"]:
        try: study_r.update(_run_llm(ws, progress)["words"]); notes.append("Zhang's value for a word depends in part on the other words asked in the same prompt")
        except Exception as e: notes.append(f"llm group not run ({e})")
    else: notes.append(f"llm group not run ({'; '.join(r['missing'])})")
    if not study_r: raise ExtraMissing("No method could be run: " + "; ".join(notes))
    out = {}
    for w in ws:
        v, raw = _value(w, mode, {s: study_r[s][w] for s in study_r}, "Computed on this computer", notes); _keep(v, raw); out[w] = v
    return out

def _value(w, mode, sr, how, notes=(), source="computed_here"):
    """(Value, value before normalisation) of `w` from {method: r~ | None}: the methods given are the ones that were run"""
    c = combine(mode, sr); keep = frozenset(sr); allm = methods(mode); ran = sorted({allm[m] for m in keep})
    v = Value(word=w, mode=mode, status=c["status"], query=w, S=c["S"], U=c["U"], n_groups=c["n_groups"], groups=c["groups"],
              methods_used=c["methods_used"], source=source, dist=c["dist"],
              S_pct=_pct(mode, keep, "S", c["S"]), U_pct=_pct(mode, keep, "U", c["U"]),
              methods={m: (None if r is None else dict(zip(COLOURS, map(float, r)))) for m, r in sr.items()},
              message=f"{how} from {len(ran)} of the 3 groups ({', '.join(ran)}; methods: {', '.join(sorted(keep))}). " + " ".join(n + "." for n in notes))
    if v.dist: v.top = max(v.dist, key=v.dist.get)
    return v, c["raw"]

# ---------- word senses (association mode) ----------
def senses(word):
    """The senses a word can be computed for: its common (non-instance) Open English WordNet 2024 synsets, all parts of
    speech, in WordNet's order, numbered from 1 — the candidates of the pipeline's sense selection. Each has the image
    query of the sense (the word plus its direct hypernym when WordNet has one).
    → [{"number", "synset", "pos", "definition", "query"}]"""
    w = resolve(word)[0] or _norm(word)
    def work():
        wn = D.wordnet(); import wn.morphy
        if not _EN: _EN.append(wn.Wordnet("oewn:2024", lemmatizer=wn.morphy.Morphy()))
        out = []
        for s in _EN[0].synsets(w):
            if s.relations("instance_hypernym"): continue
            hyp = s.hypernyms(); out.append(dict(number=len(out) + 1, synset=s.id, pos=s.pos, definition=s.definition(), query=f"{w} {hyp[0].lemmas()[0]}" if hyp else w))
        return out
    return D.in_wordnet_thread(work)
_EN = []; _SENSES = []

def _stored_senses():
    if not _SENSES:
        import pandas as pd
        f = D.data_dir() / "senses_assoc.parquet"; _SENSES.append(pd.read_parquet(f).set_index("id") if f.is_file() else None)
    return _SENSES[0]

def _pick(word, sense):
    w = resolve(word)[0] or _norm(word); cs = senses(w)
    c = [x for x in cs if x["number"] == sense or x["synset"] == sense]
    if not c: raise ValueError(f"'{w}' has {len(cs)} WordNet senses; sense= is a number from 1 or a synset id (wordcolor.extra.senses('{w}'))")
    return w, c[0]

def sense_value(word, sense):
    """The value of one sense of a word (association mode), without computing anything: the value computed on this
    computer if there is one, else the value computed with the dictionary (the words of the sense-selection check:
    every candidate sense with the language-model methods, the chosen senses also with the image methods), else None.
    sense: the number from senses(word), or a synset id. → dict (a Value's fields, plus sense, definition, where)"""
    w, c = _pick(word, sense); key = f"{w}|{c['synset']}"; v = computed(key)
    if v: return dict(v, sense=c["number"], definition=c["definition"], where="computed_here")
    T = _stored_senses()
    if T is None or key not in T.index: return None
    row = T.loc[key]; ms = [m for m, g in methods("assoc").items() if g == "llm" or (g == "img" and bool(row.img_run))]
    sr = {m: (None if not np.isfinite(a := row[[f"r_{m}_{c}" for c in COLOURS]].to_numpy(float)).all() else a) for m in ms if f"r_{m}_black" in T.columns}
    v, raw = _value(key, "assoc", sr, "Computed with the dictionary", source="dictionary_sense")
    return dict(v.to_dict(), raw=raw, sense=c["number"], definition=c["definition"], where="dictionary")

def _llm_sense_needs():
    """what the word-sense steps need beyond the language-model group itself, as a phrase ("" when nothing is missing)"""
    pipe = pipeline_dir(); miss = []
    if not (pipe / "llm" / "sense_all_items.csv").is_file(): miss.append("the sense items of the dictionary run (pipeline/work/llm/sense_all_items.csv)")
    code = "import os, wn, wn.morphy\nif os.environ.get('WORDCOLOR_WN'): wn.config.data_directory = os.path.expanduser(os.environ['WORDCOLOR_WN'])\nwn.Wordnet('oewn:2024')"
    if subprocess.run([llm_python(), "-c", code], capture_output=True, text=True).returncode:
        miss.append("the wn package with Open English WordNet 2024 in the Python that runs the models (WORDCOLOR_LLM_PYTHON)")
    return " and ".join(miss)

def compute_sense(word, sense=None, context=None, progress=None):
    """The value of one sense of a word, computed on this computer (association mode; the word may be in the dictionary
    or not). sense: the number from senses(word) or a synset id; or context: a sentence or phrase with the word, from
    which the three language models choose the sense (the pipeline's sense selection; it needs the language-model group).
    Image group: the sense's query goes through the same capture and image methods as a word; a query that is the
    dictionary word itself takes that word's stored image values. Language-model group: the sense asked as
    "word (definition)" when the group can run here, else the values computed with the dictionary if there are any.
    → dict as sense_value; with a context it also has "choice". When the context reads as a name (company, brand,
    person, place) or the word has no WordNet sense, there is no sense value: {"where": "name" | "no_senses", …}."""
    if (sense is None) == (context is None): raise ValueError("give either sense= or context=")
    if context is not None:
        context = " ".join(str(context).split())
        if not any(ch.isalpha() for ch in context): raise ValueError("context: a sentence or phrase with the word")
    w = resolve(word)[0] or _norm(word); notes = []; say = progress or (lambda *_: None)
    if not senses(w):                                                       # nothing to choose from: no model is loaded
        if sense is not None: _pick(w, sense)
        return dict(word=w, mode="assoc", sense=None, choice=None, where="no_senses", message="WordNet has no sense for this word: the word value applies.")
    if sense is not None: _pick(w, sense)                                   # a wrong number stops here, before anything runs
    caps = {r["group"]: r for r in capabilities() if r["mode"] == "assoc"}; T = _stored_senses(); asked = choice = None
    stored = context is None and T is not None and f"{w}|{_pick(w, sense)[1]['synset']}" in T.index      # its language-model values were computed with the dictionary
    if caps["llm"]["ready"] and not stored:
        miss = _llm_sense_needs()
        if miss and context is not None: raise ExtraMissing("Choosing a sense from a context needs " + miss)
        if miss: notes.append(f"llm group not run ({miss})")
    if caps["llm"]["ready"] and not stored and not notes:
        try: asked = _run_llm([], progress, senses=[dict(word=w, context=context)])
        except Exception as e:
            if context is not None: raise
            notes.append(f"llm group not run ({e})")
    elif context is not None: raise ExtraMissing("Choosing a sense from a context needs the language-model group: " + "; ".join(caps["llm"]["missing"]))
    if context is not None:
        choice = asked["choices"][0]
        if choice["chosen"] in ("", "name"):
            return dict(word=w, mode="assoc", sense=None, choice=choice, where="no_senses" if choice["chosen"] == "" else "name",
                        message=("WordNet has no sense for this word" if choice["chosen"] == "" else "The context reads as a name (a company, brand, product, person or place)") + ": the word value applies.")
        sense = choice["chosen"]
    w, c = _pick(w, sense); key = f"{w}|{c['synset']}"; q = c["query"]; sr = {}; allm = methods("assoc")
    if asked is not None:
        sr.update({m: asked["senses"][m].get(key) for m in LLM_STUDIES}); notes.append("Zhang's value depends in part on the other items asked in the same prompt (here, the word's other senses among them)")
    elif T is not None and key in T.index:
        for m in LLM_STUDIES:
            a = T.loc[key, [f"r_{m}_{x}" for x in COLOURS]].to_numpy(float); sr[m] = a if np.isfinite(a).all() else None
    elif not notes: notes.append(f"llm group not run ({'; '.join(caps['llm']['missing'])})")
    if resolve(q)[0] == q and q == w:                                       # no hypernym: the query is the dictionary word itself
        R = D.method_values("assoc")
        for m in (m for m, g in allm.items() if g == "img"):
            a = R.loc[w, [f"r_{m}_{x}" for x in COLOURS]].to_numpy(float); sr[m] = a if np.isfinite(a).all() else None
        notes.append("image group: the sense has no hypernym in WordNet, so its query is the word itself and the word's stored image values are used")
    else:
        r = caps["img"]
        if not r["ready"]: notes.append(f"img group not run ({'; '.join(r['missing'])})")
        else:
            say(f"image search for “{q}”")
            try:
                for s, o in _run_image([q], r["methods"], progress).items():
                    if "error" in o: notes.append(f"{s}: not run ({o['error']})"); continue
                    sr[s] = residual("assoc", f"img__{s}", o["q"].get(q))
                notes += r["notes"]; notes.append(f"image query: {q}")
            except Exception as e: notes.append(f"img group not run ({e})")
    if not sr: raise ExtraMissing("No method could be run for this sense: " + "; ".join(notes))
    v, raw = _value(key, "assoc", sr, "Computed on this computer", notes); _keep(v, raw)
    return dict(computed(key), sense=c["number"], definition=c["definition"], where="computed_here", **({"choice": choice} if choice else {}))

def compute(word, mode="assoc", progress=None):
    """The value of one word that is not in the dictionary (see compute_many). A dictionary word is returned from the
    dictionary (lookup)."""
    from .core import lookup
    w, _ = resolve(word)
    return lookup(w, mode) if w is not None else compute_many([word], mode, progress)[_norm(word)]

def _file(word, mode): return work_dir() / "values" / mode / (_norm(word).replace("/", "_").replace("|", "__") + ".json")
def _keep(v, raw=None):
    """A computed value is kept on this computer, apart from the dictionary files, with the day it was computed."""
    f = _file(v.word, v.mode); f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(v.to_dict(), raw=raw, computed_on=time.strftime("%Y-%m-%d")), allow_nan=False))
def computed(word, mode="assoc"):
    """The value computed earlier on this computer for a word outside the dictionary, as a dict (with `computed_on`), or None."""
    f = _file(word, D._mode(mode)); return json.loads(f.read_text()) if f.is_file() else None

def computed_many(words, mode="assoc"):
    """Of the words given, those computed earlier on this computer that have a colour signal:
    {word: {"raw": the value before normalisation (11 numbers, the weight a word has in a text profile), "n_groups", "computed_on"}}"""
    out = {}
    for w in dict.fromkeys(map(_norm, words)):
        v = computed(w, mode)
        if v and v.get("raw") and sum(v["raw"]) > 0: out[w] = dict(raw=v["raw"], n_groups=v["n_groups"], computed_on=v["computed_on"])
    return out

class _Job:
    """One computation at a time, followed by the screen."""
    def __init__(self): self.lock = threading.Lock(); self.state = dict(running=False, word=None, n=0, mode=None, step="", error=None, done=False)
    def snapshot(self):
        with self.lock: return dict(self.state)
    def start(self, words, mode, sense=None, context=None):
        """words: one word or a list; `word` in the state is the first of them, `n` their number; sense: one word's sense"""
        words = [words] if isinstance(words, str) else list(words)
        with self.lock:
            if self.state["running"]: return False
            self.state = dict(running=True, word=words[0], n=len(words), sense=sense, context=context, chosen=None, mode=mode, step="starting", error=None, done=False)
        def work():
            say = lambda t: self.state.__setitem__("step", t)
            try:
                if sense is not None or context is not None:
                    r = compute_sense(words[0], sense=sense, context=context, progress=say); self.state["chosen"] = dict(sense=r.get("sense"), where=r.get("where"), message=r.get("message"), context=context)
                else: compute_many(words, mode, progress=say)
                err = None
            except Exception as e: err = str(e)
            with self.lock: self.state.update(running=False, done=True, error=err, step="")
        threading.Thread(target=work, daemon=True).start(); return True
JOB = _Job()
