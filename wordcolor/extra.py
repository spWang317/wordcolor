"""Words that are not in the dictionary: computing a value on this computer, on the dictionary's own scale.

The methods are run by the pipeline code itself (the `pipeline/work` folder of the repository), unchanged; this module
only passes it the word, and combines what comes back the way the dictionary was combined: each method's distribution
minus that method's baseline, divided by its scale (both recorded with the dictionary), methods averaged within a
group, groups averaged with the same weight. A word is computed with the methods this computer can run. That set of
methods defines the scale: S is read against the dictionary's words recombined from the same methods, so the value sits
where `lookup(word, sources=<those methods>)` would put a dictionary word.

Association mode: the text methods that read the n-gram count tables (Setlur, Mohammad), the image methods
that read one captured result page (screenshot, Özbal, Rathore, Lin, comp-syn, Lindner) and, with a GPU, the
language-model methods (Zhang, Mukherjee; three model families), also for word senses.
Referent mode: the gate first (labels from the data; the dictionary's estimator where they do not decide, GPU) — a word
the gate cannot decide on this computer gets no referent value (status gate_unknown) — then Grefenstette and Özbal MI
(count tables), Quasimodo and ViComTe (tables) and, with a GPU, GenColor and Paik (three base models). Text2Colors (association mode) runs its trained generator on the word.
Havasi (knowledge graph), Özbal LSA (the user's own copy of the British National Corpus) and Word2Color (trained
models) run by their own scripts. Hu et al. reads the captured page with the network the dictionary was built with."""
import json, os, shutil, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
from . import data as D
from .core import COLOURS, GROUPS, Value, _MSG, _group_baseline, _jsd, _pct, methods, resolve

NGRAM_STUDIES = {"assoc": ["setlur", "mohammad"], "ref": ["grefenstette", "ozbal_mi"]}
TABLE_STUDIES = ["quasimodo", "vicomte"]                                             # referent mode: fixed tables, a word either has a row or has no value
OWN_STUDIES = ["havasi", "ozbal_lsa", "word2color"]                                 # association mode: each has its own material (a knowledge graph, a corpus, a trained model)
LLM_STUDIES = ["zhang", "mukherjee"]; LLM_FAMILIES = ["qwen", "olmo", "llama"]   # association mode; a study = the mean of the three families
PAGE_STUDIES = ["screenshot", "ozbal", "rathore", "lin2013", "compsyn", "lindner", "color2vec"]    # association mode, from one captured result page
IMAGE_STUDIES = PAGE_STUDIES + ["hu2022", "text2colors"]                                      # Text2Colors reads the word itself (a trained generator), not the page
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

def ref_tables():
    """The folder of the two fixed tables of the referent-mode text group (Quasimodo's hasColor rows, ViComTe's colour
    counts; 9 MB; build_ref_tables.py, or the archive): WORDCOLOR_REF_TABLES, else <data>/full/ref_tables."""
    d = Path(os.environ.get("WORDCOLOR_REF_TABLES") or D.data_dir() / "full" / "ref_tables")
    return d if all((d / n).is_file() for n in ("quasimodo_hascolor.tsv", "vicomte_color-dist.jsonl")) else None

def havasi_ref():
    """(ConceptNet edges folder, NodeBox word lists, colour-survey database) for Havasi et al.: WORDCOLOR_HAVASI or
    <data>/full/havasi_ref with edges.parquet, nodebox/ and xkcd.db; else the pipeline's own copies. None when one is missing."""
    pipe = pipeline_dir(); d = Path(os.environ.get("WORDCOLOR_HAVASI") or D.data_dir() / "full" / "havasi_ref")
    for cn, nb, db in ([(d, d / "nodebox", d / "xkcd.db")] + ([(pipe / "runs_server/havasi_cn", pipe / "ext/nodebox/context", pipe / "lut/ext/xkcd.db")] if pipe else [])):
        if (cn / "edges.parquet").is_file() and (nb / "red.txt").is_file() and db.is_file(): return cn, nb, db
    return None

def w2c_ref():
    """The folder of the Word2Color models the dictionary was built with (ten folds, 4.6 GB, from the archive):
    WORDCOLOR_W2C, else <data>/full/w2c, else the pipeline's runs_server/w2c."""
    pipe = pipeline_dir()
    for d in [Path(os.environ.get("WORDCOLOR_W2C") or D.data_dir() / "full" / "w2c")] + ([pipe / "runs_server/w2c"] if pipe else []):
        if (d / "config.json").is_file() and (d / "fold0" / "best.pt").is_file(): return d
    return None

def bnc_texts():
    """The Texts folder of the British National Corpus (XML Edition), which the user obtains (it may not be
    redistributed): WORDCOLOR_BNC, else <data>/full/bnc/Texts, else the pipeline's ext/bnc/Texts."""
    pipe = pipeline_dir()
    for d in [Path(os.environ.get("WORDCOLOR_BNC") or D.data_dir() / "full" / "bnc" / "Texts")] + ([pipe / "ext/bnc/Texts", pipe / "ext/bnc/BNC_XML/Texts"] if pipe else []):
        if d.is_dir() and next(d.rglob("*.xml"), None): return d
    return None

def _own_state():
    """association-mode text methods with their own material → (methods that can run, notes on the others)"""
    ok, notes = [], []
    if havasi_ref(): ok.append("havasi")
    else: notes.append("havasi: needs the ConceptNet edges, the NodeBox word lists and the colour-survey database (from the archive)")
    if bnc_texts(): ok.append("ozbal_lsa")
    else: notes.append("ozbal_lsa: needs the British National Corpus, XML Edition, which you obtain yourself (WORDCOLOR_BNC = its Texts folder)")
    if not w2c_ref(): notes.append("word2color: needs the trained models (4.6 GB, from the archive)")
    elif subprocess.run([clip_python(), "-c", "import torch, transformers, pandas, pyarrow"], capture_output=True).returncode: notes.append("word2color: needs torch and transformers in the Python that runs it (WORDCOLOR_CLIP_PYTHON)")
    else: ok.append("word2color")
    return ok, notes

def _run_own(words, studies, progress=None):
    """Havasi, Özbal LSA and Word2Color for the words, each by the pipeline's own script → {study: {"q": …} | {"error": …}}"""
    import pandas as pd
    pipe = pipeline_dir(); W = work_dir() / "text"; W.mkdir(parents=True, exist_ok=True); out = {}; say = progress or (lambda *_: None)
    wf = W / "words.txt"; wf.write_text("\n".join(words))
    def table(f):
        T = pd.read_parquet(f).set_index("word")[COLOURS].astype(float)
        return {"q": {w: (None if w not in T.index or not np.isfinite(T.loc[w]).all() else [float(x) for x in T.loc[w]]) for w in words}}
    def step(py, args, what):
        r = subprocess.run([py, *map(str, args)], cwd=str(pipe / "text"), capture_output=True, text=True, env={**os.environ, **_wn_env()})
        if r.returncode: raise RuntimeError(f"{what} did not finish: " + ((r.stderr or r.stdout).strip().splitlines() or ["no output"])[-1])
        return r
    if "havasi" in studies:
        try:
            say("looking the word up in the knowledge graph (Havasi)"); cn, nb, db = havasi_ref()
            step(sys.executable, ["havasi.py", "run", "--cn", cn, "--nodebox", nb, "--survey", db, "--words", wf, "--out", W / "havasi"], "the Havasi step"); out["havasi"] = table(W / "havasi/assoc/txt__havasi.parquet")
        except Exception as e: out["havasi"] = {"error": str(e)}
    if "ozbal_lsa" in studies:
        try:
            if not bnc_texts(): raise ExtraMissing("the British National Corpus is not on this computer")
            say("reading the corpus vectors (Özbal LSA; the first time the whole corpus is read, some minutes)")
            r = step(sys.executable, [Path(__file__).with_name("_pipeline_text.py"), "lsa", pipe, bnc_texts(), work_dir() / "lsa_cache", *words], "the LSA step")
            out["ozbal_lsa"] = json.loads(r.stdout.split("@@RESULT@@", 1)[1])["ozbal_lsa"]
        except Exception as e: out["ozbal_lsa"] = {"error": str(e)}
    if "word2color" in studies:
        try:
            say("asking the Word2Color models (ten folds)"); src = w2c_ref(); run = W / "w2c"; run.mkdir(exist_ok=True)   # the script writes into the model folder: a folder of links keeps the models' own folder as it is
            shutil.copyfile(src / "config.json", run / "config.json")
            for f in sorted(src.glob("fold*")):
                l = run / f.name
                if not l.exists(): os.symlink(f.resolve(), l, target_is_directory=True)
            step(clip_python(), ["word2color.py", "predict", "--out", run, "--words", wf], "the Word2Color step"); step(clip_python(), ["word2color.py", "q", "--out", run, "--qout", W / "w2c_q"], "the Word2Color table step")
            out["word2color"] = table(W / "w2c_q/assoc/txt__word2color.parquet")
        except Exception as e: out["word2color"] = {"error": str(e)}
    return out

def _text_state(mode):
    """the text methods that can run in a mode, and what is missing for the others"""
    pipe, tables, miss = pipeline_dir(), ngram_tables(), []
    if not pipe: return [], ["the pipeline code (the repository's pipeline/ folder)"]
    ms = list(NGRAM_STUDIES[mode]) if tables else []
    if not tables: miss.append("the n-gram count tables (232 MB, from the archive)")
    if mode == "ref":
        if ref_tables(): ms += TABLE_STUDIES
        else: miss.append("the Quasimodo and ViComTe tables (9 MB, from the archive)")
    else:
        ok, notes = _own_state(); ms += ok; miss += notes
    return ms, miss

def gate_models():
    """The folder of the referent gate's fitted estimator (stageA_*.joblib, stageB.joblib; 150 MB, from the archive):
    WORDCOLOR_GATE_MODELS, else <data>/full/gate_estimator, else the pipeline's norms/estimate/estimator_models."""
    pipe = pipeline_dir()
    for d in ([Path(os.environ["WORDCOLOR_GATE_MODELS"]).expanduser()] if os.environ.get("WORDCOLOR_GATE_MODELS") else []) + [D.data_dir() / "full" / "gate_estimator"] + ([pipe / "norms" / "estimate" / "estimator_models"] if pipe else []):
        if (d / "stageB.joblib").is_file(): return d
    return None

def _subtlex():
    """the SUBTLEX-US file in the norms folder (Setup fetches it), or None"""
    from .norms import NORMS, norms_dir, norm_state
    return norms_dir() / NORMS["zipf"]["file"] if norm_state("zipf") == "present" else None

def _gate_call(*args):
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("_pipeline_gate.py")), *map(str, args)], capture_output=True, text=True, env={**os.environ, **_wn_env()})
    if "@@RESULT@@" not in r.stdout: raise RuntimeError("the referent gate step did not finish: " + (r.stderr.strip().splitlines() or ["no output"])[-1])
    return json.loads(r.stdout.split("@@RESULT@@", 1)[1])

def _wn_env():
    try: wn = D.wordnet(); return {"WORDCOLOR_WN": str(wn.config.data_directory)}
    except Exception: return {}

def _lancaster_visual():
    """{word: Lancaster visual strength} when the sensorimotor norms are in the norms folder (Setup fetches them), else {}"""
    try:
        from .norms import _load
        return _load("sensorimotor")["visual"].dropna().to_dict()
    except Exception: return {}

def gate(words, progress=None):
    """The referent gate, by the dictionary's rule: a noun (①) naming a physical entity (③) that is seen (② visual
    strength). A dictionary word gets the dictionary's own decision. For a word outside it: ① and ③ from the data
    (SUBTLEX-US, Open English WordNet); visual strength from the Lancaster norms when the word has a rating there
    (≥ 3.5, the dictionary's rule), else from the estimator the dictionary was built with; ① / ③ where the data do not
    decide, from the same estimator. The estimator asks three language models, so it needs the GPU.
    → {word: {"gate": True | False | None, "basis", ...}}; None = not decided on this computer, with the reason in
    "why". A word whose labels say "not a physical noun" is outside the gate without any estimate."""
    ws = [_norm(w) for w in words]; out = {}
    R = D.values("ref")
    for w in ws:                                                            # a dictionary word: what the dictionary holds
        d = resolve(w)[0]
        if d is not None: out[w] = dict(gate=d in R.index, basis=(R.at[d, "basis"] if d in R.index and "basis" in R.columns else "dictionary"), dictionary_word=d)
    new = [w for w in ws if w not in out]
    if not new: return out
    pipe, sub = pipeline_dir(), _subtlex()
    miss = ([] if pipe else ["the pipeline code"]) + ([] if sub else ["the SUBTLEX-US file (Setup fetches it)"])
    if miss: return {**out, **{w: dict(gate=None, basis=None, why="the gate needs " + " and ".join(miss)) for w in new}}
    try: lab = _gate_call("labels", pipe, sub, *new)
    except Exception as e: return {**out, **{w: dict(gate=None, basis=None, why=str(e)) for w in new}}
    lanc = _lancaster_visual(); TH = 3.5
    for w in new:
        if lab[w]["joint"] is False: out[w] = dict(lab[w], gate=False, basis="data")
        elif w in lanc and lanc[w] < TH: out[w] = dict(lab[w], gate=False, basis="data", visual=float(lanc[w]), cut_v=TH)          # not seen, whatever ① / ③ are
        elif w in lanc and lab[w]["joint"] is True: out[w] = dict(lab[w], gate=True, basis="data", visual=float(lanc[w]), cut_v=TH)
    need = [w for w in new if w not in out]
    if need:
        try:
            gm = gate_models()
            if not gm: raise ExtraMissing("the gate estimator's fitted models (150 MB, from the archive)")
            lack = _gate_call("needs", "-", gm)                              # before any language model is downloaded
            if lack: raise ExtraMissing("; ".join(lack))
            ans = _gate_answers(need, progress); f = work_dir() / "gate"; f.mkdir(parents=True, exist_ok=True); f = f / "answers.json"; f.write_text(json.dumps(ans))
            g = _gate_call("estimate", pipe, sub, gm, f, *need)["gate"]
            for w in need:
                o = dict(lab[w], **g[w])
                if w in lanc:                                               # here: rated ≥ 3.5 and ① / ③ estimated
                    o.update(visual=float(lanc[w]), cut_v=TH, gate=bool(o["p"] >= o["cut_p"]))
                out[w] = o
        except Exception as e:
            for w in need: out[w] = dict(lab[w], gate=None, basis=None, why=str(e))
    return out

def _ref_gpu(cmd, words, progress, what, extra=()):
    """one referent-mode GPU step of _pipeline_ref_llm.py, in its own folder (the same request → the same folder: a run that was stopped continues)"""
    import hashlib
    W = work_dir() / "ref_llm" / (cmd + "_" + hashlib.sha1(json.dumps(list(words)).encode()).hexdigest()[:12]); W.mkdir(parents=True, exist_ok=True)
    return W, lambda: _ref_gpu_run(cmd, W, words, progress, what, extra)

def _ref_gpu_run(cmd, W, words, progress, what, extra):
    (progress or (lambda *_: None))(what)
    r = subprocess.run([llm_python(), str(Path(__file__).with_name("_pipeline_ref_llm.py")), cmd, str(pipeline_dir()), str(W), *extra, *words], capture_output=True, text=True)
    if "@@RESULT@@" not in r.stdout: raise RuntimeError(f"{what}: the step did not finish: " + (r.stderr.strip().splitlines() or ["no output"])[-1])
    return json.loads(r.stdout.split("@@RESULT@@", 1)[1])

def _gate_answers(words, progress=None):
    """the three language models' answers to the estimator's two rating questions → {model: {word: {vis_expected, phys_p_yes}}}"""
    miss = _llm_state_ref("gate")
    if miss: raise ExtraMissing("the gate estimator's three language models, which need " + "; ".join(miss))
    _, run = _ref_gpu("gate", words, progress, "asking the gate estimator's three language models (a model not on this computer is downloaded first: 14, 14 and 28 GB, one at a time)")
    res = run()
    if res["errors"]: raise RuntimeError("; ".join(res["errors"].values()))
    return res["answers"]

def _run_paik(words, progress=None):
    """Paik et al. for the words → {"paik": {word: r~ | None}} (the mean over the three families, as in the dictionary)"""
    W, run = _ref_gpu("paik", words, progress, "asking the three base language models (Paik; a model not on this computer is downloaded first: 15, 27 and 15 GB, one at a time)", (",".join(LLM_FAMILIES),))
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("_pipeline_text.py")), "countability", str(pipeline_dir()), str(ngram_tables()), str(W / "countability.tsv"), *words], capture_output=True, text=True)
    if r.returncode: raise RuntimeError("the countability table could not be built: " + (r.stderr.strip().splitlines() or ["no output"])[-1])
    res = run(); bad = [f for f in LLM_FAMILIES if "error" in res.get(f, {"error": 1})]
    if bad: raise RuntimeError("; ".join(res[f]["error"] for f in bad if f in res) or "a model family is missing")
    return llm_studies(res, words, "ref", studies=["paik"])

def _llm_state_ref(part="paik"):
    """what is missing for the referent-mode language-model steps (part: "gate" = the estimator's three models, "paik")"""
    pipe = pipeline_dir()
    if not pipe: return ["the pipeline code (the repository's pipeline/ folder)"]
    if not shutil.which("nvidia-smi"): return ["a GPU (NVIDIA, about 40 GB of memory for the largest of the three models)" if part == "gate" else "a GPU (NVIDIA, about 24 GB of memory)"]
    miss = []; need_mem = 36000 if part == "gate" else 20000
    if not (pipe / "llm" / "pins.json").is_file(): miss.append("the pinned model versions (pipeline/work/llm/pins.json)")
    if part == "gate" and not (pipe / "norms/estimate/llm_input_all/fewshot.json").is_file(): miss.append("the estimator's example words (pipeline/work/norms/estimate/llm_input_all/fewshot.json)")
    if part == "gate" and not (pipe / "design/spec/frozen.json").is_file(): miss.append("the recorded model versions (pipeline/work/design/spec/frozen.json)")
    if part == "paik" and not ngram_tables(): miss.append("the n-gram count tables (Paik's countability rule reads them)")
    if part == "paik":
        r = subprocess.run([sys.executable, "-c", "import inflect"], capture_output=True, text=True)
        if r.returncode: miss.append("the inflect package (Paik's plural forms; the dictionary used inflect 7.5.0)")
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout.split()
        if g and max(int(x) for x in g) < need_mem: miss.append(f"a GPU with about {need_mem // 1000} GB of memory (the largest here has {max(int(x) for x in g) // 1000} GB)")
    except Exception: pass
    mods = "transformers, torch" if part == "gate" else "vllm, pandas, pyarrow, scipy"
    r = subprocess.run([llm_python(), "-c", f"import {mods}, shutil, json, os, huggingface_hub as h; from huggingface_hub import constants as c; os.makedirs(c.HF_HUB_CACHE, exist_ok=True); "
                        "print(json.dumps(dict(token=bool(h.get_token()), free=shutil.disk_usage(c.HF_HUB_CACHE).free / 2**30, cache=c.HF_HUB_CACHE)))"], capture_output=True, text=True)
    if r.returncode: return miss + [("transformers and torch" if part == "gate" else "vLLM") + " in the Python that runs the models (WORDCOLOR_LLM_PYTHON)"]
    st = json.loads(r.stdout.strip().splitlines()[-1]); need = 33 if part == "gate" else 31       # the largest model of the step (Qwen2.5-14B-Instruct 29.5 GB; OLMo-2 base 27.2 GB) + 3 GB
    if st["free"] < need: miss.append(f"about {need} GB of free disk space under {st['cache']} ({st['free']:.0f} GB free; models are downloaded one at a time and removed after use)")
    if part == "paik" and not st["token"]: miss.append("a Hugging Face login (hf auth login) with an account that has accepted the licence of meta-llama/Llama-3.1-8B")
    return miss

def hu_ref():
    """The folder for Hu et al.: the network the dictionary was built with (final.pt), pts_in_hull.npy, and U^2-Net
    (u2net.pth, U-2-Net/model/u2net.py) — about 300 MB, from the archive: WORDCOLOR_HU_REF, else <data>/full/hu_ref."""
    d = Path(os.environ.get("WORDCOLOR_HU_REF") or D.data_dir() / "full" / "hu_ref")
    return d if all((d / f).is_file() for f in ("final.pt", "pts_in_hull.npy", "u2net.pth", "U-2-Net/model/u2net.py")) else None

def t2c_ref():
    """The folder of the Text2Colors generator the dictionary was built with (13 MB; build_t2c_ref.py, or the archive):
    WORDCOLOR_T2C_REF, else <data>/full/t2c_ref. None when it is not there."""
    d = Path(os.environ.get("WORDCOLOR_T2C_REF") or D.data_dir() / "full" / "t2c_ref")
    return d if (d / "data/Color-Hex-vf.pth").is_file() and any((d / "models/TPN").glob("*_G_encoder.ckpt")) else None

def _torch_python():
    """True when the Python of the trained models (clip_python: Hu, Text2Colors) has torch and the image packages"""
    return subprocess.run([clip_python(), "-c", "import torch, PIL, pandas, pyarrow, skimage, scipy"], capture_output=True, text=True).returncode == 0

def lindner_ref():
    """The folder of the Lindner reference (every dictionary tile's colour-bin shares, about 3 GB; build_lindner_ref.py,
    or the archive): WORDCOLOR_LINDNER_REF, else <data>/full/lindner_ref. None when it is not there."""
    d = Path(os.environ.get("WORDCOLOR_LINDNER_REF") or D.data_dir() / "full" / "lindner_ref")
    return d if all((d / n).is_file() for n in ("lindner_ref_values.npy", "lindner_ref_cuts.npy", "lindner_ref.json")) else None

def color2vec_tf():
    """The Color2Vec term frequencies of the dictionary run (bandwidth, colour-table sha256 and tf over the ISCC-NBS 267
    units), shipped in the dictionary files: <data>/color2vec_tf.json. None when it is not there."""
    f = D.data_dir() / "color2vec_tf.json"
    return f if f.is_file() else None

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

def llm_studies(res, words, mode="assoc", suffix="", studies=None):
    """the families' 11-colour tables → per study and word, the mean over families of r~ (a family without a value for
    the word is left out of the mean, as in the dictionary; no family with a value → None)"""
    out = {}
    for s in studies or LLM_STUDIES:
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
    if not hu_ref(): notes.append("hu2022: needs the trained network and U^2-Net (about 300 MB, from the archive)")
    elif not _torch_python() or subprocess.run([clip_python(), "-c", "import cv2"], capture_output=True).returncode: notes.append("hu2022: needs torch, scikit-image and OpenCV (opencv-python-headless) in the Python that runs it (WORDCOLOR_CLIP_PYTHON)")
    else: ok.append("hu2022")
    if not t2c_ref(): notes.append("text2colors: needs the trained generator (13 MB, from the archive)")
    elif not (pipe / "ext/text2colors/Text2Colors/solver.py").is_file(): notes.append("text2colors: needs the authors' code (pipeline/work/ext/text2colors/Text2Colors)")
    elif not _torch_python(): notes.append("text2colors: needs torch and scikit-image in the Python that runs it (WORDCOLOR_CLIP_PYTHON)")
    else: ok.append("text2colors")
    if lindner_ref(): ok.append("lindner")
    else: notes.append("lindner: needs the reference of all dictionary tiles (about 3 GB, from the archive)")
    if not color2vec_tf(): notes.append("color2vec: needs the dictionary's term frequencies (data/color2vec_tf.json)")
    elif not (pipe / "ext/iscc_nbs/iscc_nbs_267.tsv").is_file(): notes.append("color2vec: needs the ISCC-NBS centroid table (pipeline/work/ext/iscc_nbs)")
    elif subprocess.run([pipeline_python(), "-c", "import sklearn"], capture_output=True).returncode: notes.append("color2vec: needs scikit-learn in the pipeline Python")
    else: ok.append("color2vec")
    return ([m for m in IMAGE_STUDIES if m in ok] if not miss else []), miss, notes

def clip_python():
    """The Python with torch for the trained models (Hu, Text2Colors, Word2Color): WORDCOLOR_CLIP_PYTHON, else the Python the module runs in."""
    return os.environ.get("WORDCOLOR_CLIP_PYTHON") or sys.executable

def _image_state_ref():
    """referent mode: the image group is GenColor (image generation on the GPU)"""
    g = _gencolor_state()
    return (["gencolor"], [], []) if not g else ([], g, [])

def _gencolor_state():
    """what is missing for GenColor (image generation on the GPU)"""
    pipe = pipeline_dir()
    if not pipe: return ["the pipeline code"]
    if not shutil.which("nvidia-smi"): return ["a GPU for GenColor (NVIDIA, about 24 GB of memory)"]
    r = subprocess.run([llm_python(), "-c", "import diffusers, transformers, torch, torchvision, skimage, sklearn, scipy, pandas, shutil, json, huggingface_hub as h; from huggingface_hub import constants as c; import os; os.makedirs(c.HF_HUB_CACHE, exist_ok=True); "
                        "print(json.dumps(dict(token=bool(h.get_token()), free=shutil.disk_usage(c.HF_HUB_CACHE).free / 2**30, cache=c.HF_HUB_CACHE)))"], capture_output=True, text=True)
    if r.returncode: return ["diffusers, transformers, torchvision, scikit-image and scikit-learn in the Python that runs the models (WORDCOLOR_LLM_PYTHON)"]
    st = json.loads(r.stdout.strip().splitlines()[-1]); miss = []
    if not st["token"]: miss.append("a Hugging Face login with an account that has accepted the licence of stabilityai/stable-diffusion-3-medium-diffusers")
    if st["free"] < 25: miss.append(f"about 25 GB of free disk space under {st['cache']} ({st['free']:.0f} GB free) for the image models of GenColor")
    return miss

def _run_gencolor(words, progress=None):
    """GenColor for the words (50 generated images each) → {"q": {word: [11 numbers] | None}}"""
    W, run = _ref_gpu("gencolor", words, progress, "generating 50 images per word (GenColor; the image models, about 20 GB, are downloaded first when they are not on this computer)")
    res = run()
    if "error" in res: raise RuntimeError(res["error"])
    r = subprocess.run([llm_python(), str(Path(__file__).with_name("_pipeline_ref_llm.py")), "gencolor_q", str(pipeline_dir()), res["folder"], *words], capture_output=True, text=True)
    if "@@RESULT@@" not in r.stdout: raise RuntimeError("the GenColor table step did not finish: " + (r.stderr.strip().splitlines() or ["no output"])[-1])
    return {"q": json.loads(r.stdout.split("@@RESULT@@", 1)[1])}

def _run_image_ref(words, studies, progress=None):
    """referent-mode image group: GenColor"""
    out = {}
    if "gencolor" in studies:
        try: out["gencolor"] = _run_gencolor(words, progress)
        except Exception as e: out["gencolor"] = {"error": str(e)}
    return out

def capabilities():
    """What this computer can compute for a new word: one row per group and mode — the methods that can run, what is
    missing, and which methods of the group are left out."""
    rows = []
    for mode in ("assoc", "ref"):
        ms, miss = _text_state(mode)
        rows.append(dict(group="txt", mode=mode, methods=ms, ready=bool(ms), missing=miss, notes=[f"not run: {m}" for m in miss] if ms else []))
        if mode == "assoc":
            ms, miss, notes = _image_state(); rows.append(dict(group="img", mode=mode, methods=ms, ready=bool(ms), missing=miss, notes=notes))
        else: ms, miss, notes = _image_state_ref(); rows.append(dict(group="img", mode=mode, methods=ms, ready=bool(ms), missing=miss, notes=notes))
        if mode == "assoc":
            miss = _llm_state(); rows.append(dict(group="llm", mode=mode, methods=LLM_STUDIES if not miss else [], ready=not miss, missing=miss, notes=[]))
        else: miss = _llm_state_ref("paik"); rows.append(dict(group="llm", mode=mode, methods=["paik"] if not miss else [], ready=not miss, missing=miss, notes=[]))
    return rows

def _step(args, cwd, what):
    r = subprocess.run([pipeline_python(), *map(str, args)], cwd=str(cwd), capture_output=True, text=True)
    if r.returncode: raise RuntimeError(f"{what} did not finish: " + ((r.stderr or r.stdout).strip().splitlines() or ["no output"])[-1])
    return r

def _run_image(words, studies, progress=None, mode="assoc"):
    """Capture one result page per word (words already captured are not captured again), run the pipeline's image steps
    on the captures, and return {study: {word: [11 numbers] | None}}. The captures stay in work_dir()/image/shots."""
    import pandas as pd
    pipe = pipeline_dir(); img = pipe / "image"; cap = pipe.parent / "capture_pkg"; W = work_dir() / "image"; W.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda *_: None)
    say("capturing the result page" + ("s" if len(words) > 1 else ""))
    r = _step(["capture.py", "--words", ",".join(w.replace(" ", "_") for w in words), "--out", W / "shots"], cap, "the capture")
    log = W / "capture_log.txt"
    said = (r.stdout or "") + (r.stderr or "") if r is not None else ""
    with log.open("a") as f: f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {', '.join(words)}\n{said}")
    shot = lambda w: any((W / "shots").glob(f"??/{w.replace(' ', '_')}.json"))
    missing = [w for w in words if not shot(w)]                             # the capture step can stop without an error (disk, block page)
    why = [l.strip() for l in said.splitlines() if "STORAGE PROBLEM" in l or "stopping" in l.lower()]
    page = [s for s in studies if s in PAGE_STUDIES + ["hu2022"]]
    out = {"_capture": {"missing": list(missing), "why": (why[-1] if why else f"see {log}")}} if missing else {}
    if len(missing) == len(words):                                          # no page: the page methods are not run; Text2Colors reads the word itself
        out.update({s: {"q": {}, "not_run": list(words)} for s in page})
        if "text2colors" in studies: out.update(_run_t2c(words, W))
        return out
    say("reading the page"); _step(["extract.py", "--roots", W / "shots", "--out", W / "pre", "--workers", 2], img, "the extraction")
    args = ["to_q.py", "--pre", W / "pre", "--out", W / "studies"]
    if "lin2013" in studies:
        _step(["lin2013.py", "hist", "--roots", W / "shots", "--out", W / "pre_lin", "--workers", 2], img, "the Lin et al. step")
        _step(["lin2013.py", "p", "--pre", W / "pre_lin", "--model", pipe / "ext/c3/c3_data.json", "--out", W / "lin.parquet"], img, "the Lin et al. step"); args += ["--lin", W / "lin.parquet"]
    if "compsyn" in studies:
        _step(["compsyn_method.py", "--roots", W / "shots", "--out", W / "pre_compsyn", "--workers", 2], img, "the comp-syn step"); args += ["--compsyn", W / "pre_compsyn"]
    if "color2vec" in studies:                                              # the dictionary's bandwidth and term frequencies; only the words asked now
        try:
            say("segmenting the page's pictures (Color2Vec)"); tf = color2vec_tf(); h = json.loads(tf.read_text())["bandwidth"]
            wf = W / "color2vec_words.txt"; wf.write_text("".join(w.replace(" ", "_") + "\n" for w in words if w not in missing))
            _step(["color2vec.py", "pre", "--roots", W / "shots", "--bandwidth", h, "--out", W / "pre_color2vec", "--workers", 2, "--words", wf], img, "the Color2Vec step")
            _step(["color2vec.py", "table", "--pre", W / "pre_color2vec", "--out", W / "color2vec.parquet", "--tf-in", tf, "--words", wf], img, "the Color2Vec step")
            T = pd.read_parquet(W / "color2vec.parquet").set_index("word")[COLOURS].astype(float)
            out["color2vec"] = {"q": {w: (None if w.replace(" ", "_") not in T.index or not np.isfinite(T.loc[w.replace(" ", "_")]).all() else [float(x) for x in T.loc[w.replace(" ", "_")]]) for w in words}}
        except Exception as e: out["color2vec"] = {"error": f"the Color2Vec step did not finish: {e}"}
    if "lindner" in studies:
        say("ranking the page's colours against the dictionary's (Lindner)")
        _step([Path(__file__).with_name("_pipeline_lindner.py"), pipe, lindner_ref(), W / "pre", W / "lindner", *[w.replace(" ", "_") for w in words]], img, "the Lindner step")
        args += ["--lindner", W / "lindner"]
    say("turning colours into the 11 colour terms"); _step(args, img, "the table step")
    if "hu2022" in studies:                                                 # the dictionary's network read out on this page
        try:
            say("reading the page with the colorization network (Hu)")
            r = subprocess.run([clip_python(), str(Path(__file__).with_name("_pipeline_hu.py")), str(pipe), str(hu_ref()), str(W / "shots"), str(W / "hu"), *words], capture_output=True, text=True)
            if "@@RESULT@@" not in r.stdout: raise RuntimeError(((r.stderr or r.stdout).strip().splitlines() or ["no output"])[-1])
            out["hu2022"] = {"q": json.loads(r.stdout.split("@@RESULT@@", 1)[1])}
        except Exception as e: out["hu2022"] = {"error": f"the Hu step did not finish: {e}"}
    if "text2colors" in studies: out.update(_run_t2c(words, W))
    for s in [s for s in studies if s not in ("text2colors", "hu2022", "color2vec")]:
        f = W / "studies" / mode / f"img__{s}.parquet"
        if not f.is_file(): out[s] = {"error": "the step wrote no table"}; continue
        T = pd.read_parquet(f).set_index("word")[COLOURS].astype(float)
        out[s] = {"q": {w: (None if w.replace(" ", "_") not in T.index or not np.isfinite(T.loc[w.replace(" ", "_")]).all() else [float(x) for x in T.loc[w.replace(" ", "_")]]) for w in words}}
    for s in PAGE_STUDIES + ["hu2022"]:                                     # a word whose page was not captured has no run for the page methods (not "no value")
        if s in out and "q" in out[s]: out[s]["not_run"] = list(missing)
    return out

def _run_t2c(words, W):
    """Text2Colors: the word itself → 10 palettes from the trained generator; a word with a token the generator never saw has no value"""
    import pandas as pd
    try:
        wf = W / "t2c_words.txt"; wf.write_text("\n".join(words) + "\n")
        for a in (["generate", "--run", t2c_ref(), "--words", wf, "--out", W / "t2c_pre", "--device", "cpu"], ["table", "--pre", W / "t2c_pre", "--out", W / "t2c.parquet"]):
            r = subprocess.run([clip_python(), "text2colors_run.py", *map(str, a)], cwd=str(pipeline_dir() / "image"), capture_output=True, text=True)
            if r.returncode: raise RuntimeError(((r.stderr or r.stdout).strip().splitlines() or ["no output"])[-1])
        T = pd.read_parquet(W / "t2c.parquet").set_index("word")[COLOURS].astype(float)
        return {"text2colors": {"q": {w: (None if w not in T.index or not np.isfinite(T.loc[w]).all() else [float(x) for x in T.loc[w]]) for w in words}}}
    except Exception as e: return {"text2colors": {"error": f"the Text2Colors step did not finish: {e}"}}

def _run_text(words, mode, studies):
    pipe, tables = pipeline_dir(), ngram_tables()
    if not pipe or not studies: raise ExtraMissing("Computing a new word with the text group needs " + " and ".join(_text_state(mode)[1]) + ".")
    own = [s for s in studies if s in OWN_STUDIES]; studies = [s for s in studies if s not in OWN_STUDIES]; more = _run_own(words, own) if own else {}
    if not studies: return more
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("_pipeline_text.py")), str(pipe), str(tables or ""), mode, ",".join(studies), *words],
                       capture_output=True, text=True, env={**os.environ, "WORDCOLOR_REF_TABLES": str(ref_tables() or "")})
    if "@@RESULT@@" not in r.stdout: raise RuntimeError("the pipeline's text step did not finish: " + (r.stderr.strip().splitlines() or ["no output"])[-1])
    return {**json.loads(r.stdout.split("@@RESULT@@", 1)[1]), **more}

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
    out, basis = {}, {}
    if mode == "ref":                                                       # the gate first: a word outside it has no referent value, as in the dictionary
        say("checking the referent gate"); G = gate(ws, progress)
        for w in list(ws):
            g = G[w]
            if g["gate"] is False:
                out[w] = Value(word=w, mode=mode, status="no_referent_value", query=w, source="computed_here", basis=g["basis"], message=_MSG["no_referent_value"].format(w=w)); _keep(out[w]); ws.remove(w)
            elif g["gate"] is None:                                         # the referent question is asked only of words the gate admits
                why = g["why"].replace("the gate needs ", "needs ")
                out[w] = Value(word=w, mode=mode, status="gate_unknown", query=w, source="computed_here", message=_MSG["gate_unknown"].format(w=w, why=why)); _keep(out[w]); ws.remove(w)
            else: basis[w] = g["basis"]
        notes = list(dict.fromkeys(notes))
        if not ws: return out
    for g, run in (("txt", lambda ms: _run_text(ws, mode, ms)), ("img", lambda ms: _run_image(ws, ms, progress) if mode == "assoc" else _run_image_ref(ws, ms, progress))):
        r = caps[g]
        if not r["ready"]: notes.append(f"{g} group not run ({'; '.join(r['missing'])})"); continue
        if g == "txt": say("looking the word" + ("s" if len(ws) > 1 else "") + " up in the book counts")
        try: res = run(r["methods"])
        except Exception as e: notes.append(f"{g} group not run ({e})"); continue
        cap_ = res.pop("_capture", None)
        for s, o in res.items():
            if "error" in o: notes.append(f"{s}: not run ({o['error']})"); continue
            study_r[s] = {w: residual(mode, f"{g}__{s}", o["q"].get(w)) for w in ws if w not in o.get("not_run", ())}
        if cap_:                                                            # one note for the page methods, with the capture's reason
            nr = [s for s, o in res.items() if o.get("not_run")]
            notes.append(f"image methods on the result page ({', '.join(nr)}): not run for {', '.join(cap_['missing'])} (page not captured: {cap_['why']})")
        notes += r["notes"]
    r = caps["llm"]
    if r["ready"]:
        try:
            if mode == "ref": study_r.update(_run_paik(ws, progress))
            else: study_r.update(_run_llm(ws, progress)["words"]); notes.append("Zhang's value for a word depends in part on the other words asked in the same prompt")
        except Exception as e: notes.append(f"llm group not run ({e})")
    else: notes.append(f"llm group not run ({'; '.join(r['missing'])})")
    if not study_r: raise ExtraMissing("No method could be run: " + "; ".join(notes))
    none = [w for w in ws if not any(w in study_r[s] for s in study_r)]       # no method was run for this word: it gets no value and is not kept
    if none: notes.append(f"no method was run for {', '.join(none)}; not computed")
    for w in [w for w in ws if w not in none]:
        v, raw = _value(w, mode, {s: study_r[s][w] for s in study_r if w in study_r[s]}, "Computed on this computer", notes); v.basis = basis.get(w); _keep(v, raw); out[w] = v
    return out

def _value(w, mode, sr, how, notes=(), source="computed_here"):
    """(Value, value before normalisation) of `w` from {method: r~ | None}: the methods given are the ones that were run"""
    c = combine(mode, sr); keep = frozenset(sr); allm = methods(mode); ran = sorted({allm[m] for m in keep})
    v = Value(word=w, mode=mode, status=c["status"], query=w, S=c["S"], U=c["U"], n_groups=c["n_groups"], groups=c["groups"],
              methods_used=c["methods_used"], source=source, dist=c["dist"],
              S_pct=_pct(mode, keep, "S", c["S"]), U_pct=_pct(mode, keep, "U", c["U"]),
              methods={m: (None if r is None else dict(zip(COLOURS, map(float, r)))) for m, r in sr.items()},
              message=f"{how} with {len(keep)} methods of {len(ran)} groups ({', '.join(ran)}); a value from {c['n_groups']} group" + ("s" if c["n_groups"] != 1 else "")
                      + f" and {sum(r is not None for r in sr.values())} methods ({', '.join(sorted(m for m, r in sr.items() if r is not None)) or 'none'}). " + " ".join(n + "." for n in notes))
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
                res = _run_image([q], r["methods"], progress); cap_ = res.pop("_capture", None)
                for s, o in res.items():
                    if "error" in o: notes.append(f"{s}: not run ({o['error']})"); continue
                    if q in o.get("not_run", ()): continue
                    sr[s] = residual("assoc", f"img__{s}", o["q"].get(q))
                if cap_: notes.append(f"image methods on the result page ({', '.join(s for s, o in res.items() if o.get('not_run'))}): not run (page not captured: {cap_['why']})")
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
