"""Shared pieces of the LLM group: model families and pinned revisions, word lists, the frozen 3D LUT, prompt formatting, and three engines
with one interface — vLLM (server, preferred), Hugging Face transformers (server fallback), and a mock engine for the
local format test. Every call states its decoding settings explicitly (temperature, top_p, top_k off, repetition
penalty 1), so no model default (Qwen2.5: top_k 20, repetition penalty 1.05) applies silently. vLLM is required on the
server; the HF engine runs only when --engine hf is given explicitly.
Also: atomic outputs with a .done marker per unit (resume judges by the marker), claim directories so two GPU
processes share the repeats, a frozen run config, a disk guard, and an environment record.
Usage on the server:  python3 common.py pin <family>          → resolves, checks and prints the pinned revisions
                      python3 common.py env <out dir> <files…>  → env.json (vllm, torch, CUDA, GPU, input-file hashes)
                      python3 common.py clean-claims <dir>      → removes claims without a .done (only when nothing runs)"""
import gzip, hashlib, json, os, re, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent; W = HERE.parent; V2 = W.parent
C11 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
SEED = 20261019

# ---------- model families: instruct models for Zhang · Mukherjee · sense selection, base for Paik ----------
FAMILIES = {
    "qwen":  {"instruct": "Qwen/Qwen2.5-7B-Instruct", "base": "Qwen/Qwen2.5-7B"},
    "olmo":  {"instruct": "allenai/OLMo-2-1124-7B-Instruct", "base": "allenai/OLMo-2-1124-7B"},
    "llama": {"instruct": "meta-llama/Llama-3.1-8B-Instruct", "base": "meta-llama/Llama-3.1-8B"},
}
KNOWN_PINS = {                                   # pinned revisions (frozen.json); others pinned at first download
    "meta-llama/Llama-3.1-8B": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
    "meta-llama/Llama-3.1-8B-Instruct": "0e9e39f249a16976918f6564b8830bc894c89659",
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
}
PINS = HERE / "pins.json"                       # models live in the project-only cache $HF_HUB_CACHE (~/wc-hf-cache): the
                                                # shared ~/.cache/huggingface (other projects; the pre-existing Qwen) is never used

def pin(family):
    """revision (commit sha) for each model of a family: a known pin, else the hub's current sha, recorded once."""
    pins = json.loads(PINS.read_text()) if PINS.exists() else {}
    for role, repo in FAMILIES[family].items():
        if repo in pins: continue
        if repo in KNOWN_PINS: pins[repo] = KNOWN_PINS[repo]
        else:
            from huggingface_hub import HfApi
            pins[repo] = HfApi().model_info(repo).sha
    res = {r: pins.get(r) for r in FAMILIES[family].values()}
    bad = [r for r, s in res.items() if not (isinstance(s, str) and re.fullmatch(r"[0-9a-f]{40}", s))]
    if bad: raise SystemExit(f"revision could not be resolved for {bad} — stopping (no unpinned download)")
    write_atomic(PINS, json.dumps(pins, indent=1)); return res

def model_tag(repo): return repo.split("/")[-1]

# ---------- words ----------
def lexicon():
    return pd.read_csv(W / "lexicon/lexicon_words.csv", keep_default_na=False).word.tolist()
def capture_order():
    return [w for w in (V2 / "capture_pkg/words.txt").read_text().split("\n") if w]
def items_from(path=None):
    """(id, text) items: the dictionary by default; a CSV with columns id,text otherwise (e.g. sense items)."""
    if path is None: return [(w, w) for w in lexicon()]
    d = pd.read_csv(path, keep_default_na=False, dtype=str); return list(zip(d["id"], d["text"]))

# ---------- frozen 3D LUT (sha in frozen.json) ----------
import sys as _sys; _sys.path.insert(0, str(W / "lut"))
from frozen import lut, patch_rule                                      # noqa: E402  (the one shared LUT reader · patch rule)

def uw71():
    """UW-71 patches in colour_index order: hex as given to the model (as the authors' code does), and the patch colour
    for the LUT from the float r255/g255/b255 columns — the same rule as the gpt-cca reference in build_inputs.py
    (one rule for the same 71 patches)."""
    c = pd.read_csv(W / "ext/gptcca/gpt-cca-main/data/UW71coordinates_long.csv", keep_default_na=False).sort_values("color_index")
    hexes = c.color_hex.str.lower().tolist(); rgb = c[["r255", "g255", "b255"]].astype(float).to_numpy()
    assert len(set(hexes)) == 71; return hexes, rgb

# ---------- engines ----------
class Engine:
    """generate(prompts, temperature, top_p, max_tokens, seeds) → texts;  score(prefixes, continuations) → Σ log p of each
    continuation's tokens given its prefix (prefix "" = start of text)."""
    tok = None
    def chat(self, user, system=None):
        """final prompt string through the model's own chat template; a system turn only when one is given. The exact
        strings are written to each run's meta file (Llama 3.1's template inserts a fixed default date)."""
        m = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

# GPU memory share for vLLM: the server is shared with other projects, so vLLM must not take the default 0.9 of a card;
# 0.85 still leaves about 24 GB of KV cache for a 7–8B bf16 model on a 48 GB A6000. Override: WC_GPU_UTIL.
GPU_UTIL = float(os.environ.get("WC_GPU_UTIL", "0.85"))
# context length: the longest prompt (85 items with definitions, about 1.5k tokens) + the 4096-token answer cap fit in
# 8192; without a limit vLLM reserves each model's full context (Llama 3.1: 131k) and may fail to start.
# A model trained on a shorter context keeps its own (OLMo-2: 4096; stretching it would change the model), and the
# answer cap shrinks to the room left after the prompt.
MAX_MODEL_LEN = 8192
class VLLMEngine(Engine):
    def __init__(self, repo, revision):
        from vllm import LLM
        from transformers import AutoConfig
        own = getattr(AutoConfig.from_pretrained(repo, revision=revision), "max_position_embeddings", None)
        self.max_len = min(MAX_MODEL_LEN, int(own)) if own else MAX_MODEL_LEN
        print(f"context: {self.max_len} tokens (model's own {own})", flush=True)
        self.llm = LLM(model=repo, revision=revision, tokenizer_revision=revision, dtype="bfloat16", seed=SEED,
                       enable_prefix_caching=True, generation_config="vllm",   # ignore the model's generation_config.json
                       gpu_memory_utilization=GPU_UTIL, max_model_len=self.max_len)
        self.tok = self.llm.get_tokenizer()
    def ids(self, prompts):
        """token ids of chat-template strings without adding special tokens again: the template already carries BOS
        (Llama), so passing the string would give a double BOS. Same tokenisation as the HF engine."""
        return [{"prompt_token_ids": self.tok(p, add_special_tokens=False).input_ids} for p in prompts]
    def generate(self, prompts, temperature, top_p, max_tokens, seeds):
        from vllm import SamplingParams
        ids = self.ids(prompts)
        sp = [SamplingParams(n=1, temperature=temperature, top_p=top_p, top_k=-1, min_p=0.0, repetition_penalty=1.0,
                             presence_penalty=0.0, frequency_penalty=0.0, seed=int(s),
                             max_tokens=min(max_tokens, self.max_len - len(i["prompt_token_ids"]))) for s, i in zip(seeds, ids)]
        out = self.llm.generate(ids, sp, use_tqdm=False)
        return [o.outputs[0].text for o in out], [len(o.outputs[0].token_ids) for o in out], [o.outputs[0].finish_reason for o in out]
    def score(self, prefixes, continuations):
        from vllm import SamplingParams
        texts, cut = [], []
        for p, c in zip(prefixes, continuations):
            ids_p = self.tok(p, add_special_tokens=False).input_ids if p else []
            ids = self.tok(p + c, add_special_tokens=False).input_ids
            assert ids[:len(ids_p)] == ids_p, "prefix tokenisation changed at the boundary"
            bos = [self.tok.bos_token_id] if self.tok.bos_token_id is not None and not p else []
            texts.append({"prompt_token_ids": bos + ids}); cut.append(len(bos) + len(ids_p))
        out = self.llm.generate(texts, SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0), use_tqdm=False)
        res = []
        for o, k, t in zip(out, cut, texts):
            lp = o.prompt_logprobs; ids = t["prompt_token_ids"]
            res.append(float(sum(lp[i][ids[i]].logprob for i in range(max(k, 1), len(ids)))))
        return res

class HFEngine(Engine):
    def __init__(self, repo, revision):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision); self.tok.padding_side = "left"
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        self.m = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch.bfloat16, device_map="auto").eval()
    def generate(self, prompts, temperature, top_p, max_tokens, seeds, batch=16):
        texts, ntok, fin = [], [], []
        for i in range(0, len(prompts), batch):
            enc = self.tok(prompts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(self.m.device)
            self.torch.manual_seed(int(seeds[i]))
            kw = dict(do_sample=temperature > 0, max_new_tokens=max_tokens, top_k=0, repetition_penalty=1.0, pad_token_id=self.tok.pad_token_id)
            if temperature > 0: kw.update(temperature=temperature, top_p=top_p)
            with self.torch.no_grad(): out = self.m.generate(**enc, **kw)
            for o in out[:, enc.input_ids.shape[1]:]:
                o = [t for t in o.tolist() if t != self.tok.pad_token_id]
                texts.append(self.tok.decode(o, skip_special_tokens=True)); ntok.append(len(o))
                fin.append("stop" if self.tok.eos_token_id in o or len(o) < max_tokens else "length")
        return texts, ntok, fin
    def score(self, prefixes, continuations, batch=32):
        res = []
        for p, c in zip(prefixes, continuations):
            ids_p = self.tok(p, add_special_tokens=False).input_ids if p else []
            ids = self.tok(p + c, add_special_tokens=False).input_ids
            assert ids[:len(ids_p)] == ids_p, "prefix tokenisation changed at the boundary"
            bos = [self.tok.bos_token_id] if self.tok.bos_token_id is not None and not p else []
            x = self.torch.tensor([bos + ids], device=self.m.device); k = len(bos) + len(ids_p)
            with self.torch.no_grad(): lp = self.torch.log_softmax(self.m(x).logits[0].float(), -1)
            res.append(float(sum(lp[i - 1, x[0, i]].item() for i in range(max(k, 1), x.shape[1]))))
        return res

class MockEngine(Engine):
    """local format test only: deterministic fake answers in the formats the parsers must handle (some invalid)."""
    class _Tok:
        eos_token = "<eos>"
        def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True):
            return "".join(f"<{x['role']}>{x['content']}</{x['role']}>" for x in m) + "<assistant>"
    def __init__(self, repo="mock", revision="0"):
        self.tok = self._Tok(); self.rng = np.random.default_rng(0)
    def generate(self, prompts, temperature, top_p, max_tokens, seeds):
        out = []
        for p in prompts:
            if "Answer with only the number" in p:                              # Mukherjee
                out.append(self.rng.choice([f"{self.rng.random():.3f}", "Rating: 0.42", "high", "1.7", "0."], p=[.83, .07, .05, .03, .02]))
            else:                                                               # Zhang: numbered list
                n = len(re.findall(r"^\d+\. ", p, re.M)); lines = []
                for k in range(1, n + 1):
                    r = self.rng.random()
                    if r < 0.03: continue                                       # omitted
                    if r < 0.05: lines.append(f"[{k}: x]: (300, 1, 2)"); continue  # out of range
                    lines.append(f"[{k}: x]: ({self.rng.integers(256)}, {self.rng.integers(256)}, {self.rng.integers(256)})")
                out.append("\n".join(lines))
        fin = ["length" if o == "0." else "stop" for o in out]                    # "0." stands for a cut answer
        return out, [len(o) // 4 for o in out], fin
    def score(self, prefixes, continuations):
        return [float(-len(c) - self.rng.random() * 3) for c in continuations]

def engine(kind, repo, revision):
    return {"vllm": VLLMEngine, "hf": HFEngine, "mock": MockEngine}[kind](repo, revision)
def default_engine():
    """vLLM only: no silent fallback to the HF engine, which would make Zhang take weeks. The HF engine
    runs only when --engine hf is given on purpose."""
    try:
        import vllm  # noqa: F401
        return "vllm"
    except ImportError:
        raise SystemExit("vLLM is not importable in this Python — activate the project venv (install_vllm_server.sh), or pass --engine hf on purpose")

# ---------- outputs: atomic files, .done markers, claims, frozen config, disk guard ----------
def write_atomic(path, data):
    """bytes / str to path via a temporary file, fsync and rename: a crash never leaves a partial file under the name."""
    path = Path(path); tmp = path.with_name(f"{path.name}.{os.getpid()}.part")   # per process: two GPU workers never share a temp file
    with open(tmp, "wb") as f:
        f.write(data.encode() if isinstance(data, str) else data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
def parquet_atomic(df, path):
    import io; b = io.BytesIO(); df.to_parquet(b); write_atomic(path, b.getvalue())
def write_gz_jsonl(path, rows):
    data = gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()); write_atomic(path, data)
def done(path): return Path(str(path) + ".done").exists()
def mark_done(path, stats=None):
    """the unit is finished only when this marker exists — written after the raw file and the parquet (resume rule)."""
    write_atomic(Path(str(path) + ".done"), json.dumps(stats or {}))
def claim(out, key):
    """atomic claim of one unit (repeat / part) so two GPU processes never do the same unit."""
    try: os.mkdir(Path(out) / f".claim_{key}"); return True
    except FileExistsError: return False
def clean_claims(out):
    """remove claims whose unit has no .done (left by a crash). Run only when no worker of the family is running."""
    n = 0
    for c in Path(out).glob(".claim_*"):
        key = c.name[len(".claim_"):]
        if not any(Path(out).glob(f"*{key}*.done")): shutil.rmtree(c, ignore_errors=True); n += 1
    return n
def frozen_config(out, cfg):
    """the run configuration (prompts, decoding, caps) is written on the first run and must be identical on every resume:
    a changed setting stops the run instead of mixing two configurations in one output folder."""
    f = Path(out) / "config.json"
    if f.exists():
        old = json.loads(f.read_text()); diff = {k for k in cfg if k not in ("engine",) and old.get(k) != cfg[k]}
        if diff: raise SystemExit(f"run configuration differs from the frozen {f}: {sorted(diff)} — use a new output folder")
    else: write_atomic(f, json.dumps(cfg, indent=1, ensure_ascii=False))
MIN_FREE_GB = float(os.environ.get("WC_MIN_FREE_GB", "10"))
def disk_guard(path):
    """stop before the disk fills: outputs are small, so 10 GB free is far more than one unit needs."""
    free = shutil.disk_usage(Path(path)).free / 2**30
    if free < MIN_FREE_GB: raise SystemExit(f"only {free:.1f} GB free under {path} — stopping before the disk fills")

def env_record(out, files):
    """env.json: package versions, CUDA, GPU and sha256 of the input files."""
    rec = {"python": sys.version.split()[0]}
    for m in ("vllm", "torch", "transformers", "huggingface_hub", "wn", "pandas", "numpy"):
        try: rec[m] = __import__(m).__version__
        except Exception: rec[m] = None
    try:
        import torch; rec["cuda"] = torch.version.cuda; rec["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception: pass
    rec["HF_HUB_CACHE"] = os.environ.get("HF_HUB_CACHE"); rec["inputs"] = {}
    for f in list(files) + [str(W / "lexicon/lexicon_words.csv"), str(W / "lut/data/lut_merged.npz"),
                            str(W / "ext/gptcca/gpt-cca-main/data/UW71coordinates_long.csv")]:
        p = Path(f); rec["inputs"][str(f)] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    Path(out).mkdir(parents=True, exist_ok=True); write_atomic(Path(out) / "env.json", json.dumps(rec, indent=1))
    return rec

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "pin": print(json.dumps(pin(sys.argv[2]), indent=1))
    elif len(sys.argv) >= 3 and sys.argv[1] == "env": print(json.dumps(env_record(sys.argv[2], sys.argv[3:]), indent=1))
    elif len(sys.argv) == 3 and sys.argv[1] == "clean-claims": print(f"removed {clean_claims(sys.argv[2])} stale claims in {sys.argv[2]}")
    else: sys.exit("usage: python3 common.py pin <qwen|olmo|llama> | env <out> <files…> | clean-claims <dir>")
