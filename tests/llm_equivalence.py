"""Run by test_extra.py in a separate process: the pipeline's Zhang loop asked one repeat at a time and the runner's
batched way write the same files, with an engine whose answer depends only on the prompt and the seed (as a model's
sampled answer does). Also: a stopped run resumes, and a finished family loads no model.
    python llm_equivalence.py <pipeline work folder> <scratch folder>"""
import argparse, gzip, hashlib, json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd
work, S = sys.argv[1], Path(sys.argv[2]).resolve(); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "wordcolor"))
os.environ.update(WORDCOLOR_LLM_ENGINE="mock", WORDCOLOR_LLM_K="7", WORDCOLOR_LLM_TOGETHER="3")
import _pipeline_llm as P
llm, C = P._pipeline(work); import zhang as Z
loads, sizes = [], []
class Fake(C.MockEngine):
    def __init__(self, *a): super().__init__(); loads.append(1)
    def generate(self, prompts, t, p, m, seeds):
        sizes.append(len(prompts)); out = []
        for pr, s in zip(prompts, seeds):
            rng = np.random.default_rng(int(hashlib.sha256(f"{pr}|{s}|{t}".encode()).hexdigest(), 16) % 2**32)
            if "numbered" in pr or re.search(r"^\d+\. ", pr, re.M):
                n = len(re.findall(r"^\d+\. ", pr, re.M)); out.append("\n".join(f"[{k}: x]: ({rng.integers(256)}, {rng.integers(256)}, {rng.integers(256)})" for k in range(1, n + 1) if rng.random() > 0.05))
            else: out.append(f"{rng.random():.3f}")
        return out, [len(o) // 4 for o in out], ["stop"] * len(out)
C.engine = lambda *a: Fake()
words = [f"newword{i}" for i in range(90)]                                   # 90 words: two prompts per repeat
out = S / "batched"; P.prepare(work, out, words); assert len(pd.read_csv(out / "items_zhang.csv")) == 170
repo = C.FAMILIES["qwen"]["instruct"]; rev = json.loads(C.PINS.read_text())[repo]
Z.run(argparse.Namespace(out=str(S / "direct"), items=str(out / "items_zhang.csv"), k=7, model=repo, revision=rev, engine="mock", format_check=0))
direct_sizes = list(sizes); sizes.clear(); C.engine = lambda *a: Fake()
P.family(work, out, "qwen")
def same():
    a, b = S / "direct", out / "qwen" / "zhang"
    for r in range(7):
        assert pd.read_parquet(a / f"rep_{r:03d}.parquet").equals(pd.read_parquet(b / f"rep_{r:03d}.parquet")), r
        assert gzip.open(a / f"rep_{r:03d}.raw.jsonl.gz").read() == gzip.open(b / f"rep_{r:03d}.raw.jsonl.gz").read(), r
        da, db = (json.loads(Path(str(x / f"rep_{r:03d}.parquet") + ".done").read_text()) for x in (a, b)); da.pop("seconds"); db.pop("seconds"); assert da == db, r
    assert json.loads((a / "config.json").read_text()) == json.loads((b / "config.json").read_text())
same(); zs = [n for n in sizes if n != 90 * 71]; assert direct_sizes == [2] * 7 and max(zs) <= 3 and sum(zs) == 14, (direct_sizes, sizes)
for n in ("rep_005.parquet.done", "rep_005.parquet", "rep_002.parquet.done"): (out / "qwen" / "zhang" / n).unlink()      # a run stopped in the middle
assert (out / "qwen" / "zhang" / ".claim_005").is_dir(); C.engine = lambda *a: Fake(); sizes.clear(); P.family(work, out, "qwen"); same(); assert sum(sizes) == 4, sizes
n = len(loads); C.engine = lambda *a: Fake(); P.family(work, out, "qwen"); assert len(loads) == n, "a finished family loaded the model"
P.collect(work, out, ["qwen"], words[:2]); r = json.loads((out / "result.json").read_text()); assert len(r["qwen"]["zhang"]["newword0"]) == 11 and len(r["qwen"]["mukherjee"]["newword1"]) == 11
assert len(loads) == n; print("\nEQUIVALENT")
