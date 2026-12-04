"""Runs the pipeline's own language-model methods (association mode: Zhang, Mukherjee) for a given list of words, on a
computer with a GPU. The pipeline code is imported unchanged; only its item list is the words asked for.

Zhang's prompt holds 85 items, and a dictionary word was answered among 84 other dictionary words. A new word is
therefore placed in a full prompt as well: the list is filled up to a multiple of 85 with dictionary words (the members
of the dictionary run's first prompt, in its order). Mukherjee asks one word at a time, so only the new words are asked.
One process per model family (the model is loaded once and shared by the steps); the parent turns the answers into
11-colour tables with the pipeline's to_q functions and prints JSON:
{family: {study: {word: [11 numbers] | null}} | {"error": text}}.

    python _pipeline_llm.py run    <pipeline work folder> <out folder> <family,family,...> <word> [<word> ...]
    python _pipeline_llm.py family <pipeline work folder> <out folder> <family>          (called by run)
    python _pipeline_llm.py prepare <pipeline work folder> <out folder> <word> [<word> ...]   (item lists only)
A family whose answers are already complete in the out folder is not asked again (its model is not loaded).
Environment: WORDCOLOR_LLM_ENGINE (default: the pipeline's default, vLLM), WORDCOLOR_LLM_K (default 300, the
dictionary's number of repeats), CUDA_VISIBLE_DEVICES as usual."""
import argparse, json, os, subprocess, sys
from pathlib import Path

def _pipeline(work):
    llm = Path(work) / "llm"; os.chdir(llm); sys.path.insert(0, str(llm))
    import common as C
    return llm, C

def prepare(work, out, words):
    """items for the two methods: Zhang's list filled to full prompts with dictionary words; Mukherjee's = the words"""
    import pandas as pd
    llm, C = _pipeline(work); import zhang as Z
    lex = C.lexicon(); first = [lex[i] for i in Z.batches(lex, 0)[0]]
    fill = [w for w in first if w not in set(words)][:(-len(words)) % Z.BATCH]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": words + fill, "text": words + fill}).to_csv(out / "items_zhang.csv", index=False)
    pd.DataFrame({"id": words, "text": words}).to_csv(out / "items_mukherjee.csv", index=False)

def family(work, out, fam):
    llm, C = _pipeline(work); import zhang as Z, mukherjee as M
    repo = C.FAMILIES[fam]["instruct"]; rev = json.loads(C.PINS.read_text())[repo]
    kind = os.environ.get("WORDCOLOR_LLM_ENGINE") or None; box = []
    real = C.engine
    def shared(k, r, v):                                   # one model load for both methods
        if not box: box.append(real(k, r, v))
        return box[0]
    C.engine = shared
    base = dict(model=repo, revision=rev, engine=kind, format_check=0)
    Z.run(argparse.Namespace(out=str(out / fam / "zhang"), items=str(out / "items_zhang.csv"), k=int(os.environ.get("WORDCOLOR_LLM_K", 300)), **base))
    M.run(argparse.Namespace(out=str(out / fam / "mukherjee"), items=str(out / "items_mukherjee.csv"), **base))

def run(work, out, fams, words):
    out = Path(out).resolve(); prepare(work, out, words); res = {}
    for fam in fams:
        r = subprocess.run([sys.executable, __file__, "family", str(work), str(out), fam], stdout=sys.stderr)
        if r.returncode: res[fam] = {"error": f"the {fam} models did not finish (exit {r.returncode})"}
    llm, C = _pipeline(work); import numpy as np, to_q as T
    for fam in fams:
        if fam in res: continue
        res[fam] = {}
        for study, f in (("zhang", T.zhang_q), ("mukherjee", T.mukherjee_q)):
            q = f(out / fam / study)[0].set_index("word")[C.C11]
            res[fam][study] = {w: (None if w not in q.index or not np.isfinite(q.loc[w]).all() else [float(x) for x in q.loc[w]]) for w in words}
    (out / "result.json").write_text(json.dumps(res)); sys.stdout.write("\n@@RESULT@@" + json.dumps(res))

if __name__ == "__main__":
    if sys.argv[1] == "family": family(sys.argv[2], Path(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == "prepare": prepare(sys.argv[2], Path(sys.argv[3]).resolve(), sys.argv[4:])
    else: run(sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5:])
