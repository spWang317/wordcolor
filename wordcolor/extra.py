"""Words that are not in the dictionary: computing a value on this computer, on the dictionary's own scale.

The methods are run by the pipeline code itself (the `pipeline/work` folder of the repository), unchanged; this module
only passes it the word, and combines what comes back the way the dictionary was combined: each method's distribution
minus that method's baseline, divided by its scale (both recorded with the dictionary), methods averaged within a
group, groups averaged with the same weight. A word is computed with the methods this computer can run. That set of
methods defines the scale: S is read against the dictionary's words recombined from the same methods, so the value sits
where `lookup(word, sources=<those methods>)` would put a dictionary word.

Connected so far: the text methods that read the n-gram count tables (association: Setlur, Özbal MI, Mohammad;
referent: Grefenstette). The image and language-model groups are not connected yet."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
from . import data as D
from .core import COLOURS, GROUPS, Value, _group_baseline, _jsd, _pct, methods, resolve

NGRAM_STUDIES = {"assoc": ["setlur", "ozbal_mi", "mohammad"], "ref": ["grefenstette"]}
class ExtraMissing(RuntimeError): pass

def pipeline_dir():
    """The pipeline's `work` folder: WORDCOLOR_PIPELINE, else `pipeline/work` beside the package (a clone of the repository)."""
    here = Path(__file__).resolve().parent.parent
    for d in ([Path(os.environ["WORDCOLOR_PIPELINE"]).expanduser()] if os.environ.get("WORDCOLOR_PIPELINE") else []) + [here / "pipeline" / "work", here.parent]:
        if (d / "text" / "studies.py").is_file() and (d / "merge" / "merge.py").is_file(): return d
    return None

def ngram_tables():
    """The word × colour count tables of the text group: WORDCOLOR_NGRAM, else <data folder>/full/ngram_tables."""
    d = Path(os.environ["WORDCOLOR_NGRAM"]).expanduser() if os.environ.get("WORDCOLOR_NGRAM") else D.data_dir() / "full" / "ngram_tables"
    return d if (d / "tables_meta.json").is_file() else None

def capabilities():
    """What this computer can compute for a new word: one row per group and mode, with what is missing."""
    pipe, tables = pipeline_dir(), ngram_tables(); rows = []
    for mode in ("assoc", "ref"):
        miss = ([] if pipe else ["the pipeline code (the repository's pipeline/ folder)"]) + ([] if tables else ["the n-gram count tables (232 MB, from the archive)"])
        rows.append(dict(group="txt", mode=mode, methods=NGRAM_STUDIES[mode], ready=not miss, missing=miss))
        for g in ("img", "llm"): rows.append(dict(group=g, mode=mode, methods=[], ready=False, missing=["not connected yet"]))
    return rows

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
    out = dict(n_groups=n, S=None, U=None, dist=None, groups={g: None for g in G}, methods_used=tuple(sorted(keep)))
    if not n: return dict(out, status="no_value")
    Z = {g: (float(G[g].sum()) - base[g][0]) / base[g][1] for g in present if base[g][1] > 0}   # a group whose baseline words all have the same total has no scale
    out["S"] = float(sum(Z.values()) / np.sqrt(len(Z))) if Z else None
    out["groups"].update({g: {"z": Z.get(g), "value": dict(zip(COLOURS, map(float, G[g])))} for g in present})
    sig = [g for g in present if G[g].sum() > 0]
    if len(sig) >= 2:
        sh = {g: G[g] / G[g].sum() for g in sig}; out["U"] = float(np.mean([1 - _jsd(sh[a], sh[b]) for i, a in enumerate(sig) for b in sig[i + 1:]]))
    mean = np.sum([G[g] for g in present], 0) / n
    if mean.sum() <= 0: return dict(out, status="no_signal")
    return dict(out, status="ok", dist=dict(zip(COLOURS, map(float, mean / mean.sum()))))

def compute(word, mode="assoc"):
    """The value of a word that is not in the dictionary, computed on this computer with the methods it can run.
    A dictionary word is returned from the dictionary (lookup); this function is for the others."""
    from .core import lookup
    mode = D._mode(mode); w, _ = resolve(word)
    if w is not None: return lookup(w, mode)
    w = " ".join(str(word).strip().lower().split()); res = _run_text([w], mode, NGRAM_STUDIES[mode]); study_r, notes = {}, []
    for s, o in res.items():
        if "error" in o: notes.append(f"{s}: not run ({o['error']})"); continue
        study_r[s] = residual(mode, f"txt__{s}", o["q"].get(w))
    if not study_r: raise ExtraMissing("No method could be run: " + "; ".join(notes))
    c = combine(mode, study_r); keep = frozenset(study_r)
    v = Value(word=w, mode=mode, status=c["status"], query=str(word), S=c["S"], U=c["U"], n_groups=c["n_groups"], groups=c["groups"],
              methods_used=c["methods_used"], source="computed_here", dist=c["dist"],
              S_pct=_pct(mode, keep, "S", c["S"]), U_pct=_pct(mode, keep, "U", c["U"]),
              methods={m: (None if r is None else dict(zip(COLOURS, map(float, r)))) for m, r in study_r.items()},
              message="Computed on this computer with " + ", ".join(sorted(keep)) + " (text group only; the image and language-model groups are not part of this value)." + ("".join(" " + n for n in notes)))
    if v.dist: v.top = max(v.dist, key=v.dist.get)
    return v
