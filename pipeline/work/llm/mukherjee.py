"""Mukherjee 2026 (Cognitive Science 50(6), e70219) variant 1.1 colour–concept ratings for the dictionary.
System and user prompts as in the paper §2.2 and the authors' data (all_stim.csv): one call
per (word, UW-71 patch), greedy decoding (temperature 0), each pair rated once. The patch is given to the model as the
lower-case hex of UW71coordinates_long.csv (what the authors' code passes); the LUT reads the float r255/g255/b255.
max_new_tokens = 64, the cap of the format check (a valid answer is a few tokens, so none is cut); an answer that stops
at the cap is invalid ("0." must not be read as 0.0) and counted.
Parsing: the whole answer a number, or else the first number in it; valid only if 0 ≤ x ≤ 1 and not cut. An invalid
patch is left empty (no resampling); to_q.py applies the patch rule to the remaining patches.
Output per model, per part of 2,000 items: part_####.raw.jsonl.gz (texts + finish reasons), part_####.parquet (item,
s00 … s70, NaN = invalid), part_####.parquet.done — finished only with the .done; parts are claimed (two GPUs).
Usage: python3 mukherjee.py --model <repo> --revision <sha> --out <dir> [--items items.csv]"""
import argparse, json, re, time
from pathlib import Path
import numpy as np, pandas as pd
import common as C

SYSTEM = "You are an expert on color-concept associations."
USER = ("I will give you the hex code for a color and a concept word. Rate on a continuous scale from 0 to 1, using 3 "
        "decimal places, how associated the color is with the concept.\nLet's do the rating task -\nConcept: '{w}'\n"
        "Color: {hex}\nAnswer with only the number:")
NUM = re.compile(r"-?\d+(?:\.\d+)?")
PART = 2000                                     # items per output file (resume unit; no effect on values)

def parse(text, finish="stop"):
    if finish == "length": return None                                              # cut at the cap: invalid
    t = text.strip()
    try: x = float(t)
    except ValueError:
        m = NUM.search(t); x = float(m.group()) if m else None
    return x if x is not None and 0.0 <= x <= 1.0 else None

CAP = 64
def run(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    hexes, _ = C.uw71(); pairs = C.items_from(a.items)
    if a.format_check: pairs = pairs[:a.format_check]
    cfg = dict(model=a.model, revision=a.revision, system=SYSTEM, user=USER, temperature=0.0, max_tokens=CAP, patches=hexes,
               items=a.items or "dictionary", n_items=len(pairs), part=PART)
    if not a.format_check: C.frozen_config(out, cfg)
    E = None
    for p0 in range(0, len(pairs), PART):
        key = f"{p0 // PART:04d}"
        f = out / ("format_check.json" if a.format_check else f"part_{key}.parquet")
        if not a.format_check and (C.done(f) or not C.claim(out, key)): continue
        C.disk_guard(out)
        if E is None: E = C.engine(a.engine, a.model, a.revision)
        chunk = pairs[p0:p0 + PART]
        prompts = [E.chat(USER.format(w=t, hex=h), system=SYSTEM) for _, t in chunk for h in hexes]
        t0 = time.time()
        txt, ntok, fin = E.generate(prompts, 0.0, 1.0, CAP, [C.SEED] * len(prompts))
        vals = np.array([np.nan if (x := parse(t, fr)) is None else x for t, fr in zip(txt, fin)], np.float32).reshape(len(chunk), 71)
        cut = int(sum(fr == "length" for fr in fin))
        if a.format_check:
            ok = [n for t, n, fr in zip(txt, ntok, fin) if parse(t, fr) is not None]
            rep = dict(prompts=len(prompts), valid_rate=float(np.isfinite(vals).mean()), longest_valid_tokens=max(ok) if ok else None, cut=cut,
                       distinct_values_per_word_median=float(np.median([len(set(v[np.isfinite(v)])) for v in vals])), example_prompt=prompts[0], **cfg)
            C.write_atomic(f, json.dumps(rep, indent=1)); print(json.dumps({k: rep[k] for k in list(rep)[:5]})); return
        C.write_gz_jsonl(out / f"part_{key}.raw.jsonl.gz",
                         [dict(item=i, texts=txt[j * 71:(j + 1) * 71], finish=fin[j * 71:(j + 1) * 71]) for j, (i, _) in enumerate(chunk)])
        df = pd.DataFrame(vals, columns=[f"s{k:02d}" for k in range(71)]); df.insert(0, "item", [i for i, _ in chunk])
        C.parquet_atomic(df, f)
        C.mark_done(f, dict(items=len(chunk), invalid=int(np.isnan(vals).sum()), cut=cut, seconds=round(time.time() - t0),
                            example_prompt=prompts[0] if p0 == 0 else None))
        print(f"part {key}: {len(chunk)} items, invalid {int(np.isnan(vals).sum())}, cut {cut}, {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--revision"); ap.add_argument("--out"); ap.add_argument("--items")
    ap.add_argument("--engine", default=None); ap.add_argument("--format-check", type=int, default=0)
    a = ap.parse_args(); a.engine = a.engine or C.default_engine()
    run(a)
