"""Zhang 2026 (ICCE) RGB association answers for the dictionary.
Prompt: the original instruction sentence as printed (p.2 §II.B), only "noun" → "word" (our dictionary has every part of
speech); 85 items per prompt as numbered lines (p.2). Fixed item order as in the original
("Responses were elicited in a fixed item order", p.2): the dictionary is split ONCE (one permutation, seed 20261019) into
batches of 85 — the original's 85 concepts fit one prompt, our 36,684 words need batches — and the same batches in
the same order are used for every repeat and every model; K = 300 repeats (p.1, p.4 Fig. 2).
Decoding: temperature 1.0, top_p 1.0, top_k off, repetition penalty 1 (original "platform defaults" = API defaults);
max_new_tokens = 4096 for every answer (a cap measured on 20 answers would cut about 5 % of later ones;
4096 is the cap used in the format check, so no valid answer is cut; for OLMo-2 the cap is the room left in its own
4096 context). Cut answers are counted per repeat.
Parsing: per line "number … (r, g, b)"; valid = number in 1..n, appearing once, r g b integers 0–255. An invalid line
drops that answer only (no resampling). An answer numbered from 0 is invalid as a whole (its numbers cannot be matched
to the items) and counted. Outputs per model: <out>/rep_###.raw.jsonl.gz (raw texts + finish reasons), then
rep_###.parquet (item, repeat, r, g, b — valid answers only), then rep_###.parquet.done (per-repeat counts) — a repeat
counts as finished only with its .done (resume rule); config.json frozen on the first run.
Two processes (one per GPU) can run the same command on the same <out>: each repeat is claimed atomically (.claim_###).
Modes:
  --format-check N   N prompts from the first repeat, cap 4096 tokens: validity rate and the longest valid answer.
Usage: python3 zhang.py --model <repo> --revision <sha> --out <dir> [--items items.csv] [--k 300]"""
import argparse, json, re, time
from pathlib import Path
import numpy as np, pandas as pd
import common as C

INSTR = ("Based on your default associations, to sequentially provide the color of each word as RGB values "
         "(e.g., 255, 87, 51), answering strictly in the format [Question Number: Content]: (r, g, b) and omitting none.")
BATCH = 85
LINE = re.compile(r"^\s*\[?\s*(\d{1,3})\s*[:.\])]?.*?\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", re.M)

def prompt_text(items): return INSTR + "\n" + "\n".join(f"{k}. {t}" for k, t in enumerate(items, 1))

def parse(text, n):
    """({position (1-based): (r, g, b)} for valid lines, zero_numbered). Numbers that appear twice are invalid for that
    position; an answer that uses the number 0 is invalid as a whole (numbering shifted, items cannot be matched)."""
    seen, out = {}, {}
    for m in LINE.finditer(text):
        k = int(m.group(1)); seen[k] = seen.get(k, 0) + 1
        rgb = tuple(int(x) for x in m.groups()[1:])
        if 1 <= k <= n and all(0 <= v <= 255 for v in rgb): out.setdefault(k, rgb)
    if 0 in seen: return {}, True
    return {k: v for k, v in out.items() if seen[k] == 1}, False

def batches(ids, repeat):
    """the same partition and order for every repeat (fixed item order, as in the original); `repeat` is not used."""
    rng = np.random.default_rng(C.SEED); order = rng.permutation(len(ids))
    return [order[i:i + BATCH] for i in range(0, len(order), BATCH)]

def run(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pairs = C.items_from(a.items); ids = [p[0] for p in pairs]; texts = [p[1] for p in pairs]
    cap = 4096
    cfg = dict(model=a.model, revision=a.revision, instruction=INSTR, batch=BATCH, k=a.k, temperature=1.0, top_p=1.0,
               top_k="off", repetition_penalty=1.0, max_tokens=cap, seed_rule="partition: numpy SEED once (fixed for all repeats); sampling seed SEED*1000 + r*1000 + j",
               items=a.items or "dictionary", n_items=len(pairs))
    E = None
    reps = range(1) if a.format_check else range(a.k)
    if not a.format_check: C.frozen_config(out, cfg)
    for r in reps:
        f = out / ("format_check.json" if a.format_check else f"rep_{r:03d}.parquet")
        if not a.format_check and (C.done(f) or not C.claim(out, f"{r:03d}")): continue
        C.disk_guard(out)
        if E is None: E = C.engine(a.engine, a.model, a.revision)
        groups = batches(ids, r)
        if a.format_check: groups = groups[:a.format_check]
        item_text = lambda g: [texts[i] for i in g]; item_id = lambda g: [ids[i] for i in g]
        prompts = [E.chat(prompt_text(item_text(g))) for g in groups]
        seeds = [C.SEED * 1000 + r * 1000 + j for j in range(len(prompts))]
        t0 = time.time()
        txt, ntok, fin = E.generate(prompts, 1.0, 1.0, cap, seeds)
        rows, raw, cut, zero = [], [], 0, 0
        for g, t, nt, fr in zip(groups, txt, ntok, fin):
            got, z = parse(t, len(g)); cut += fr == "length"; zero += z; idg = item_id(g)
            raw.append(dict(items=idg, text=t, tokens=nt, finish=fr, zero_numbered=z))
            rows += [dict(item=idg[k - 1], repeat=r, r=v[0], g=v[1], b=v[2]) for k, v in got.items()]
        if a.format_check:
            full = [nt for (g, t, nt, fr) in zip(groups, txt, ntok, fin) if len(parse(t, len(g))[0]) == len(g) and fr == "stop"]
            rep = dict(prompts=len(groups), valid_line_rate=len(rows) / sum(len(g) for g in groups),
                       fully_valid_answers=len(full), longest_fully_valid_tokens=max(full) if full else None, cut=cut,
                       zero_numbered=zero, example_prompt=prompts[0], **cfg)
            C.write_atomic(f, json.dumps(rep, indent=1)); print(json.dumps({k: rep[k] for k in list(rep)[:6]})); return
        C.write_gz_jsonl(out / f"rep_{r:03d}.raw.jsonl.gz", raw)                      # raw first,
        C.parquet_atomic(pd.DataFrame(rows, columns=["item", "repeat", "r", "g", "b"]).astype({"r": "uint8", "g": "uint8", "b": "uint8"}), f)   # then values,
        C.mark_done(f, dict(valid=len(rows), cut=cut, zero_numbered=zero, prompts=len(prompts), seconds=round(time.time() - t0),
                            example_prompt=prompts[0] if r == 0 else None))         # then the marker
        print(f"repeat {r}: {len(rows)} valid answers, {cut} cut, {zero} zero-numbered, {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--revision"); ap.add_argument("--out"); ap.add_argument("--items")
    ap.add_argument("--k", type=int, default=300)
    ap.add_argument("--engine", default=None); ap.add_argument("--format-check", type=int, default=0)
    a = ap.parse_args()
    a.engine = a.engine or C.default_engine(); run(a)
