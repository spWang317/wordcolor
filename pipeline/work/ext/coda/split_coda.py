"""Lock CoDa into a pilot half and a test half. Uses only object names and CoDa object_group,
never colour values. Rule:
  1) CoDa objects that are Keha 2026 words follow Keha's split (Keha pilot -> pilot, Keha test -> test),
     so the Keha-vs-CoDa comparison stays clean on both halves.
  2) The remaining objects are split at random within each object_group (single / multi / any), seed fixed.
Run: python3 ext/coda/split_coda.py  -> ext/coda/coda_split.csv"""
import csv, json, random, hashlib
from pathlib import Path
W = Path(__file__).resolve().parent.parent.parent
SEED = 20261018
objs = {}
for f in ["default_train", "default_validation", "default_test"]:
    for l in open(W/f"ext/coda/{f}.jsonl"):
        r = json.loads(l); objs[r["ngram"].lower()] = ["single", "multi", "any"][r["object_group"]]
keha = {r["word"].strip().lower(): ("pilot" if r["half"] == "pilot" else "test")
        for r in csv.DictReader(open(W/"pilot/keha_counts.csv"))}
split = {w: keha[w] for w in objs if w in keha}
rnd = random.Random(SEED)
for g in ["single", "multi", "any"]:
    rest = sorted(w for w in objs if objs[w] == g and w not in split)
    rnd.shuffle(rest)
    # top up each half to equal size within the group, counting the Keha-assigned objects
    have_p = sum(1 for w in split if objs[w] == g and split[w] == "pilot")
    have_t = sum(1 for w in split if objs[w] == g and split[w] == "test")
    for w in rest:
        if have_p <= have_t: split[w] = "pilot"; have_p += 1
        else: split[w] = "test"; have_t += 1
rows = sorted((w, objs[w], split[w], "keha" if w in keha else "") for w in objs)
out = W/"ext/coda/coda_split.csv"
with open(out, "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["ngram", "object_group", "half", "from"]); wr.writerows(rows)
from collections import Counter
print(Counter((g, h) for _, g, h, _ in rows))
print("keha-assigned:", Counter(h for _, _, h, s in rows if s))
print("total:", Counter(h for _, _, h, _ in rows), "| sha256:", hashlib.sha256(out.read_bytes()).hexdigest()[:16])
