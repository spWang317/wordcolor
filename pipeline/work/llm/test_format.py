"""Local format test (no GPU, no model download): every LLM script runs end to end on a few words with the mock engine,
then to_q.py → merge.py's layout, and the shapes and rules are checked. Usage: python3 test_format.py <scratch dir>"""
import shutil, sys, types
from pathlib import Path
import numpy as np, pandas as pd
import common as C, zhang, mukherjee, paik, sense_select, to_q

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/llm_format_test")
if out.exists(): shutil.rmtree(out)
out.mkdir(parents=True)
words = ["apple", "idea", "none", "null", "bank"]                                  # "none"/"null" must stay words
pd.DataFrame({"id": words, "text": words}).to_csv(out / "items.csv", index=False)
ns = lambda **k: types.SimpleNamespace(engine="mock", model="mock", revision="0", items=str(out / "items.csv"), **k)

# Zhang: format check, then K = 4 repeats
zhang.run(ns(out=str(out / "zhang_fc"), k=4, format_check=2))
zhang.run(ns(out=str(out / "zhang"), k=4, format_check=0))
Z = pd.concat([pd.read_parquet(p) for p in sorted((out / "zhang").glob("rep_*.parquet"))])
assert set(Z.item) <= set(words) and Z[["r", "g", "b"]].max().max() <= 255 and len(list((out / "zhang").glob("rep_*.raw.jsonl.gz"))) == 4
assert len(list((out / "zhang").glob("rep_*.parquet.done"))) == 4 and (out / "zhang/config.json").exists()
p, z = zhang.parse("[1: apple]: (255, 0, 0)\n2. idea: (12,34,56)\n[3: none]: (300, 1, 1)\n[1: apple]: (1, 2, 3)", 3)
assert p == {2: (12, 34, 56)} and not z, p                                         # duplicate 1 and out-of-range 3 are invalid
p, z = zhang.parse("[0: apple]: (1, 2, 3)\n[1: idea]: (4, 5, 6)", 2); assert p == {} and z   # numbered from 0: whole answer invalid
# frozen config: a changed setting stops instead of mixing configurations
try: zhang.run(ns(out=str(out / "zhang"), k=5, format_check=0)); raise AssertionError("config change not caught")
except SystemExit as e: assert "configuration differs" in str(e)

# resume after a crash: a repeat with values but no .done is redone; a stale claim is cleaned first
(out / "zhang/rep_002.parquet.done").unlink(); C.clean_claims(out / "zhang")
before = (out / "zhang/rep_002.parquet").stat().st_mtime_ns
zhang.run(ns(out=str(out / "zhang"), k=4, format_check=0))
assert C.done(out / "zhang/rep_002.parquet") and (out / "zhang/rep_002.parquet").stat().st_mtime_ns != before
assert all(C.done(out / f"zhang/rep_{r:03d}.parquet") for r in range(4))

# two GPU processes on the same output folder: every repeat done exactly once (claims)
import multiprocessing as mp
def worker(k):
    import zhang as Zh
    Zh.run(types.SimpleNamespace(engine="mock", model="mock", revision="0", items=str(out / "items.csv"), out=str(out / "zhang2"), k=k, format_check=0))
ps = [mp.get_context("fork").Process(target=worker, args=(12,)) for _ in range(2)]
for x in ps: x.start()
for x in ps: x.join(); assert x.exitcode == 0
assert sorted(int(f.name[4:7]) for f in (out / "zhang2").glob("rep_*.parquet.done")) == list(range(12))
assert len(list((out / "zhang2").glob(".claim_*"))) == 12

# Mukherjee
mukherjee.run(ns(out=str(out / "muk_fc"), format_check=2))
mukherjee.run(ns(out=str(out / "muk"), format_check=0))
M = pd.read_parquet(out / "muk/part_0000.parquet"); assert M.shape == (5, 72) and C.done(out / "muk/part_0000.parquet")
assert mukherjee.parse("0.42") == 0.42 and mukherjee.parse("Rating: 0.5") == 0.5 and mukherjee.parse("1.7") is None and mukherjee.parse("high") is None
assert mukherjee.parse("0.", "length") is None and mukherjee.parse("0.42", "length") is None    # cut answers are invalid
import gzip, json
raw = [json.loads(l) for l in gzip.open(out / "muk/part_0000.raw.jsonl.gz", "rt")]; assert "finish" in raw[0] and len(raw[0]["finish"]) == 71

# Paik (mock countability: "idea" as a mass noun to exercise the "{singular} is" form)
class Cnt:
    def plural(self, w): return {"apple": "apples", "bank": "banks"}.get(w, w + "s")
    def countable(self, w): return w != "idea"
(out / "words.txt").write_text("\n".join(words))
paik.run(types.SimpleNamespace(engine="mock", model="mock", revision="0", out=str(out / "paik"), words=str(out / "words.txt"), countability=Cnt()))
P = pd.read_parquet(out / "paik/paik.parquet"); assert np.allclose(P[C.C11].sum(1), 1)
S = paik.sentences("idea", Cnt()); assert S[0][0] == "All idea is black." and S[9][3] == "This idea is gray."

# Sense selection: build from NRC (prints counts only), score 6 rows with the mock engine for three "models", combine
sense_select.build(out / "sense_items_all.csv")
it = pd.read_csv(out / "sense_items_all.csv", keep_default_na=False)
it = it[it.n_candidates > 0].head(6); it.to_csv(out / "sense_items.csv", index=False)
# name option: a mock engine that puts the most mass on the last option (the name option) for the first word, so a
# "name" choice flows through combine → to_q → merge
NAME_WORD = it.word.iloc[0]
class NameMock(C.MockEngine):
    def score(self, prefixes, continuations):
        v = super().score(prefixes, continuations)
        v[-1] = max(v) + 5.0 if f"word '{NAME_WORD}'" in prefixes[0] else min(v) - 5.0      # name for that word only
        return v
_engine = C.engine; C.engine = lambda kind, repo, rev: NameMock() if kind == "mockname" else _engine(kind, repo, rev)
for m in ["a", "b", "c"]:
    sense_select.score(types.SimpleNamespace(engine="mockname", model=m, revision="0", items=str(out / "sense_items.csv"), out=str(out / f"sense_{m}"), limit=None))
C.engine = _engine
pr = pd.read_csv(out / "sense_a/sense_probs.csv", keep_default_na=False)
assert all(len(p.split("|")) == len(s.split("|")) + 1 == int(n) for p, s, n in zip(pr.probs, pr.synsets, pr.name_option))   # n senses + name, name last
assert sense_select.NAME_OPTION in json.loads((out / "sense_a/meta.json").read_text())["example_prompt"]
sense_select.allitems(types.SimpleNamespace(items=str(out / "sense_items.csv"), out=str(out / "sense_all_items.csv")))
sense_select.combine(types.SimpleNamespace(runs=[str(out / f"sense_{m}") for m in "abc"], out=str(out / "sense"), all_items=str(out / "sense_all_items.csv")))
ch = pd.read_csv(out / "sense/sense_choices.csv", keep_default_na=False); si = pd.read_csv(out / "sense/sense_items.csv", keep_default_na=False)
nm = ch.chosen == sense_select.NAME_CHOICE
assert len(ch) == 6 and nm.sum() == (it.word == NAME_WORD).sum() and set(ch.word[nm]) == {NAME_WORD}
assert ch.chosen[~nm].str.startswith("oewn-").all() and si.text.str.contains(r"\(").all() and not si.id.str.endswith("|name").any()
assert (ch.note[nm] == "name").all() and (ch.image_query[nm] == "").all() and (ch.chosen_number[nm] == pr.name_option[nm.to_numpy()].astype(int)).all()
# exact tie between sense 1 and the name option → sense 1 (the lower number); a run scored without the name option is refused
import wn as _wn; _syn = _wn.Wordnet("oewn:2024").synsets("bank")[:2]
for m in "xyz":
    (out / f"sense_{m}").mkdir(); pd.DataFrame([dict(word="bank", clue="slope", synsets="|".join(x.id for x in _syn), probs="0.4|0.2|0.4", name_option=3)]).to_csv(out / f"sense_{m}/sense_probs.csv", index=False)
sense_select.combine(types.SimpleNamespace(runs=[str(out / f"sense_{m}") for m in "xyz"], out=str(out / "sense_tie"), all_items=None))
assert pd.read_csv(out / "sense_tie/sense_choices.csv", keep_default_na=False).chosen[0] == _syn[0].id
pd.read_csv(out / "sense_x/sense_probs.csv").drop(columns="name_option").to_csv(out / "sense_x/sense_probs.csv", index=False)
try: sense_select.combine(types.SimpleNamespace(runs=[str(out / f"sense_{m}") for m in "xyz"], out=str(out / "sense_old"), all_items=None)); raise RuntimeError("not caught")
except AssertionError as e: assert "without the name option" in str(e)
bad = it.copy(); bad.loc[bad.index[0], "n_candidates"] = 999; bad.to_csv(out / "sense_bad.csv", index=False)   # server OEWN differs
try: sense_select.score(types.SimpleNamespace(engine="mock", model="a", revision="0", items=str(out / "sense_bad.csv"), out=str(out / "sense_bad"), limit=None)); raise RuntimeError("not caught")
except AssertionError as e: assert "candidate senses differ" in str(e)
pd.DataFrame({"id": ["x|y"], "text": ["x"]}).to_csv(out / "sense_all_bad.csv", index=False)
try: sense_select.combine(types.SimpleNamespace(runs=[str(out / f"sense_{m}") for m in "abc"], out=str(out / "sense_x"), all_items=str(out / "sense_all_bad.csv"))); raise RuntimeError("not caught")
except AssertionError as e: assert "not computed" in str(e)
# sense items through Zhang / Mukherjee (as on the server), for the D4 append below
zhang.run(types.SimpleNamespace(engine="mock", model="mock", revision="0", items=str(out / "sense_all_items.csv"), out=str(out / "zhang_senses"), k=4, format_check=0))
mukherjee.run(types.SimpleNamespace(engine="mock", model="mock", revision="0", items=str(out / "sense_all_items.csv"), out=str(out / "muk_senses"), format_check=0))

# to_q → merge layout
import subprocess
r = subprocess.run([sys.executable, str(Path(__file__).parent / "to_q.py"), "--zhang", str(out / "zhang"), "--mukherjee", str(out / "muk"),
                    "--paik", str(out / "paik"), "--tag", "mock", "--out", str(out / "studies")], capture_output=True, text=True)
assert r.returncode == 0, r.stderr
for f in ["assoc/llm__zhang__mock.parquet", "assoc/llm__mukherjee__mock.parquet", "ref/llm__paik__mock.parquet"]:
    q = pd.read_parquet(out / "studies" / f); s = q[C.C11].sum(1)
    assert ((s - 1).abs() < 1e-6) .__or__(s == 0).all(), f                          # sum 1, or all zeros (no signal)
    assert set(q.word) <= set(words), f
cnt = pd.read_parquet(out / "zhang/counts.parquet"); assert set(cnt.word) == set(words) and (cnt.n_valid + cnt.n_invalid == 4).all()
# D4: chosen sense rows appended to the same per-model file, in a separate folder
r = subprocess.run([sys.executable, str(Path(__file__).parent / "to_q.py"), "--zhang", str(out / "zhang"), "--mukherjee", str(out / "muk"),
                    "--zhang-senses", str(out / "zhang_senses"), "--mukherjee-senses", str(out / "muk_senses"),
                    "--chosen", str(out / "sense/sense_choices.csv"), "--tag", "mock", "--out", str(out / "studies_d4")], capture_output=True, text=True)
assert r.returncode == 0, r.stderr
assert f"name option (no sense value) {int(nm.sum())}" in r.stdout, r.stdout                 # the name count is printed
q4 = pd.read_parquet(out / "studies_d4/assoc/llm__zhang__mock.parquet"); q0 = pd.read_parquet(out / "studies/assoc/llm__zhang__mock.parquet")
chosen_ids = {f"{w}|{s}" for w, s in zip(ch.word, ch.chosen) if s != sense_select.NAME_CHOICE}
assert set(q4.word) - set(q0.word) <= chosen_ids and len(set(q4.word) & chosen_ids) > 0
assert not q4.word.str.endswith("|name").any()                                     # a name choice adds no sense row
assert np.allclose(q4.set_index("word").loc[q0.word, C.C11].to_numpy(), q0.set_index("word")[C.C11].to_numpy())   # dictionary rows unchanged
# merge.py on the D4 folder: the chosen sense rows get values (same baseline as the dictionary rows)
import shutil as sh
sh.copytree(out / "studies_d4", out / "merge_in"); words_all = pd.read_parquet(out / "merge_in/assoc/llm__zhang__mock.parquet").word
for g in ["img", "txt"]:
    rng = np.random.default_rng(1); P = rng.dirichlet(np.ones(11), len(words_all))
    pd.DataFrame(P, columns=C.C11).assign(word=words_all.to_numpy())[["word"] + C.C11].to_parquet(out / f"merge_in/assoc/{g}__x__mock.parquet")
r = subprocess.run([sys.executable, str(C.W / "merge/merge.py"), str(out / "merge_in"), str(out / "merge_out")], capture_output=True, text=True)
assert r.returncode == 0, r.stderr
V = pd.read_parquet(out / "merge_out/values_main_assoc.parquet").set_index("word")
sense_rows = [w for w in V.index if "|" in w]
assert sense_rows and (V.loc[sense_rows, "n_groups"] > 0).all() and V.loc[sense_rows, [f"m_{c}" for c in C.C11]].notna().all().all()
print("FORMAT TEST PASSED —", out)
