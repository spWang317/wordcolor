"""Synthetic end-to-end test of the D4 input (no real values; real NRC items, WordNet ids and dictionary words only):
two passes of sense choices (incl. name and no-WordNet rows) → a D4 studies folder (LLM sense rows in the same files as
the dictionary rows, as llm/to_q.py writes them; image tables with and without sense rows) → merge.py → build_senses.py
(checked against a main merge of the same units) → score.d4 with the five row kinds and per-row groups;
the D4 folder through assemble_d4.py, the score input through assemble_score_inputs.py, and every refusal of those scripts.
Usage: python3 test_senses.py [<scratch dir>]"""
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import build_senses as BS, score as SC

W = Path(__file__).resolve().parents[1]; C11 = BS.C11
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/senses_test")
if out.exists(): shutil.rmtree(out)
out.mkdir(parents=True)
rng = np.random.default_rng(3)

# two passes of choices from the real build files (first 12 rows of each half)
import wn, wn.morphy
EN = wn.Wordnet("oewn:2024", lemmatizer=wn.morphy.Morphy())
def first_synset(w):
    s = [x for x in EN.synsets(w) if not x.relations("instance_hypernym")]; return s[0].id if s else ""
halves = []
for h, f in [("test", "sense_items.csv"), ("fit", "sense_items_fit.csv")]:
    it = pd.read_csv(W / "llm" / f, keep_default_na=False, dtype=str).head(12); it.to_csv(out / f"items_{h}.csv", index=False)
    ch = it[["word", "clue"]].copy(); ch["chosen"] = [first_synset(w) for w in ch.word]
    halves.append(ch)
halves[0].loc[1, "chosen"] = "name"; halves[1].loc[[2, 5], "chosen"] = "name"          # three name choices
halves[1].loc[7, "chosen"] = ""                                                        # one "no WordNet senses" row (forced)
for (h, _), ch in zip([("test", 0), ("fit", 0)], halves): ch.to_csv(out / f"choices_{h}.csv", index=False)
CH = pd.concat(halves, ignore_index=True)
syn_ids = sorted({f"{w}|{s}" for w, s in zip(CH.word, CH.chosen) if s not in ("", "name")})
no_value_id = syn_ids[0]; zero_id = syn_ids[1]                                         # one sense without a value, one without signal

# main studies folder (dictionary rows only) and the to_q D4 output (LLM: dictionary + sense rows, three tags); the D4
# folder is assembled by assemble_d4.py (main img / txt copies + LLM files + image sense rows appended)
import assemble_d4 as AD, assemble_score_inputs as AS
order = (W.parent / "capture_pkg/words.txt").read_text().split()
dict_words = list(dict.fromkeys(order[:1200] + sorted(set(CH.word))))
TAGS = ("qwen", "olmo", "llama")
def table(ids, zero=()):
    P = rng.dirichlet(np.full(11, 0.5), len(ids)); P[[i for i, x in enumerate(ids) if x in zero]] = 0
    return pd.DataFrame(P, columns=C11).assign(word=ids)[["word"] + C11]
def merge(folder, dest):
    r = subprocess.run([sys.executable, str(W / "merge/merge.py"), str(folder), str(dest)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return dest / "values_main_assoc.parquet"
def fails(fn, msg):
    try: fn()
    except (AssertionError, SystemExit) as e:
        assert msg in str(e), f"expected {msg!r}, got {e}"; return
    raise RuntimeError(f"not caught: {msg}")
FILES = dict(choices=[out / "choices_test.csv", out / "choices_fit.csv"], items=[out / "items_test.csv", out / "items_fit.csv"])
ms = out / "studies_main" / "assoc"; ms.mkdir(parents=True); ld = out / "llm_d4" / "assoc"; ld.mkdir(parents=True)
llm_sense = [x for x in syn_ids if x != no_value_id]
for st in ["zhang", "mukherjee"]:
    for tag in TAGS:
        t = table(dict_words + llm_sense, zero={zero_id}); t[~t.word.str.contains("|", regex=False)].to_parquet(ms / f"llm__{st}__{tag}.parquet")
        t.to_parquet(ld / f"llm__{st}__{tag}.parquet")
table(dict_words).to_parquet(ms / "img__screenshot.parquet"); table(dict_words).to_parquet(ms / "txt__havasi.parquet")
mr = out / "studies_main" / "ref"; mr.mkdir(parents=True); table(dict_words).to_parquet(mr / "img__screenshot.parquet")   # a referent study, so the main merge writes refall_main.parquet
isd = out / "img_senses" / "assoc"; isd.mkdir(parents=True)
llm_only_id = syn_ids[2]                                                               # a sense with LLM values only (per-row groups)
table(syn_ids[3:]).to_parquet(isd / "img__screenshot.parquet")
main = merge(out / "studies_main", out / "merged_main")
for case, img_senses in [("llm_only", False), ("img_llm", True)]:
    alog = AD.assemble(out / "studies_main", out / "llm_d4", out / case / "studies", out / "img_senses" if img_senses else None, TAGS)
    assert len(set(alog["sense_rows"].values())) == 1 and alog["img_senses"] == ({"img__screenshot.parquet": len(syn_ids) - 3} if img_senses else {})
    vals = merge(out / case / "studies", out / case / "merged")
    S, log = BS.build(vals, FILES["choices"], FILES["items"], main_values=main)
    assert log["main_check_words"] == len(dict_words) and log["groups_checked"] == ["img", "llm"] and log["groups_skipped"] == []
    assert sorted(log["units_checked"]) == sorted(["img__screenshot"] + [f"llm__{s_}__{t}" for s_ in ["zhang", "mukherjee"] for t in TAGS])

    # rows, the five kinds, name count, NRC tops
    assert len(S) == len(CH) == 24 and (S.sense == "name").sum() == 3 == log["kind_name"]
    assert log["kind_no_wordnet"] == 1 and (S.loc[S.kind == "no_wordnet", "sense"] == "").all()
    assert all(log[f"kind_{k}"] > 0 for k in SC.D4_KINDS) and sum(log[f"kind_{k}"] for k in SC.D4_KINDS) == 24
    tops = BS.nrc_tops(BS.NRC); it = pd.concat([pd.read_csv(f, keep_default_na=False, dtype=str) for f in FILES["items"]])
    nm = dict(zip(zip(it.word, it.clue), it.nrc_name))
    assert all(t == tops[(nm[(w, c)], c)] for w, c, t in zip(S.word, S.clue, S.top))
    mc = [f"m_{c}" for c in C11]
    assert S.loc[S.kind.isin(["name", "no_wordnet", "no_sense_value", "no_signal"]), mc].isna().all().all()
    assert np.allclose(S.loc[S.kind == "sense", mc].sum(axis=1), 1)
    k = S.set_index(S.word + "|" + S.sense).kind; gr = S.set_index(S.word + "|" + S.sense).groups_row
    assert (k.loc[[no_value_id]] == "no_sense_value").all() and (k.loc[[zero_id]] == "no_signal").all()         # neither has an image row
    if img_senses:
        assert log["groups_present"] == ["img", "llm"] and log["groups_missing"] == [] and (S.groups == "img|llm").all()
        assert log["sense_rows_by_n_groups"].get(2, 0) > 0
        assert (gr.loc[[llm_only_id]] == "llm").all() and (gr.loc[[x for x in syn_ids[3:]]] == "img|llm").all()
        assert (S.groups_row[S.kind.isin(["name", "no_wordnet", "no_sense_value"])] == "img|llm").all()
    else:
        assert log["groups_present"] == ["llm"] and log["groups_missing"] == ["img"] and (S.groups == "llm").all() and (S.groups_row == "llm").all()
    V = pd.read_parquet(vals).set_index("word"); row = S[S.kind == "sense"].iloc[0]
    assert np.allclose(row[mc].to_numpy(float), V.loc[f"{row.word}|{row.sense}", mc].to_numpy(float))

    # score.d4 on the main merge
    Vd = pd.read_parquet(main).set_index("word")
    res = SC.d4({"senses": S, "values": {"main": {"assoc": Vd}}}, 50).iloc[0]
    assert all(res[f"rows_{k}"] == log[f"kind_{k}"] for k in SC.D4_KINDS) and res.left_out_no_signal == log["kind_no_signal"]
    assert res.pairs == 24 - log["kind_no_signal"] and res.left_out_no_word_value == 0 and res.rows_not_in_main == 0
    assert np.isclose(res.name_share, log["name_share"])                                # same denominator
    Wv = {g: SC.merge_with_weights(Vd, w) for g, w in [("img|llm", (0.5, 0, 0.5)), ("llm", (0, 0, 1.0))]}
    keep = S.kind != "no_signal"; a, b = [], []
    for r_ in S[keep].itertuples():
        wv = Wv[r_.groups_row].loc[r_.word].to_numpy(); sv = np.array([getattr(r_, c) for c in mc]) if r_.kind == "sense" else wv
        h = [set(C11.index(c) for c in r_.top.split("|"))]
        a.append(SC.top_match(sv[None], h)[0]); b.append(SC.top_match(wv[None], h)[0])
    E = pd.DataFrame({"word": S.word[keep].to_numpy(), "a": a, "b": b}).groupby("word").mean()
    assert np.isclose(res.sense_value, E.a.mean()) and np.isclose(res.no_sense_value, E.b.mean()) and res.words == len(E)
    # a word missing from the main values: its rows are counted, not dropped silently
    gone = S.word.iloc[0]; r2 = SC.d4({"senses": S, "values": {"main": {"assoc": Vd.drop(index=gone)}}}, 20).iloc[0]
    assert r2.rows_not_in_main == int((S.word == gone).sum()) and sum(r2[f"rows_{k}"] for k in SC.D4_KINDS) + r2.rows_not_in_main == 24
    print(case, json.dumps(log))

# ---- failures ----
D4V = out / "img_llm/merged/values_main_assoc.parquet"
# assemble_d4: sense rows differ between model tags; a D4 dictionary row differs from the main file; non-empty output
bad = out / "llm_d4_bad"; shutil.copytree(out / "llm_d4", bad)
t = pd.read_parquet(bad / "assoc/llm__zhang__olmo.parquet"); t[t.word != llm_sense[-1]].to_parquet(bad / "assoc/llm__zhang__olmo.parquet")
fails(lambda: AD.assemble(out / "studies_main", bad, out / "x1", None, TAGS), "sense rows differ between model tags")
bad2 = out / "llm_d4_bad2"; shutil.copytree(out / "llm_d4", bad2)
t = pd.read_parquet(bad2 / "assoc/llm__zhang__qwen.parquet"); t.loc[0, C11] = 1 / 11; t.to_parquet(bad2 / "assoc/llm__zhang__qwen.parquet")
fails(lambda: AD.assemble(out / "studies_main", bad2, out / "x2", None, TAGS), "dictionary values differ")
fails(lambda: AD.assemble(out / "studies_main", out / "llm_d4", out / "img_llm/studies", None, TAGS), "is not empty")
# build_senses: main merge with a unit missing (values differ)
bm = out / "bad_main" / "assoc"; bm.mkdir(parents=True)
for f in ms.glob("*.parquet"):
    if "olmo" not in f.name: shutil.copy(f, bm / f.name)
badv = merge(out / "bad_main", out / "bad_merged")
fails(lambda: BS.build(D4V, FILES["choices"], FILES["items"], main_values=badv), "D4 merge ≠ main merge")
# zero dictionary rows in the D4 merge
z = out / "zero_dict"; z.mkdir(); V = pd.read_parquet(D4V); V[V.word.str.contains("|", regex=False)].to_parquet(z / "values_main_assoc.parquet")
shutil.copy(out / "img_llm/merged/merge_log.json", z / "merge_log.json")
fails(lambda: BS.build(z / "values_main_assoc.parquet", FILES["choices"], FILES["items"], main_values=main), "no dictionary rows")
# a required group without values in the D4 merge (image copy forgotten): fails with img required, passes with llm only (logged)
noimg = out / "noimg" / "assoc"; noimg.mkdir(parents=True)
for f in (out / "llm_only/studies/assoc").glob("*.parquet"):
    if not f.name.startswith("img__"): shutil.copy(f, noimg / f.name)
nv = merge(out / "noimg", out / "noimg_merged")
fails(lambda: BS.build(nv, FILES["choices"], FILES["items"], main_values=main), "group img is required")
_, lg = BS.build(nv, FILES["choices"], FILES["items"], main_values=main, require=("llm",))
assert lg["groups_checked"] == ["llm"] and lg["groups_skipped"] == ["img"]
# merge_log differs for one unit (B · m0 recorded): fails naming the unit
ml = out / "badlog"; shutil.copytree(out / "img_llm/merged", ml)
L = json.loads((ml / "merge_log.json").read_text()); L["main_assoc"]["llm__zhang__qwen"]["m0"] += 1e-9; (ml / "merge_log.json").write_text(json.dumps(L))
fails(lambda: BS.build(ml / "values_main_assoc.parquet", FILES["choices"], FILES["items"], main_values=main), "llm__zhang__qwen: m0 differs")
# overlapping passes
fails(lambda: BS.build(D4V, [out / "choices_test.csv", out / "choices_test.csv"], [out / "items_test.csv"]), "overlap")

# assemble_score_inputs: D4 values refused, pilot refused without the flag, the main merge accepted
ri = out / "ref_inputs"; ri.mkdir(); (ri / "input_log.json").write_text(json.dumps({"mode": "all"})); pd.DataFrame({"word": ["x"]}).to_parquet(ri / "norms.parquet")
BS_out = out / "senses_dir"; BS_out.mkdir(); S.to_parquet(BS_out / "senses.parquet")
fails(lambda: AS.assemble(ri, out / "img_llm/merged", BS_out, out / "si1"), "that is the D4 merge")
c = AS.assemble(ri, out / "merged_main", BS_out, out / "si2"); assert "values_main_assoc.parquet" in c and "senses.parquet" in c and "norms.parquet" in c
rp = out / "ref_pilot"; shutil.copytree(ri, rp); (rp / "input_log.json").write_text(json.dumps({"mode": "pilot"}))
fails(lambda: AS.assemble(rp, out / "merged_main", BS_out, out / "si3"), "needs build_inputs.py --all")
AS.assemble(rp, out / "merged_main", BS_out, out / "si4", allow_pilot=True)
print("SENSES TEST PASSED")
