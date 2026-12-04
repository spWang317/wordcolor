"""Build senses.parquet, the D4 input of score.py.
One row per (word, NRC sense clue) choice of the sense selection, both passes (test, then fit):
  word, clue, sense, kind, top, m_<c>, n_groups, groups
  sense  the chosen WordNet synset id; "name" when the name option won; "" when the word has no WordNet
         candidates
  kind   sense          — a chosen synset with a sense value (image and/or LLM; one group is enough)
         name           — name option: no sense value, m_<c> NaN (score.py gives the word value, difference 0)
         no_wordnet     — no WordNet candidates: no sense value, m_<c> NaN
         no_sense_value — chosen synset, but no group gave the sense a value (the module shows the word
                          value flagged "no sense value"); m_<c> NaN
         no_signal      — chosen synset whose participating groups all have r~ = 0 (S only, no distribution); m_<c> NaN
  top    the NRC top colour(s) of that sense ("|" for ties = equal votes), read from the NRC sense-level file by
         (NRC name, clue); the NRC name of a (word, clue) comes from the build files (sense_items*.csv)
  m_<c>  the sense value = the merged value of the "word|synset" row of the D4 merge (image + LLM groups that have a
         value, equal weight, sum 1); the D4 merge is merge.py run on the D4 studies folder, where the sense rows sit
         in the same per-unit files as the dictionary rows (to_q.py), so they get the dictionary's B · m0
  n_groups groups with a value for that sense (zero-signal groups included); groups_row = those groups ("img|llm",
         "llm", "img"), compared in score.py with the word value of the same groups; groups = the groups that gave any sense a value in this run ("img|llm"
         when both exist, else the one that does) — score.py compares with the word value of
         the same groups, so a run without the image senses compares LLM with LLM.
Scoring per kind: sense → the sense value; name, no_wordnet, no_sense_value → the word value (pair
difference 0); no_signal → left out of the comparison and counted (as B1 / C1). All five counts are reported.
--main-values: the D4 merge's dictionary rows must equal the main merge (same units, B · m0) — asserted on the values
  (g_img / g_llm) and on merge_log.json (n_base, B, m0 per unit); --require-groups (default img,llm; "llm" when there are
  no image sense values): a required group without values fails; the checked and skipped groups are logged.
Asserts: every choice is a built item; the passes do not overlap; the number of name choices equals the name rows written.
Usage: python3 build_senses.py --values <D4 merge>/values_main_assoc.parquet --main-values <main merge>/values_main_assoc.parquet
         --out <score input folder> [--require-groups img,llm]
         [--choices ../llm/sense/sense_choices.csv ../llm/sense_fit/sense_choices.csv]
         [--items ../llm/sense_items.csv ../llm/sense_items_fit.csv] [--nrc <NRC sense-level file>]"""
import os, argparse, collections, json, re
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[1]
C11 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
SENSE_GROUPS = ["img", "llm"]                                                       # text studies are word-level (no sense values)
NAME_CHOICE = "name"                                                                # = llm/sense_select.NAME_CHOICE
NRC = Path(os.environ.get("WC_NRC", str(Path(__file__).resolve().parents[1] / "ext/nrc/NRC-color-lexicon-senselevel-v0.92.txt")))   # NRC lexicon v0.92 (not redistributed; set WC_NRC to its location)
LINE = re.compile(r"^(?P<w>.+?)--(?P<s>.*?)\tColour=(?P<c>\S+)\tVotesForThisColour=(?P<v>\d+|None)\s+TotalVotesCast=(?P<n>\d+)\s*$")

def nrc_tops(path):
    """(NRC name, clue) → top colour(s): the coloured lines of that sense with the most votes, ties joined by "|"."""
    lines = collections.defaultdict(list)
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = LINE.match(raw)
        if m and m["c"] != "None": lines[(m["w"], m["s"])].append((m["c"].lower().replace("gray", "grey"), int(m["v"])))
    out = {}
    for k, v in lines.items():
        mx = max(n for _, n in v); out[k] = "|".join(sorted({c for c, n in v if n == mx}))
    return out

def check_main(V, main_values, values=None, require=("img", "llm")):
    """the D4 merge's dictionary rows must equal the main merge (same units, same B · m0), so
    the sense values sit on the scale of the word values they are compared with.
    (a) at least one dictionary row; (b) g_<grp>_* equal for every sense group that has values in the D4 merge; a group in
    `require` without values fails (default img and llm; llm alone when there are no image sense values);
    (c) merge_log.json next to each values file: every D4 unit of a sense group equals the main unit (n_base, B, m0) and
    every main unit of a checked group is in the D4 merge — the failure names the unit. Returns a log dict."""
    Mn = pd.read_parquet(main_values); Mn = Mn.set_index("word") if "word" in Mn.columns else Mn
    d = V[~V.index.str.contains("|", regex=False)]
    assert len(d) > 0, "the D4 merge has no dictionary rows (the sense rows have no baseline)"
    assert set(d.index) <= set(Mn.index), "the D4 merge has dictionary words the main merge lacks"
    checked, skipped = [], []
    for g in SENSE_GROUPS:
        cols = [f"g_{g}_{c}" for c in C11]
        if cols[0] not in d or d[cols].isna().all().all():
            assert g not in require, f"group {g} is required but has no dictionary values in the D4 merge (missing copy?)"
            skipped.append(g); continue
        a, b = d[cols].to_numpy(float), Mn.loc[d.index, cols].to_numpy(float)
        assert np.allclose(a, b, equal_nan=True, rtol=0, atol=1e-12), f"D4 merge ≠ main merge for group {g} (units or baseline differ)"
        checked.append(g)
    units = []
    if values is not None:
        lm = json.loads((Path(main_values).parent / "merge_log.json").read_text())["main_assoc"]
        ld = json.loads((Path(values).parent / "merge_log.json").read_text())["main_assoc"]
        grp = lambda u: u.split("__")[0]
        for u, e in ld.items():
            if u.startswith("_") or grp(u) not in checked: continue
            assert u in lm, f"D4 unit {u} is not a unit of the main merge"
            for k in ("n_base", "B", "m0"):
                assert e.get(k) == lm[u].get(k), f"D4 unit {u}: {k} differs from the main merge"
            units.append(u)
        miss = [u for u in lm if not u.startswith("_") and grp(u) in checked and u not in ld]
        assert not miss, f"main units missing from the D4 merge: {miss}"
    return dict(main_check_words=len(d), groups_checked=checked, groups_skipped=skipped, units_checked=units)

def build(values, choices, items, nrc=NRC, main_values=None, require=("img", "llm")):
    ch = pd.concat([pd.read_csv(f, keep_default_na=False, dtype=str) for f in choices], ignore_index=True)
    it = pd.concat([pd.read_csv(f, keep_default_na=False, dtype=str) for f in items], ignore_index=True)
    assert not ch.duplicated(["word", "clue"]).any(), "the choice files overlap (the same word and clue twice)"
    assert not it.duplicated(["word", "clue"]).any(), "the item files overlap"
    name_of = dict(zip(zip(it.word, it.clue), it.nrc_name))
    missing = [k for k in zip(ch.word, ch.clue) if k not in name_of]
    assert not missing, f"{len(missing)} choices are not built items, e.g. {missing[:3]}"
    tops = nrc_tops(nrc)
    top = [tops.get((name_of[(w, c)], c)) for w, c in zip(ch.word, ch.clue)]
    assert all(t is not None for t in top), "a chosen item has no coloured NRC sense"
    assert all(set(t.split("|")) <= set(C11) for t in top), "NRC colour outside the 11 basic colours"
    V = pd.read_parquet(values); V = V.set_index("word") if "word" in V.columns else V
    chk = check_main(V, main_values, values, require) if main_values is not None else {}
    sid = [f"{w}|{s}" for w, s in zip(ch.word, ch.chosen)]
    is_name = (ch.chosen == NAME_CHOICE).to_numpy(); no_wn = (ch.chosen == "").to_numpy(); syn = ~is_name & ~no_wn
    R = V.reindex(sid)                                                              # sense rows of the D4 merge (NaN if absent)
    M = R[[f"m_{c}" for c in C11]].to_numpy(float).copy(); M[~syn] = np.nan                 # a name / no-WordNet choice never has a sense value
    G = {g: (R[[f"g_{g}_{c}" for c in C11]].notna().all(axis=1).to_numpy() & syn) if f"g_{g}_black" in R else np.zeros(len(R), bool)
         for g in SENSE_GROUPS}
    ng = sum(G[g].astype(int) for g in SENSE_GROUPS)
    has_m = np.isfinite(M).all(axis=1)
    kind = np.select([is_name, no_wn, syn & has_m, syn & (ng > 0)], ["name", "no_wordnet", "sense", "no_signal"], "no_sense_value")
    present = [g for g in SENSE_GROUPS if G[g].any()]
    out = pd.DataFrame({"word": ch.word, "clue": ch.clue, "sense": np.where(no_wn, "", ch.chosen), "kind": kind, "top": top})
    for j, c in enumerate(C11): out[f"m_{c}"] = M[:, j]
    out["n_groups"] = ng; out["groups"] = "|".join(present)
    # per-row groups: a sense row is compared with the word value of the groups that gave it a value; rows that
    # return the word value (name / no_wordnet / no_sense_value) use every sense group of the run (difference 0 anyway)
    out["groups_row"] = ["|".join(g for g in SENSE_GROUPS if G[g][i]) if syn[i] and ng[i] > 0 else "|".join(present) for i in range(len(out))]
    n_name = int(is_name.sum())
    assert n_name == int((out.sense == NAME_CHOICE).sum()) == int((out.kind == "name").sum()), "name choices ≠ name rows written"
    assert np.allclose(M[has_m].sum(axis=1), 1), "sense values do not sum to 1"
    log = dict(choices=len(ch), words=int(ch.word.nunique()), **{f"kind_{k}": int((kind == k).sum()) for k in
               ["sense", "name", "no_wordnet", "no_sense_value", "no_signal"]},
               **chk, name_share=n_name / max(int((~no_wn).sum()), 1), groups_present=present,
               groups_missing=[g for g in SENSE_GROUPS if g not in present],
               sense_rows_by_n_groups={int(k): int(v) for k, v in pd.Series(ng[syn]).value_counts().sort_index().items()})
    return out, log

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--values", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--main-values", required=True, help="main merge values_main_assoc.parquet (dictionary rows must match)")
    ap.add_argument("--choices", nargs="+", default=[str(W / "llm/sense/sense_choices.csv"), str(W / "llm/sense_fit/sense_choices.csv")])
    ap.add_argument("--items", nargs="+", default=[str(W / "llm/sense_items.csv"), str(W / "llm/sense_items_fit.csv")])
    ap.add_argument("--require-groups", default="img,llm", help="sense groups that must be present and checked (final: img,llm; before the image senses: llm)")
    ap.add_argument("--nrc", default=str(NRC)); a = ap.parse_args()
    out, log = build(a.values, a.choices, a.items, a.nrc, a.main_values, tuple(g for g in a.require_groups.split(",") if g))
    o = Path(a.out); o.mkdir(parents=True, exist_ok=True); out.to_parquet(o / "senses.parquet")
    (o / "senses_log.json").write_text(json.dumps(log, indent=1)); print(json.dumps(log, indent=1)); print(f"wrote {o / 'senses.parquet'}")
