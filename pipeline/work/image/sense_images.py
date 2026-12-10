"""Image values for the word senses of the sense-selection comparison.
Each chosen sense has an image query (the word, plus its direct hypernym when WordNet has one). The query goes through the
same capture and image methods as a dictionary word; the result is stored once per query and then written as one row per
"word|synset" id, the row format of the sense values in the sense-comparison studies folder (eval/assemble_d4.py --img-senses).

A query equal to a dictionary word uses that word's capture and stored outputs. Every other query has its own capture.
Lindner 2013 is the one corpus-level method: a query's HSV bins are ranked against all dictionary tiles, the formula of
lindner.stage_z with the query as the word. Sense queries do not enter each other's reference, so dictionary rows stay unchanged.

Stages, in order (the commands are in eval/FINAL_SCORING.md):
  plan      queries.csv (query, reused, ids) and sense_ids.csv (id, query) from the sense choices; new_queries.txt
  link      copies the stored per-word outputs of the reused queries beside those of the new queries
  lindner   z and palettes of the new queries; the palettes of the reused queries are the dictionary palettes
  expand    the per-query tables written by to_q.py and hu2022.py table → <out>/assoc/img__<study>.parquet, one row per id;
            a query listed in failed.txt gives a NaN row (no value); a query neither captured nor listed, or a captured query missing from a table, stops the run. Every image table of the main studies folder must be present.
Usage: python3 sense_images.py plan --out sense_img
       python3 sense_images.py link --out sense_img --pre pre --compsyn pre_compsyn --lin pre_lin [--hu hu_pre] [--color2vec pre_color2vec]
       python3 sense_images.py lindner --out sense_img --main-pre pre --main-palettes lindner/palettes.parquet
       python3 sense_images.py expand --out sense_img --main-studies ../studies --to ../studies_d4_img --roots <shots_sense>"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import imgcore as I, lindner as LD

CHOICES = [I.W / "llm/sense/sense_choices.csv", I.W / "llm/sense_fit/sense_choices.csv"]
DICT_WORDS = I.W.parent / "capture_pkg/words.txt"
NAME_CHOICE = "name"                                                            # = llm/sense_select.NAME_CHOICE
key = lambda q: q.strip().replace(" ", "_")                                     # the capture's spelling of a query

def plan(out, choices=CHOICES, dict_words=DICT_WORDS):
    """the ids are those of llm/to_q.py: every choice with a WordNet synset."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ch = pd.concat([pd.read_csv(f, keep_default_na=False) for f in choices], ignore_index=True)
    assert not ch.duplicated(["word", "clue"]).any(), "the choice files overlap (the same word and clue twice)"
    s = ch[(ch.chosen != "") & (ch.chosen != NAME_CHOICE)]
    ids = pd.DataFrame(dict(id=s.word + "|" + s.chosen, query=s.image_query.map(key))).drop_duplicates()
    assert not ids.id.duplicated().any(), "a sense id with two queries"
    assert (ids["query"] != "").all(), "a sense without a query"
    dictionary = set(Path(dict_words).read_text().split())
    q = ids.groupby("query").size().rename("ids").reset_index(); q["reused"] = q["query"].isin(dictionary)
    ids.sort_values("id").to_csv(out / "sense_ids.csv", index=False); q.to_csv(out / "queries.csv", index=False)
    (out / "new_queries.txt").write_text("".join(w + "\n" for w in sorted(q.loc[~q.reused, "query"])))
    return dict(ids=len(ids), queries=len(q), reused=int(q.reused.sum()), new=int((~q.reused).sum()))

def _queries(out): return pd.read_csv(Path(out) / "queries.csv", keep_default_na=False)

def link(out, **folders):
    """copies <main folder>/<shard>/<word>.npz to <out>/<name>/<shard>/<word>.npz for each reused query; a missing file stops the run."""
    q = _queries(out); reused = q.loc[q.reused, "query"].tolist(); n = {}
    for name, main in folders.items():
        if main is None: continue
        missing = [w for w in reused if not I.out_path(main, w).exists()]
        assert not missing, f"{name}: {len(missing)} reused queries have no stored output in {main}, e.g. {missing[:3]}"
        for w in reused:
            t = I.out_path(Path(out) / name, w); t.parent.mkdir(parents=True, exist_ok=True)
            if not t.exists(): shutil.copy2(I.out_path(main, w), t)
        n[name] = len(reused)
    return n

def query_z(main_pre, sense_files, passes=8):
    """(queries, 4096) z of each sense query against all dictionary tiles. Ranks are those of the pool dictionary tiles ∪ the query's
    tiles, average rank for ties; the ranks within the query sum to N_q (N_q + 1) / 2, so only the dictionary counts vary."""
    main = sorted(Path(main_pre).glob("??/*.npz"))
    Nq = np.zeros(len(sense_files)); Nc = 0
    for i, f in enumerate(sense_files): Nq[i] = int((np.load(f)["tile_n"] > 0).sum())
    for f in main: Nc += int((np.load(f)["tile_n"] > 0).sum())
    N = Nc + Nq; sd = np.sqrt(Nq * Nc * (N + 1) / 12); Z = np.zeros((len(sense_files), LD.NB), np.float32); per = LD.NB // passes
    def entries(f, lo, hi):
        z = np.load(f); ok = z["tile_n"] > 0; t, b, v = z["hsv_t"], z["hsv_b"], z["hsv_v"]
        m = (b >= lo) & (b < hi) & (ok[t] if len(t) else np.zeros(0, bool)); return b[m].astype(np.int16), v[m]
    for ps in range(passes):
        lo, hi = ps * per, (ps + 1) * per
        pairs = [entries(f, lo, hi) for f in main]
        cb, cv = np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs]); del pairs
        pairs = [entries(f, lo, hi) for f in sense_files]; owner = np.repeat(np.arange(len(pairs)), [len(p[0]) for p in pairs])
        qb, qv = np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs]); del pairs
        co, qo = np.argsort(cb, kind="stable"), np.argsort(qb, kind="stable"); cb, cv, qb, qv, owner = cb[co], cv[co], qb[qo], qv[qo], owner[qo]
        ccut, qcut = np.searchsorted(cb, np.arange(lo, hi + 1)), np.searchsorted(qb, np.arange(lo, hi + 1))
        for b in range(lo, hi):
            vs = np.sort(cv[ccut[b - lo]:ccut[b - lo + 1]]); n0 = Nc - len(vs)
            x, who = qv[qcut[b - lo]:qcut[b - lo + 1]], owner[qcut[b - lo]:qcut[b - lo + 1]]
            nnz = np.bincount(who, minlength=len(sense_files)).astype(float)
            left, right = np.searchsorted(vs, x, "left"), np.searchsorted(vs, x, "right")
            T = Nq * (Nq + 1) / 2 + (Nq - nnz) * n0 / 2 + np.bincount(who, weights=n0 + left + (right - left) / 2, minlength=len(sense_files))
            Z[:, b] = (T - Nq * (N + 1) / 2) / np.where(sd > 0, sd, np.nan)
    return Z, Nq

def lindner(out, main_pre, main_palettes):
    """<out>/lindner/palettes.parquet, the layout of lindner.py: a query without a tile has no row (no value in expand)."""
    out = Path(out); d = out / "lindner"; d.mkdir(parents=True, exist_ok=True); q = _queries(out)
    new = q.loc[~q.reused, "query"].tolist(); files = [I.out_path(out / "pre", w) for w in new]
    have = [(w, f) for w, f in zip(new, files) if f.exists()]; absent = [w for w, f in zip(new, files) if not f.exists()]
    rows = []
    if have:
        Z, Nq = query_z(main_pre, [f for _, f in have]); np.save(d / "z.npy", Z); pd.Series([w for w, _ in have]).to_csv(d / "z_words.csv", index=False, header=["word"])
        for (w, _), z, n in zip(have, Z, Nq):
            if n == 0: continue
            s, name, P = LD.best_palette(z); rows.append(dict(word=w, template=name, score=s, palette_hsv=json.dumps(P.tolist()), **dict(zip(I.C11, LD.palette_shares(P)))))
    M = pd.read_parquet(main_palettes); M = M[M.word.isin(set(q.loc[q.reused, "query"]))]
    assert len(M) == int(q.reused.sum()), "a reused query has no dictionary palette"
    I.parquet_atomic(pd.concat([pd.DataFrame(rows, columns=list(M.columns)), M], ignore_index=True) if rows else M.reset_index(drop=True), d / "palettes.parquet")
    return dict(new_with_palette=len(rows), new_without_capture=len(absent), reused=len(M))

def expected_queries(out, roots):
    """queries that must have a value row: every query whose stored outputs hold a tile with pixels. A captured query without
    stored outputs stops the run (an interrupted extraction must not pass as "no value")."""
    q = _queries(out); pre = out / "pre"; captured = set(I.captures(roots).word)
    missing = sorted(w for w in q.loc[~q.reused, "query"] if w in captured and not I.out_path(pre, w).exists())
    assert not missing, f"{len(missing)} captured queries have no stored outputs, e.g. {missing[:3]}"
    lost = [w for w in q.loc[q.reused, "query"] if not I.out_path(pre, w).exists()]; assert not lost, f"{len(lost)} reused queries are not linked, e.g. {lost[:3]}"
    failed = set().union(*[set((Path(r) / "failed.txt").read_text().split()) if (Path(r) / "failed.txt").exists() else set() for r in roots])
    absent = sorted(set(q.loc[~q.reused, "query"]) - captured - failed)         # a wrong or partly copied folder stops here
    assert not absent, f"{len(absent)} new queries are neither captured nor listed in failed.txt, e.g. {absent[:3]}"
    return {w for w in q["query"] if I.out_path(pre, w).exists() and (np.load(I.out_path(pre, w))["tile_n"] > 0).any()}

def expand(out, main_studies, to, roots, q_dir=None):
    out, to = Path(out), Path(to); q_dir = Path(q_dir) if q_dir else out / "q"; must = expected_queries(out, roots)
    ids = pd.read_csv(out / "sense_ids.csv", keep_default_na=False); log = {}
    expected = sorted(f.name for f in (Path(main_studies) / "assoc").glob("img__*.parquet"))
    found = sorted(f.name for f in (q_dir / "assoc").glob("img__*.parquet"))
    assert expected and expected == found, f"image tables differ: only main {sorted(set(expected) - set(found))}, only sense {sorted(set(found) - set(expected))}"
    for name in expected:
        t = pd.read_parquet(q_dir / "assoc" / name).set_index("word")[I.C11]; assert not t.index.duplicated().any(), f"{name}: a query twice"
        lost = sorted(must - set(t.index)); assert not lost, f"{name}: {len(lost)} queries with tiles have no row, e.g. {lost[:3]}"
        v = t.reindex(ids["query"]).reset_index(drop=True); v.insert(0, "word", ids.id.values)
        I.parquet_atomic(v, to / "assoc" / name)
        log[name] = dict(rows=len(v), no_value=int(v[I.C11].isna().any(axis=1).sum()), queries_without_row=int((~ids["query"].isin(t.index)).sum()))
    (to / "expand_log.json").write_text(json.dumps(log, indent=1))                  # outside the mode folder
    return log

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); s = ap.add_subparsers(dest="stage", required=True)
    for n in ("plan", "link", "lindner", "expand"): s.add_parser(n).add_argument("--out", default="sense_img")
    l = s.choices["link"]; l.add_argument("--pre", required=True); l.add_argument("--compsyn", required=True); l.add_argument("--lin", required=True); l.add_argument("--hu"); l.add_argument("--color2vec")
    l = s.choices["lindner"]; l.add_argument("--main-pre", required=True); l.add_argument("--main-palettes", required=True)
    l = s.choices["expand"]; l.add_argument("--main-studies", required=True); l.add_argument("--to", required=True); l.add_argument("--roots", nargs="+", required=True); l.add_argument("--q")
    a = ap.parse_args()
    if a.stage == "plan": r = plan(a.out)
    elif a.stage == "link": r = link(a.out, pre=a.pre, pre_compsyn=a.compsyn, pre_lin=a.lin, pre_hu=a.hu, pre_color2vec=a.color2vec)
    elif a.stage == "lindner": r = lindner(a.out, a.main_pre, a.main_palettes)
    else: r = expand(a.out, a.main_studies, a.to, a.roots, a.q)
    print(json.dumps(r, indent=1))
