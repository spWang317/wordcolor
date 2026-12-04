"""Tests of sense_images.py on synthetic data: the query z equals lindner.stage_z run with that word in the corpus and brute-force
ranks; plan, link and expand keep ids, reuse and no-value rows. Usage: python3 test_sense_images.py [<scratch dir>]"""
import json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, str(Path(__file__).parent))
import imgcore as I, lindner as LD, sense_images as S

def word_file(root, w, rng, nt):
    t, b, v = [], [], []
    for i in range(nt):
        k = sorted(rng.choice(LD.NB, 30, replace=False)); p = rng.choice([.1, .2, .3, .4], 30).astype(np.float32); t += [i] * 30; b += k; v += list(p)
    f = I.out_path(root, w); I.save_npz_atomic(f, tile_n=np.r_[np.ones(nt, int) * 10, 0], hsv_t=np.array(t, np.int32), hsv_b=np.array(b, np.int32),
                                               hsv_v=np.array(v, np.float32), meta=np.array(json.dumps(dict(word=w))))
    return f

def main(tmp):
    tmp = Path(tmp); rng = np.random.default_rng(0); words = [f"w{i}" for i in range(12)]
    files = {w: word_file(tmp / "all", w, rng, int(rng.integers(3, 8))) for w in words}
    LD.stage_z(tmp / "all", tmp / "z"); Z = np.load(tmp / "z/z.npy"); order = pd.read_csv(tmp / "z/z_words.csv").word.tolist()
    for w in words[:-1]: f = files[w]; t = I.out_path(tmp / "corpus", w); t.parent.mkdir(parents=True, exist_ok=True); t.write_bytes(f.read_bytes())
    t = I.out_path(tmp / "sense", "w11"); t.parent.mkdir(parents=True, exist_ok=True); t.write_bytes(files["w11"].read_bytes())
    Zq, Nq = S.query_z(tmp / "corpus", [t]); assert np.allclose(Zq[0], Z[order.index("w11")], atol=2e-4), "query z differs from stage_z"
    a = [np.load(files[w]) for w in words]; bin0 = int(np.load(files["w11"])["hsv_b"][0]); vals, own = [], []
    for k, z in enumerate(a):
        v = np.zeros(int((z["tile_n"] > 0).sum())); m = z["hsv_b"] == bin0; v[z["hsv_t"][m]] = z["hsv_v"][m]; vals.append(v); own += [k] * len(v)
    r = rankdata(np.concatenate(vals)); own = np.array(own); n = (own == 11).sum(); N = len(r)
    assert abs((r[own == 11].sum() - n * (N + 1) / 2) / np.sqrt(n * (N - n) * (N + 1) / 12) - Zq[0, bin0]) < 2e-4, "query z differs from brute-force ranks"
    (tmp / "words.txt").write_text("due\n"); c = tmp / "c.csv"
    pd.DataFrame(dict(word=["due", "bank", "bank", "river", "pike"], clue=["a", "b", "c", "d", "e"], chosen=["s1", "s2", "s2", "name", ""], image_query=["due", "bank land", "bank land", "river", "pike"])).to_csv(c, index=False)
    o = tmp / "out"; p = S.plan(o, [c], tmp / "words.txt"); assert p == dict(ids=2, queries=2, reused=1, new=1), p
    assert (o / "new_queries.txt").read_text() == "bank_land\n"
    f = word_file(tmp / "m", "due", rng, 3); assert S.link(o, pre=tmp / "m") == dict(pre=1) and I.out_path(o / "pre", "due").exists()
    (tmp / "st/assoc").mkdir(parents=True); C = I.C11; d = pd.DataFrame([["due"] + [1 / 11] * 11], columns=["word"] + C)
    d.to_parquet(tmp / "st/assoc/img__x.parquet"); (o / "q/assoc").mkdir(parents=True); d.to_parquet(o / "q/assoc/img__x.parquet")
    (tmp / "none").mkdir()
    try: S.expand(o, tmp / "st", tmp / "to0", [tmp / "none"]); raise SystemExit("a query neither captured nor failed must fail")
    except AssertionError: pass
    (tmp / "none/failed.txt").write_text("bank_land\n")
    lg = S.expand(o, tmp / "st", tmp / "to", [tmp / "none"]); v = pd.read_parquet(tmp / "to/assoc/img__x.parquet").set_index("word")
    assert lg["img__x.parquet"] == dict(rows=2, no_value=1, queries_without_row=1) and v.loc["bank|s2"].isna().all() and abs(v.loc["due|s1"].sum() - 1) < 1e-9
    word_file(o / "pre", "bank_land", rng, 2)
    try: S.expand(o, tmp / "st", tmp / "to3", [tmp / "none"]); raise SystemExit("a query with tiles and no row must fail")
    except AssertionError: pass
    I.out_path(o / "pre", "bank_land").unlink(); d.to_parquet(tmp / "st/assoc/img__y.parquet")
    try: S.expand(o, tmp / "st", tmp / "to2", [tmp / "none"]); raise SystemExit("a missing image table must fail")
    except AssertionError: pass
    print("test_sense_images: all passed")

if __name__ == "__main__":
    if len(sys.argv) > 1: main(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory() as t: main(t)
