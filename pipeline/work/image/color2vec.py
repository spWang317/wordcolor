"""Color2Vec (Xu, Park & Lee 2023, ACM TOCHI 30(4), 51) on the shared screenshot tiles. Word value = the paper's
identity-colour score CF-ITF (pp. 51:5–51:7, Eq. 1–4), the one per-word colour score the paper defines without the user's
settings; the later stages (Color2Vec embedding, ICXIC palette selection with a · b, Matsuda harmony, Word2Vec map) do not
enter a word's value and are not run.

Published steps and what this script does:
  images       : the word's image-search results  → the shared screenshot tiles, one tile = one image (imgcore.tile_pixels:
                 page-background pixels removed, overlay undone); tiles without a picture pixel are skipped.
  search rank k: "search order"                    → the order of the capture's `tiles` list (the results page's document
                 order); k = 1..n over the tiles that have pixels, n = their number.
  segmentation : Mean-shift, one parameter (51:5)  → sklearn MeanShift on the tile's RGB pixels (colour only, no position),
                 one bandwidth h for every tile, chosen before the run by `calib` (see below); a segment = one cluster label,
                 its colour = the mean RGB of its pixels, its area = its pixel count / the tile's pixel count.
  colour units : NCD Hue & Tone 130 (commercial colour chart) → ISCC-NBS 267 centroid colours (Kelly 1958, public), each
                 segment to the nearest centroid by CIELAB ΔE76 (D65).
  CF-ITF       : Eq. (1)–(4) as printed: O(k) = −0.8·log_n k + 1 (O = 1 when n = 1); P(cp) = 2/√(2π)·exp(−½(10cp − 5)² + 1);
                 cf_{u,j} = Σ_k O(k)·P(cp_{u,k}) over all k (cp = 0 included); tf_u = Σ_j cf_{u,j} over the dictionary words
                 that have tiles (not normalised); CF-ITF_{u,j} = cf_{u,j} · ln(max tf / (tf_u + 1)).
  11 colours   : the shared patch rule (frozen.patch_rule): CF-ITF clipped at 0, spread by each centroid's lookup-table
                 probabilities, sum 1. No tile with pixels → no value (NaN); patch-rule sum 0 → no signal (zeros).

Modes
  pre   : python color2vec.py pre --roots <pictures roots> --bandwidth H --out pre_color2vec [--workers N] [--words FILE]
          per word <out>/<2 hex>/<word>.npz: seg_tile (tile position 0..n−1), seg_rgb, seg_n, tile_npx, tile_index (the tile's place in
          the capture's `tiles` list, before skipping empty tiles), meta (bandwidth, sklearn version, row_order_diff).
          Failed words are listed in <out>/errors.txt and stop the run (exit 1). Resumable, atomic writes, CPU.
  calib : python color2vec.py calib --roots ... --grid 8,12,... --n-words 200 --seed 20261207 --exclude FILE --out calib.json
          per h: median number of distinct ISCC-NBS units per tile; h = the value whose median is nearest 15 (51:10
          "segmented and quantized to 10∼20 colors"), ties → the smaller h (51:5: Mean-shift "can preserve salient colors in
          small regions"). A choice at either end of the grid stops the run (widen the grid).
  table : python color2vec.py table --pre pre_color2vec --out studies/assoc/img__color2vec.parquet (--tf-out tf.json | --tf-in tf.json)
          [--expect-words FILE] [--words FILE]; the dictionary run writes tf (--tf-out, with the bandwidth and the colour-table sha256); sense
          pictures and new words use that fixed tf (--tf-in, checked against both). One bandwidth per folder.
  summary: python color2vec.py summary --pre pre_color2vec   (segments per tile, tiles off row order — no word values)"""
import argparse, hashlib, json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread per worker (numeric sums in one order), set before numpy loads
from multiprocessing import get_context
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import imgcore as I

ISCC = I.W / "ext/iscc_nbs/iscc_nbs_267.tsv"
TARGET = 15              # middle of "10∼20 colors" (51:10)
_U = {}

def units():
    """ISCC-NBS 267: (Lab D65 (267×3), sRGB 0–255 (267×3)); checked against the build's recorded sha256."""
    if not _U:
        rec = json.loads((ISCC.parent / "iscc_nbs_267_run.json").read_text())
        assert hashlib.sha256(ISCC.read_bytes()).hexdigest() == rec["output_sha256"], "iscc_nbs_267.tsv is not the built file"
        d = pd.read_csv(ISCC, sep="\t")
        assert len(d) == 267
        _U["lab"] = d[["L_D65", "a_D65", "b_D65"]].to_numpy(float); _U["rgb"] = d[["R", "G", "B"]].to_numpy(float)
    return _U["lab"], _U["rgb"]

_M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])     # IEC 61966-2-1 matrix
_WHITE = np.array([0.9504559270516716, 1.0, 1.0890577507598784])                          # D65, CIE 1931 2° xy (0.3127, 0.3290)

def srgb_to_lab(rgb):
    """sRGB 0–255 (…×3) → CIELAB, D65 — the same constants as the centroid build (colour-science sRGB, D65 xy)."""
    c = np.asarray(rgb, float) / 255; lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    t = (lin @ _M.T) / _WHITE; d = 6 / 29
    f = np.where(t > d ** 3, np.cbrt(t), t / (3 * d * d) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)

def assign(seg_rgb):
    """segment mean colours (S×3) → index of the nearest ISCC-NBS centroid (ΔE76)."""
    lab, _ = units(); s = srgb_to_lab(seg_rgb)
    return np.argmin(((s[:, None, :] - lab[None]) ** 2).sum(-1), 1) if len(s) else np.zeros(0, int)

def segment(px, h):
    """one tile's pixels (n×3) → (mean RGB per label (L×3), pixel count per label (L,)). Colour-space Mean-shift."""
    from sklearn.cluster import MeanShift
    x = np.asarray(px, np.float64)
    lab = MeanShift(bandwidth=h, bin_seeding=True, cluster_all=True).fit_predict(x)
    ids = np.unique(lab); n = np.array([(lab == i).sum() for i in ids])
    return np.array([x[lab == i].mean(0) for i in ids]), n

def word_segments(info, im, h):
    seg_tile, seg_rgb, seg_n, tile_npx, tile_index = [], [], [], [], []
    for t, crop in enumerate(I.tiles(info, im)):
        px = I.tile_pixels(crop)
        if len(px) == 0: continue
        m, n = segment(px, h); k = len(tile_npx)
        seg_tile += [k] * len(n); seg_rgb.append(m); seg_n.append(n); tile_npx.append(len(px)); tile_index.append(t)
    return (np.array(seg_tile, int), np.concatenate(seg_rgb) if seg_rgb else np.zeros((0, 3)),
            np.concatenate(seg_n) if seg_n else np.zeros(0, int), np.array(tile_npx, int), np.array(tile_index, int))

# ---------- Eq. (1)–(4) ----------
def O(k, n):
    """Eq. (3): rank weight, k = 1..n."""
    k = np.asarray(k, float)
    return np.ones_like(k) if n == 1 else -0.8 * np.log(k) / np.log(n) + 1

def P(cp):
    """Eq. (4) as printed, "+1" inside the exponent."""
    return 2 / np.sqrt(2 * np.pi) * np.exp(-0.5 * (10 * np.asarray(cp, float) - 5) ** 2 + 1)

def cf(seg_tile, seg_u, seg_n, tile_npx, nu=267):
    """Eq. (2): cf_u = Σ_k O(k)·P(cp_{u,k}); cp_{u,k} = area share of unit u in tile k. None when no tile has pixels."""
    n = len(tile_npx)
    if n == 0: return None
    cp = np.zeros((n, nu)); np.add.at(cp, (seg_tile, seg_u), seg_n / tile_npx[seg_tile])
    return O(np.arange(1, n + 1), n) @ P(cp)

def cf_itf(cfv, tf):
    """Eq. (1)."""
    return cfv * np.log(tf.max() / (tf + 1))

def q11(score):
    """the shared patch rule over the 267 centroid colours."""
    _, rgb = units(); return I.patch_rule(score, I.lut(rgb))

# ---------- modes ----------
def pre_files(pre):
    """the finished word files of a pre folder (atomic-write leftovers *.partNNN.npz are not words); one file per word."""
    fs = sorted(f for f in Path(pre).glob("??/*.npz") if ".part" not in f.name)
    names = [f.name for f in fs]; assert len(names) == len(set(names)), "a word stored twice"
    return fs

def row_order_diff(info):
    """number of tiles whose place in the capture's list differs from top-to-bottom, left-to-right order (a check only)."""
    r = [(round(y0), round(x0)) for x0, y0, x1, y1 in info["tiles"]]
    return int(sum(a != b for a, b in zip(r, sorted(r))))
def _pre_one(args):
    row, out, h = args
    p = I.out_path(out, row["word"])
    if p.exists():
        b = json.loads(str(np.load(p)["meta"]))["bandwidth"]
        return (row["word"], "skip") if float(b) == float(h) else (row["word"], f"error stored with bandwidth {b}, not {h}")
    try: info, im = I.load(row)
    except Exception as e: return row["word"], f"error {e}"
    st, sr, sn, tn, ti = word_segments(info, im, h)
    import sklearn
    meta = dict(word=row["word"], image=row["image"], json=row["json"], captured_at=row["captured_at"], machine=row["machine"],
                bandwidth=h, bin_seeding=True, cluster_all=True, sklearn=sklearn.__version__, n_tiles_capture=len(info["tiles"]), row_order_diff=row_order_diff(info))
    I.save_npz_atomic(p, seg_tile=st, seg_rgb=sr, seg_n=sn, tile_npx=tn, tile_index=ti, meta=np.array(json.dumps(meta)))
    return row["word"], "ok"

def _calib_one(args):
    row, grid = args
    try: info, im = I.load(row)
    except Exception as e: return row["word"], None, f"error {e}"
    out = {h: [] for h in grid}
    for crop in I.tiles(info, im):
        px = I.tile_pixels(crop)
        if len(px) == 0: continue
        for h in grid:
            m, _ = segment(px, h); out[h].append(int(len(np.unique(assign(m)))))
    return row["word"], out, "ok"

def choose(med):
    """{h: median} → (h whose median is nearest TARGET, ties → the smaller h; True when that h is an end of the grid)."""
    best = min(med, key=lambda h: (abs(med[h] - TARGET), h)); return best, best in (min(med), max(med))

def calib(roots, grid, n_words, seed, exclude, out, workers):
    d = I.captures(roots)
    if exclude: d = d[~d.word.isin(set(Path(exclude).read_text().split()))]
    d = d.sample(n=n_words, random_state=seed).sort_values("word")
    jobs = [(r, grid) for r in d.to_dict("records")]
    res = map(_calib_one, jobs) if workers == 1 else get_context("spawn").Pool(workers).imap_unordered(_calib_one, jobs, chunksize=1)
    counts = {h: [] for h in grid}; words = []
    for w, o, s in res:
        if o is None: print(w, s, flush=True); raise SystemExit(f"STOP: {w} could not be read ({s})")
        words.append(w)
        for h in grid: counts[h] += o[h]
    med = {h: float(np.median(counts[h])) for h in grid}
    best, edge = choose(med)
    rec = dict(rule=f"median distinct ISCC-NBS units per tile nearest {TARGET}, ties -> smaller h", seed=seed, grid=grid,
               n_words=len(words), words_sha256=hashlib.sha256("\n".join(sorted(words)).encode()).hexdigest(),
               n_tiles=len(counts[grid[0]]), median=med,
               quartiles={h: [float(np.percentile(counts[h], q)) for q in (25, 75)] for h in grid},
               chosen=None if edge else best, stop="grid edge: widen the grid" if edge else None)
    Path(out).write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))

def table(pre, out, tf_out=None, tf_in=None, expect_words=None, words=None):
    """exactly one of tf_out (the dictionary run: tf from this folder) and tf_in (sense pictures, new words: the stored tf)."""
    assert (tf_out is None) != (tf_in is None), "give exactly one of --tf-out and --tf-in"
    only = set(Path(words).read_text().split()) if words else None              # a word list: only these words (the module's new words)
    words, C, hs, sk = [], [], set(), set()
    for f in pre_files(pre):
        z = np.load(f); m = json.loads(str(z["meta"]))
        if only is not None and m["word"] not in only: continue
        words.append(m["word"]); hs.add(float(m["bandwidth"])); sk.add(m["sklearn"])
        C.append(cf(z["seg_tile"], assign(z["seg_rgb"]), z["seg_n"], z["tile_npx"]))
    assert len(hs) == 1 and len(sk) == 1, f"one bandwidth and one sklearn version per folder, found {hs} {sk}"
    h = hs.pop(); iscc = hashlib.sha256(ISCC.read_bytes()).hexdigest()
    if expect_words:
        want = set(Path(expect_words).read_text().split()); got = set(words)
        assert got == want, f"{len(want - got)} expected words without a file, {len(got - want)} files not expected"
    if tf_in:
        rec = json.loads(Path(tf_in).read_text()); tf = np.array(rec["tf"], float)
        assert len(tf) == 267 and rec["iscc_sha256"] == iscc and float(rec["bandwidth"]) == h, "the stored tf is not for this bandwidth / colour table"
    else:
        tf = np.sum([c for c in C if c is not None], 0)
        Path(tf_out).write_text(json.dumps(dict(tf=tf.tolist(), n_words=sum(c is not None for c in C), pre=str(pre), bandwidth=h,
                                                sklearn=sk.pop(), iscc_sha256=iscc)))
    rows = [np.full(11, np.nan) if c is None else q11(cf_itf(c, tf)) for c in C]
    d = pd.DataFrame(np.array(rows, float).reshape(-1, 11), columns=I.C11); d.insert(0, "word", words)
    I.parquet_atomic(d, Path(out)); print("wrote", out, len(d), "words;", int(np.isnan(d[I.C11[0]]).sum()), "no value;",
                                          int(((d[I.C11].sum(1) == 0) & d[I.C11[0]].notna()).sum()), "no signal")

def summary(pre):
    """checks without word values: segments per tile, tiles whose list place differs from row order."""
    segs, diff, tiles = [], 0, 0
    for f in pre_files(pre):
        z = np.load(f); m = json.loads(str(z["meta"]))
        segs += np.bincount(z["seg_tile"], minlength=len(z["tile_npx"])).tolist(); diff += m["row_order_diff"]; tiles += m["n_tiles_capture"]
    q = np.percentile(segs, [10, 25, 50, 75, 90]).tolist() if segs else []
    print(json.dumps(dict(words=len(pre_files(pre)), tiles_with_pixels=len(segs), segments_per_tile_p10_25_50_75_90=q,
                          tiles_off_row_order=diff, tiles_in_captures=tiles)))

if __name__ == "__main__":
    a = argparse.ArgumentParser(); s = a.add_subparsers(dest="mode", required=True)
    p = s.add_parser("pre"); p.add_argument("--roots", nargs="+", required=True); p.add_argument("--bandwidth", type=float, required=True)
    p.add_argument("--out", default="pre_color2vec"); p.add_argument("--workers", type=int, default=1); p.add_argument("--words")
    c = s.add_parser("calib"); c.add_argument("--roots", nargs="+", required=True); c.add_argument("--grid", default="8,12,16,20,24,32,40,48,64")
    c.add_argument("--n-words", type=int, default=200); c.add_argument("--seed", type=int, default=20261207); c.add_argument("--exclude")
    c.add_argument("--out", default="calib.json"); c.add_argument("--workers", type=int, default=1)
    t = s.add_parser("table"); t.add_argument("--pre", required=True); t.add_argument("--out", required=True)
    g = t.add_mutually_exclusive_group(required=True); g.add_argument("--tf-out"); g.add_argument("--tf-in")
    t.add_argument("--expect-words", help="word list the folder must cover exactly (the dictionary run: the captured dictionary words)")
    t.add_argument("--words", help="only these words of the folder (with --tf-in: words outside the dictionary)")
    u = s.add_parser("summary"); u.add_argument("--pre", required=True)
    x = a.parse_args()
    if x.mode == "pre":
        d = I.captures(x.roots)
        if x.words: d = d[d.word.isin(set(Path(x.words).read_text().split()))]
        jobs = [(r, x.out, x.bandwidth) for r in d.to_dict("records")]; print(f"{len(jobs)} captured words -> {x.out}", flush=True)
        res = map(_pre_one, jobs) if x.workers == 1 else get_context("spawn").Pool(x.workers).imap_unordered(_pre_one, jobs, chunksize=2)
        k = {"ok": 0, "skip": 0, "error": 0}; errors = []
        for i, (w, st) in enumerate(res, 1):
            k[st.split()[0]] += 1
            if st.startswith("error"): print(w, st, flush=True); errors.append(f"{w}\t{st}")
            if i % 500 == 0: print(f"{i}/{len(jobs)} {k}", flush=True)
        Path(x.out).mkdir(parents=True, exist_ok=True); (Path(x.out) / "errors.txt").write_text("".join(e + "\n" for e in errors))
        print("done", k)
        if errors: sys.exit(f"STOP: {len(errors)} words failed (listed in {x.out}/errors.txt)")
    elif x.mode == "calib":
        calib(x.roots, [float(g) for g in x.grid.split(",")], x.n_words, x.seed, x.exclude, x.out, x.workers)
    elif x.mode == "summary":
        summary(x.pre)
    else:
        assert not (x.words and x.tf_out), "--words goes with --tf-in (tf is made from the whole dictionary folder)"
        table(x.pre, x.out, x.tf_out, x.tf_in, x.expect_words, x.words)
