"""Lindner et al. 2013 (CIC 21) colour palettes from the significance of HSV bins — corpus-level, so it runs once the
capture is complete (every word's z is ranked against all other words' tiles).
Stage z (Lindner 2012/2013 framework, 2013 p.2, eq. 3): for every HSV 16³ bin, Mann–Whitney–Wilcoxon rank sum of the
word's tiles against all other tiles; z = (T − μ_T) / σ_T, μ_T = N_w (N + 1) / 2, σ²_T = N_w N_w̄ (N + 1) / 12 (no tie
correction, as the paper); ties get the average rank (a tile without the bin has value 0).
Stage palette (2013 p.3, eq. 1–2, Table 1): score s = Σ_bins z(c) · max_n exp(−|c − c_n|² / σ²), σ = 0.1 in HSV [0, 1]³
with circular hue distance; four hue templates (Table 1; reconstruction below); 8 quantised values per parameter;
the highest-scoring palette over all templates. The 5 palette colours → sRGB → frozen LUT, equal weight
→ q (palette_shares). palettes.parquet keeps the palette at full precision (palette_hsv) = the pre-LUT output; to_q.py
applies the table to it, so a lookup-table alternative re-reads the palettes without re-ranking.
Where the paper is open (sign of the exponent, quantised values, α range) the choice is noted at the constants below.
Usage: python3 lindner.py z --pre pre --out lindner    then    python3 lindner.py palette --out lindner [--workers 8]"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import imgcore as I

NB = 4096; SIGMA = 0.1
CENTRES = np.stack(np.meshgrid(*[(np.arange(16) + 0.5) / 16] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)   # bin = (h*16+s)*16+v
# Table 1 (p.3), checked cell by cell against the rendered printed table: per palette colour (Δh, Δs, Δv);
# "a" = α multiples (analogous)
TEMPLATES = {
    "monochromatic": [(0, -.3, .05), (0, 0, .3), (0, 0, 0), (0, -.3, .3), (0, 0, -.2)],
    "complementary": [(0, -.1, .3), (0, .1, -.2), (0, 0, 0), (.5, .2, -.2), (.5, 0, 0)],
    "analogous":     [("-2a", .05, .1), ("-1a", .05, .05), (0, 0, 0), ("1a", .05, .05), ("2a", .05, .1)],
    "triad":         [(.33, -.1, 0), (0, .1, -.3), (0, 0, 0), (.66, .1, -.2), (.66, 0, .3)]}
Q = (np.arange(8) + 0.5) / 8                      # 8 quantised values per parameter (centres of 8 equal intervals; paper open)
ALPHA = Q / 8                                     # α in (0, 1/8): the 5 analogous hues stay within half the hue circle (paper open)

# ---------- stage z ----------
def stage_z(pre, out, passes=8):
    """memory: the corpus has about 0.9 M tiles × ~1,000 non-empty bins; bins are processed in `passes` groups, each pass
    reading every word file once and keeping only that group's entries (≈ 1.3 GB per pass at 8 passes)."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); files = sorted(Path(pre).glob("??/*.npz"))
    words, ntile = [], []
    for f in files:                                                                 # tile counts and word order
        z = np.load(f); words.append(json.loads(str(z["meta"]))["word"]); ntile.append(int((z["tile_n"] > 0).sum()))
    N = int(sum(ntile)); owner = np.repeat(np.arange(len(words)), ntile); Nw = np.array(ntile, float)
    sd = np.sqrt(Nw * (N - Nw) * (N + 1) / 12); Z = np.zeros((len(words), NB), np.float32); per = NB // passes
    from scipy.stats import rankdata
    for ps in range(passes):
        lo, hi = ps * per, (ps + 1) * per; tid, bins, vals = [], [], []; base = 0
        for f in files:
            z = np.load(f); n = z["tile_n"]; ok = n > 0; remap = -np.ones(len(n), np.int64); remap[ok] = np.arange(ok.sum()) + base
            t, b, v = z["hsv_t"], z["hsv_b"], z["hsv_v"]
            m = (b >= lo) & (b < hi) & (ok[t] if len(t) else np.zeros(0, bool))
            tid.append(remap[t[m]].astype(np.int32)); bins.append(b[m].astype(np.int16)); vals.append(v[m]); base += int(ok.sum())
        tid, bins, vals = np.concatenate(tid), np.concatenate(bins), np.concatenate(vals)
        order = np.argsort(bins, kind="stable"); tid, bins, vals = tid[order], bins[order], vals[order]
        cuts = np.searchsorted(bins, np.arange(lo, hi + 1))
        for b in range(lo, hi):
            ids, vs = tid[cuts[b - lo]:cuts[b - lo + 1]], vals[cuts[b - lo]:cuts[b - lo + 1]]; n0 = N - len(ids)
            T = Nw * (n0 + 1) / 2                                                       # every tile starts at the zero rank
            if len(ids): T = T + np.bincount(owner[ids], weights=n0 + rankdata(vs) - (n0 + 1) / 2, minlength=len(words))
            Z[:, b] = (T - Nw * (N + 1) / 2) / np.where(sd > 0, sd, np.nan)
    np.save(out / "z.npy", Z); pd.Series(words).to_csv(out / "z_words.csv", index=False, header=["word"])
    return len(words), N

# ---------- stage palette ----------
def palettes_for(template):
    """all quantised palettes of a template: (combos, 5, 3) HSV in [0,1] and the parameter tuples."""
    rows, params = [], []
    alphas = ALPHA if template == "analogous" else [0.0]
    for h in Q:
        for s in Q:
            for v in Q:
                for a in alphas:
                    cols = []
                    for dh, ds, dv in TEMPLATES[template]:
                        dh = float(dh[:-1]) * a if isinstance(dh, str) else dh
                        cols.append(((h + dh) % 1.0, min(max(s + ds, 0), 1), min(max(v + dv, 0), 1)))
                    rows.append(cols); params.append((h, s, v, a))
    return np.array(rows), params

_PAL = {}
def best_palette(z):
    best = (-np.inf, None, None)
    for name in TEMPLATES:
        if name not in _PAL: _PAL[name] = palettes_for(name)
        P, params = _PAL[name]; zz = np.nan_to_num(z).astype(np.float32); S = np.empty(len(P))
        for i in range(0, len(P), 128):                                               # chunks keep memory small
            Pc = P[i:i + 128].astype(np.float32)
            dh = np.abs(Pc[:, :, None, 0] - CENTRES[None, None, :, 0]); dh = np.minimum(dh, 1 - dh)
            d2 = dh ** 2 + (Pc[:, :, None, 1] - CENTRES[None, None, :, 1]) ** 2 + (Pc[:, :, None, 2] - CENTRES[None, None, :, 2]) ** 2
            S[i:i + 128] = np.exp(-d2 / SIGMA ** 2).max(1) @ zz
        k = int(S.argmax())
        if S[k] > best[0]: best = (float(S[k]), name, P[k])
    return best

def palette_shares(P):
    """palette (5, 3) HSV in [0, 1] → 11 shares: every colour equal weight, read by the table selected by WC_LUT."""
    from matplotlib.colors import hsv_to_rgb
    rgb = hsv_to_rgb(np.asarray(P, float).reshape(-1, 1, 3)).reshape(-1, 3) * 255
    q = I.lut(rgb).mean(0); return q / q.sum()

def stage_palette(out, workers=1):
    out = Path(out); Z = np.load(out / "z.npy"); words = pd.read_csv(out / "z_words.csv", keep_default_na=False).word
    rows = []
    for w, z in zip(words, Z):
        s, name, P = best_palette(z); q = palette_shares(P)
        rows.append(dict(word=w, template=name, score=s, palette_hsv=json.dumps(P.tolist()), **dict(zip(I.C11, q))))
    I.parquet_atomic(pd.DataFrame(rows), out / "palettes.parquet"); return len(rows)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("stage", choices=["z", "palette"]); a.add_argument("--pre", default="pre")
    a.add_argument("--out", default="lindner"); x = a.parse_args()
    print(stage_z(x.pre, x.out) if x.stage == "z" else stage_palette(x.out))
