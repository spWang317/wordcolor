"""Tests of the 3D boundary tables (report, never tune). The procedure below was fixed before any test set was opened.

Models compared on the same responses:
  merged (main), xkcd, screenshot — our LUTs, trilinear lookup on the sRGB grid. Screenshot grid points with no defined
               value (0.05%) give an all-zero row: counted as "undefined" (never correct, log loss at 1/11) and reported.
  w2c        — van de Weijer et al. 2009 (pilot/ext/w2c.mat), index r//8 + 32 g//8 + 1024 b//8
  v1_1d      — a per-pixel classifier built from the v1 PLOS ONE boundary constants (v1_1d_constants.py, verbatim), using
               v1's own rgb_to_lch: chroma < threshold → black/grey/white by L, else hue range. This is our reading of v1,
               not v1 itself (v1 produced separate hue and lightness shares). v1 has no brown: macro recall capped at 10/11.
               Hard labels: its log loss is not interpreted.
  knn50      — baseline from the same A1 material: 50 nearest A1 named points (basic / modifier+basic) in Lab,
               sex-balanced weighted vote

Test sets (each opened once; log in data/sealed/OPENED.txt):
  mylonas   — Mylonas et al. 2026, American/British English, Native Speaker or Bilingual (main); also US/UK separately and
              all proficiency levels (sensitivity); same name rules; clusters = participants
  lindsey   — Lindsey & Brown 2014, 51 subjects x 330 WCS chips; also the 230 chips inside the sRGB gamut; clusters = subjects

Metrics with 95% cluster-bootstrap intervals (2,000 resamples, seed 20261017, same resamples for every model):
accuracy, macro recall, macro recall without brown, log loss (floor 1e-4), per-colour recall; paired differences.
Human agreement: same-cell / same-sample / leave-one-subject-out pair agreement — an agreement rate, not an accuracy ceiling;
the share of the cell majority is given as the upper reference.

Usage:
  python eval_lut.py --dry              Mylonas/Lindsey with labels randomly permuted (tests code; reveals nothing)
  python eval_lut.py --open mylonas|lindsey
Guard (once per LUT version — results of every version are reported): pre-checks (hashes, inputs) run first; then "opened <set> code=<sha> luts=<sha>" is logged; on success
"completed <set> luts=<sha> out=<sha>". A completed set is never re-run; an opened-but-not-completed set may be re-run only with
identical code and LUT hashes (crash recovery)."""
import argparse, datetime, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from skimage.color import rgb2lab

HERE = Path(__file__).parent; D = HERE / "data"; S = D / "sealed"
sys.path.insert(0, str(HERE.parent / "pilot")); sys.path.insert(0, str(HERE))
from lut_w2c import W2C                                     # (32768, 11), column order = BASIC
from v1_1d_constants import CHROMA_THRESHOLD, HUE_RANGES, LIGHT_RANGES, rgb_to_lch
BASIC = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
NOBROWN = [i for i, c in enumerate(BASIC) if c != "brown"]
MODS = {"light", "dark", "pale", "bright", "deep", "pastel", "dull", "muted", "vivid", "medium", "very", "faded",
        "dusty", "soft", "rich", "neon", "hot", "baby", "royal", "dirty"}
FLOOR, NBOOT, SEED = 1e-4, 2000, 20261017
OPENED = S / "OPENED.txt"
LUT_FILES = [D / f"lut_{n}.npz" for n in ["merged", "xkcd", "screenshot"]]

def sha(paths): h = hashlib.sha256(); [h.update(Path(p).read_bytes()) for p in paths]; return h.hexdigest()[:16]

# ---------- models: each returns (N, 11) probabilities; an all-zero row = undefined ----------
def lut_model(name):
    z = np.load(D / f"lut_{name}.npz"); grid = z["grid"].astype(float); P = np.nan_to_num(z["probs"].astype(np.float64))
    assert list(z["colours"]) == BASIC
    def f(rgb):
        idx = np.stack([np.interp(rgb[:, k].astype(float), grid, np.arange(len(grid))) for k in range(3)])
        out = np.stack([map_coordinates(P[..., c], idx, order=1, mode="nearest") for c in range(11)], 1)
        s = out.sum(1, keepdims=True); return np.where(s > 0, out / np.where(s > 0, s, 1), 0)   # renormalise; 0 row = undefined
    return f
def w2c(rgb):
    rgb = rgb.astype(np.int64); return W2C[rgb[:, 0] // 8 + 32 * (rgb[:, 1] // 8) + 1024 * (rgb[:, 2] // 8)]
def lab_of(rgb): return rgb2lab((rgb.astype(float) / 255).reshape(-1, 1, 3)).reshape(-1, 3)
def v1_1d(rgb):
    lch = rgb_to_lch(rgb.astype(np.uint8)); L, C, H = lch[:, 0], lch[:, 1], lch[:, 2]
    out = np.zeros((len(rgb), 11))
    for c, (lo, hi) in LIGHT_RANGES.items():
        m = (C < CHROMA_THRESHOLD) & (L >= lo) & (L <= hi) & (out.sum(1) == 0); out[m, BASIC.index(c)] = 1
    for c, rs in HUE_RANGES.items():
        for lo, hi in rs:
            m = (C >= CHROMA_THRESHOLD) & (H >= lo) & (H <= hi) & (out.sum(1) == 0); out[m, BASIC.index(c)] = 1
    return out
def knn50_model():
    a1 = pd.read_parquet(D / "A1.parquet"); a1 = a1[a1.kind.isin(["basic", "modifier_basic"])]
    tree = cKDTree(a1[["L", "A", "B"]].to_numpy()); y = a1.basic.map(BASIC.index).to_numpy(); w = a1.w.to_numpy()
    def f(rgb):
        out = np.zeros((len(rgb), 11)); lab = lab_of(rgb)
        for s in range(0, len(lab), 50000):
            _, ix = tree.query(lab[s:s + 50000], k=50)
            for c in range(11): out[s:s + 50000, c] = (w[ix] * (y[ix] == c)).sum(1)
        return out / out.sum(1, keepdims=True)
    return f
def all_models():
    return {"merged": lut_model("merged"), "xkcd": lut_model("xkcd"), "screenshot": lut_model("screenshot"),
            "w2c": w2c, "v1_1d": v1_1d, "knn50": knn50_model()}

# ---------- name rule (identical to prepare_xkcd.py's name rules 1-2) ----------
def basic_of(names):
    n = names.fillna("").str.lower().str.strip().str.replace(r"[-_]", " ", regex=True).str.replace(r"\s+", " ", regex=True)
    n = n.str.replace(r"\bgray\b", "grey", regex=True)
    def r(x):
        t = x.split()
        if any(w.endswith("ish") for w in t) or sum(w in BASIC for w in t) >= 2: return None
        if len(t) == 1 and t[0] in BASIC: return t[0]
        if len(t) >= 2 and t[-1] in BASIC and all(w in MODS for w in t[:-1]): return t[-1]
        return None
    return n.map(r)

def pair_agreement(group, y):
    t = pd.crosstab(group, y).to_numpy().astype(float); n = t.sum(1)
    return float((t * (t - 1)).sum() / (n * (n - 1)).sum()), float(t.max(1).sum() / n.sum())   # pair agreement, majority share

# ---------- test sets → list of (label, rgb, y, w, cluster, extra-lines) ----------
def mylonas_sets(dry):
    m0 = pd.read_csv(HERE / "ext/mylonas2026/SCF/data/processed_combined_data.csv", encoding="utf-8-sig", low_memory=False)
    m0 = m0[m0.language.isin(["American English", "British English"])].assign(basic=basic_of(m0.color_name))
    vc = m0.colour_vision_test.value_counts(dropna=False).to_dict()
    m0 = m0[m0.basic.notna()]; out = []
    subsets = [("Native/Bilingual (main)", m0.language_skills.isin(["Native Speaker", "Bilingual"])),
               ("American English, Native/Bilingual", m0.language_skills.isin(["Native Speaker", "Bilingual"]) & (m0.language == "American English")),
               ("British English, Native/Bilingual", m0.language_skills.isin(["Native Speaker", "Bilingual"]) & (m0.language == "British English")),
               ("all proficiency levels (sensitivity)", m0.language.notna())]
    for lab, mask in subsets:
        m = m0[mask]; rgb = m[["red", "green", "blue"]].to_numpy(); y = m.basic.map(BASIC.index).to_numpy()
        if dry: y = np.random.default_rng(0).permutation(y)
        pa, mj = pair_agreement(m.color_id.to_numpy(), y)
        notes = [f"Human agreement: two responses to the same colour sample agree {pa:.3f}; sample-majority share {mj:.3f}.",
                 f"colour_vision_test values in the English rows (before filtering): {vc}"]
        out.append((f"Mylonas 2026 — {lab}" + (" — DRY, labels permuted" if dry else ""), rgb, y, np.full(len(y), 1 / len(y)),
                    m.user_id.astype(str).to_numpy(), notes, ("samples", m.color_id.to_numpy())))
    return out
def lindsey_sets(dry):
    ch = pd.read_csv(D / "lindsey_chips.csv").set_index("chip")
    x = pd.read_excel(HERE / "ext/lindsey2014/bcNamesEnglish51SubjForDistribution.xlsx", header=None).iloc[1:].set_index(0)
    x = x.apply(lambda c: c.str.strip().str.lower().replace({"gray": "grey"})); ch = ch.loc[x.index]
    Y = np.vectorize(BASIC.index)(x.to_numpy())                     # (330, 51)
    if dry: Y = np.random.default_rng(0).permutation(Y.ravel()).reshape(Y.shape)
    out = []
    for lab, keep in [("all 330 chips", np.ones(len(ch), bool)), ("230 chips inside the sRGB gamut", ~ch.clipped.to_numpy())]:
        Yk = Y[keep]; nchip = len(Yk); rgbc = ch[["r", "g", "b"]].to_numpy()[keep]
        rgb = np.repeat(rgbc, 51, 0); y = Yk.ravel(); subj = np.tile(np.arange(51), nchip)
        agree = []                                                   # leave-one-subject-out, ties: any tied colour counts
        for s in range(51):
            cnt = np.stack([np.bincount(r, minlength=11) for r in np.delete(Yk, s, 1)]); top = cnt == cnt.max(1, keepdims=True)
            agree.append(np.mean(top[np.arange(nchip), Yk[:, s]]))
        notes = [f"Human agreement: leave-one-subject-out agreement with the majority of the other 50 (ties: any tied colour) {np.mean(agree):.3f}.",
                 "Chip colours: WCS colorimetry (Illuminant C) → Bradford to D65 → sRGB; physical chips named under lighting, shown here as screen sRGB.",
                 "Per-chip naming counts were stored in lindsey_chips.csv before opening (descriptive only); this set was not sealed."]
        out.append((f"Lindsey & Brown 2014 — {lab}" + (" — DRY, labels permuted" if dry else ""), rgb, y, np.full(len(y), 1 / len(y)), subj, notes,
                    ("chips", np.repeat(np.arange(nchip), 51))))
    return out

# ---------- metrics ----------
def cluster_stats(P, y, w, cl):
    undefined = P.sum(1) == 0
    pred = np.where(undefined, -1, P.argmax(1)); u, inv = np.unique(cl, return_inverse=True); K = len(u)
    corr = np.zeros((K, 11)); tot = np.zeros((K, 11)); ll = np.zeros(K)
    np.add.at(corr, (inv, y), w * (pred == y)); np.add.at(tot, (inv, y), w)
    py = np.where(undefined, 1 / 11, P[np.arange(len(y)), y])
    np.add.at(ll, inv, -w * np.log(np.clip(py, FLOOR, 1)))
    return corr, tot, ll, int(undefined.sum())
def metrics(corr, tot, ll, k=None):
    c, t, l = (corr.sum(0), tot.sum(0), ll.sum()) if k is None else (k @ corr, k @ tot, k @ ll)
    rec = c / np.where(t > 0, t, np.nan)
    return dict(accuracy=c.sum() / t.sum(), macro_recall=np.nanmean(rec), macro_recall_nobrown=np.nanmean(rec[NOBROWN]),
                logloss=l / t.sum(), recall=rec)
def ci(a): return np.percentile(a, [2.5, 97.5])

def evaluate(tag, rgb, y, w, cl, notes, unit=None, models=None, dry=False):
    P = {m: f(rgb) for m, f in models.items()}
    st = {m: cluster_stats(P[m], y, w, cl) for m in models}
    K = len(st["merged"][2]); boots = np.random.default_rng(SEED).multinomial(K, np.full(K, 1 / K), size=NBOOT).astype(float)
    point = {m: metrics(*st[m][:3]) for m in models}
    B = {m: [metrics(*st[m][:3], k) for k in boots] for m in models}
    arr = lambda m, key: np.array([b[key] for b in B[m]])
    res = {"set": tag, "responses": int(len(y)), "clusters": K, "models": {}, "diffs": {}}
    out = [f"## {tag}", "", f"responses {len(y):,} · clusters {K:,}", ""] + [f"- {n}" for n in notes] + ["",
           "| model | accuracy [95% CI] | macro recall [95% CI] | macro recall w/o brown | log loss [95% CI] | undefined |", "|---|---|---|---|---|---|"]
    for m in models:
        p = point[m]; r = {}
        for key in ["accuracy", "macro_recall", "macro_recall_nobrown", "logloss"]: r[key] = [float(p[key]), *map(float, ci(arr(m, key)))]
        r["recall"] = [[float(v), *map(float, ci(np.array([b["recall"][c] for b in B[m]])))] for c, v in enumerate(p["recall"])]
        r["undefined"] = st[m][3]; res["models"][m] = r
        ll_note = " (hard labels — not interpreted)" if m == "v1_1d" else ""
        out.append(f"| {m} | {r['accuracy'][0]:.3f} [{r['accuracy'][1]:.3f}, {r['accuracy'][2]:.3f}] | {r['macro_recall'][0]:.3f} [{r['macro_recall'][1]:.3f}, {r['macro_recall'][2]:.3f}] | "
                   f"{r['macro_recall_nobrown'][0]:.3f} | {r['logloss'][0]:.3f} [{r['logloss'][1]:.3f}, {r['logloss'][2]:.3f}]{ll_note} | {r['undefined']} |")
    out += ["", "Per-colour recall [95% CI]:", "", "| model | " + " | ".join(BASIC) + " |", "|---|" + "---|" * 11]
    for m in models: out.append(f"| {m} | " + " | ".join(f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for v in res["models"][m]["recall"]) + " |")
    out += ["", "Paired differences, merged − comparator (same resamples):", "", "| comparator | macro recall | macro recall w/o brown | accuracy |", "|---|---|---|---|"]
    for m in [x for x in models if x != "merged"]:
        row = {}
        for key in ["macro_recall", "macro_recall_nobrown", "accuracy"]:
            d = arr("merged", key) - arr(m, key); row[key] = [float(point["merged"][key] - point[m][key]), *map(float, ci(d))]
        res["diffs"][m] = row
        out.append(f"| {m} | " + " | ".join(f"{row[k][0]:+.3f} [{row[k][1]:+.3f}, {row[k][2]:+.3f}]" for k in ["macro_recall", "macro_recall_nobrown", "accuracy"]) + " |")
    pm = P["merged"]; cm = pd.crosstab(pd.Series([BASIC[i] for i in y], name="true"),
                                       pd.Series([BASIC[i] if pm[j].sum() > 0 else "undefined" for j, i in enumerate(pm.argmax(1))], name="merged"),
                                       values=w, aggfunc="sum", normalize="index").reindex(index=BASIC).fillna(0)
    out += ["", "Confusion (merged; rows = true, row-normalised):", "", "```", cm.round(2).to_string(), "```"]
    if unit is not None:                                             # unit-level agreement with the unit majority (ties: any tied colour)
        uname, uid = unit; ids, inv = np.unique(uid, return_inverse=True)
        cnt = np.zeros((len(ids), 11)); np.add.at(cnt, (inv, y), 1); n = cnt.sum(1); keep = n >= 5
        top = cnt == cnt.max(1, keepdims=True); first = np.zeros(len(ids), int); first[inv[::-1]] = np.arange(len(y))[::-1]
        out += ["", f"Agreement with the {uname[:-1]} majority ({uname} with ≥ 5 basic responses: {keep.sum()} of {len(ids)}; ties: any tied colour):", ""]
        res["unit_majority"] = {}
        for m in models:
            pu = P[m][first]; ok = np.where(pu.sum(1) > 0, top[np.arange(len(ids)), pu.argmax(1)], False)
            res["unit_majority"][m] = float(ok[keep].mean()); out.append(f"- {m}: {ok[keep].mean():.3f}")
    return out, res

_GUARD = {"ok": False}
def run(name, dry):
    if not dry and not _GUARD["ok"]: sys.exit("Test sets open only through guarded_open (--open).")
    models = all_models()
    sets = {"mylonas": mylonas_sets, "lindsey": lindsey_sets}[name](dry)
    lines = [f"# LUT test — {name}{' (DRY RUN)' if dry else ''} — generated by eval_lut.py {datetime.date.today()}",
             f"code sha {sha([__file__, HERE / 'v1_1d_constants.py'])} · LUT sha {sha(LUT_FILES)}", ""]
    results = []
    for i, s in enumerate(sets):
        unit = s[6] if len(s) > 6 else None
        o, r = evaluate(*s[:6], unit=unit, models=models, dry=dry)
        lines += o + [""]; results.append(r)
    stem = f"eval_{name}" + ("_DRY" if dry else f"_{sha(LUT_FILES)}")
    (D / f"{stem}.md").write_text("\n".join(lines) + "\n"); json.dump(results, open(D / f"{stem}.json", "w"), indent=1)
    print("\n".join(lines)); return D / f"{stem}.md"

def guarded_open(name):
    """Open-once guard. Pre-checks first, then log, then run, then log completion."""
    log = OPENED.read_text() if OPENED.exists() else ""
    code0, luts0 = sha([__file__, HERE / "v1_1d_constants.py"]), sha(LUT_FILES)
    if any(l.startswith(f"completed {name} ") and f"luts={luts0}" in l for l in log.splitlines()): sys.exit(f"{name} already completed for these LUTs (once per LUT version).")
    code, luts = sha([__file__, HERE / "v1_1d_constants.py"]), sha(LUT_FILES)
    started = [l for l in log.splitlines() if l.startswith(f"opened {name} ") and f"luts={luts}" in l]
    if started and not all(f"code={code} luts={luts}" in l for l in started):
        sys.exit(f"{name} was opened before with different code/LUT hashes and did not complete — re-run refused.")
    with open(OPENED, "a") as fh: fh.write(f"opened {name} code={code} luts={luts} {datetime.datetime.now().isoformat(timespec='seconds')}\n")
    _GUARD["ok"] = True; out = run(name, False); _GUARD["ok"] = False
    with open(OPENED, "a") as fh: fh.write(f"completed {name} luts={luts} out={sha([out])} {datetime.datetime.now().isoformat(timespec='seconds')}\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry", action="store_true"); g.add_argument("--open", choices=["mylonas", "lindsey"])
    a = ap.parse_args()
    if a.dry:
        for n in ["mylonas", "lindsey"]: run(n, True)
    else: guarded_open(a.open)
