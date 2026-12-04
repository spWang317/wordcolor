"""Local tests for havasi.py (no downloads; synthetic ConceptNet / survey / NodeBox; one check against the real xkcd Lab columns).
 1. rgb2lab matches the Lab columns stored in work/lut/data/A1.parquet; lab2rgb inverts it.
 2. concept extraction ("lemon yellow", "chlorinated swimming pool", "clouds", stop words, vocab check).
 3. normalize_all = divisi2 (entry / sqrt(row norm · col norm)); 3-core as divisi2 prune(3); spectral_factor with k = N reproduces expm(C) association (V'' V''^T = row-normalised e^C).
 4. centroid rule (median, then the nearest actual observation).
 5. NodeBox directory loader; saturated colour = centroid of exact-name answers; Colorizer end to end on a tiny graph: direct centroid, interpolation from neighbours, 3-answer survey threshold, no concept,
    NodeBox pair, ConceptNet HasProperty colour; output through frozen.lut → rows sum 1, NaN for no value.
 6. `q` subcommand (table step alone, for lookup-table alternatives) = the q of `run`.
Run: python3 test_havasi.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import havasi as H                                                              # noqa: E402

lem = lambda t: t[:-1] if t.endswith("s") and len(t) > 3 else t                 # stand-in for Morphy in the unit tests
ok = lambda m: print("ok  ", m)

# 1 --- colour space against the stored columns of the real survey
a1 = pd.read_parquet(HERE.parent / "lut/data/A1.parquet", columns=["r", "g", "b", "L", "A", "B"]).sample(5000, random_state=0)
lab = H.rgb2lab(a1[["r", "g", "b"]].to_numpy(float))
assert np.abs(lab - a1[["L", "A", "B"]].to_numpy()).max() < 0.05, np.abs(lab - a1[["L", "A", "B"]].to_numpy()).max()
inr = np.array([[0, 0, 0], [255, 255, 255], [34, 193, 111], [165, 42, 42]], float)
assert np.abs(H.lab2rgb(H.rgb2lab(inr)) - inr).max() < 1e-6
assert np.abs(H.lab2rgb([50, 120, 90]) - np.clip(H.lab2rgb([50, 120, 90]), 0, 255)).max() == 0          # out of gamut is clipped
ok("rgb2lab = stored Lab (max diff %.4f), lab2rgb inverse, gamut clip" % np.abs(lab - a1[["L", "A", "B"]].to_numpy()).max())

# 2 --- concept extraction
V = {"lemon", "yellow", "swimming pool", "cloud", "swimming", "pool", "orange", "peel", "orange peel", "dark"}
assert H.extract_concepts("lemon yellow", V, lem) == ["lemon", "yellow"]
assert H.extract_concepts("chlorinated swimming pool", V, lem) == ["swimming", "pool", "swimming pool"]
assert H.extract_concepts("ocean under dark clouds", V, lem) == ["dark", "cloud"]
assert H.extract_concepts("orange peel", V, lem) == ["orange", "peel", "orange peel"]
assert H.extract_concepts("the of", V, lem) == [] and H.extract_concepts("xyzzy", V, lem) == []
assert H.extract_concepts("light minty green", None, lem) == ["light minty green"]
ok("concept extraction")

# 3 --- scaling and spectral association
import scipy.sparse as sp
from scipy.linalg import expm
rng = np.random.default_rng(1); n = 30
A = np.triu((rng.random((n, n)) < 0.2) * rng.random((n, n)), 1); A = A + A.T
for i in range(n): A[i, (i + 1) % n] = A[(i + 1) % n, i] = 0.5                  # no isolated nodes
Cs = H.normalize_all(sp.csr_matrix(A)); res = 0.0
rn = np.linalg.norm(A, axis=1); assert np.allclose(Cs.toarray(), A / np.sqrt(np.outer(rn, rn)))   # divisi2 normalize_all
assert abs(Cs - Cs.T).max() < 1e-12
# 3-core: a triangle + a 4-clique joined by one edge, plus a pendant path → only the 4-clique and the triangle survive
E = pd.DataFrame([("a","b"),("b","c"),("c","a"),("w","x"),("w","y"),("w","z"),("x","y"),("x","z"),("y","z"),("c","w"),("z","p"),("p","q")], columns=["start","end"]); E["rel"]="R"; E["weight"]=1.0
kc = H.core3(E); assert set(kc.start) | set(kc.end) == {"w","x","y","z"}
Vpp = H.spectral_factor(Cs, k=n)
# the paper: V'V'^T = e^C; V'' = row-normalised V'  →  V''V''^T[i,j] = e^C[i,j] / (‖V'_i‖‖V'_j‖), with ‖V'_i‖² = e^C[i,i]
eC = expm(Cs.toarray()); d = np.sqrt(np.diag(eC)); assert np.abs(Vpp @ Vpp.T - eC / d[:, None] / d[None, :]).max() < 1e-8
assert np.allclose(np.diag(Vpp @ Vpp.T), 1)
Vk = H.spectral_factor(Cs, k=10); assert Vk.shape == (n, 10) and np.allclose(np.linalg.norm(Vk, axis=1), 1)
ok(f"divisi2 normalize_all; 3-core; V''V''^T = e^C normalised (k = N); k = 10 truncation rows unit")

# 4 --- centroid
P = np.array([[0, 0, 0], [10, 0, 0], [11, 1, 0], [100, 50, 50.0]])
assert np.allclose(H.centroid(P), [10, 0, 0])                                   # median (10.5, 0.5, 0) → nearest observation
# saturated colour = centroid of answers named exactly that colour
sv = pd.DataFrame(dict(name=["Green", "green ", "green", "dark green"], r=[0, 10, 20, 99], g=[200, 210, 190, 99], b=[0, 10, 5, 99]))
assert np.allclose(H.lab2rgb(H.saturated_lab(sv)["green"]), [0, 200, 0], atol=0.01) and set(H.saturated_lab(sv)) == {"green"}
ok("centroid = observation nearest to the component-wise median")

# 5 --- end to end
edges = pd.DataFrame([
    ("lemon", "HasProperty", "yellow", 1.0), ("banana", "HasProperty", "yellow", 1.0), ("banana", "IsA", "fruit", 2.0),
    ("lemon", "IsA", "fruit", 2.0), ("fruit", "RelatedTo", "food", 1.0), ("apple", "IsA", "fruit", 1.0),
    ("apple", "HasProperty", "red", 1.0), ("cherry", "IsA", "fruit", 1.0), ("cherry", "HasProperty", "red", 1.0),
    ("sea", "RelatedTo", "water", 1.0), ("water", "HasProperty", "blue", 1.0), ("lime", "IsA", "fruit", 1.0),
    ("pear", "IsA", "fruit", 1.0), ("pear", "RelatedTo", "lonelyword", 0.1),
    ("grape", "IsA", "fruit", 1.0), ("lemon", "IsA", "yellow", 1.0), ("yellow", "RelatedTo", "red", 0.3),
    ("island", "RelatedTo", "sea", 1.0), ("peel", "PartOf", "fruit", 1.0),
    # extra links so the fruit cluster forms a 3-core (only the 3-core enters C, L11); island / sea / water stay outside it
    ("lemon", "RelatedTo", "banana", 1.0), ("apple", "RelatedTo", "cherry", 1.0), ("banana", "RelatedTo", "apple", 1.0),
    ("cherry", "RelatedTo", "lemon", 1.0), ("yellow", "RelatedTo", "fruit", 1.0), ("red", "RelatedTo", "fruit", 1.0),
    ("red", "RelatedTo", "apple", 1.0), ("yellow", "RelatedTo", "banana", 1.0)], columns=["start", "rel", "end", "weight"])
survey = pd.DataFrame(dict(name=["lime green", "lime green", "lime green", "lime", "grape", "grape", "grape purple"],
                           r=[50, 60, 55, 70, 100, 110, 105], g=[205, 200, 210, 190, 20, 30, 25], b=[50, 40, 60, 45, 150, 160, 155]))
nb = [("sea", "blue"), ("tangerine", "red"), ("pears", "yellow")]
import tempfile
nbd = Path(tempfile.mkdtemp()); (nbd / "blue.txt").write_text("sea, melancholy,\nsky"); (nbd / "red.txt").write_text("anger, apples"); (nbd / "notes.txt").write_text("x")
assert H.load_nodebox(nbd) == [("sea", "blue"), ("melancholy", "blue"), ("sky", "blue"), ("anger", "red"), ("apples", "red")]
log = []
survey = pd.concat([survey, pd.DataFrame(dict(name=["yellow"] * 3 + ["blue"] * 3 + ["red"] * 3, r=[250, 255, 245, 10, 0, 20, 220, 230, 210],
                    g=[240, 250, 235, 20, 10, 30, 20, 25, 15], b=[10, 0, 20, 220, 250, 240, 20, 10, 25]))], ignore_index=True)
col = H.Colorizer(edges, nb, survey, k=100, lemma=lem, log=log.append)
assert {"fruit", "lemon", "banana", "apple", "cherry", "yellow", "red"} <= set(col.names) and not {"island", "sea", "lonelyword"} & set(col.names)
assert set(col.sat) == {"yellow", "blue", "red"}
assert "lemon" in col.centroids and "banana" in col.centroids and "tangerine" in col.centroids and "pear" in col.centroids   # CN / NodeBox colours
assert "lime" in col.centroids and "grape" in col.centroids                      # survey ≥ 3 answers (lime 3+1, grape 3 via 'grape' ×2 + 'grape purple')
rgb, how, nn = col.run(["lemon", "fruit", "island", "zzz", "orange peel", "lemons", "food"])
assert how[0] == "centroid" and how[5] == "centroid" and np.allclose(rgb[0], H.lab2rgb(col.centroids["lemon"]))
assert how[1] == "interp" and nn[1] <= 10 and np.isfinite(rgb[1]).all()
assert how[3] == "no concept" and np.isnan(rgb[3]).all()
# a fruit neighbours yellow/red/green things: result is a weighted Lab mean of centroids that are in its ten nearest
w = col.colour("fruit"); assert w[1] == "interp"
q = H.to_q(rgb); assert np.isnan(q[3]).all() and np.allclose(q[np.isfinite(q).all(1)].sum(1), 1, atol=1e-6)
ok("Colorizer on tiny graph: " + ", ".join(f"{w}:{h}" for w, h in zip(["lemon", "fruit", "island", "zzz", "orange peel", "lemons", "food"], how)))
# 6 --- `q`: the table step alone from the stored RGB file equals the q written by `run`
import subprocess
d6 = Path(tempfile.mkdtemp()); pd.DataFrame(dict(word=["lemon", "zzz", "fruit"], r=rgb[[0, 3, 1], 0], g=rgb[[0, 3, 1], 1], b=rgb[[0, 3, 1], 2],
                                                how=["centroid", "no concept", "interp"], n_neighbours=[0, 0, nn[1]])).to_parquet(d6 / "havasi_rgb.parquet", index=False)
r6 = subprocess.run([sys.executable, str(HERE / "havasi.py"), "q", "--out", str(d6), "--qout", str(d6 / "q")], capture_output=True, text=True); assert r6.returncode == 0, r6.stderr[-1500:]
t6 = pd.read_parquet(d6 / "q/assoc/txt__havasi.parquet"); assert list(t6.word) == ["lemon", "zzz", "fruit"]
assert np.array_equal(t6.iloc[:, 1:].to_numpy(), q[[0, 3, 1]], equal_nan=True)
ok("q subcommand: table step from havasi_rgb.parquet = run's q (NaN row kept)")
print("all havasi tests passed")
