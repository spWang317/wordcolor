"""Where the published tables carry U and S: word counts per mode.

Reads the published value tables (merged_main/values_main_assoc.parquet, values_main_ref.parquet) and counts, per mode:
  words in the table; words with S; words with U; words whose U compares three groups and words whose U compares two;
  words without U; the number of groups with a value (n_groups).
A group enters U when its pre-normalisation value (the mean r~ in g_<group>_<colour>) is present for all 11 colours
and sums to more than 0 — the rule of merge.py, where U is the mean of 1 − JSD over pairs of such groups and needs
at least two. The script checks that this rule reproduces the U column of every table (U present ⇔ two or more such
groups) and stops with a message otherwise. Only counts are written.

Output (--out, default score_report_355/): u_coverage.md and u_coverage.json, with the SHA-256 of this script and of
each input table, and the Python and pandas versions.

Run: python3 u_coverage.py [--values <merged_main folder>] [--out <folder>]"""
import hashlib, json, platform, sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[1]
C11 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
GROUPS = ["img", "txt", "llm"]

def arg(name, default):
    return Path(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default

def count(path):
    d = pd.read_parquet(path)
    state = {}
    for g in GROUPS:
        v = d[[f"g_{g}_{c}" for c in C11]].to_numpy(float)
        present = np.isfinite(v).all(1)
        state[g] = np.where(~present, "no value", np.where(v.sum(1) > 0, "distribution", "no signal"))
    k = sum((state[g] == "distribution").astype(int) for g in GROUPS)
    has_u = d["U"].notna().to_numpy()
    if not (has_u == (k >= 2)).all():
        sys.exit(f"{path.name}: the U column does not follow the two-group rule; nothing written")
    combos = pd.DataFrame(state).value_counts().sort_index()
    return dict(
        words=int(len(d)), with_S=int(d["S"].notna().sum()), with_U=int(has_u.sum()),
        U_three_groups=int((k == 3).sum()), U_two_groups=int((k == 2).sum()), without_U=int((~has_u).sum()),
        groups_with_distribution={str(i): int((k == i).sum()) for i in range(4)},
        n_groups={str(int(i)): int(n) for i, n in d["n_groups"].value_counts().sort_index().items()},
        group_states=[dict(zip(GROUPS, idx), words=int(n)) for idx, n in combos.items()],
        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def main():
    src, out = arg("--values", W / "merged_main"), arg("--out", W / "score_report_355")
    res = {m: count(src / f"values_main_{m}.parquet") for m in ["assoc", "ref"]}
    run = dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               python=platform.python_version(), pandas=pd.__version__)
    out.mkdir(parents=True, exist_ok=True)
    (out / "u_coverage.json").write_text(json.dumps(dict(run=run, **res), indent=1))
    name = {"assoc": "association", "ref": "referent"}
    lines = ["# Where U and S are present (published tables)", "",
             f"u_coverage.py {run['script_sha256'][:16]} · Python {run['python']} · pandas {run['pandas']}", "",
             "| mode | words | with S | with U | U from three groups | U from two groups | without U | n_groups |",
             "|---|---|---|---|---|---|---|---|"]
    for m, r in res.items():
        ng = " · ".join(f"{k}: {v:,}" for k, v in r["n_groups"].items())
        lines.append(f"| {name[m]} | {r['words']:,} | {r['with_S']:,} | {r['with_U']:,} | {r['U_three_groups']:,} | "
                     f"{r['U_two_groups']:,} | {r['without_U']:,} | {ng} |")
    lines += ["", "Group states (distribution = present and sums to more than 0; no signal = present, all 0; no value = absent):", ""]
    for m, r in res.items():
        lines.append(f"- {name[m]}: " + "; ".join(f"image {s['img']}, text {s['txt']}, LLM {s['llm']}: {s['words']:,}"
                                                  for s in r["group_states"]))
    lines += ["", "Inputs (SHA-256): " + "; ".join(f"values_main_{m}.parquet {r['input_sha256'][:16]}" for m, r in res.items())]
    (out / "u_coverage.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out / 'u_coverage.md'}")

if __name__ == "__main__":
    main()
