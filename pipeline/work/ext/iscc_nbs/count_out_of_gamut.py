"""Counts the ISCC-NBS centroids whose sRGB (D65) lies outside [0, 255] before clipping, and those with Munsell value < 1.
Output: count_out_of_gamut_out.txt beside this file. Run with this folder's .venv."""
from pathlib import Path
import numpy as np, colour
import build_centroids as B
HERE = Path(__file__).parent
rows = [l.split("\t") for l in (HERE / "kelly1958_table1.tsv").read_text().splitlines() if l and not l.startswith("#")][1:]
C, D65 = B.C_WHITE, B.D65_WHITE
out = []; low = []
for n, name, spec in rows:
    XYZ = colour.adaptation.chromatic_adaptation_VonKries(colour.xyY_to_XYZ(B.notation_to_xyY(spec)), colour.xy_to_XYZ(C),
                                                          colour.xy_to_XYZ(D65), transform="Bradford")
    rgb = colour.XYZ_to_sRGB(XYZ)
    if (rgb < 0).any() or (rgb > 1).any(): out.append(n)
    v = spec[1:].strip().rstrip("/") if spec.startswith("N") else spec.split()[1].split("/")[0]
    if float(v) < 1: low.append(n)
txt = (f"centroids: {len(rows)}\noutside sRGB before clipping: {len(out)}\nnumbers: {' '.join(out)}\n"
       f"Munsell value < 1: {len(low)} ({' '.join(low)})\n")
(HERE / "count_out_of_gamut_out.txt").write_text(txt); print(txt)
