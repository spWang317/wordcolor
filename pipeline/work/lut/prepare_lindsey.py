"""Lindsey & Brown 2014 English constrained naming (51 subjects x 330 WCS chips, 11 basic terms),
provided by D. Lindsey (not redistributed). Chip colours from the WCS colorimetry table (CIE Lab, Illuminant C).
Lindsey's chip codes put row A at the bottom of the chart, so their row letter is mirrored to the WCS letter (A<->J, B<->I, ...).
Lab (C) -> XYZ (C) -> Bradford to D65 -> sRGB; out-of-gamut chips (checked before clipping) are clipped and flagged.
Output: data/lindsey_chips.csv (chip, WCS code, Lab, sRGB, clipped, counts per colour). Descriptive only; no LUT is evaluated here."""
from pathlib import Path
import numpy as np, pandas as pd
from skimage.color import lab2xyz, xyz2rgb

HERE = Path(__file__).parent; E = HERE / "ext" / "lindsey2014"
BASIC = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]
x = pd.read_excel(E / "bcNamesEnglish51SubjForDistribution.xlsx", header=None)
x = x.iloc[1:].set_index(0); assert x.shape == (330, 51)
resp = x.apply(lambda c: c.str.strip().str.lower().replace({"gray": "grey"}))
assert set(np.unique(resp.values)) <= set(BASIC)
w = pd.read_csv(E / "wcs_cnum-vhcm-lab-new.txt", sep="\t")
w["code"] = w.V + w.H.astype(int).astype(str)
lab = w.set_index("code")[["L*", "a*", "b*"]]
MIRROR = dict(zip("ABCDEFGHIJ", "JIHGFEDCBA"))
rows = []
for chip, r in resp.iterrows():
    wcs = MIRROR[chip[0]] + str(int(chip[1:]))
    L, a, b = lab.loc[wcs]
    rows.append(dict(chip=chip, wcs=wcs, L=L, A=a, B=b, **{c: int((r == c).sum()) for c in BASIC}))
d = pd.DataFrame(rows)
xyz = lab2xyz(d[["L", "A", "B"]].to_numpy(float).reshape(-1, 1, 3), illuminant="C").reshape(-1, 3)
BRAD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
def white(xy): x_, y_ = xy; return np.array([x_ / y_, 1.0, (1 - x_ - y_) / y_])
src, dst = BRAD @ white((0.31006, 0.31616)), BRAD @ white((0.31271, 0.32902))
M = np.linalg.inv(BRAD) @ np.diag(dst / src) @ BRAD
xyz65 = xyz @ M.T
# linear sRGB before any clipping (skimage's xyz2rgb clips internally, which would hide out-of-gamut chips)
M_XYZ2LIN = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]])
lin = xyz65 @ M_XYZ2LIN.T
d["clipped"] = ((lin < -1e-6) | (lin > 1 + 1e-6)).any(1)
lin = np.clip(lin, 0, 1); srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
rgb = np.round(srgb * 255).astype(int); d["r"], d["g"], d["b"] = rgb.T
chk = np.round(np.clip(xyz2rgb(xyz65.reshape(-1, 1, 3)).reshape(-1, 3), 0, 1) * 255).astype(int)
assert np.abs(chk - rgb).max() <= 1, "manual sRGB conversion disagrees with skimage"
d.to_csv(HERE / "data" / "lindsey_chips.csv", index=False)
print("chips", len(d), "clipped", int(d.clipped.sum()), "responses", int(d[BASIC].to_numpy().sum()))
print("check: WCS J0", d.loc[d.wcs == "J0", ["r", "g", "b"]].values, "A0", d.loc[d.wcs == "A0", ["r", "g", "b"]].values)
print(d[BASIC].sum().to_dict())
