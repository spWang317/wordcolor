"""ISCC-NBS 267 centroid colours for the Color2Vec colour units.

Input : kelly1958_table1.tsv (Munsell central notations, Kelly 1958 Table 1).
Output: iscc_nbs_267.tsv — number, name, notation, CIE xyY (illuminant C, Munsell renotation), CIELAB (D65), sRGB 0–255
        (D65, clipped to the gamut), and a run record (iscc_nbs_267_run.json: versions, input sha256).

Conversion: Munsell renotation (colour-science munsell_colour_to_xyY, illuminant C) → XYZ (Y/100) → Bradford adaptation
C → D65 → CIELAB (D65) and sRGB (IEC 61966-2-1). Centroids with value V < 1 (four near-black blocks: 24, 65, 114, 157) lie
outside the renotation domain of the converter; for them the chromaticity of the same hue and chroma at V = 1 is used with
the luminance of value V (ASTM D1535 polynomial); neutrals N V/ use that luminance at illuminant C. Run with this folder's .venv."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, colour

HERE = Path(__file__).parent
SRC, OUT = HERE / "kelly1958_table1.tsv", HERE / "iscc_nbs_267.tsv"
C_WHITE = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["C"]
D65_WHITE = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"]

def notation_to_xyY(s):
    s = s.strip()
    if s.startswith("N"):
        v = float(s[1:].strip().rstrip("/"))
        return np.array([*C_WHITE, _luminance(v)])
    hue, rest = s.split(" ") if " " in s else (s, "")
    v, c = rest.split("/")
    v = float(v)
    if v >= 1: return colour.munsell_colour_to_xyY(f"{hue} {v}/{c}")
    xy = colour.munsell_colour_to_xyY(f"{hue} 1.0/{c}")[:2]
    return np.array([*xy, _luminance(v)])

def _luminance(v):
    """Y (0–1) of Munsell value v by the ASTM D1535 polynomial (the renotation's value scale)."""
    Y = 1.1914 * v - 0.22533 * v**2 + 0.23352 * v**3 - 0.020484 * v**4 + 0.00081939 * v**5   # ASTM D1535, Y in %
    return Y / 100

def main():
    rows = [l.rstrip("\n").split("\t") for l in SRC.read_text().splitlines() if l and not l.startswith("#")][1:]
    assert len(rows) == 267, len(rows)
    out = ["number\tname\tnotation\tx_C\ty_C\tY\tL_D65\ta_D65\tb_D65\tR\tG\tB\toutside_V_domain"]
    for n, name, spec in rows:
        xyY = notation_to_xyY(spec)
        XYZ_C = colour.xyY_to_XYZ(xyY)
        XYZ = colour.adaptation.chromatic_adaptation_VonKries(XYZ_C, colour.xy_to_XYZ(C_WHITE), colour.xy_to_XYZ(D65_WHITE), transform="Bradford")
        lab = colour.XYZ_to_Lab(XYZ, D65_WHITE)
        rgb = np.clip(colour.XYZ_to_sRGB(XYZ), 0, 1) * 255
        low = spec.split()[1].split("/")[0] if not spec.startswith("N") else spec[1:].strip().rstrip("/")
        out.append("\t".join([n, name, spec, *(f"{x:.6f}" for x in xyY), *(f"{x:.4f}" for x in lab), *(f"{x:.3f}" for x in rgb),
                              str(int(float(low) < 1))]))
    OUT.write_text("\n".join(out) + "\n")
    rec = dict(python=sys.version.split()[0], colour=colour.__version__, numpy=np.__version__,
               input=SRC.name, input_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),
               output_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest())
    (HERE / "iscc_nbs_267_run.json").write_text(json.dumps(rec, indent=1))
    print(rec)

if __name__ == "__main__":
    main()
