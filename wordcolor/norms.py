"""Word norms to analyse the values by: concreteness, word frequency (Zipf), sensorimotor strength. The files stay with
their publishers; download them once into <data folder>/norms/ (see `norms_status()`)."""
import numpy as np, pandas as pd
from . import data as D

NORMS = {
 "concreteness": dict(sha256="1673ead761e28833a40e82c0d20f10782955ced9366d600eafeefee0f2254545", label="Concreteness ratings (Brysbaert et al., 2014)", file="brysbaert2014_concreteness_ESM1.xlsx",
    where="https://doi.org/10.3758/s13428-013-0403-5 (electronic supplementary material)", terms="CC BY-NC-ND 3.0."),
 "zipf": dict(sha256="3a8cb93a4e28988c2ce722a63f6b8d394acdc42ebe2ab6e1f0e484ee0d4167a7", label="SUBTLEX-US word frequency, Zipf scale (Brysbaert & New, 2009; van Heuven et al., 2014)",
    file="SUBTLEX-US frequency list with PoS and Zipf information.xlsx",
    where="https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus", terms="CC BY-NC-SA 4.0."),
 "sensorimotor": dict(sha256="445d363fb1f9f3e50b86d88e2f46cdc9a22b5dd8a713ce4e7be2a773d57f43c5", label="Lancaster Sensorimotor Norms (Lynott et al., 2020)", file="lancaster_sensorimotor_39707.csv",
    where="https://osf.io/7emr6/", terms="CC BY 4.0."),
}
class NormsMissing(RuntimeError): pass
def norms_dir():
    """Folder for the norm files: WORDCOLOR_NORMS, else <data folder>/norms."""
    import os; from pathlib import Path
    env = os.environ.get("WORDCOLOR_NORMS"); return Path(env).expanduser() if env else D.data_dir() / "norms"
def norm_state(k, adopt=True):
    """present: the file is there and is the file the dictionary was built with · different · missing."""
    s = NORMS[k]
    if adopt: D.adopt(norms_dir(), {s["file"]: s["sha256"]})
    return D.file_state(norms_dir(), s["file"], s["sha256"])
def norms_status():
    return pd.DataFrame([dict(norm=k, label=s["label"], state=norm_state(k), where=s["where"], terms=s["terms"], put_in=str(norms_dir()), file=s["file"])
                         for k, s in NORMS.items()])
def _load(k):
    s = NORMS[k]; f = norms_dir() / s["file"]; state = norm_state(k)
    if state == "missing": raise NormsMissing(f"{s['label']} is not in {norms_dir()}.\n  Get it from: {s['where']}\n  Terms: {s['terms']}\n  File name: {s['file']}")
    if state == "different": raise NormsMissing(f"{s['label']}: the file in {norms_dir()} is not the file the dictionary was built with (its content differs), so it is not used.\n  Replace it with the file from: {s['where']}")
    if k == "concreteness":
        b = pd.read_excel(f, keep_default_na=False, na_values=[""]); b["word"] = b.Word.astype(str).str.strip().str.lower()
        return b.drop_duplicates("word").set_index("word")[["Conc.M"]].rename(columns={"Conc.M": "concreteness"})
    if k == "zipf":
        b = pd.read_excel(f, keep_default_na=False, na_values=[""], usecols=["Word", "Zipf-value"]); b["word"] = b.Word.astype(str).str.strip().str.lower()
        return b.drop_duplicates("word").set_index("word")[["Zipf-value"]].rename(columns={"Zipf-value": "zipf"})
    b = pd.read_csv(f, keep_default_na=False, na_values=[""]); b["word"] = b.Word.astype(str).str.strip().str.lower()
    cols = [c for c in b.columns if c.endswith(".mean")]
    return b.drop_duplicates("word").set_index("word")[cols].rename(columns=lambda c: c[:-5].lower())
ZIPF0 = float(np.log10(1 / ((51e6 + 74286) / 1e6)) + 3)       # Zipf of a word that does not occur in SUBTLEX-US

def join_norms(table, norms=("concreteness", "zipf", "sensorimotor")):
    """Add norm columns to a table that has a `word` column. A word absent from SUBTLEX-US gets the Zipf value of count 0."""
    t = table.copy(); key = t["word"] if "word" in t else pd.Series(t.index, index=t.index)
    for k in ([norms] if isinstance(norms, str) else norms):
        if k not in NORMS: raise ValueError(f"norms: {k!r} is not one of {', '.join(NORMS)}")
        N = _load(k)
        for c in N.columns: t[c] = key.map(N[c]).to_numpy()
        if k == "zipf": t["zipf"] = t["zipf"].where(t["zipf"].notna() | key.isna().to_numpy(), ZIPF0)
    return t
