"""What is installed and what is missing, with how to get it."""
import importlib, importlib.util, sys
from . import data as D

def doctor(verbose=True):
    """→ {"ok": basic tier usable, "lines": [(status, item, note)]}; prints a report when verbose."""
    L = []; ok = True
    L.append(("ok", f"Python {sys.version.split()[0]}", ""))
    try:
        d = D.check(); m = D.meta()
        L.append(("ok", "dictionary files", f"{d}  (version {m['data_version']}; {m['modes']['assoc']['n_words']:,} words, {m['modes']['ref']['n_words']:,} with a referent value)"))
    except D.DataMissing as e: ok = False; L.append(("MISSING", "dictionary files", str(e)))
    for mod, why, how in [("pandas", "tables", "pip install pandas"), ("pyarrow", "reading the dictionary files", "pip install pyarrow"),
                          ("spacy", "text analysis", "pip install 'wordcolor[text]'"), ("matplotlib", "plot()", "pip install matplotlib"),
                          ("wn", "linking human-data names to dictionary words", "pip install wn && python -m wn download oewn:2024"),
                          ("scipy", "gpt-cca human data (colour lookup table)", "pip install scipy"), ("openpyxl", "Keha data and the norm files (xlsx)", "pip install openpyxl"),
                          ("fitz", "Sutton & Altarriba table (PDF)", "pip install pymupdf")]:
        have = importlib.util.find_spec(mod) is not None
        L.append(("ok" if have else "missing", f"package {mod}", why if have else f"{why} — {how}"))
    if importlib.util.find_spec("spacy"):
        from .text import SPACY_MODEL
        have = importlib.util.find_spec(SPACY_MODEL) is not None
        L.append(("ok" if have else "missing", f"spaCy model {SPACY_MODEL}", "" if have else f"python -m spacy download {SPACY_MODEL}"))
    if ok:
        from .human import human_status
        from .norms import norms_status
        for r in human_status().itertuples():
            L.append((("ok" if r.state == "present" else r.state), f"human data: {r.label}", "" if r.state == "present" else f"{r.where} → {r.put_in}  ({r.terms})"))
        for r in norms_status().itertuples():
            L.append((("ok" if r.state == "present" else r.state), f"norms: {r.label}", "" if r.state == "present" else f"{r.where} → {r.put_in}"))
    if any(x[0] == "missing" for x in L): L.append(("info", "to fetch what is missing in one step", "wordcolor setup"))
    if ok:
        from .extra import capabilities
        name = {"txt": "text group", "img": "image group", "llm": "language-model group"}
        for r in capabilities():
            if r["mode"] != "assoc": continue
            L.append(("ok" if r["ready"] else "not here", f"words outside the dictionary: {name[r['group']]}",
                      (", ".join(r["methods"]) if r["ready"] else "; ".join(r["missing"])) + ("".join(" · " + n for n in r["notes"]))))
    if verbose:
        for s, item, note in L: print(f"[{s:^14}] {item}" + (f"\n{'':17}{note}" if note else ""))
    return {"ok": ok, "lines": L}
