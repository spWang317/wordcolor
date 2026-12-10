"""Write the human data sets that are distributed with the dictionary into data/human/<folder>/, each with a NOTICE
(source, licence, what was changed). Called by build_data.py; can be run on its own (it touches nothing else).

    coda         CoDa (Apache-2.0): the files as published
    nadler       Nadler et al. (2025), Study I (CC0 1.0): a table of answers per concept word and colour word, made here
                 from the published response file; the response file itself is not distributed
    goodhew      Goodhew & Kidd (2017), Table 5: the numbers of the table, typed from the article (extract_table5.py)
    ccb          ColorConceptBench (CC BY 4.0): the per-concept UW-71 distributions gathered into one table, UW71lab.csv,
                 and the 71 patches × 11 colours computed with the dictionary's lookup table
    imagenetvc   ImageNetVC (CC BY 4.0): color.csv as published
    sutton       Sutton & Altarriba (2016), Appendix 1, Table 6: the numbers of the table (word, colour name, frequency),
                 read from the article's PDF here; the article is not distributed
    jonauskaite  Jonauskaite (2023), OSF 2w6gh (CC BY 4.0): the rows of the English survey and the columns the module
                 reads (participants numbered in order; no other column kept)

Inputs are the published files as downloaded into the pipeline's ext/ folders (MATERIALS.md says where from). To make
the Sutton & Altarriba table again you also need the article's PDF (references/pdf/, not distributed) and the PDF
reader PyMuPDF (pip install pymupdf); the module itself reads only the distributed table and needs neither.
Prints file names, sizes and sha256 only, and stops if a file is not the one named in wordcolor/human.py (SETS).
Run     python3 build_human.py"""
import hashlib, json, shutil
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
W = HERE / "pipeline/work" if (HERE / "pipeline/work").is_dir() else HERE.parent   # the pipeline's work/ folder (see build_data.py)
EXT = W / "ext"; OUT = HERE / "data/human"
C12 = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow", "turquoise"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fresh(name):
    d = OUT / name
    if d.exists(): shutil.rmtree(d)
    d.mkdir(parents=True); return d

# Nadler et al. (2025), Study I: the filters of the authors' notebook (Study I/color_word_survey_loop.ipynb, cell 3):
# rows of the 40 people tested in the laboratory are dropped, and only people who read every Ishihara plate they
# answered correctly are kept ("colorseeing").
NADLER_IN_PERSON = {"CM012", "cm0021", "cm022", "CM023", "CM024", "cm026", "CM027", "CM028", "CM029", "CM030", "CM031", "CM032", "CM033",
                    "CM034", "CM035", "CM036", "CM038", "CMO39", "CM041", "CM037", "CM001", "CN002", "CM003", "CM004", "CM005", "CM006",
                    "CM007", "CM008", "CM009", "CM010", "CM011", "cm013", "CM014", "CM015", "CM016", "CM017", "CM018", "CM019", "CM020",
                    "CM025"}
ISHIHARA = dict(zip(range(1, 14), [12, 8, 29, 5, 3, 15, 74, 6, 45, 5, 7, 16, 73]))

def nadler_counts(src):
    """concept word → number of answers for each of the 12 colour words, and the number of people who answered. The
    question columns are found by their question text (row 0 of the Qualtrics export); the participant column is read
    only to drop the laboratory rows and is not kept."""
    head = pd.read_csv(src, dtype=str, keep_default_na=False, na_values=[""], nrows=1).iloc[0]
    qcol = {str(head[c]).rsplit(": ", 1)[-1]: c for c in head.index if "MOST resembles" in str(head[c]) and "[Field" not in str(head[c])}
    assert len(qcol) == 34, len(qcol)                                           # "[Field-n]" questions are the pseudowords
    plates = [f"Ishihara plate {k}" for k in ISHIHARA]
    raw = pd.read_csv(src, dtype=str, keep_default_na=False, na_values=[""], usecols=list(qcol.values()) + plates + ["ProlificID"])
    lab = raw["ProlificID"].isin(NADLER_IN_PERSON).to_numpy()
    rows = raw.loc[~lab, list(qcol.values()) + plates].iloc[2:].reset_index(drop=True); del raw
    def plate_score(r):                                                         # share of plates answered with a whole number that are right
        ok = tot = 0
        for k, right in ISHIHARA.items():
            try: v = int(r[f"Ishihara plate {k}"])
            except (ValueError, TypeError): continue
            tot += 1; ok += (v == right)
        return ok / tot if tot else np.nan
    s = rows.apply(plate_score, axis=1).to_numpy(); seeing = rows[np.isfinite(s) & (s > 0.99)]
    out = []
    for term, col in qcol.items():
        a = seeing[col].dropna().str.lower().str.replace("gray", "grey"); assert a.isin(C12).all(), term
        out.append(dict(concept=term, n=len(a), **{c: int((a == c).sum()) for c in C12}))
    return pd.DataFrame(out)

SUTTON_PDF = W.parent / "references/pdf/sutton2016_color_emotion_words_BRM.pdf"

def sutton_rows(pdf):
    """Appendix 1, Table 6 of the article (pages 7–26 of the PDF) as rows (word, colour name, frequency)."""
    import fitz, re
    doc = fitz.open(pdf); toks = []
    for i in range(6, 26): toks += [l.strip() for l in doc[i].get_text().split("\n") if l.strip()]
    s = toks.index("Table 6"); e = toks.index("Table 7") if "Table 7" in toks else len(toks); toks = toks[s:e]
    SKIP = {"Table 6", "(continued)", "Table 6 (continued)", "Word", "Color", "Freq", "%", "Appendix 1", "Appendix 2",
            "Color associations for the negative and positive emotion and", "emotion-laden words",
            "Negative Emotion", "Positive Emotion", "Negative Emotion-Laden", "Positive Emotion-Laden"}
    toks = [t for t in toks if t not in SKIP and not t.startswith("Table 6") and not t.startswith("Behav Res")
            and not (re.fullmatch(r"\d{3}", t) and 686 <= int(t) <= 728)]                  # running heads and page numbers
    PCT = lambda t: re.fullmatch(r"\d+(\.\d+)? ?%", t) is not None; isint = lambda t: re.fullmatch(r"\d+", t) is not None
    rows, word, i = [], None, 0
    while i < len(toks):
        t = toks[i]
        if i + 2 < len(toks) and isint(toks[i + 1]) and (PCT(toks[i + 2]) or (isint(toks[i + 2]) and not isint(t))):
            rows.append((word, t.lower(), int(toks[i + 1]))); i += 3                      # colour name, frequency, per cent
        elif i + 3 < len(toks) and isint(toks[i + 2]) and PCT(toks[i + 3]): word = t.lower(); i += 1   # a new word
        else: i += 1
    return pd.DataFrame(rows, columns=["word", "name", "freq"]).dropna()

def jonauskaite_english(path):
    """DATA.csv (one row per participant × colour term) → the English-survey rows with resp (participants numbered in
    file order), colour and the 20 emotion ratings."""
    d = pd.read_csv(path, low_memory=False); emo = list(d.columns[d.columns.get_loc("colour") + 1:]); assert len(emo) == 20
    assert not d.duplicated(["user", "colour"]).any() and (d.groupby("user").lang.nunique(dropna=False) == 1).all()
    e = d[d.lang == "en"]; num = {u: i + 1 for i, u in enumerate(e.user.drop_duplicates())}
    return e.assign(resp=e.user.map(num))[["resp", "colour"] + emo].reset_index(drop=True)

def main():
    # CoDa
    d = fresh("coda")
    for f in ["default_train.jsonl", "default_validation.jsonl", "default_test.jsonl", "raw_repo/annotations.jsonl", "raw_repo/LICENSE"]:
        shutil.copy(EXT / "coda" / f, d / Path(f).name)
    (d / "NOTICE").write_text(
        "CoDa (Paik, Aroca-Ouellette, Roncone & Kann, 2021), licensed under the Apache License, Version 2.0 (see LICENSE).\n\n"
        "Files, unchanged:\n"
        "  default_train.jsonl, default_validation.jsonl, default_test.jsonl — the \"default\" configuration of the CoDa data set\n"
        "      as distributed on the Hugging Face Hub (data set name: coda)\n"
        "  annotations.jsonl, LICENSE — from the authors' repository, https://github.com/nala-cub/coda\n\n"
        "The module converts these files on the user's computer (object names are linked to dictionary words; ratings are\n"
        "turned into shares over the 11 colours). The public page shows the converted values.\n")

    # Nadler et al. (2025)
    src = EXT / "nadler2025_color_metaphor"; d = fresh("nadler")
    nadler_counts(src / "color_word_survey_loop_data.csv").to_csv(d / "nadler2025_study1_counts.csv", index=False)
    shutil.copy(src / "LICENSE", d / "LICENSE")
    commit = (src / "COMMIT.txt").read_text().strip()
    (d / "NOTICE").write_text(
        "Nadler, E. O., et al. (2025). Statistical or embodied? Comparing colorseeing, colorblind, painters, and large\n"
        "language models in their processing of color metaphors. Cognitive Science, 49(7), e70083.\n"
        "https://doi.org/10.1111/cogs.70083 — Study I. Data: https://github.com/eonadler/color-metaphor\n"
        f"(commit {commit}), dedicated to the public domain under CC0 1.0 (see LICENSE).\n\n"
        "File made from the published data (color_word_survey_loop_data.csv, which is not distributed here):\n"
        "  nadler2025_study1_counts.csv — for each of the 34 concept words asked with \"Which color word MOST resembles ...\",\n"
        "      the number of answers naming each of the 12 colour words, and n, the number of people who answered.\n"
        "      Kept, as in the authors' notebook (Study I/color_word_survey_loop.ipynb): people tested online (the 40\n"
        "      laboratory participants removed) who answered every Ishihara plate they read with the right number.\n"
        "      No other column of the response file is kept.\n\n"
        "The module turns the counts into shares over the 11 colours (turquoise split by the dictionary's colour-name list).\n")

    # Goodhew & Kidd (2017)
    src = EXT / "goodhew_kidd2017"; d = fresh("goodhew")
    shutil.copy(src / "table5_nonsyn.csv", d / "table5_nonsyn.csv")
    (d / "NOTICE").write_text(
        "Goodhew, S. C., & Kidd, E. (2017). Language use statistics and prototypical grapheme colours predict synaesthetes'\n"
        "and non-synaesthetes' word-colour associations. Acta Psychologica, 173, 73–86. https://doi.org/10.1016/j.actpsy.2016.12.008\n\n"
        "table5_nonsyn.csv — the numbers of Table 5 of the article (Experiment 1B, non-synaesthetes): how often each of 18\n"
        "colour categories was reported for each of 24 concept words. Typed from the article's text layer by a script and\n"
        "checked against Table 6 of the same page. The article itself is not distributed here.\n\n"
        "The module turns the 18 categories into the 11 colours with the dictionary's colour-name list.\n")

    # ColorConceptBench
    src = EXT / "colorconceptbench"; d = fresh("ccb")
    rows = []
    for f in sorted((src / "uw71").glob("*/*_uw71_distribution.json")):
        j = json.loads(f.read_text()); v = np.asarray(j["uw71_distribution"], float); assert v.shape == (71,)
        rows.append(dict(concept=j["concept"], category=f.parent.name, **{f"p{k:02d}": x for k, x in enumerate(v)}))
    T = pd.DataFrame(rows); assert len(T) == 1281, len(T)
    T.to_csv(d / "ccb_uw71_distributions.csv", index=False, float_format="%.17g")
    shutil.copy(src / "UW71lab.csv", d / "UW71lab.csv")
    g = pd.read_csv(EXT / "gptcca/gpt-cca-main/data/UW71coordinates_long.csv").sort_values("color_index")
    assert g.color_index.tolist() == list(range(71))
    lab = pd.read_csv(src / "UW71lab.csv", header=None).to_numpy(float)
    assert np.abs(lab - g[["L", "a", "b"]].to_numpy(float)).max() == 0         # the same 71 patches, in the same order
    from wordcolor.human import _lut                                            # the dictionary's lookup table (data/lut_merged.npz)
    PL = _lut()(g[["r255", "g255", "b255"]].to_numpy(float))                     # 71 patches × 11 colours
    pd.DataFrame(PL, columns=C12[:11]).rename_axis("patch").reset_index().to_csv(d / "uw71_patch_colours.csv", index=False, float_format="%.17g")
    hf = (src / "HF_SHA.txt").read_text().strip()
    (d / "NOTICE").write_text(
        "ColorConceptBench (Ruan et al., 2026), https://huggingface.co/datasets/ColorConceptBench/ColorConceptBench\n"
        f"(revision {hf}), licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).\n\n"
        "Files:\n"
        "  ccb_uw71_distributions.csv — the 1,281 files uw71_distribution_by_category/<category>/<concept>_uw71_distribution.json\n"
        "      gathered into one table: concept, category, and the 71 shares p00–p70 in the order of the files (values unchanged)\n"
        "  UW71lab.csv — unchanged: the CIELAB coordinates of the 71 patches\n"
        "  uw71_patch_colours.csv — made here: the shares of the 11 basic colours of each of the 71 patches (patch 0–70, in the\n"
        "      order of UW71lab.csv), computed with this dictionary's colour-naming lookup table\n\n"
        "The module turns each concept's 71 shares into the 11 colours with the dictionary's lookup table.\n")

    # ImageNetVC
    src = EXT / "imagenetvc"; d = fresh("imagenetvc")
    shutil.copy(src / "color_huggingface.csv", d / "color.csv")
    (d / "NOTICE").write_text(
        "ImageNetVC (Xia et al., 2023), the colour questions.\n\n"
        "color.csv — the file of the Hugging Face dataset hemingkx/ImageNetVC (retrieved 2026-12-10), unchanged,\n"
        "under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Its rows are the same as those of color.csv\n"
        "in the authors' GitHub repository (hemingkx/ImageNetVC); only the line endings differ.\n\n"
        "The module keeps the questions that ask the colour of the whole object and takes each answer's colour.\n")

    # Sutton & Altarriba (2016)
    if not SUTTON_PDF.is_file(): raise SystemExit(f"the article's PDF is not at {SUTTON_PDF}")
    d = fresh("sutton"); sutton_rows(SUTTON_PDF).to_csv(d / "sutton2016_table6.csv", index=False)
    (d / "NOTICE").write_text(
        "Sutton, T. M., & Altarriba, J. (2016). Color associations to emotion and emotion-laden words: A collection of norms\n"
        "for stimulus construction and selection. Behavior Research Methods, 48(2), 686–728. https://doi.org/10.3758/s13428-015-0598-8\n\n"
        "sutton2016_table6.csv — the numbers of Appendix 1, Table 6 of the article (colour associations for the emotion and\n"
        "emotion-laden words): one row per word and colour name with the number of people who named it (word, name, freq).\n"
        "Read from the article's text layer by a script. Only these counts are given: the table's layout, its percentages\n"
        "and the text of the article are not. The publisher states no open licence for the article; the article itself is\n"
        "not distributed here.\n\n"
        "The module turns the colour names into the 11 colours with the dictionary's colour-name list.\n")

    # Jonauskaite (2023), OSF 2w6gh
    src = EXT / "jonauskaite2020/osf_2w6gh"; d = fresh("jonauskaite")
    jonauskaite_english(src / "x/DATA.csv").to_csv(d / "jonauskaite2023_english.csv", index=False)
    (d / "NOTICE").write_text(
        "Jonauskaite, D. (2023). Lithuanian colour-emotion associations in the global context of 37 nations [Dataset]. OSF.\n"
        "https://osf.io/2w6gh — licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The release holds the\n"
        "survey of Jonauskaite, Abu-Akel, et al. (2020), Psychological Science, 31(10), 1245–1260.\n\n"
        f"jonauskaite2023_english.csv — made from DATA.csv of the release (sha256 {sha(src / 'x/DATA.csv')}): only the rows of people who took the survey in\n"
        "      English (lang = en), and only the columns resp (the participants numbered 1, 2, … in the order they appear in\n"
        "      DATA.csv, in place of the user code), colour, and the 20 emotion ratings (0 = not chosen, 1–5 = intensity;\n"
        "      values unchanged). All other columns (language names, dates and times, country, mother tongue, gender, birth\n"
        "      year, age and the others) are left out.\n\n"
        "The module reads the English survey: for each emotion, the share of people who chose it for each colour term,\n"
        "turned round to colours per emotion (turquoise split by the dictionary's colour-name list).\n")

    from wordcolor.human import SETS                                            # the hashes the module expects
    bad = []
    for k, s in SETS.items():
        if s["get"] != "bundled": continue
        for f in sorted((OUT / s["folder"]).iterdir()):
            h = sha(f); want = s["files"].get(f.name)
            if want is not None and h != want: bad.append(f"{s['folder']}/{f.name}")
            print(f"{f.stat().st_size / 1e6:8.3f} MB  {h}  {f.relative_to(HERE)}")
        bad += [f"{s['folder']}/{f} (missing)" for f in s["files"] if not (OUT / s["folder"] / f).exists()]
    if bad: raise SystemExit("not the files named in wordcolor/human.py SETS: " + ", ".join(bad))

if __name__ == "__main__":
    main()
