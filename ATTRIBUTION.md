# Sources and attribution

The Combined Word–Colour Dictionary was computed from the materials below. Terms are given as each source states
them (checked 2026-12-03).

## Materials that carry an attribution requirement

| Material | Used for | Terms | Note |
|---|---|---|---|
| Google Books Ngram Corpus, version 3, English | four text methods; word frequency baseline | CC BY 3.0 | the word × colour counts were computed from it |
| ConceptNet 5.7 | the Havasi et al. method | CC BY-SA 4.0 | This work includes data from ConceptNet 5, which was compiled by the Commonsense Computing Initiative. ConceptNet 5 is freely available under the Creative Commons Attribution-ShareAlike license (CC BY SA 3.0) from http://conceptnet.io. (attribution text of the ConceptNet wiki, which also states that the complete data is available under CC BY-SA 4.0). The Havasi et al. values (`r_havasi_*` in `methods_*.parquet`) and the dictionary values are computed from it and are released under CC BY-NC 4.0 with this attribution; the ConceptNet edges the module reads are a separate archive file under CC BY-SA 4.0 (`cwcd_compute_conceptnet.tar`) |
| Quasimodo v4.3 | text group | CC BY 2.0 | |
| ViComTe, built on Visual Genome | text group | MIT; Visual Genome CC BY 4.0 | |
| Open English WordNet 2024 | word list, linking of names, senses | CC BY 4.0, with the Princeton WordNet licence | |
| Lancaster Sensorimotor Norms | word list | CC BY 4.0 | |
| meodai color-names | the Word2Color method | MIT | |
| Llama 3.1 8B | two of the language models | Llama 3.1 Community License | Built with Llama |
| CoDa (Paik et al., 2021) | human data distributed with the dictionary | Apache-2.0 | unchanged; see `human/coda/LICENSE` and `NOTICE` |
| Jonauskaite (2023), OSF 2w6gh — the survey of Jonauskaite, Abu-Akel, et al. (2020) | human data distributed with the dictionary | CC BY 4.0 | the English-survey rows and the columns the module reads, values unchanged (participants renumbered); see `human/jonauskaite/NOTICE` |
| Nadler et al. (2025), Study I | human data distributed with the dictionary | CC0 1.0 | a table of answer counts made from the published responses (the response file is not distributed); see `human/nadler/LICENSE` and `NOTICE` |
| ColorConceptBench (Ruan et al., 2026) | human data distributed with the dictionary | CC BY 4.0 | the per-concept distributions gathered into one table, values unchanged, with the 71 patches' shares of the 11 colours computed with this dictionary's lookup table; see `human/ccb/NOTICE` |
| ImageNetVC (Xia et al., 2023) | human data distributed with the dictionary | CC BY 4.0 (Hugging Face dataset hemingkx/ImageNetVC) | `color.csv` of the Hugging Face dataset, unchanged; see `human/imagenetvc/NOTICE` |
| Goodhew & Kidd (2017), Table 5 | human data distributed with the dictionary | numbers from the published article | the numbers of the table only; see `human/goodhew/NOTICE` |
| Sutton & Altarriba (2016), Appendix 1, Table 6 | human data distributed with the dictionary | numbers from the published article (no open licence stated by the publisher) | the counts of the table only (word, colour name, number of people); see `human/sutton/NOTICE` |

## Materials limited to non-commercial or research use

| Material | Used for | Terms |
|---|---|---|
| Stable Diffusion 3 Medium | the GenColor method | Stability AI Non-Commercial Research Community License |
| Concreteness ratings (Brysbaert et al., 2014) | selecting the words | CC BY-NC-ND 3.0 |
| SUBTLEX-US | deciding nouns; word frequency | CC BY-NC-SA 4.0 |
| Google Images result pages | the image group (captured pages) | Google's terms of service |

The use of Stable Diffusion 3 Medium and of the captured search pages in this work was non-commercial research use.
This is why the values are released under CC BY-NC 4.0 (see LICENSE-DATA).

## The colour lookup table

`lut_merged.npz`, which turns a colour into shares of the 11 basic colour terms, was built for this work from published
colour-naming data, among them the xkcd colour survey (`rgb.txt`, CC0) and the colour-name table of van de Weijer et
al. (2009, `w2c`), used with the authors' permission. The original files are not redistributed; the merged table and the
code that rebuilds it are.

## Other materials

The Word2Color model deposited with the dictionary was trained for this work on embeddings of CLIP ViT-L/14; the code
repository of CLIP is MIT-licensed and its model card states no licence for the weights.


Code and models under MIT, BSD or Apache-2.0 licences (comp-syn, CLIP, Grounding DINO, SAM, Qwen2.5, OLMo-2,
c3, the Parraga colour categorisation, the Hu et al. and Text2Colors code, GloVe, spaCy), Roget's Thesaurus of 1911
(public domain in the USA, Project Gutenberg), the ISCC-NBS central notations of Kelly (1958, J. Res. NBS 61(5), RP2911;
US government work) with their colour conversion by colour-science (BSD-3), the NodeBox colour word lists (GPL v2), the xkcd colour survey
(`rgb.txt`, CC0) and the function-word list of NLTK. The published methods that were run are cited in the paper.
`MATERIALS.md` in the repository says where each material is obtained and under what terms.

## Third-party files inside the archive's computing files

The archive holds, for computing words outside the dictionary, some files that are other people's work, unchanged or
cut down to the part that is read. They keep their own terms; the two under share-alike or copyleft terms are archive
files of their own, apart from the files under CC BY-NC 4.0:

| File | From | Terms |
|---|---|---|
| `ref_tables/quasimodo_hascolor.tsv` | the hasColor rows of Quasimodo v4.3 (Romero et al., 2019) | CC BY 2.0 |
| `ref_tables/vicomte_color-dist.jsonl` | ViComTe (Zhang et al., 2022), from Visual Genome | MIT; Visual Genome CC BY 4.0 |
| `havasi_ref/edges.parquet` (archive file `cwcd_compute_conceptnet.tar`, with `CONCEPTNET-LICENSE.txt` and `CONCEPTNET-NOTICE.txt`) | the English assertions of ConceptNet 5.7 that come from Open Mind Common Sense | CC BY-SA 4.0 — not under CC BY-NC 4.0 |
| `havasi_ref/nodebox/` (archive file `cwcd_compute_nodebox.tar`, with `LICENSE.txt` and `NOTICE.txt`) | colour word lists of the NodeBox Colors library (Shoebot copy), unchanged | GPL v2 — not under CC BY-NC 4.0 |
| `hu_ref/u2net.pth`, `hu_ref/U-2-Net/` | U²-Net (Qin et al., 2020) | Apache-2.0 |
| `hu_ref/pts_in_hull.npy` | the colour bins of Zhang et al. (2016), richzhang/colorization | BSD-2-Clause |
| `t2c_ref/data/hexcolor_vf/*.pkl` | the vocabulary of the Text2Colors generator (the words of the palette names of Bahng et al., 2018; no palette) | the authors ask that their paper be cited |
| `ngram_tables/` | counts computed from the Google Books Ngram Corpus, version 3 | CC BY 3.0 |

The screen is set in Fraunces (The Fraunces Project Authors) and IBM Plex (IBM Corp.), both under the SIL Open Font
License 1.1; the licence texts are beside the font files.

The other human data that the module can show beside the values (Keha et al., gpt-cca, NRC,
SWOW-EN, the USF free association norms, Memory Colors, the feature norms of McRae et al., Buchanan et al. and Vinson &
Vigliocco, and the ratings of Binder et al.) are not part of the dictionary and are not distributed with it; they keep
their publishers' terms, which `wordcolor human` lists.
