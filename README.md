# The Combined Word–Colour Dictionary (CWCD) — module `wordcolor`

The Combined Word–Colour Dictionary (CWCD) gives the word–colour associations of 36,684 English words as distributions over the 11 basic colour terms, combined from 22 published methods.
Each word has a value in **association** mode (the colours a word brings to mind) and, for 5,235 words, in **referent** mode
(the colours of the thing the word names), with two numbers for choosing words: **S** (how distinct the colour association is)
and **U** (how far the three method groups — images, text, language models — agree). Also written *word-color association*.

```python
import wordcolor as wc
v = wc.lookup("jealousy")            # v.dist {colour: share}, v.top, v.S, v.U, v.S_pct, v.n_groups
wc.lookup("banana", mode="ref")      # the referent value (v.basis: how the referent gate was decided)
wc.lookup("jealousy", exclude="llm") # leave a group or a method out; the rest is recombined by the same rules
wc.lookup("jealousy", sources=["img", "txt"], detail=True)   # the same thing said the other way; group and method values
wc.lookup_many(["sky", "centre", "qqq"])                     # a table; British spellings are looked up as American
p = wc.text_profile(open("poem.txt").read())                 # p.profile, p.words, p.tokens, p.segments, p.coverage
wc.plot(v)
wc.serve()                           # the Word | Text screen, on this computer only
```
Command line: `wordcolor` (the screen) · `wordcolor setup` · `wordcolor doctor` · `wordcolor human` · `wordcolor lookup jealousy --exclude llm` · `wordcolor text poem.txt`.

## Two ways to use it
1. **The public page** — nothing to install: open the link and look words up (all values, the three groups, the method
   values, the human data distributed with the dictionary).
2. **On your own computer** — everything: text analysis with base forms and parts of speech, leaving methods out, tables
   for many words, the other human data sets. Download the release bundle, unpack it and double-click
   **Start Word Colour.command** (macOS, Linux) or **Start Word Colour.bat** (Windows). The first start prepares a private
   Python environment inside the folder (a few minutes, needs the internet; if the computer has no Python 3.10–3.14, one
   is fetched into the folder), then the screen opens in your browser and its Setup panel fetches the rest with one
   button. Everything is kept inside the folder (about 1.8 GB once text analysis is installed); delete the folder to
   remove it all. People who use Python can `pip install` the folder instead (below).

   The first time you open the start file:
   - **macOS** refuses a downloaded file it does not know. Right-click the file and choose *Open*, or allow it under
     *System Settings → Privacy & Security → Open Anyway*.
   - **Linux**: run `bash "Start Word Colour.command"` in a terminal opened in the folder.
   - **Windows** may show "Windows protected your PC": choose *More info → Run anyway*. The Windows start file has not
     yet been tried on a Windows computer.

## What a value is
| layer | what | in the output |
|---|---|---|
| method | one published method's 11 colours for the word, baseline removed, on a common scale | `detail=True` → `v.methods` |
| group | mean of the group's methods that have a value (image · text · language model) | `v.groups` |
| dictionary value | mean of the groups that have a value, normalised to sum 1 | `v.dist` |

`S` = sum of the groups' standardised totals / √(groups with a value); 0 is the level of an ordinary word. `U` = mean over
group pairs of 1 − Jensen–Shannon divergence; read it together with S — the screen marks U as "not interpreted" for
words whose S is at or below a level the user sets on the U card (0 unless changed; kept in the browser). There is no weight to tune: `exclude=` /
`sources=` choose what takes part, and everything that takes part weighs the same within its layer.

A word can have **no value** in different ways, and they are kept apart: `not_in_dictionary`; `no_referent_value` (the
word is not a noun naming a physical thing); `no_value` (none of the methods that take part has a value for it — this
happens when methods are left out); `no_signal` (computed, no colour above the baseline); and, with `prefer="human"`,
`no_human_data`; for a word outside the dictionary in referent mode, `gate_unknown` (the referent gate could not be
checked on this computer). Nothing is put in the place of a missing value.

## Words outside the dictionary and word senses
A word that is not in the dictionary can be computed on your own computer: the module runs the same methods on the
word (the published pipeline code in `pipeline/`, unchanged) and combines the results with the dictionary's own baselines
and scales. A word sense can be computed too — picked by number, or chosen from a sentence by three language models.

```python
from wordcolor import extra
extra.capabilities()                       # per group and mode: which methods this computer can run, and what is missing
v = wc.lookup("durian", compute=True)      # computes the word if it is not in the dictionary (extra.compute)
extra.compute("durian", mode="ref")        # referent mode: the gate is checked first
extra.senses("bank")                       # the candidate senses (Open English WordNet)
extra.compute_sense("bank", sense=1)       # one sense, by number
extra.compute_sense("bank", context="They sat on the bank of the river.")   # the sense is chosen from the sentence
```
In the screen: the Setup panel shows what each group needs; a word that is not in the dictionary gets a *Compute this
word* button; the Text tab can compute the words of a text that are not in the dictionary.

A value is computed with the methods your computer can run, and says so (`n_groups`, `methods_used`, a note). Its S is read
against the dictionary's words recombined from the same methods. What runs where:

| group | association mode | referent mode | needs |
|---|---|---|---|
| text | Setlur, Mohammad · Havasi · Özbal LSA · Word2Color | Grefenstette, Özbal MI · Quasimodo, ViComTe | the count tables and reference files from the archive; Özbal LSA reads your own copy of the British National Corpus |
| image | screenshot, Özbal, Rathore, Lin, comp-syn, Lindner, Color2Vec, Hu · Text2Colors | GenColor | Google Chrome (one search page is captured per word; the capture stops when less than 8 GB of disk is free, and the reason is written to `computed/image/capture_log.txt`); reference files from the archive; Color2Vec needs scikit-learn; GenColor needs a GPU |
| language models | Zhang, Mukherjee (three models) | Paik (three models) | a GPU with about 24 GB of memory; models are downloaded one at a time and removed after use |

- **Referent gate.** A word gets a referent value only if it is a noun naming a visible physical thing. The labels come
  from SUBTLEX-US and WordNet; where they do not decide, and for the visual strength of a word without a Lancaster
  rating, the dictionary's estimator is used, which asks three language models (GPU, about 40 GB for the largest). Where
  the gate cannot be checked on this computer the word gets no referent value (`gate_unknown`, with what is missing).
- **Senses** are association-mode values from the image and language-model groups. The senses computed with the
  dictionary (10,426 senses of 2,285 words) are looked up without computing (`extra.sense_value`).
- **Zhang's method** asks many words in one prompt, so its value for a word depends in part on the other words asked.
- Computed values are kept in `<data folder>/computed/`, apart from the dictionary files, with the date.
- The reference files come from the archive record: `wordcolor setup --full` fetches them (or only some parts:
  `--full small,conceptnet,nodebox,lindner,word2color,survey`), checks each file against its sha256 and unpacks it into
  `<data folder>/full/`. The ConceptNet edges (`conceptnet`, CC BY-SA 4.0) and the NodeBox colour word lists (`nodebox`,
  GPL v2) that the Havasi method reads are separate archive files under their own licences, each with its licence text
  and a notice; the other archive files are CC BY-NC 4.0. The colour-survey answers that the Havasi method reads are
  fetched from their publisher (xkcd.com), not from the archive.
- Python packages: `pip install -e ".[full]"` for the text and image groups and the gate; the language-model steps run in
  a Python with vLLM, transformers and diffusers (`WORDCOLOR_LLM_PYTHON`), which may be another environment.
- Folders (each can be set with the variable named): `full/ngram_tables` (`WORDCOLOR_NGRAM`), `full/ref_tables`
  (`WORDCOLOR_REF_TABLES`), `full/lindner_ref` (`WORDCOLOR_LINDNER_REF`), `full/hu_ref` (`WORDCOLOR_HU_REF`), `full/t2c_ref`
  (`WORDCOLOR_T2C_REF`), `full/w2c` (`WORDCOLOR_W2C`), `full/havasi_ref` (`WORDCOLOR_HAVASI`), `full/gate_estimator`
  (`WORDCOLOR_GATE_MODELS`), the British National Corpus (`WORDCOLOR_BNC`), the pipeline code (`WORDCOLOR_PIPELINE`).

## Text
`text_profile` uses spaCy (`en_core_web_trf`) for sentences, lemmas and parts of speech, and the English stop-word list of
NLTK for the function words; both are fetched by the Setup step (the list's publisher states no licence for it, so it is
not distributed with the dictionary). Stop words, numbers
and punctuation are left out; a name is left out only if it is not a dictionary word. Each word's value *before* the final
normalisation is added once per occurrence, so weakly coloured words add little. In referent mode only nouns with a
referent value take part. The result reports the words outside the dictionary and the share covered.

## Human data
Published human data can be shown beside the values (`lookup(..., prefer="human")`, `join_human`, the Human data switch
on the screen). Seven sets come with the dictionary, each with a NOTICE (and the licence text where its publisher supplies one): CoDa
(Apache-2.0), ColorConceptBench, ImageNetVC and Jonauskaite et al. (CC BY 4.0), Nadler et al. (CC0 1.0; a table of answer
counts made from the published responses), and the numbers of Goodhew & Kidd's Table 5 and of Sutton & Altarriba's
Table 6. Every other set stays with its publisher: `wordcolor human` (or the
Setup panel of the screen) lists where to get each, under what terms, and the folder to put it in. The files are
converted on your computer with the rules used when the dictionary was scored; sets of referent mode keep the words that
have a referent value.

| kind | sets | what the module gives |
|---|---|---|
| distribution | CoDa, ColorConceptBench (referent); Keha et al., gpt-cca, Jonauskaite et al., Nadler et al., Goodhew & Kidd, Sutton & Altarriba (association) | 11 shares and the number of respondents |
| top colour only | ImageNetVC, Memory Colors, the feature norms of McRae et al., Buchanan et al. and Vinson & Vigliocco (referent); NRC, SWOW-EN, USF (association) | the most frequent colour(s) |
| colour rating | Binder et al. (referent) | the mean rating (0–6) of having a characteristic or defining colour |

Top-colour sets are never averaged with the distribution sets, and the colour rating is shown on its own
(`human_values(...)["strength"]`, `join_human(..., "binder")` → `binder_colour_rating`).

## Install (development)
```
pip install -e ".[all]"        # or only the parts you need: [text], [human], [plot]
wordcolor setup                # fetches the rest in one step, with progress and the time left; `--list` only shows it
wordcolor doctor
```
`wordcolor setup` (and the “Download and install” button in the screen's Setup panel) fetches the Python packages that are
missing, the spaCy model, Open English WordNet, the two human data sets it fetches (gpt-cca, Keha et al.) and
the three word norms, and puts each where the module looks for it. The other human data sets that are not distributed with
the dictionary stay manual (`wordcolor human`).

A data file is used only if it is the file the dictionary was built or scored with (its sha256). A file with other content under the
expected name is reported as *different* and is not used. If your computer's name server cannot find a download host,
the address is asked of a public resolver (Cloudflare, then Google; only the host name is sent, and never when a proxy
is set); the connection is still checked against the host's certificate.

### Where the files go
`wordcolor setup --list` and `wordcolor human` print the folders; in the Setup panel the folder of a data set you fetch
yourself opens with its button.

| what | folder | change it with |
|---|---|---|
| dictionary files | `./data` beside the package, else `~/.wordcolor/data` | `WORDCOLOR_DATA` |
| human data | `<data folder>/human/<data set>/` (the sets distributed with the dictionary always in the dictionary folder) | `WORDCOLOR_HUMAN` |
| word norms | `<data folder>/norms/` | `WORDCOLOR_NORMS` |
| spaCy model, Python packages | the Python environment the module runs in | — |
| Open English WordNet | `~/.wn_data`; the start files keep it inside the folder | `WORDCOLOR_WN` |

A file you download yourself can keep the name it came with, and a zip or tar archive can go in as it is: the module
finds the expected file by its content, gives it the expected name (or takes it out of the archive) and leaves the archive
untouched. A file whose content is not the expected one is left alone.

The dictionary files are read from `WORDCOLOR_DATA`, else `./data` beside the package, else `~/.wordcolor/data`; every file is
checked against `MANIFEST.sha256`.

## Public page (no installation)
`python build_site.py` writes `site/`: the same screen as plain files for any static host. It holds the dictionary values and,
of the human data, the sets distributed with the dictionary. That page has the Word tab; analysing a text is done by the installed module. The page makes no request to any other site.

## Licence and attribution
- **Values:** CC BY-NC 4.0 (non-commercial) — `LICENSE-DATA`. They are non-commercial because some materials they were
  computed with are: the Stable Diffusion 3 Medium model and the captured image search pages were used for
  non-commercial research, and the concreteness norms and SUBTLEX-US carry non-commercial terms.
- **Sources:** `ATTRIBUTION.md` lists every material and its terms (Google Books Ngram, ConceptNet, Quasimodo, ViComTe /
  Visual Genome, Open English WordNet, Llama and the others). The values computed from ConceptNet (the Havasi et al.
  columns and the dictionary values) are CC BY-NC 4.0 with ConceptNet's attribution; the ConceptNet edges and the NodeBox
  word lists that the module reads are separate archive files under CC BY-SA 4.0 and GPL v2.
  `MATERIALS.md` says where to obtain the materials that are not redistributed, for rerunning the pipeline.
- **Human data:** the seven sets distributed with the dictionary keep their own terms (CoDa Apache-2.0; ColorConceptBench,
  ImageNetVC and Jonauskaite et al. CC BY 4.0; Nadler et al. CC0 1.0; Goodhew & Kidd and Sutton & Altarriba: numbers of
  published tables), each
  with a NOTICE that says where it comes from and what was changed (`data/human/<set>/`). The other sets stay with their
  publishers and under their terms.
- **Code:** PolyForm Noncommercial License 1.0.0 (`LICENSE`): free to use, change and share for non-commercial purposes
  (research, teaching, personal use, non-commercial organisations). The code is non-commercial for the same reason as
  the values. Third-party code and models that the pipeline uses keep their own licences.
- **Typefaces of the screen:** Fraunces and IBM Plex, SIL Open Font License (`wordcolor/web/fonts/`).

## Reproducing the dictionary
`pipeline/` holds the code that produced the values, in the layout it was run in. `pipeline/RUN.md` gives three levels:
rebuilding the dictionary from the per-method values and checking it against the released files (minutes, on a laptop:
`python pipeline/work/merge/rebuild_dictionary.py --studies <per-method values> --released <dictionary files>`),
recomputing the paper's tables once you have fetched the human data, and rerunning every method from its materials.
`MATERIALS.md` lists what has to be fetched and from where.

## For the maintainer
- `build_data.py` writes `data/` from the merged values (`work/merged_main`, `work/studies`); it imports the merging code
  and changes nothing. It and `build_human.py` read the pipeline's `work/` folder: `pipeline/work/` in this repository
  (with the merged values and the downloaded materials put where `pipeline/RUN.md` says), or the module folder's parent
  when the module sits inside `work/`. The human data distributed with the dictionary are written by `build_human.py` (called by
  `build_data.py`, or run on its own), which stops if a file is not the one named in `wordcolor/human.py`. `data/` is not in the code repository. The bundle for the archive is written by `build_release.py`, which copies a
  fixed list of files (the values, `MANIFEST.sha256`, the human data distributed with the dictionary with their licences and
  notices, `LICENSE-DATA`,
  `ATTRIBUTION.md`); the data folder itself is never packed, because a working installation also keeps fetched human
  data, norms and tables converted from them there.
- `tests/` (`pytest`; they read the dictionary files from `./data` — without them only the tests that need no dictionary
  files run and the others are skipped with the reason — and the comparisons with the pipeline's own outputs
  run where those are — set `WORDCOLOR_PROJECT`): lookup = released table; `exclude=` = the merging code run on the reduced set of methods (9 cases);
  S and U recomputed from the method values = stored; text profile = hand computation; human converters = the scoring
  inputs (only where the official files are held; values are compared, never printed); the local server.
- The reference files of the computed words are written by `build_ref_tables.py`, `build_lindner_ref.py`, `build_t2c_ref.py`
  and `build_senses.py`; checks that the new-word path reproduces the stored method values are in `tests/` and, with
  their outputs, in the project's `*_check` folders.
- The values are CC BY-NC 4.0; the human data sets keep their own terms.
