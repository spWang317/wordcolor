# Materials you fetch yourself

Reproducing the dictionary from scratch needs corpora, data sets and models that belong to other people. This
repository does not redistribute them. The table says where each one comes from, under what terms, and what it is used
for, so that every step of the paper can be rerun. The module does the same for the human data it can show (its Setup
panel and `wordcolor human`).

Terms are given as the source states them (checked 2026-12-03); they are not legal advice. "Not stated" means the source
has no sentence that settles the point.

## 1. Not redistributed here — get them from the source

| Material | Used for | Where | Terms |
|---|---|---|---|
| British National Corpus, XML Edition | the Özbal et al. LSA method (text group) | http://www.natcorp.ox.ac.uk | BNC User Licence; no redistribution. Without it only this one method has no value |
| NRC Word–Colour Association Lexicon v0.92 | evaluation only | https://saifmohammad.com/WebPages/lexicons.html | free for research; commercial use by arrangement; "Do not redistribute the data" |
| SWOW-EN (2018 release) | evaluation only | https://smallworldofwords.org/en/project/research | CC BY-NC-ND 3.0 |
| Jonauskaite et al. (2020) colour–emotion survey | evaluation only | https://www.swissubase.ch/en/catalogue/studies/13018 | academic research and teaching only; account and agreement to the contract |
| Keha et al. (2026) item-level data | evaluation only | https://osf.io/twqys/ | no licence statement on the OSF project (the article is CC BY 4.0) |
| Sutton & Altarriba (2016), Appendix 1, Table 6 | evaluation only | https://doi.org/10.3758/s13428-015-0598-8 | published article (Springer), no open licence stated; the table is read from your copy of the PDF |
| gpt-cca ratings (Mukherjee et al., 2026) | evaluation only | https://github.com/SchlossVRL/gpt-cca | MIT (stated for the repository) |
| Rathore et al. (2020) repository files | the Rathore method (image group) | https://github.com/Raginii/Color-Concept-Associations-using-Google-Images | no licence statement at the top level; fetched at a fixed commit, not copied here |
| Llama 3.1 8B (base and instruct) | language-model group | Hugging Face, after accepting Meta's terms | Llama 3.1 Community License and use policy |
| Stable Diffusion 3 Medium | the GenColor method (image group) | https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers | Stability AI Non-Commercial Research Community License (the version used); non-commercial and research use only |
| Google Images result pages | the image group (captured result pages) | captured by the capture scripts | no licence; Google's terms of service apply. The captured images are not published; the per-word colour output before the lookup table is |

## 2. Available only from their authors

These were provided to the author for this study and cannot be passed on. The steps that use them are marked in the
pipeline; everything else runs without them.

| Material | Used for | Note |
|---|---|---|
| Images from Hu et al. | checking that the Hu method was reproduced | recipients only; deleted after the study. Results computed from them are published |
| Özbal et al. (2011) gold data | evaluation only | provided by the authors; no public source |
| Lindsey & Brown (2014) naming data | checking the colour lookup table | provided by the authors for this comparison only |
| van de Weijer et al. `w2c` table (original file) | one of the three sources of the colour lookup table | http://lear.inrialpes.fr/people/vandeweijer/color_names.html — the original file is not copied here; the merged lookup table and the code that rebuilds it are published |

## 3. Fetched automatically when a step runs (open terms)

| Material | Used for | Where | Terms |
|---|---|---|---|
| Google Books Ngram v3, English | four text methods and the frequency baseline | https://storage.googleapis.com/books/ngrams/books/datasetsv3.html | CC BY 3.0. The word × colour count tables computed from it are published here |
| ConceptNet 5.7 | the Havasi et al. method | https://github.com/commonsense/conceptnet5/wiki/Downloads | CC BY-SA 4.0 |
| NodeBox colour word lists | the Havasi et al. method | https://github.com/shoebot/shoebot/tree/master/lib/colors/ | GPL v2 |
| Quasimodo v4.3 | text group | https://www.mpi-inf.mpg.de/departments/databases-and-information-systems/research/yago-naga/commonsense/quasimodo | CC BY 2.0 |
| ViComTe (from Visual Genome) | text group | see the method's folder | MIT; Visual Genome CC BY 4.0 |
| Roget's Thesaurus (1911) | the Mohammad method | https://www.gutenberg.org/ebooks/10681 | public domain in the USA; Project Gutenberg License |
| GloVe 840B | the Text2Colors method | https://nlp.stanford.edu/projects/glove/ | PDDL 1.0 |
| meodai color-names | the Word2Color method | https://github.com/meodai/color-names | MIT |
| c3 colour naming data | the Lin et al. method | https://github.com/StanfordHCI/c3 | BSD-3 |
| Parraga colour categorisation | the Rathore method | https://github.com/ArashAkbarinia/ColourCategorisation | Apache-2.0 |
| comp-syn | image group | https://github.com/comp-syn/comp-syn | MIT |
| OpenCLIP ViT-L-14 (laion2b), CLIP ViT-L/14 | image group, Word2Color | Hugging Face | MIT (OpenCLIP code and weights); the CLIP model card states no licence |
| Grounding DINO tiny, SAM ViT-H | the GenColor method | Hugging Face | Apache-2.0 |
| Qwen2.5 (7B base and instruct, 14B instruct), OLMo-2-1124-7B (base and instruct) | language-model group | Hugging Face | Apache-2.0 (the OLMo instruct card also refers to the Gemma terms) |
| Open English WordNet 2024 | word list, linking names, senses | through the `wn` package | CC BY 4.0, with the Princeton WordNet licence |
| Lancaster Sensorimotor Norms | word list, analysis by word property | https://osf.io/7emr6/ | CC BY 4.0 |
| Concreteness ratings (Brysbaert et al., 2014) | word list, analysis by word property | https://doi.org/10.3758/s13428-013-0403-5 | CC BY-NC-ND 3.0 |
| SUBTLEX-US | noun decision, analysis by word frequency | https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus | CC BY-NC-SA 4.0 |
| CoDa (Paik et al., 2021) | evaluation; shown by the module | https://github.com/nala-cub/coda | Apache-2.0 — the only human data distributed with the dictionary |
| Mylonas et al. (2026) | checking the colour lookup table | https://doi.org/10.17605/OSF.IO/3BQMP | CC BY 4.0 |

## 4. What is published here instead

The dictionary values (CC BY-NC 4.0), the colour lookup table and the colour word list, the baselines and scales, the
word × colour count tables, the models trained for this study, and the scoring outputs. The values are non-commercial
because some of the materials above are: Stable Diffusion 3 Medium, the concreteness norms and SUBTLEX-US, and the
terms of the image search pages.
