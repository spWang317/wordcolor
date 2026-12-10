# Code and models of other people that the pipeline uses

None of this code is copied into the repository, with one exception noted below. The scripts load it from the paths in
`work/ext/README.md`; each keeps its own licence.

| what | used by | licence | how it is used |
|---|---|---|---|
| Text2Colors (Bahng et al., 2018), github awesome-davian/Text2Colors | `work/image/text2colors_run.py` | MIT | imported from `work/ext/text2colors/Text2Colors`, never edited; the wrapper changes a few settings in memory. A few lines of the wrapper follow that code's data loading — MIT, Copyright (c) the Text2Colors authors |
| ColorConcept-Share (Hu et al.), from the authors | `work/image/hu2022.py`, `hu2022_repro.py` | code BSD-2-Clause; its images, ratings, colour libraries and models are not covered and are not redistributed | the method follows the authors' code; the colour library is read from the package |
| Colorization (Zhang et al., 2016), github richzhang/colorization | `work/image/hu2022.py` | BSD-2-Clause | weights and the ab-bin files, loaded at run time |
| U²-Net, github xuebinqin/U-2-Net (commit ac7e1c817ecab7c7dff5ce6b1abba61cd213ff29) | `work/image/hu2022.py` | Apache-2.0 | imported from the path given on the command line |
| comp-syn, github comp-syn/comp-syn | `work/image/compsyn_method.py` | MIT | imported from `work/ext/compsyn/comp-syn` |
| Parraga colour categorisation, github ArashAkbarinia/ColourCategorisation | `work/image/rathore.py` | Apache-2.0 | read from `work/ext/parraga/ColourCategorisation` |
| Rathore et al. repository, github Raginii/Color-Concept-Associations-using-Google-Images | `work/image/rathore.py` | no licence statement at the top level | files read from `work/ext/rathore/repo`, not copied |
| c3 (Lin et al.), github StanfordHCI/c3 | `work/image/lin2013.py` | BSD-3-Clause | `c3_data.json` read from `work/ext/c3` |
| CLIP, Grounding DINO, SAM, Stable Diffusion 3 Medium, Qwen2.5, OLMo-2, Llama 3.1, sentence-embedding models | image, text and language-model steps | see `../MATERIALS.md` | downloaded from Hugging Face at the revisions in `work/design/spec/frozen.json` and `work/llm/pins.json` |
| vLLM | language-model steps | Apache-2.0 | installed by `work/llm/install_vllm_server.sh` |

The methods of Lindner et al., Lin et al., Havasi et al., Word2Color and Color2Vec were implemented from their papers. Color2Vec's colour units are the 267 ISCC–NBS centroids of Kelly (1958, a work of the US government), typed from the paper into `work/ext/iscc_nbs/kelly1958_table1.tsv` and converted by `build_centroids.py` with colour-science (BSD-3-Clause).
