# Versions that were run

Recorded by the runs themselves (the language-model runs write an `env.json` beside their outputs; the Text2Colors run
writes `run_env.txt`). Newer versions should work for merging and scoring; the GPU steps were only run with these.

## GPU server (language models, GenColor, Hu, Text2Colors training, the referent gate's language models)
| | version |
|---|---|
| Python | 3.12.9 |
| vLLM | 0.32.0 |
| torch | 2.13.0+cu130 |
| transformers | 5.19.0 |
| CUDA | 13.0 |
| GPUs | 2 × NVIDIA RTX A6000 |

Also on the server: huggingface_hub 2.2.0, wn 1.1.1, pandas 3.0.6, numpy 2.3.5. Model revisions: `work/llm/pins.json` and
`work/design/spec/frozen.json`.

## Mac (image methods on the captures, table steps, merging, scoring)
| | version |
|---|---|
| Python | 3.12.7 |
| torch | 2.11.0 |
| numpy | 1.26.4 |
| scikit-image | 0.24.0 |
| matplotlib | 3.9.2 |

The numpy and pandas versions of the merging run were not recorded. The rebuild check
(`work/merge/rebuild_dictionary.py`) passes with Python 3.14.6, numpy 2.4.4, pandas 3.0.3 and pyarrow 24.0.0.
