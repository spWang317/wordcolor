# E2 reproduction check (reproduce.py 9be8bf66ae4ee680; final scoring run)

Paper value next to our re-run, same data and same metric as the paper. No result selects or drops a method.

| paper | method (re-run) | data | metric | paper value | our value | concepts / words linked (of) | n scored |
|---|---|---|---|---|---|---|---|
| Mukherjee 2026 | variant 1.1, ours: qwen | gpt-cca UW-71 (70 concepts x 71 patches) | mean per-concept Pearson r | 0.71 (GPT-4 no anchoring) | 0.239 | 68/70 | 68 |
| Mukherjee 2026 | variant 1.1, ours: qwen | gpt-cca UW-71 (70 concepts x 71 patches) | mean per-concept Pearson r | 0.39 (Qwen-3 4B text-only) | 0.239 | 68/70 | 68 |
| Mukherjee 2026 | variant 1.1, ours: olmo | gpt-cca UW-71 (70 concepts x 71 patches) | mean per-concept Pearson r | 0.71 (GPT-4 no anchoring) | -0.048 | 68/70 | 68 |
| Mukherjee 2026 | variant 1.1, ours: olmo | gpt-cca UW-71 (70 concepts x 71 patches) | mean per-concept Pearson r | 0.39 (Qwen-3 4B text-only) | -0.048 | 68/70 | 68 |
| Mukherjee 2026 | variant 1.1, ours: llama | gpt-cca UW-71 (70 concepts x 71 patches) | mean per-concept Pearson r | 0.71 (GPT-4 no anchoring) | 0.332 | 68/70 | 31 |
| Mukherjee 2026 | variant 1.1, ours: llama | gpt-cca UW-71 (70 concepts x 71 patches) | mean per-concept Pearson r | 0.39 (Qwen-3 4B text-only) | 0.332 | 68/70 | 31 |
| Rathore 2020 | Sector+Category, fixed weights | UW-58, 12 fruits x 58 colours | pooled Pearson r (Table 2) | 0.81 | 0.766 | 12/12 | 12 |
| Rathore 2020 | Sector+Category, fixed weights | UW-58, 12 fruits | mean of per-fruit r (Fig. S.5) | 0.81 | 0.764 | 12/12 | 12 |
| Rathore 2020 | Sector+Category, fixed weights | BCP-37 recycling, 6 concepts x 37 colours | pooled Pearson r (Exp. 3) | 0.68 | 0.673 | 6/6 | 6 |
| Hu 2023 | colourisation, ours | Fruit12 (UW58) | Corr (mean over concepts) | 0.697 | 0.442 | 12/12 | 12 |
| Hu 2023 | colourisation, ours | Fruit12 (UW58) | TV (mean over concepts) | 0.210 | 0.281 | 12/12 | 12 |
| Hu 2023 | colourisation, ours | Fruit12 (UW58) | EMD (mean over concepts) | 12.346 | 17.716 | 12/12 | 12 |
| Hu 2023 | colourisation, ours | Fruit12 (UW58) | ED (mean over concepts) | 0.068 | 0.071 | 12/12 | 12 |
| Hu 2023 | colourisation, ours | Fruit5 (UW71) | Corr (mean over concepts) | 0.497 | 0.347 | 5/5 | 5 |
| Hu 2023 | colourisation, ours | Fruit5 (UW71) | TV (mean over concepts) | 0.301 | 0.297 | 5/5 | 5 |
| Hu 2023 | colourisation, ours | Fruit5 (UW71) | EMD (mean over concepts) | 18.448 | 19.166 | 5/5 | 5 |
| Hu 2023 | colourisation, ours | Fruit5 (UW71) | ED (mean over concepts) | 0.204 | 0.070 | 5/5 | 5 |
| Hu 2023 | colourisation, ours | Vegetable5 (UW71) | Corr (mean over concepts) | 0.510 | 0.303 | 5/5 | 5 |
| Hu 2023 | colourisation, ours | Vegetable5 (UW71) | TV (mean over concepts) | 0.323 | 0.334 | 5/5 | 5 |
| Hu 2023 | colourisation, ours | Vegetable5 (UW71) | EMD (mean over concepts) | 20.432 | 21.590 | 5/5 | 5 |
| Hu 2023 | colourisation, ours | Vegetable5 (UW71) | ED (mean over concepts) | 0.205 | 0.097 | 5/5 | 5 |
| Hu 2023 | colourisation, ours | Recycling6 (BCP37) | Corr (mean over concepts) | 0.717 | 0.223 | 6/6 | 6 |
| Hu 2023 | colourisation, ours | Recycling6 (BCP37) | TV (mean over concepts) | 0.163 | 0.247 | 6/6 | 6 |
| Hu 2023 | colourisation, ours | Recycling6 (BCP37) | EMD (mean over concepts) | 8.043 | 12.375 | 6/6 | 6 |
| Hu 2023 | colourisation, ours | Recycling6 (BCP37) | ED (mean over concepts) | 0.034 | 0.061 | 6/6 | 6 |
| Ozbal 2011 | image (125 colours → shared table), ours | gold standard (strict: unique-mode items) | best accuracy % | 36.69 (Image) | 38.92 | 167/169 | 167 |
| Ozbal 2011 | image (125 colours → shared table), ours | gold standard (strict: unique-mode items) | oot accuracy % | 56.80 (Image) | 68.86 | 167/169 | 167 |
| Ozbal 2011 | MI on Web 1T bigrams (ours: MI) | gold standard (strict: unique-mode items) | best accuracy % | 21.89 (N-Gram) | 19.16 | 167/169 | 167 |
| Ozbal 2011 | MI on Web 1T bigrams (ours: MI) | gold standard (strict: unique-mode items) | oot accuracy % | 53.25 (N-Gram) | 52.16 | 167/169 | 167 |
| Ozbal 2011 | LSA similarity, ours | gold standard (strict: unique-mode items) | best accuracy % | 16.57 (LSA) | 13.17 | 167/169 | 167 |
| Ozbal 2011 | LSA similarity, ours | gold standard (strict: unique-mode items) | oot accuracy % | 31.95 (LSA) | 32.34 | 167/169 | 167 |
| Ozbal 2011 | random baseline (paper: one random draw; ours: exact chance) | gold standard (strict) | best accuracy % | 13.02 | 9.09 (expected) | – | – |
| Ozbal 2011 | random baseline (paper: one random draw; ours: exact chance) | gold standard (strict) | oot accuracy % | 30.18 | 27.27 (expected) | – | – |
| Wang & Park 2026 | ours, main (11 colours) | NRC, paper's 100 words | median per-colour AUC | 0.65 | 0.591 | 99/100 | 99 |
| Wang & Park 2026 | ours, main (11 colours) | NRC, paper's 100 words | chromatic top-3 | 0.680 | 0.694 | 99/100 | 49 |
| Wang & Park 2026 | ours, decomposition: v1 value form | NRC, paper's 100 words | median per-colour AUC (decomposition) | 0.65 | 0.541 | 99/100 | 99 |
| Wang & Park 2026 | ours, decomposition: v1 value form | NRC, paper's 100 words | chromatic top-3 (decomposition) | 0.680 | 0.694 | 99/100 | 49 |
| Wang & Park 2026 | ours, extra: all NRC ∩ dictionary words | NRC, paper's 100 words | median per-colour AUC (extra) | 0.65 | 0.641 | all | 10062 |
| Wang & Park 2026 | ours, extra: all NRC ∩ dictionary words | NRC, paper's 100 words | chromatic top-3 (extra) | 0.680 | 0.608 | all | 4347 |
| Wang & Park 2026 | ours, main (11 colours) | Rathore 12 fruits (UW-58) + 6 materials (BCP-37) | mean cosine | 0.853 | 0.813 | 18/18 | 18 |
| Wang & Park 2026 | ours, main (11 colours) | Rathore 12 fruits (UW-58) + 6 materials (BCP-37) | mean chromatic-block cosine | 0.777 | 0.913 | 18/18 | 18 |
| Wang & Park 2026 | ours, main (11 colours) | Rathore 12 fruits (UW-58) + 6 materials (BCP-37) | mean achromatic-block cosine | 0.920 | 0.916 | 18/18 | 18 |
| Wang & Park 2026 | ours, main (11 colours) | Rathore 12 fruits (UW-58) + 6 materials (BCP-37) | mean per-concept Pearson r | 0.656 | 0.425 | 18/18 | 18 |
| Wang & Park 2026 | ours, decomposition: v1 value form | Rathore 12 fruits (UW-58) + 6 materials (BCP-37) | mean cosine | 0.853 | 0.914 | 18/18 | 18 |
| Wang & Park 2026 | ours, decomposition: v1 value form | Rathore 12 fruits (UW-58) + 6 materials (BCP-37) | mean chromatic-block cosine | 0.777 | 0.913 | 18/18 | 18 |
| Wang & Park 2026 | ours, decomposition: v1 value form | Rathore 12 fruits (UW-58) + 6 materials (BCP-37) | mean achromatic-block cosine | 0.920 | 0.916 | 18/18 | 18 |
| Wang & Park 2026 | ours, decomposition: v1 value form | Rathore 12 fruits (UW-58) + 6 materials (BCP-37) | mean per-concept Pearson r | 0.656 | 0.736 | 18/18 | 18 |
| Zhang 2022 (ViComTe) | ours, main (11 colours) | CoDa, All | Spearman rho x100, mean ± SD | 64.3 ± 23.9 (n 355) | 64.6 ± 23.9 | 419/521 | 314 |
| Zhang 2022 (ViComTe) | ours, main (11 colours) | CoDa, Single | Spearman rho x100, mean ± SD | 62.2 ± 24.0 (n 131) | 63.6 ± 23.2 | 419/521 | 118 |
| Zhang 2022 (ViComTe) | ours, main (11 colours) | CoDa, Multi | Spearman rho x100, mean ± SD | 69.3 ± 20.7 (n 136) | 70.0 ± 20.6 | 419/521 | 118 |
| Zhang 2022 (ViComTe) | ours, main (11 colours) | CoDa, Any | Spearman rho x100, mean ± SD | 58.4 ± 27.1 (n 88) | 57.8 ± 27.6 | 419/521 | 78 |
| Zhang 2022 (ViComTe) | ours, main (11 colours) | CoDa, Single | Acc@1 % | 80.2 | 80.5 | 419/521 | 118 |
| Zhang 2022 (ViComTe) | ours, decomposition: released 12 colours without silver | CoDa, All | Spearman rho x100, mean ± SD | 64.3 ± 23.9 (n 355) | 64.3 ± 23.9 | 419/521 | 355 |
| Zhang 2022 (ViComTe) | ours, decomposition: released 12 colours without silver | CoDa, Single | Spearman rho x100, mean ± SD | 62.2 ± 24.0 (n 131) | 62.5 ± 23.7 | 419/521 | 131 |
| Zhang 2022 (ViComTe) | ours, decomposition: released 12 colours without silver | CoDa, Multi | Spearman rho x100, mean ± SD | 69.3 ± 20.7 (n 136) | 69.5 ± 21.2 | 419/521 | 136 |
| Zhang 2022 (ViComTe) | ours, decomposition: released 12 colours without silver | CoDa, Any | Spearman rho x100, mean ± SD | 58.4 ± 27.1 (n 88) | 58.6 ± 26.6 | 419/521 | 88 |
| Zhang 2022 (ViComTe) | ours, decomposition: released 12 colours without silver | CoDa, Single | Acc@1 % | 80.2 | 78.6 | 419/521 | 131 |
| Paik 2021 | ours (qwen), main: 10 templates averaged | CoDa, Single | rho x100 | 40.3 ± 26.6 | 46.1 ± 24.6 | 419/521 | 164 |
| Paik 2021 | ours (qwen), main: 10 templates averaged | CoDa, Single | tau x100 | 33.6 ± 22.1 | 38.2 ± 21.0 | 419/521 | 164 |
| Paik 2021 | ours (qwen), main: 10 templates averaged | CoDa, Single | acc1 % | 40.4 | 61.0 | 419/521 | 164 |
| Paik 2021 | ours (qwen), main: 10 templates averaged | CoDa, Single | djs | 0.39 ± 0.07 | 0.30 ± 0.20 | 419/521 | 164 |
| Paik 2021 | ours (qwen), main: 10 templates averaged | CoDa, Multi | rho x100 | 44.8 ± 20.9 | 50.3 ± 24.1 | 419/521 | 164 |
| Paik 2021 | ours (qwen), main: 10 templates averaged | CoDa, Multi | tau x100 | 36.5 ± 16.8 | 39.8 ± 20.1 | 419/521 | 164 |
| Paik 2021 | ours (qwen), main: 10 templates averaged | CoDa, Multi | acc1 % | 29.8 | 38.4 | 419/521 | 164 |
| Paik 2021 | ours (qwen), main: 10 templates averaged | CoDa, Multi | djs | 0.26 ± 0.06 | 0.25 ± 0.12 | 419/521 | 164 |
| Paik 2021 | ours (qwen), main: 10 templates averaged | CoDa, Any | rho x100 | 48.1 ± 25.1 | 41.2 ± 27.6 | 419/521 | 91 |
| Paik 2021 | ours (qwen), main: 10 templates averaged | CoDa, Any | tau x100 | 38.2 ± 20.2 | 31.5 ± 22.4 | 419/521 | 91 |
| Paik 2021 | ours (qwen), main: 10 templates averaged | CoDa, Any | acc1 % | 40.0 | 36.3 | 419/521 | 91 |
| Paik 2021 | ours (qwen), main: 10 templates averaged | CoDa, Any | djs | 0.09 ± 0.04 | 0.17 ± 0.10 | 419/521 | 91 |
| Paik 2021 | ours (qwen), decomposition: best-tau template per object | CoDa, Single | rho x100 | 40.3 ± 26.6 | 60.8 ± 20.3 | 419/521 | 164 |
| Paik 2021 | ours (qwen), decomposition: best-tau template per object | CoDa, Single | tau x100 | 33.6 ± 22.1 | 51.8 ± 18.2 | 419/521 | 164 |
| Paik 2021 | ours (qwen), decomposition: best-tau template per object | CoDa, Single | acc1 % | 40.4 | 67.7 | 419/521 | 164 |
| Paik 2021 | ours (qwen), decomposition: best-tau template per object | CoDa, Single | djs | 0.39 ± 0.07 | 0.25 ± 0.20 | 419/521 | 164 |
| Paik 2021 | ours (qwen), decomposition: best-tau template per object | CoDa, Multi | rho x100 | 44.8 ± 20.9 | 67.9 ± 18.9 | 419/521 | 164 |
| Paik 2021 | ours (qwen), decomposition: best-tau template per object | CoDa, Multi | tau x100 | 36.5 ± 16.8 | 55.9 ± 17.1 | 419/521 | 164 |
| Paik 2021 | ours (qwen), decomposition: best-tau template per object | CoDa, Multi | acc1 % | 29.8 | 46.3 | 419/521 | 164 |
| Paik 2021 | ours (qwen), decomposition: best-tau template per object | CoDa, Multi | djs | 0.26 ± 0.06 | 0.22 ± 0.12 | 419/521 | 164 |
| Paik 2021 | ours (qwen), decomposition: best-tau template per object | CoDa, Any | rho x100 | 48.1 ± 25.1 | 58.7 ± 22.7 | 419/521 | 91 |
| Paik 2021 | ours (qwen), decomposition: best-tau template per object | CoDa, Any | tau x100 | 38.2 ± 20.2 | 47.6 ± 20.0 | 419/521 | 91 |
| Paik 2021 | ours (qwen), decomposition: best-tau template per object | CoDa, Any | acc1 % | 40.0 | 48.4 | 419/521 | 91 |
| Paik 2021 | ours (qwen), decomposition: best-tau template per object | CoDa, Any | djs | 0.09 ± 0.04 | 0.18 ± 0.10 | 419/521 | 91 |
| Paik 2021 | ours (olmo), main: 10 templates averaged | CoDa, Single | rho x100 | 40.3 ± 26.6 | 46.2 ± 25.9 | 419/521 | 164 |
| Paik 2021 | ours (olmo), main: 10 templates averaged | CoDa, Single | tau x100 | 33.6 ± 22.1 | 38.4 ± 22.2 | 419/521 | 164 |
| Paik 2021 | ours (olmo), main: 10 templates averaged | CoDa, Single | acc1 % | 40.4 | 61.0 | 419/521 | 164 |
| Paik 2021 | ours (olmo), main: 10 templates averaged | CoDa, Single | djs | 0.39 ± 0.07 | 0.27 ± 0.20 | 419/521 | 164 |
| Paik 2021 | ours (olmo), main: 10 templates averaged | CoDa, Multi | rho x100 | 44.8 ± 20.9 | 47.3 ± 24.9 | 419/521 | 164 |
| Paik 2021 | ours (olmo), main: 10 templates averaged | CoDa, Multi | tau x100 | 36.5 ± 16.8 | 37.8 ± 20.6 | 419/521 | 164 |
| Paik 2021 | ours (olmo), main: 10 templates averaged | CoDa, Multi | acc1 % | 29.8 | 42.7 | 419/521 | 164 |
| Paik 2021 | ours (olmo), main: 10 templates averaged | CoDa, Multi | djs | 0.26 ± 0.06 | 0.25 ± 0.13 | 419/521 | 164 |
| Paik 2021 | ours (olmo), main: 10 templates averaged | CoDa, Any | rho x100 | 48.1 ± 25.1 | 40.4 ± 28.0 | 419/521 | 91 |
| Paik 2021 | ours (olmo), main: 10 templates averaged | CoDa, Any | tau x100 | 38.2 ± 20.2 | 31.4 ± 22.6 | 419/521 | 91 |
| Paik 2021 | ours (olmo), main: 10 templates averaged | CoDa, Any | acc1 % | 40.0 | 38.5 | 419/521 | 91 |
| Paik 2021 | ours (olmo), main: 10 templates averaged | CoDa, Any | djs | 0.09 ± 0.04 | 0.16 ± 0.09 | 419/521 | 91 |
| Paik 2021 | ours (olmo), decomposition: best-tau template per object | CoDa, Single | rho x100 | 40.3 ± 26.6 | 60.3 ± 20.5 | 419/521 | 164 |
| Paik 2021 | ours (olmo), decomposition: best-tau template per object | CoDa, Single | tau x100 | 33.6 ± 22.1 | 51.2 ± 18.4 | 419/521 | 164 |
| Paik 2021 | ours (olmo), decomposition: best-tau template per object | CoDa, Single | acc1 % | 40.4 | 72.0 | 419/521 | 164 |
| Paik 2021 | ours (olmo), decomposition: best-tau template per object | CoDa, Single | djs | 0.39 ± 0.07 | 0.23 ± 0.19 | 419/521 | 164 |
| Paik 2021 | ours (olmo), decomposition: best-tau template per object | CoDa, Multi | rho x100 | 44.8 ± 20.9 | 65.0 ± 20.6 | 419/521 | 164 |
| Paik 2021 | ours (olmo), decomposition: best-tau template per object | CoDa, Multi | tau x100 | 36.5 ± 16.8 | 54.2 ± 18.2 | 419/521 | 164 |
| Paik 2021 | ours (olmo), decomposition: best-tau template per object | CoDa, Multi | acc1 % | 29.8 | 51.2 | 419/521 | 164 |
| Paik 2021 | ours (olmo), decomposition: best-tau template per object | CoDa, Multi | djs | 0.26 ± 0.06 | 0.23 ± 0.13 | 419/521 | 164 |
| Paik 2021 | ours (olmo), decomposition: best-tau template per object | CoDa, Any | rho x100 | 48.1 ± 25.1 | 59.0 ± 23.7 | 419/521 | 91 |
| Paik 2021 | ours (olmo), decomposition: best-tau template per object | CoDa, Any | tau x100 | 38.2 ± 20.2 | 47.9 ± 20.9 | 419/521 | 91 |
| Paik 2021 | ours (olmo), decomposition: best-tau template per object | CoDa, Any | acc1 % | 40.0 | 45.1 | 419/521 | 91 |
| Paik 2021 | ours (olmo), decomposition: best-tau template per object | CoDa, Any | djs | 0.09 ± 0.04 | 0.19 ± 0.10 | 419/521 | 91 |
| Paik 2021 | ours (llama), main: 10 templates averaged | CoDa, Single | rho x100 | 40.3 ± 26.6 | 47.8 ± 25.5 | 419/521 | 164 |
| Paik 2021 | ours (llama), main: 10 templates averaged | CoDa, Single | tau x100 | 33.6 ± 22.1 | 39.7 ± 21.7 | 419/521 | 164 |
| Paik 2021 | ours (llama), main: 10 templates averaged | CoDa, Single | acc1 % | 40.4 | 62.8 | 419/521 | 164 |
| Paik 2021 | ours (llama), main: 10 templates averaged | CoDa, Single | djs | 0.39 ± 0.07 | 0.28 ± 0.18 | 419/521 | 164 |
| Paik 2021 | ours (llama), main: 10 templates averaged | CoDa, Multi | rho x100 | 44.8 ± 20.9 | 52.9 ± 23.3 | 419/521 | 164 |
| Paik 2021 | ours (llama), main: 10 templates averaged | CoDa, Multi | tau x100 | 36.5 ± 16.8 | 42.3 ± 19.9 | 419/521 | 164 |
| Paik 2021 | ours (llama), main: 10 templates averaged | CoDa, Multi | acc1 % | 29.8 | 40.2 | 419/521 | 164 |
| Paik 2021 | ours (llama), main: 10 templates averaged | CoDa, Multi | djs | 0.26 ± 0.06 | 0.24 ± 0.12 | 419/521 | 164 |
| Paik 2021 | ours (llama), main: 10 templates averaged | CoDa, Any | rho x100 | 48.1 ± 25.1 | 46.8 ± 28.5 | 419/521 | 91 |
| Paik 2021 | ours (llama), main: 10 templates averaged | CoDa, Any | tau x100 | 38.2 ± 20.2 | 36.5 ± 22.6 | 419/521 | 91 |
| Paik 2021 | ours (llama), main: 10 templates averaged | CoDa, Any | acc1 % | 40.0 | 35.2 | 419/521 | 91 |
| Paik 2021 | ours (llama), main: 10 templates averaged | CoDa, Any | djs | 0.09 ± 0.04 | 0.16 ± 0.08 | 419/521 | 91 |
| Paik 2021 | ours (llama), decomposition: best-tau template per object | CoDa, Single | rho x100 | 40.3 ± 26.6 | 61.9 ± 20.6 | 419/521 | 164 |
| Paik 2021 | ours (llama), decomposition: best-tau template per object | CoDa, Single | tau x100 | 33.6 ± 22.1 | 52.5 ± 18.2 | 419/521 | 164 |
| Paik 2021 | ours (llama), decomposition: best-tau template per object | CoDa, Single | acc1 % | 40.4 | 70.1 | 419/521 | 164 |
| Paik 2021 | ours (llama), decomposition: best-tau template per object | CoDa, Single | djs | 0.39 ± 0.07 | 0.23 ± 0.17 | 419/521 | 164 |
| Paik 2021 | ours (llama), decomposition: best-tau template per object | CoDa, Multi | rho x100 | 44.8 ± 20.9 | 67.9 ± 18.4 | 419/521 | 164 |
| Paik 2021 | ours (llama), decomposition: best-tau template per object | CoDa, Multi | tau x100 | 36.5 ± 16.8 | 56.6 ± 16.7 | 419/521 | 164 |
| Paik 2021 | ours (llama), decomposition: best-tau template per object | CoDa, Multi | acc1 % | 29.8 | 48.2 | 419/521 | 164 |
| Paik 2021 | ours (llama), decomposition: best-tau template per object | CoDa, Multi | djs | 0.26 ± 0.06 | 0.21 ± 0.12 | 419/521 | 164 |
| Paik 2021 | ours (llama), decomposition: best-tau template per object | CoDa, Any | rho x100 | 48.1 ± 25.1 | 61.2 ± 24.0 | 419/521 | 91 |
| Paik 2021 | ours (llama), decomposition: best-tau template per object | CoDa, Any | tau x100 | 38.2 ± 20.2 | 49.6 ± 20.5 | 419/521 | 91 |
| Paik 2021 | ours (llama), decomposition: best-tau template per object | CoDa, Any | acc1 % | 40.0 | 45.1 | 419/521 | 91 |
| Paik 2021 | ours (llama), decomposition: best-tau template per object | CoDa, Any | djs | 0.09 ± 0.04 | 0.17 ± 0.09 | 419/521 | 91 |

Paper values from:
- Mukherjee 2026, Exp. 1 Sec. 2.3.1, Fig. 3: GPT-4 no anchoring (= variant 1.1), mean r over 70 concepts
- Mukherjee 2026, Exp. 2B Sec. 5.2, Fig. 8: Qwen-3 4B text-only, mean r
- Mukherjee 2026, Sec. 2.3.1: human split-half r (ceiling), mean over concepts
- Rathore 2020 p.6-7 Table 2: Sector+Category, Top 50, r over 12 fruits x 58 colours (leave-one-fruit-out weights)
- Rathore 2020 Fig. S.5 (p.16): r per fruit, Sector+Category
- Rathore 2020 p.8 Sec. 4.5.2: Sector+Category on 6 recycling concepts x 37 BCP colours, r pooled (authors' Exp3 notebook output 0.678)
- Hu 2023 p.6 Table 1 (row 'Our method'): mean over the concepts of each data set
- Ozbal 2011 p.7 Table 2(a) (printed p.48), strict mode, 169 items with a unique modal colour
- Wang & Park 2026 S1 Table, NRC row: median per-colour one-vs-rest AUC over 10 base colours, 100 random words
- Wang & Park 2026 S1 Table, NRC row: top-3 chromatic accuracy (chance 0.429)
- Wang & Park 2026 S1 Table, Rathore row: mean per-concept cosine, 18 concepts
- Wang & Park 2026 S1 Table, Rathore row: chromatic block cosine
- Wang & Park 2026 S1 Table, Rathore row: achromatic block cosine
- Wang & Park 2026 S1 Table, Rathore row: Pearson r (mean of per-concept r)
- Zhang 2022 Table 2 (VG rows), Sec. 3.5: mean Spearman rho x100 over subjects, Acc@1 of the Single group
- Paik 2021 Table 6 (GPT-2 rows; Single and Any from GPT-2 XL, Multi from GPT-2 L, Table 9): zero-shot, per object the template with the highest tau

Differences that are expected by design (not faults): shared screenshots instead of each paper's own images; Rathore weights are the authors' fixed all-12-fruit weights (the paper's .81 is leave-one-fruit-out); LLMs are open-weight models, not GPT-4; Ozbal's 125 → 11 step uses the shared table.
