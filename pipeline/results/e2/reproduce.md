# E2 reproduction check (reproduce.py c04bc06d899ef051; final scoring run)

Paper value next to our re-run, same data and same metric as the paper. No result selects or drops a method.

| paper | method (re-run) | data | metric | paper value | our value | concepts / words linked (of) | n scored |
|---|---|---|---|---|---|---|---|
| Mukherjee 2026 | variant 1.1, ours: qwen | gpt-cca UW-71 (70 concepts x 71 patches) | mean per-concept Pearson r | 0.71 (GPT-4 no anchoring) | 0.239 | 68/70 | 68 |
| Mukherjee 2026 | variant 1.1, ours: qwen | gpt-cca UW-71 (70 concepts x 71 patches) | mean per-concept Pearson r | 0.39 (Qwen-3 4B text-only) | 0.239 | 68/70 | 68 |
| Mukherjee 2026 | variant 1.1, ours: olmo | gpt-cca UW-71 (70 concepts x 71 patches) | mean per-concept Pearson r | 0.71 (GPT-4 no anchoring) | -0.048 | 68/70 | 68 |
| Mukherjee 2026 | variant 1.1, ours: olmo | gpt-cca UW-71 (70 concepts x 71 patches) | mean per-concept Pearson r | 0.39 (Qwen-3 4B text-only) | -0.048 | 68/70 | 68 |
| Mukherjee 2026 | variant 1.1, ours: llama | gpt-cca UW-71 (70 concepts x 71 patches) | mean per-concept Pearson r | 0.71 (GPT-4 no anchoring) | 0.332 | 68/70 | 31 |
| Mukherjee 2026 | variant 1.1, ours: llama | gpt-cca UW-71 (70 concepts x 71 patches) | mean per-concept Pearson r | 0.39 (Qwen-3 4B text-only) | 0.332 | 68/70 | 31 |
| Rathore 2020 | Sector+Category, fixed weights | UW-58, 12 fruits x 58 colours | pooled Pearson r (Table 2) | 0.81 | 0.762 | 12/12 | 12 |
| Rathore 2020 | Sector+Category, fixed weights | UW-58, 12 fruits | mean of per-fruit r (Fig. S.5) | 0.81 | 0.759 | 12/12 | 12 |
| Rathore 2020 | Sector+Category, fixed weights | BCP-37 recycling, 6 concepts x 37 colours | pooled Pearson r (Exp. 3) | 0.68 | not computed (our features cover UW-58 only) | – | 0 |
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

Paper values from:
- Mukherjee 2026, Exp. 1 Sec. 2.3.1, Fig. 3: GPT-4 no anchoring (= variant 1.1), mean r over 70 concepts
- Mukherjee 2026, Exp. 2B Sec. 5.2, Fig. 8: Qwen-3 4B text-only, mean r
- Mukherjee 2026, Sec. 2.3.1: human split-half r (ceiling), mean over concepts
- Rathore 2020 p.6-7 Table 2: Sector+Category, Top 50, r over 12 fruits x 58 colours (leave-one-fruit-out weights)
- Rathore 2020 Fig. S.5 (p.16): r per fruit, Sector+Category
- Rathore 2020 p.8 Sec. 4.5.2: Sector+Category on 6 recycling concepts x 37 BCP colours, r pooled
- Hu 2023 p.6 Table 1 (row 'Our method'): mean over the concepts of each data set
- Ozbal 2011 p.7 Table 2(a) (printed p.48), strict mode, 169 items with a unique modal colour

Differences that are expected by design (not faults): shared screenshots instead of each paper's own images; Rathore weights are the authors' fixed all-12-fruit weights (the paper's .81 is leave-one-fruit-out); LLMs are open-weight models, not GPT-4; Ozbal's 125 → 11 step uses the shared table.
