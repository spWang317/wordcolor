# Cross-mode scoring (cross_mode.py a9b460c4cac27395, score.py 31ad96c36ddd9402, boot 2000, seed 20261210)

Words with a distribution in both published tables: 5235. Each data set: n_scored = words score.py scores with the set's own mode; n_both = of these, words with both values.

Inputs and own-mode scores checked against the score.py report (report_numbers.json sha256 aaa8c5feb7904a4f; B1 merged rows, D3): 18 data sets and the Stroop row

Environment: python 3.14.6, numpy 2.4.4, pandas 3.0.3, scipy 1.17.1, sklearn 1.9.0

Input hashes: in report_numbers.json (meta.input_hashes).

## Per data set: association value vs referent value on the words with both (d = referent − association, paired, word-level bootstrap; JSD lower = closer, top higher = closer)

| ref | mode | kind | n_scored | n_both | jsd_assoc | jsd_ref | d_jsd | d_jsd_lo | d_jsd_hi | top_assoc | top_ref | d_top | d_top_lo | d_top_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ccb | ref | dist | 156 | 156 | 0.145 | 0.243 | 0.097 | 0.079 | 0.114 | 0.506 | 0.500 | -0.006 | -0.077 | 0.064 |
| coda | ref | dist | 354 | 354 | 0.308 | 0.218 | -0.090 | -0.108 | -0.072 | 0.359 | 0.607 | 0.249 | 0.189 | 0.305 |
| goodhew | assoc | dist | 24 | 9 | 0.297 | 0.192 | -0.105 | -0.194 | -0.025 | 0.333 | 0.333 | 0.000 | -0.333 | 0.333 |
| gptcca | assoc | dist | 68 | 39 | 0.155 | 0.323 | 0.169 | 0.135 | 0.205 | 0.359 | 0.308 | -0.051 | -0.179 | 0.077 |
| jonauskaite | assoc | dist | 20 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| keha | assoc | dist | 138 | 111 | 0.287 | 0.149 | -0.139 | -0.166 | -0.111 | 0.685 | 0.775 | 0.090 | 0.009 | 0.180 |
| nadler | assoc | dist | 28 | 4 | 0.219 | 0.109 | -0.109 | -0.166 | -0.048 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| ozbal | assoc | dist | 198 | 137 | 0.262 | 0.249 | -0.013 | -0.036 | 0.010 | 0.431 | 0.569 | 0.139 | 0.051 | 0.226 |
| sutton | assoc | dist | 158 | 17 | 0.284 | 0.250 | -0.034 | -0.126 | 0.067 | 0.353 | 0.471 | 0.118 | -0.118 | 0.412 |
| featnorms_buchanan | ref | top | 120 | 120 | nan | nan | nan | nan | nan | 0.625 | 0.792 | 0.167 | 0.058 | 0.275 |
| featnorms_mcrae | ref | top | 186 | 186 | nan | nan | nan | nan | nan | 0.500 | 0.780 | 0.280 | 0.194 | 0.360 |
| featnorms_vinson | ref | top | 69 | 69 | nan | nan | nan | nan | nan | 0.464 | 0.754 | 0.290 | 0.159 | 0.406 |
| imagenetvc | ref | top | 78 | 78 | nan | nan | nan | nan | nan | 0.474 | 0.615 | 0.141 | 0.013 | 0.256 |
| memcol | ref | top | 66 | 66 | nan | nan | nan | nan | nan | 0.758 | 0.924 | 0.167 | 0.075 | 0.258 |
| nrc_A | assoc | top | 4608 | 1008 | nan | nan | nan | nan | nan | 0.352 | 0.423 | 0.070 | 0.033 | 0.108 |
| nrc_C | assoc | top | 5549 | 1049 | nan | nan | nan | nan | nan | 0.349 | 0.386 | 0.037 | 0.000 | 0.071 |
| swow | assoc | top | 6026 | 1965 | nan | nan | nan | nan | nan | 0.376 | 0.519 | 0.142 | 0.117 | 0.169 |
| usf | assoc | top | 568 | 333 | nan | nan | nan | nan | nan | 0.462 | 0.715 | 0.252 | 0.189 | 0.312 |

## Semantic Stroop on the Stroop words with both values: Spearman with the mean effect (last row: difference of the two correlations, same resamples)

| predictor | n | rho | lo | hi |
|---|---|---|---|---|
| association value | 107 | 0.186 | -0.001 | 0.372 |
| referent value | 107 | 0.302 | 0.122 | 0.467 |
| Keha strength rating (reference) | 107 | 0.260 | 0.088 | 0.413 |
| Keha top-colour share (reference) | 107 | 0.165 | -0.022 | 0.350 |
| referent − association (difference of the two correlations) | 107 | 0.116 | -0.037 | 0.271 |
