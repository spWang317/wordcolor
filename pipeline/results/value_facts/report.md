# Value facts (value_facts.py a5229723dae0e4ae, merge.py e5fcce80a27adf49)

released main tables equal merge() on the per-method files; unit parts add up to the group values.

Environment: python 3.14.6, numpy 2.4.4, pandas 3.0.3

Input hashes: in report_numbers.json (meta.input_hashes).

## assoc

Words: 36684 (with a distribution: 36684)

### 1. Sum of r~ per unit (largest over all words; words with a sum > 10)

| unit | largest sum | words > 10 |
|---|---|---|
| img__color2vec | 3.08 | 0 |
| img__compsyn | 5.50 | 0 |
| img__hu2022 | 4.56 | 0 |
| img__lin2013 | 3.18 | 0 |
| img__lindner | 2.00 | 0 |
| img__ozbal | 3.78 | 0 |
| img__rathore | 5.05 | 0 |
| img__screenshot | 3.85 | 0 |
| img__text2colors | 2.10 | 0 |
| llm__mukherjee__llama | 2.11 | 0 |
| llm__mukherjee__olmo | 57.07 | 175 |
| llm__mukherjee__qwen | 9.67 | 0 |
| llm__zhang__llama | 4.98 | 0 |
| llm__zhang__olmo | 4.00 | 0 |
| llm__zhang__qwen | 3.80 | 0 |
| txt__havasi | 1.66 | 0 |
| txt__mohammad | 6.24 | 0 |
| txt__ozbal_lsa | 6.68 | 0 |
| txt__setlur | 1.20 | 0 |
| txt__word2color | 3.20 | 0 |

Largest: llm__mukherjee__olmo 57.07; largest among the other units 9.67; words > 10 in the other units 0.

### 2. Group Z

- img: largest 7.30, 99th percentile 3.16
- txt: largest 6.81, 99th percentile 3.24
- llm: largest 24.08, 99th percentile 3.44

### 3. One unit's share of the dictionary value

- Top 20 words by S: 12 with one unit's share >= 0.4 (by unit: llm__mukherjee__olmo 12)
- Top 100 words by S: 29 with one unit's share >= 0.4 (by unit: llm__mukherjee__olmo 29)
- All words: 126 with one unit's share >= 0.5 (by unit: llm__mukherjee__olmo 57, txt__ozbal_lsa 68, txt__word2color 1)

### 4. Group shares

- img: mean 0.394, median 0.392
- txt: mean 0.273, median 0.263
- llm: mean 0.333, median 0.321
- Largest group share per word: median 0.443; > 0.67 in 0.3% of words; > 0.8 in 0.0%

### 5. Gap between the first and second colour

- gap < 0.02: 6314 words (17.2%)
- gap < 0.01: 3278 words (8.9%)

First colour differs from the main table in at least one of 20 seed tables, by gap:

| gap | words | changed | proportion |
|---|---|---|---|
| [0.0, 0.01) | 3278 | 2370 | 72.3% |
| [0.01, 0.02) | 3036 | 610 | 20.1% |
| [0.02, 0.05) | 7475 | 60 | 0.8% |
| [0.05, inf) | 22895 | 0 | 0.0% |
| all | | 3040 | 8.3% |

## ref

Words: 5235 (with a distribution: 5235)

### 1. Sum of r~ per unit (largest over all words; words with a sum > 10)

| unit | largest sum | words > 10 |
|---|---|---|
| img__gencolor | 2.76 | 0 |
| llm__paik__llama | 2.75 | 0 |
| llm__paik__olmo | 2.72 | 0 |
| llm__paik__qwen | 2.72 | 0 |
| txt__grefenstette | 2.10 | 0 |
| txt__ozbal_mi | 1.76 | 0 |
| txt__quasimodo | 1.57 | 0 |
| txt__vicomte | 1.80 | 0 |

Largest: img__gencolor 2.76; largest among the other units 2.75; words > 10 in the other units 0.

### 2. Group Z

- img: largest 4.41, 99th percentile 3.23
- txt: largest 2.26, 99th percentile 2.02
- llm: largest 4.19, 99th percentile 3.18

### 3. One unit's share of the dictionary value

- Top 20 words by S: 9 with one unit's share >= 0.4 (by unit: img__gencolor 9)
- Top 100 words by S: 37 with one unit's share >= 0.4 (by unit: img__gencolor 37)
- All words: 581 with one unit's share >= 0.5 (by unit: img__gencolor 581)

### 4. Group shares

- img: mean 0.356, median 0.345
- txt: mean 0.286, median 0.307
- llm: mean 0.358, median 0.347
- Largest group share per word: median 0.429; > 0.67 in 1.9% of words; > 0.8 in 0.1%

### 5. Gap between the first and second colour

- gap < 0.02: 355 words (6.8%)
- gap < 0.01: 167 words (3.2%)

First colour differs from the main table in at least one of 20 seed tables, by gap:

| gap | words | changed | proportion |
|---|---|---|---|
| [0.0, 0.01) | 167 | 132 | 79.0% |
| [0.01, 0.02) | 188 | 80 | 42.6% |
| [0.02, 0.05) | 502 | 38 | 7.6% |
| [0.05, inf) | 4378 | 1 | 0.0% |
| all | | 251 | 4.8% |
