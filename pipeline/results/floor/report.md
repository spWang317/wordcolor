# Word-independent baseline (floor_check.py b7cab3d844ddb594, boot 2000, seed 20261210)

The word-independent distribution of a mode is the mean of the published dictionary values over every word of that mode's table, renormalised to sum 1, given to every scored word. Top-colour data sets score its constant top colour with the dictionary's top-colour rule. JSD: lower = closer; top-colour match: higher = closer.

Dictionary scores checked against the score.py report: 18 data sets

Input hashes: alt_dist_jonauskaite_en_all_intensity.parquet 11001a256b54070d, alt_dist_jonauskaite_en_native_prob.parquet 45d723688c69d56b, alt_dist_jonauskaite_gb_prob.parquet 6c0a2b4ca0262da1, alt_dist_jonauskaite_in_prob.parquet 30afbac4d245ff4b, alt_dist_jonauskaite_ng_prob.parquet f23fed0aa01fd3ee, alt_dist_jonauskaite_nz_prob.parquet 0108557a964290d3, alt_dist_jonauskaite_ph_prob.parquet 15636645a92a6a51, alt_dist_jonauskaite_us_prob.parquet 47759765b41647bd, colour_words.txt 6345375c66c8f571, gates/gate_alt_estimates.txt 223b95da62d29bad, gates/gate_alt_nophys.txt 1ba0f57127a0e41a, gates/gate_alt_th33.txt e58e9f2f05b3ecaf, gates/gate_alt_th40.txt cba2be4ab6d9b7ce, gates/gate_words.txt 57f216bfb4310065, input_log.json 12d505261252e0a9, name_links.csv 5cda34e1b1074562, norms.parquet 292c064a55301ba3, ref_dist_ccb.parquet 84bb717992bd4982, ref_dist_coda.parquet 448321869e34e3f0, ref_dist_goodhew.parquet ec072a135dfe9d7d, ref_dist_gptcca.parquet c09cfd909b9126f1, ref_dist_jonauskaite.parquet fcc284044680805b, ref_dist_keha.parquet a44561cf113007a8, ref_dist_nadler.parquet bc73852825100fb1, ref_dist_ozbal.parquet 661a127316eff0cd, ref_dist_sutton.parquet 81b1445aa777c442, ref_mode_words.json a2501c9106420f61, ref_resp_coda.parquet 3579344d8f82ac5e, ref_resp_gptcca.parquet 467a92a45a3abcb1, ref_resp_jonauskaite.parquet 2b9ac4116e090711, ref_resp_keha.parquet 1bf1bb8c5aaa4aa0, ref_resp_nadler.parquet d7b5541220196b54, ref_resp_sutton.parquet d1877ebdb7e2f857, ref_strength_binder.parquet 20fd21d54a2ccfa0, ref_strength_featnorms_buchanan.parquet 4f709afe922f6c01, ref_strength_featnorms_mcrae.parquet 5173e5e7ef76a806, ref_strength_featnorms_vinson.parquet 0c3daf30dca09628, ref_strength_goodhew.parquet e87a259b429b8dfc, ref_strength_keha.parquet f6eb650e3c8110f0, ref_strength_nrc.parquet 2f2cb5d79bc6fbb4, ref_strength_swow.parquet aae04b8521147830, ref_strength_usf.parquet 209e37c1753f11da, ref_top_featnorms_buchanan.parquet 3d52f51afaccc3b5, ref_top_featnorms_mcrae.parquet fd99a2b222f5875c, ref_top_featnorms_vinson.parquet 0bd5f47db9aba929, ref_top_imagenetvc.parquet cd1bc7430d4a01cd, ref_top_memcol.parquet 51afb5d407d96efc, ref_top_nrc_A.parquet 211c0529510689de, ref_top_nrc_C.parquet 0103b83d79666b2b, ref_top_swow.parquet ebf6bdcb77a22d22, ref_top_usf.parquet 545124e8353a34f7, refall_main.parquet b17ef26010a825a1, senses.parquet 4937cefba5e5f903, senses_log.json aebf564bba03cbce, stroop.parquet 576d2e3dc9e64efc, values_colourZ_assoc.parquet fc3800b7cfbfd236, values_colourZ_ref.parquet c644ef1ee236ccbb, values_lut_w2c_assoc.parquet 50473362596f6f99, values_lut_w2c_ref.parquet c0e7aa7fc14c146b, values_lut_xkcd_assoc.parquet 0d67e6052ed767c6, values_lut_xkcd_ref.parquet 5c0b322193422e86, values_main_assoc.parquet 140f7bd020daec7f, values_main_ref.parquet ff65d4255444c26e, values_nobaseline_assoc.parquet b8abf7b08f078b35, values_nobaseline_ref.parquet 1292e6d16b58d9dd, values_seed10_assoc.parquet 894600fec0138f77, values_seed10_ref.parquet 277d6ccc25c5b92c, values_seed11_assoc.parquet abe40ae6c294e854, values_seed11_ref.parquet 722a2259ba4684b0, values_seed12_assoc.parquet 223a8cc3efe3c49a, values_seed12_ref.parquet 141e059741fb9fe1, values_seed13_assoc.parquet 8ee2d7a990132764, values_seed13_ref.parquet 1b376d99240b8b76, values_seed14_assoc.parquet f18172493b5d3a14, values_seed14_ref.parquet fa7ff9d9ca3ef425, values_seed15_assoc.parquet 427d1a90d2923dc3, values_seed15_ref.parquet 9fe1ddd6a4597555, values_seed16_assoc.parquet b88519dad93d244d, values_seed16_ref.parquet f2b54380f6e54714, values_seed17_assoc.parquet 1667f456c9c9ecff, values_seed17_ref.parquet 95e7045424726a35, values_seed18_assoc.parquet 3afe8659cfe74d68, values_seed18_ref.parquet 7d818fa62250fedf, values_seed19_assoc.parquet 4ac03083999fc961, values_seed19_ref.parquet 6e693142bb474d0a, values_seed1_assoc.parquet a62e9d76b97e1f6a, values_seed1_ref.parquet 345d10070b6c032d, values_seed20_assoc.parquet b9eaf50b8fc71b48, values_seed20_ref.parquet 21cee60a0ac5babb, values_seed2_assoc.parquet a15350ef344ac000, values_seed2_ref.parquet 158d433248f10f04, values_seed3_assoc.parquet 4031cf03acf9a7f9, values_seed3_ref.parquet 3e516b298793f1e8, values_seed4_assoc.parquet a0a32ff9e47e66ee, values_seed4_ref.parquet 3dfc2f614cc06c43, values_seed5_assoc.parquet 3e1a02f5a32f5ebb, values_seed5_ref.parquet 390ffc56630cdca6, values_seed6_assoc.parquet 4205f205fd32163e, values_seed6_ref.parquet 136a434742c56236, values_seed7_assoc.parquet 7f9435cd056a38db, values_seed7_ref.parquet 7987fe737af8127a, values_seed8_assoc.parquet 3be7103e29824325, values_seed8_ref.parquet 824952f2e599f861, values_seed9_assoc.parquet 0be390c0db610015, values_seed9_ref.parquet a7fbd53d25bf8678, values_studyweight_assoc.parquet 152de3203c412033, values_studyweight_ref.parquet e018e8c08c2b64ae

## Word-independent distribution per mode (mean of the published dictionary values, sum 1)

| mode | words_in_table | black | blue | brown | grey | green | orange | pink | purple | red | white | yellow |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| assoc | 36684 | 0.075 | 0.146 | 0.087 | 0.113 | 0.136 | 0.069 | 0.073 | 0.083 | 0.079 | 0.077 | 0.063 |
| ref | 5235 | 0.189 | 0.088 | 0.111 | 0.092 | 0.110 | 0.046 | 0.037 | 0.022 | 0.081 | 0.152 | 0.071 |

## Agreement: dictionary value vs word-independent distribution (d = word-independent − dictionary, paired, word-level bootstrap)

| ref | mode | n | jsd_dict | jsd_floor | d_jsd | d_jsd_lo | d_jsd_hi | top_dict | top_floor | d_top | d_top_lo | d_top_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ccb | ref | 156 | 0.243 | 0.226 | -0.017 | -0.045 | 0.010 | 0.500 | 0.000 | -0.500 | -0.577 | -0.417 |
| coda | ref | 354 | 0.218 | 0.339 | 0.121 | 0.098 | 0.145 | 0.607 | 0.153 | -0.455 | -0.514 | -0.395 |
| goodhew | assoc | 24 | 0.293 | 0.371 | 0.078 | 0.009 | 0.147 | 0.458 | 0.125 | -0.333 | -0.583 | -0.083 |
| gptcca | assoc | 68 | 0.163 | 0.050 | -0.113 | -0.130 | -0.097 | 0.294 | 0.132 | -0.162 | -0.279 | -0.044 |
| jonauskaite | assoc | 20 | 0.139 | 0.087 | -0.052 | -0.081 | -0.023 | 0.500 | 0.250 | -0.250 | -0.550 | 0.050 |
| keha | assoc | 138 | 0.287 | 0.600 | 0.313 | 0.284 | 0.342 | 0.681 | 0.058 | -0.623 | -0.703 | -0.543 |
| nadler | assoc | 28 | 0.163 | 0.264 | 0.100 | 0.022 | 0.180 | 0.500 | 0.214 | -0.286 | -0.536 | -0.071 |
| ozbal | assoc | 198 | 0.267 | 0.378 | 0.110 | 0.089 | 0.134 | 0.399 | 0.066 | -0.333 | -0.404 | -0.263 |
| sutton | assoc | 158 | 0.270 | 0.338 | 0.068 | 0.045 | 0.092 | 0.399 | 0.108 | -0.291 | -0.392 | -0.196 |
| featnorms_buchanan | ref | 120 | nan | nan | nan | nan | nan | 0.792 | 0.150 | -0.642 | -0.750 | -0.542 |
| featnorms_mcrae | ref | 186 | nan | nan | nan | nan | nan | 0.780 | 0.161 | -0.618 | -0.704 | -0.538 |
| featnorms_vinson | ref | 69 | nan | nan | nan | nan | nan | 0.754 | 0.116 | -0.638 | -0.754 | -0.507 |
| imagenetvc | ref | 78 | nan | nan | nan | nan | nan | 0.615 | 0.090 | -0.526 | -0.641 | -0.410 |
| memcol | ref | 66 | nan | nan | nan | nan | nan | 0.924 | 0.106 | -0.818 | -0.924 | -0.697 |
| nrc_A | assoc | 4608 | nan | nan | nan | nan | nan | 0.272 | 0.092 | -0.180 | -0.194 | -0.166 |
| nrc_C | assoc | 5549 | nan | nan | nan | nan | nan | 0.283 | 0.109 | -0.174 | -0.187 | -0.160 |
| swow | assoc | 6026 | nan | nan | nan | nan | nan | 0.337 | 0.119 | -0.218 | -0.232 | -0.205 |
| usf | assoc | 568 | nan | nan | nan | nan | nan | 0.428 | 0.076 | -0.352 | -0.396 | -0.310 |

## By concreteness and frequency tertiles (same bins as score.py B2)

| ref | mode | by | bin | n | jsd_dict | jsd_floor | d_jsd | d_jsd_lo | d_jsd_hi | top_dict | top_floor | d_top | d_top_lo | d_top_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ccb | ref | conc_bin | high | 156 | 0.243 | 0.226 | -0.017 | -0.043 | 0.008 | 0.500 | 0.000 | -0.500 | -0.577 | -0.417 |
| ccb | ref | zipf_bin | low | 1 | 0.174 | 0.323 | 0.149 | 0.149 | 0.149 | 1.000 | 0.000 | -1.000 | -1.000 | -1.000 |
| ccb | ref | zipf_bin | mid | 16 | 0.265 | 0.231 | -0.034 | -0.123 | 0.057 | 0.438 | 0.000 | -0.438 | -0.688 | -0.188 |
| ccb | ref | zipf_bin | high | 139 | 0.241 | 0.224 | -0.016 | -0.044 | 0.011 | 0.504 | 0.000 | -0.504 | -0.583 | -0.424 |
| coda | ref | conc_bin | high | 354 | 0.218 | 0.339 | 0.121 | 0.097 | 0.145 | 0.607 | 0.153 | -0.455 | -0.514 | -0.395 |
| coda | ref | zipf_bin | low | 5 | 0.246 | 0.432 | 0.186 | -0.017 | 0.391 | 0.600 | 0.200 | -0.400 | -1.000 | 0.400 |
| coda | ref | zipf_bin | mid | 36 | 0.244 | 0.331 | 0.086 | 0.021 | 0.149 | 0.611 | 0.194 | -0.417 | -0.611 | -0.222 |
| coda | ref | zipf_bin | high | 313 | 0.215 | 0.338 | 0.124 | 0.099 | 0.150 | 0.607 | 0.147 | -0.460 | -0.521 | -0.399 |
| goodhew | assoc | conc_bin | low | 5 | 0.421 | 0.376 | -0.046 | -0.154 | 0.062 | 0.200 | 0.400 | 0.200 | 0.000 | 0.600 |
| goodhew | assoc | conc_bin | mid | 9 | 0.216 | 0.315 | 0.100 | 0.018 | 0.195 | 0.667 | 0.111 | -0.556 | -0.889 | -0.111 |
| goodhew | assoc | conc_bin | high | 10 | 0.298 | 0.419 | 0.121 | 0.005 | 0.245 | 0.400 | 0.000 | -0.400 | -0.700 | -0.100 |
| goodhew | assoc | zipf_bin | high | 24 | 0.293 | 0.371 | 0.078 | 0.014 | 0.151 | 0.458 | 0.125 | -0.333 | -0.583 | -0.083 |
| gptcca | assoc | conc_bin | low | 10 | 0.192 | 0.042 | -0.150 | -0.186 | -0.116 | 0.200 | 0.000 | -0.200 | -0.500 | 0.000 |
| gptcca | assoc | conc_bin | mid | 9 | 0.189 | 0.042 | -0.147 | -0.187 | -0.110 | 0.222 | 0.111 | -0.111 | -0.444 | 0.333 |
| gptcca | assoc | conc_bin | high | 49 | 0.152 | 0.052 | -0.099 | -0.118 | -0.081 | 0.327 | 0.163 | -0.163 | -0.306 | -0.020 |
| gptcca | assoc | zipf_bin | mid | 2 | 0.225 | 0.045 | -0.180 | -0.214 | -0.145 | 0.500 | 0.000 | -0.500 | -1.000 | 0.000 |
| gptcca | assoc | zipf_bin | high | 66 | 0.161 | 0.050 | -0.111 | -0.128 | -0.095 | 0.288 | 0.136 | -0.152 | -0.273 | -0.045 |
| jonauskaite | assoc | conc_bin | low | 16 | 0.141 | 0.078 | -0.063 | -0.097 | -0.030 | 0.500 | 0.250 | -0.250 | -0.562 | 0.062 |
| jonauskaite | assoc | conc_bin | mid | 4 | 0.128 | 0.120 | -0.007 | -0.084 | 0.048 | 0.500 | 0.250 | -0.250 | -1.000 | 0.750 |
| jonauskaite | assoc | zipf_bin | mid | 1 | 0.113 | 0.039 | -0.074 | -0.074 | -0.074 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| jonauskaite | assoc | zipf_bin | high | 19 | 0.140 | 0.089 | -0.051 | -0.082 | -0.020 | 0.526 | 0.211 | -0.316 | -0.579 | 0.000 |
| keha | assoc | conc_bin | high | 138 | 0.287 | 0.600 | 0.313 | 0.283 | 0.341 | 0.681 | 0.058 | -0.623 | -0.696 | -0.543 |
| keha | assoc | zipf_bin | mid | 11 | 0.304 | 0.554 | 0.250 | 0.142 | 0.356 | 0.455 | 0.000 | -0.455 | -0.727 | -0.182 |
| keha | assoc | zipf_bin | high | 127 | 0.285 | 0.604 | 0.319 | 0.289 | 0.347 | 0.701 | 0.063 | -0.638 | -0.724 | -0.559 |
| nadler | assoc | conc_bin | low | 9 | 0.206 | 0.243 | 0.036 | -0.048 | 0.120 | 0.333 | 0.111 | -0.222 | -0.667 | 0.222 |
| nadler | assoc | conc_bin | mid | 10 | 0.135 | 0.190 | 0.055 | -0.037 | 0.165 | 0.700 | 0.300 | -0.400 | -0.700 | -0.100 |
| nadler | assoc | conc_bin | high | 9 | 0.151 | 0.367 | 0.216 | 0.030 | 0.397 | 0.444 | 0.222 | -0.222 | -0.778 | 0.333 |
| nadler | assoc | zipf_bin | mid | 3 | 0.150 | 0.055 | -0.095 | -0.105 | -0.083 | 0.333 | 0.000 | -0.333 | -1.000 | 0.000 |
| nadler | assoc | zipf_bin | high | 25 | 0.165 | 0.289 | 0.124 | 0.048 | 0.211 | 0.520 | 0.240 | -0.280 | -0.520 | -0.040 |
| ozbal | assoc | conc_bin | low | 4 | 0.337 | 0.325 | -0.012 | -0.113 | 0.061 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ozbal | assoc | conc_bin | mid | 8 | 0.336 | 0.356 | 0.019 | -0.043 | 0.083 | 0.125 | 0.000 | -0.125 | -0.375 | 0.000 |
| ozbal | assoc | conc_bin | high | 186 | 0.263 | 0.380 | 0.117 | 0.094 | 0.141 | 0.419 | 0.070 | -0.349 | -0.425 | -0.280 |
| ozbal | assoc | zipf_bin | low | 1 | 0.084 | 0.397 | 0.313 | 0.313 | 0.313 | 1.000 | 0.000 | -1.000 | -1.000 | -1.000 |
| ozbal | assoc | zipf_bin | mid | 9 | 0.166 | 0.365 | 0.200 | 0.114 | 0.281 | 0.444 | 0.111 | -0.333 | -0.667 | -0.111 |
| ozbal | assoc | zipf_bin | high | 188 | 0.273 | 0.378 | 0.105 | 0.082 | 0.129 | 0.394 | 0.064 | -0.330 | -0.404 | -0.255 |
| sutton | assoc | conc_bin | low | 45 | 0.264 | 0.265 | 0.001 | -0.032 | 0.035 | 0.267 | 0.178 | -0.089 | -0.289 | 0.089 |
| sutton | assoc | conc_bin | mid | 61 | 0.259 | 0.331 | 0.072 | 0.032 | 0.112 | 0.459 | 0.115 | -0.344 | -0.508 | -0.197 |
| sutton | assoc | conc_bin | high | 52 | 0.287 | 0.409 | 0.122 | 0.087 | 0.161 | 0.442 | 0.038 | -0.404 | -0.558 | -0.269 |
| sutton | assoc | zipf_bin | mid | 5 | 0.262 | 0.280 | 0.018 | -0.095 | 0.154 | 0.400 | 0.200 | -0.200 | -0.800 | 0.400 |
| sutton | assoc | zipf_bin | high | 153 | 0.270 | 0.340 | 0.070 | 0.047 | 0.094 | 0.399 | 0.105 | -0.294 | -0.386 | -0.190 |
| featnorms_buchanan | ref | conc_bin | high | 120 | nan | nan | nan | nan | nan | 0.792 | 0.150 | -0.642 | -0.734 | -0.542 |
| featnorms_buchanan | ref | zipf_bin | mid | 9 | nan | nan | nan | nan | nan | 0.778 | 0.111 | -0.667 | -1.000 | -0.111 |
| featnorms_buchanan | ref | zipf_bin | high | 111 | nan | nan | nan | nan | nan | 0.793 | 0.153 | -0.640 | -0.748 | -0.532 |
| featnorms_mcrae | ref | conc_bin | high | 186 | nan | nan | nan | nan | nan | 0.780 | 0.161 | -0.618 | -0.699 | -0.532 |
| featnorms_mcrae | ref | zipf_bin | low | 1 | nan | nan | nan | nan | nan | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| featnorms_mcrae | ref | zipf_bin | mid | 17 | nan | nan | nan | nan | nan | 0.824 | 0.118 | -0.706 | -0.882 | -0.471 |
| featnorms_mcrae | ref | zipf_bin | high | 168 | nan | nan | nan | nan | nan | 0.780 | 0.167 | -0.613 | -0.696 | -0.524 |
| featnorms_vinson | ref | conc_bin | high | 69 | nan | nan | nan | nan | nan | 0.754 | 0.116 | -0.638 | -0.754 | -0.507 |
| featnorms_vinson | ref | zipf_bin | mid | 2 | nan | nan | nan | nan | nan | 1.000 | 0.000 | -1.000 | -1.000 | -1.000 |
| featnorms_vinson | ref | zipf_bin | high | 67 | nan | nan | nan | nan | nan | 0.746 | 0.119 | -0.627 | -0.761 | -0.493 |
| imagenetvc | ref | conc_bin | high | 78 | nan | nan | nan | nan | nan | 0.615 | 0.090 | -0.526 | -0.641 | -0.410 |
| imagenetvc | ref | zipf_bin | low | 7 | nan | nan | nan | nan | nan | 0.857 | 0.143 | -0.714 | -1.000 | -0.429 |
| imagenetvc | ref | zipf_bin | mid | 16 | nan | nan | nan | nan | nan | 0.438 | 0.062 | -0.375 | -0.688 | -0.062 |
| imagenetvc | ref | zipf_bin | high | 55 | nan | nan | nan | nan | nan | 0.636 | 0.091 | -0.545 | -0.673 | -0.418 |
| memcol | ref | conc_bin | high | 66 | nan | nan | nan | nan | nan | 0.924 | 0.106 | -0.818 | -0.909 | -0.712 |
| memcol | ref | zipf_bin | mid | 5 | nan | nan | nan | nan | nan | 1.000 | 0.000 | -1.000 | -1.000 | -1.000 |
| memcol | ref | zipf_bin | high | 61 | nan | nan | nan | nan | nan | 0.918 | 0.115 | -0.803 | -0.918 | -0.672 |
| nrc_A | assoc | conc_bin | low | 1121 | nan | nan | nan | nan | nan | 0.194 | 0.087 | -0.108 | -0.134 | -0.084 |
| nrc_A | assoc | conc_bin | mid | 1400 | nan | nan | nan | nan | nan | 0.238 | 0.102 | -0.136 | -0.161 | -0.111 |
| nrc_A | assoc | conc_bin | high | 2087 | nan | nan | nan | nan | nan | 0.336 | 0.088 | -0.248 | -0.271 | -0.226 |
| nrc_A | assoc | zipf_bin | low | 231 | nan | nan | nan | nan | nan | 0.221 | 0.091 | -0.130 | -0.186 | -0.074 |
| nrc_A | assoc | zipf_bin | mid | 1521 | nan | nan | nan | nan | nan | 0.256 | 0.087 | -0.169 | -0.193 | -0.146 |
| nrc_A | assoc | zipf_bin | high | 2856 | nan | nan | nan | nan | nan | 0.284 | 0.095 | -0.190 | -0.207 | -0.172 |
| nrc_C | assoc | conc_bin | low | 1546 | nan | nan | nan | nan | nan | 0.222 | 0.113 | -0.109 | -0.132 | -0.084 |
| nrc_C | assoc | conc_bin | mid | 1848 | nan | nan | nan | nan | nan | 0.272 | 0.106 | -0.166 | -0.187 | -0.143 |
| nrc_C | assoc | conc_bin | high | 2155 | nan | nan | nan | nan | nan | 0.336 | 0.110 | -0.227 | -0.249 | -0.206 |
| nrc_C | assoc | zipf_bin | low | 150 | nan | nan | nan | nan | nan | 0.193 | 0.093 | -0.100 | -0.173 | -0.027 |
| nrc_C | assoc | zipf_bin | mid | 1519 | nan | nan | nan | nan | nan | 0.272 | 0.109 | -0.163 | -0.187 | -0.136 |
| nrc_C | assoc | zipf_bin | high | 3880 | nan | nan | nan | nan | nan | 0.291 | 0.110 | -0.181 | -0.197 | -0.165 |
| swow | assoc | conc_bin | low | 947 | nan | nan | nan | nan | nan | 0.289 | 0.147 | -0.143 | -0.175 | -0.110 |
| swow | assoc | conc_bin | mid | 1447 | nan | nan | nan | nan | nan | 0.321 | 0.111 | -0.210 | -0.236 | -0.183 |
| swow | assoc | conc_bin | high | 3632 | nan | nan | nan | nan | nan | 0.356 | 0.115 | -0.241 | -0.258 | -0.224 |
| swow | assoc | zipf_bin | low | 84 | nan | nan | nan | nan | nan | 0.321 | 0.107 | -0.214 | -0.333 | -0.095 |
| swow | assoc | zipf_bin | mid | 1102 | nan | nan | nan | nan | nan | 0.353 | 0.109 | -0.244 | -0.275 | -0.213 |
| swow | assoc | zipf_bin | high | 4840 | nan | nan | nan | nan | nan | 0.334 | 0.121 | -0.212 | -0.227 | -0.197 |
| usf | assoc | conc_bin | low | 25 | nan | nan | nan | nan | nan | 0.240 | 0.040 | -0.200 | -0.400 | 0.000 |
| usf | assoc | conc_bin | mid | 64 | nan | nan | nan | nan | nan | 0.391 | 0.141 | -0.250 | -0.375 | -0.125 |
| usf | assoc | conc_bin | high | 479 | nan | nan | nan | nan | nan | 0.443 | 0.069 | -0.374 | -0.426 | -0.326 |
| usf | assoc | zipf_bin | low | 2 | nan | nan | nan | nan | nan | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| usf | assoc | zipf_bin | mid | 39 | nan | nan | nan | nan | nan | 0.487 | 0.051 | -0.436 | -0.590 | -0.282 |
| usf | assoc | zipf_bin | high | 527 | nan | nan | nan | nan | nan | 0.425 | 0.078 | -0.347 | -0.395 | -0.302 |

## Mean entropy (bits) over the scored words; maximum for 11 colours = log2 11 = 3.459

| ref | mode | n | entropy_reference | entropy_dictionary |
|---|---|---|---|---|
| ccb | ref | 156 | 2.693 | 1.761 |
| coda | ref | 354 | 1.901 | 1.977 |
| goodhew | assoc | 24 | 2.028 | 2.637 |
| gptcca | assoc | 68 | 3.195 | 2.532 |
| jonauskaite | assoc | 20 | 3.112 | 2.812 |
| keha | assoc | 138 | 0.834 | 2.340 |
| nadler | assoc | 28 | 2.328 | 2.618 |
| ozbal | assoc | 198 | 2.107 | 2.630 |
| sutton | assoc | 158 | 2.060 | 2.842 |
| featnorms_buchanan | ref | 120 | nan | 1.570 |
| featnorms_mcrae | ref | 186 | nan | 1.777 |
| featnorms_vinson | ref | 69 | nan | 1.784 |
| imagenetvc | ref | 78 | nan | 1.916 |
| memcol | ref | 66 | nan | 1.314 |
| nrc_A | assoc | 4608 | nan | 2.852 |
| nrc_C | assoc | 5549 | nan | 2.873 |
| swow | assoc | 6026 | nan | 2.794 |
| usf | assoc | 568 | nan | 2.582 |
