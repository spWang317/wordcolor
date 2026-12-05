# Provenance

Every file under `work/` and `capture_pkg/` was copied from the folder the pipeline was run in. The table gives the sha256 of
the file that was run and of the file published here. All but a few are the same file, byte for byte — among them
`eval/score.py`, `eval/reproduce.py`, `lut/eval_lut.py` and `lut/v1_1d_constants.py`, whose own hashes are printed in the reports
under `results/` and in `work/lut/data/eval_mylonas_*.md`.

## Files that differ from the file that was run

| file | what changed | how it was checked |
|---|---|---|
| `work/nrc/nrc_counts.py` | the path of the NRC lexicon: from a folder on the author's disk to `work/ext/nrc/` | both versions run on the same lexicon file: identical `nrc_counts.md` |
| `work/nrc/nrc_senses.py` | the same path | identical `nrc_senses.md` |
| `work/ext/splits/split_sutton_nrc.py` | the same path; one phrase of the docstring | run in an empty copy of its folder: `sutton_split.csv` and `nrc_split.csv` have the sha256 recorded in `split_log.md` |
| `work/lexicon/check_inputs.py` | the same path | both versions run in the same folder tree: identical `check_inputs.md` |
| `work/norms/estimate/run_llms_add_server.sh` | a line that deleted a model from the shared Hugging Face cache after use is removed | `bash -n`; the line ran after the outputs were written |
| `work/norms/estimate/run_llms_add2_server.sh` | the same kind of line removed | `bash -n` |
| `work/norms/estimate/run_llms_physall_server.sh` | the same kind of line removed | `bash -n` |
| `work/ext/sutton2016/parse_sutton.py` | two phrases of the docstring | the code without docstrings is identical (syntax trees compared) |
| `work/ext/coda/split_coda.py` | one phrase of the docstring | syntax trees compared |
| `work/ext/roget1911/roget_coverage.py` | one phrase of the docstring | syntax trees compared |
| `work/design/spec/frozen.json` | description strings only: an e-mail address, a name and internal note numbers removed | every key is present and every hash, revision and number is unchanged (compared leaf by leaf) |
| `work/ext/text2colors/pat_original/SOURCE.md` | a reference to an internal note removed | — |

## Files written for the public version

| file | what it is | check |
|---|---|---|
| `work/merge/rebuild_dictionary.py` | the rebuild check of RUN.md section 3 | passes on the released files; fails when one released number is changed by 1e-6 |
| `work/pilot/make_keha_counts.py`, `work/pilot/keha_half.csv` | build the Keha counts file from the OSF file | output identical, byte for byte, to the file that was scored (sha256 `62ed33e6cdaa5f44750670307ddbdb9852b5c28685877ca3dc46289e4b3ecb18`) |
| `work/llm/restore_sense_choices.py` | puts the NRC clue column back into the deposited sense choices | restores both files byte for byte (sha256 `1c021d488005bbf3cb4e3abed6707bc64241de0359989615ff4791a6c7a79f20` test, `53486f415440c6cdd5bee386aac1cd0c8c9d44b762811356b0b277d0b07f12c9` fit); the items files they need: `cf293610607bc6bcbd963417b90f58870f4a7e41f708f82b7a6ee0c060a5fbd7` (test), `2f82e42a6a34a9029b15b38d2c3112044fc622521af16d1300c4044a514e1298` (fit) |
| `work/llm/pins.json` | the six model revisions that were run | equal to `llm_method_revisions` in `frozen.json` |

## All files

| file | sha256 of the file that was run | published |
|---|---|---|
| `work/merge/merge.py` | `e5fcce80a27adf494a22163abfe8adf30478ee185cf32e47d0a44e42cd0ec30a` | the same file |
| `work/merge/rebuild_dictionary.py` | `21623b5e71f7ea4b142cd0539e725a1b29d49ee566703e5738a9132f4acc0ed3` | the same file |
| `work/merge/test_merge.py` | `e016b5e5cf6274d0e958913ddd5df36bcb36343c43e1d040ebfc071e1d648e13` | the same file |
| `work/eval/assemble_d4.py` | `5f5832e7ca5887770df8acf9735772a4bebb1f32bfa6fff4794081c801999027` | the same file |
| `work/eval/assemble_score_inputs.py` | `ad5c382b0728eb28c12ff3be88f38d0917f5cd2d9dc4f319564120755fd8a9b7` | the same file |
| `work/eval/build_inputs.py` | `80a2ced3ada1c5324a0b6ed6842375ebb7488117fb6a82a48f5bce3af9ab89aa` | the same file |
| `work/eval/build_senses.py` | `3c8aee01e54aa12a5fde4870825feefe125625f1ac68ac5b792bc7813724416e` | the same file |
| `work/eval/fake_inputs.py` | `0a29b54f4b22a36c302607cbef12ba6f59a870277e40e3e8c793fc553d42e768` | the same file |
| `work/eval/integration_check.py` | `40daa35d1fb9d8121ac8d2d5ea647250dfa7915993fe10c4ed0f6eb1da721645` | the same file |
| `work/eval/reproduce.py` | `c04bc06d899ef051a5b13a9c4d086b4b4b9b5d7abbbf74059cfd3ca8e0dd9c6d` | the same file |
| `work/eval/rules.py` | `cfd4cf81db0227ccd486a7c479d36038709c4d59d70359a0138f2ed462c0aa29` | the same file |
| `work/eval/score.py` | `16739562ab3d289cd3812a0efa93594cd198efb8016547d7ea8ec103a2e851e9` | the same file |
| `work/eval/test_prescoring.py` | `172b4f90978f662e922adaaccf1d07640265a894599256a24b3fbd5623d1d9aa` | the same file |
| `work/eval/test_reproduce.py` | `ca8c19d94637260fad8ca933a2407e3eab23a0871c4008cb8ffae4b45c28fff5` | the same file |
| `work/eval/test_senses.py` | `2038610cd37fc7e51e3bac61ab0177606319cc3aa9cc459f107c0fbef55b38f9` | the same file |
| `work/lexicon/build_lexicon.py` | `b11b1b661d74abba42a76ace9cb39a9977ba41a204c516ef89edd87061604f49` | the same file |
| `work/lexicon/check_inputs.py` | `6c3c6c25aadf36bb7ca42455d87fcca1c28ed82047fd6795718ca43ea0c7d063` | `eff6d6be58676c7930eba8f09eceac8f9f026cda44304e16a0496113d003dd19` |
| `work/lexicon/make_capture_order.py` | `5b56b30ead71b88bfe6b5ba0c6c62ebc4560c503b8b8fe980260d74b84836d65` | the same file |
| `work/lexicon/lexicon_words.csv` | `2a9d5fad9197583ad8eea0156586cfc428e7938528c2463d1ca62894fa52fefe` | the same file |
| `work/lexicon/lexicon_log.md` | `be287c9f357a8686dc9b3b82f4bb1997a5bb68f7e7ab5828f4149fe2eea78372` | the same file |
| `work/modes/referent_gate_counts.py` | `dc8194f6e547b5b7fdb2e56271e3bb46236903761c3fa001af5066fe0cd7fc5c` | the same file |
| `work/nrc/nrc_counts.py` | `81270456938d1ef6cd62c7354a13ef21b412393680077d621e72176145acad85` | `1c283422d2e392c611b35382a3aa6e0c4bd416cfeeb36e662cef9078f2cc0518` |
| `work/nrc/nrc_senses.py` | `885d0996e5fcece88c6202e483efd0e92ff8d55f45c8d18ee2c8b67b0bef2980` | `93850dfe4b1598116a523ebbacf4e29a8d5d9628c8ad1b85ad59b13b9d94eebf` |
| `work/norms/estimate/build_labels.py` | `f850f29d649a49d08b5fae973c637f9bfdc565094a23fe38ac232ed5fed0a108` | the same file |
| `work/norms/estimate/labels_io.py` | `905ef8c5f9d274dbf244e571df4f05e819b49ae191411e7e3b804fa577ec6e90` | the same file |
| `work/norms/estimate/search_embed.py` | `ee84f2033013e6ef9bf3152809dd241f829c8a24c234d9a9d4805016aefce49c` | the same file |
| `work/norms/estimate/search_combine.py` | `905ff7e95389f5b805c89cdfa4424e14dadedcfdb38910a40307afeecd6485b8` | the same file |
| `work/norms/estimate/gate_alternatives.py` | `a1b09c270340e2e008eaf2ba792fad75973203d73b389b1900c3bb8ad3fe8050` | the same file |
| `work/norms/estimate/llm_norms.py` | `f77006638e131ff6edc999444f9ec0c9c3561e551b772510ebfecc78803fdc32` | the same file |
| `work/norms/estimate/llm_input_all/fewshot.json` | `b68ad52941e4ee6133a1b294804e641be479fe718a49169ab8d7df22f934394b` | the same file |
| `work/norms/estimate/run_llms_server.sh` | `dc8994c61c90dbae4056277644cdd6e4a2227deea5699410eed9d98eaf211cae` | the same file |
| `work/norms/estimate/run_llms_add_server.sh` | `69ec8994fa6faddd7b7f512514ac0827c9c0dbda82076f30ef460ec98f362680` | `9bbcfa6266481deae6288fe3fb19c11461f775c62c34e1a756546f2781f7a2d7` |
| `work/norms/estimate/run_llms_add2_server.sh` | `3ae65f444c7fd1a74cc489f1a48d1c73e123e2484840fc4aea0863f972b3a5cb` | `8b97757e481913e3fe55b78722c1829a11a809602a825ac22f3c4e9605fbf307` |
| `work/norms/estimate/run_llms_physall_server.sh` | `329de4af7cd1a276a515ef6b7428a4086aeebc134487ce9ee9169a89ea3d357c` | `65ed5034f59f4042bb7c2c31bd139c249a0b5c5bbc59c9cdbe450e576b5828d3` |
| `work/norms/estimate/gate_words.txt` | `57f216bfb4310065f46f4948e9f4879466d5786d061614fb9746dc09f8f92c72` | the same file |
| `work/norms/estimate/gate_alt_th33.txt` | `e58e9f2f05b3ecaf88b7a6caf2e275798ae21f499ffda7c2fe2129b0ddf4208c` | the same file |
| `work/norms/estimate/gate_alt_th40.txt` | `cba2be4ab6d9b7ce8205d85b6bc88435dd55573dd9e9c2d172b91008c59291b6` | the same file |
| `work/norms/estimate/gate_alt_nophys.txt` | `1ba0f57127a0e41ac34f2094c14da8b6064679b666bc7f698066e0a9207d9037` | the same file |
| `work/norms/estimate/gate_alt_estimates.txt` | `223b95da62d29badf7482fbdd8362164ce97aa568d146a89ae2e9cc049cd5b31` | the same file |
| `work/text/build_tables.py` | `be0fb8a87a83e190d66e79dab15c0d2ceee8b1016c78b184a2708fa35a5deb79` | the same file |
| `work/text/countability.py` | `d3fdba0280e7291cea2351928ba3a0b9dc08cc02efc8f48bf06ad2d3df090834` | the same file |
| `work/text/havasi.py` | `9e4c57cee0a8b549602572fbef86549e422f8c3025e795ea13daa9dc5b39a1d0` | the same file |
| `work/text/lsa_bnc.py` | `716b96fe28f1572ad4ce375b61547489973c99585370c67250fe0eb5c16bad5e` | the same file |
| `work/text/ngram_pass.py` | `3f59a4aa27e712c28fcfce22dcb36af3162122c11bd2ccdf0edb9e605b1d2578` | the same file |
| `work/text/roget.py` | `782dbf5fc92faee83caa4caf12e371ee74dd4b12a1c53c48d42817ccf8b38c4f` | the same file |
| `work/text/studies.py` | `dab18441f65d6432bfe5f46f33205c3a18ad070b522e0c73b609e3c9c290ec42` | the same file |
| `work/text/text_common.py` | `a1679c032744accc60cc563a3e77e7d87b247b0de623b4ac62283fe85a488d66` | the same file |
| `work/text/word2color.py` | `6f72bb84e082db485e02f7f0e9aec1c798b716a88f33173f8427e7a66bdb2723` | the same file |
| `work/text/test_havasi.py` | `c467e6a8bcea6ee9e215e9c394117e41a1f1f5d7271f0c159ab42024720e78c6` | the same file |
| `work/text/test_text.py` | `082bb1690a5f4ca70238175e59af806bada118ff410c55ec73533db101850095` | the same file |
| `work/text/test_word2color.py` | `c6be3cac8b41911e5ca98adfb47bb882118a86a9cc4b3a61d8a6a3108baaab1a` | the same file |
| `work/llm/common.py` | `4a9189aba53cfb0a117c8c0d1bac2ad0dde6f093036dfdbba4dc35e542106b11` | the same file |
| `work/llm/make_referent_words.py` | `6d648335f9dbf4617afa18548e36b32b1d23e922bff64746a1eeecac26094544` | the same file |
| `work/llm/mukherjee.py` | `50e30bb90cb24b52afda8977e6612a2df66eaf1fc2850a7bf89b9466f36779aa` | the same file |
| `work/llm/paik.py` | `73981fc283c2ba52a31f9956bef426d1b77a327a43e6f00c536384b741aebfb9` | the same file |
| `work/llm/sense_select.py` | `b5c21c7e61442eea971b6dfbe0888871cb79ec98358fd9f98ec3edf70734be10` | the same file |
| `work/llm/to_q.py` | `a6f74050339e641258a3c49d0eb5e65a7f3017a8cff50039c8429539af20f065` | the same file |
| `work/llm/zhang.py` | `6c17cbf8d160465f4b99d021cdb84ccf95a66ae97e1a3d7a129f3d98d107a787` | the same file |
| `work/llm/test_format.py` | `2af6af958b2af9ec4520d2c8352fc62293d8d7c9d000cf0bec6cfa73c3e8a1c4` | the same file |
| `work/llm/install_vllm_server.sh` | `31a0207b51fdb27cdfb2335d61aa5fda1e0f943381a0a83e876a4a21939e9523` | the same file |
| `work/llm/preflight_server.sh` | `b235ebdf3427ef58e8b1dbd138ff8cdc3aa3b8f64462a0758bc53ac8d36c5f7e` | the same file |
| `work/llm/run_family_server.sh` | `e52cd4527c0295fb4048120a1b83934c0204e77eae57ecc848255fcb335f7965` | the same file |
| `work/llm/referent_words.txt` | `9e389a899c7be7664de38eb0643c40ba03948f3952b2336002e724a08d2a8c64` | the same file |
| `work/lut/build_lut_ensemble.py` | `e8f2ddada2a0031ad08153380cd2d0c9c9e002c4f6775f63d2092dbc75eddaac` | the same file |
| `work/lut/build_lut_screenshot.py` | `6a891175385e52d738b5b62f82d78bf272d5d6c394806f02ca9dac1e9de2b25d` | the same file |
| `work/lut/build_lut_xkcd_all.py` | `97beb1f70fd6ddffd907f8f5424a3b5d7317a78e7306cae3e1020321341755d1` | the same file |
| `work/lut/eval_lut.py` | `e5021c13491bad6b51af83a9c933e25c16ca8c48281473d7a93396377f9139cf` | the same file |
| `work/lut/frozen.py` | `568e6bbc0e206124259b0ca3f02e497db969af6dc75fec1c2ef59f4a22989299` | the same file |
| `work/lut/prepare_lindsey.py` | `15a0ba970a40e92e1eb563ae3eb4b95abe61b9bf08666ef3fb622c5cad5a76bd` | the same file |
| `work/lut/prepare_xkcd.py` | `3e92cdd6362538e682eb54c13359eeed51f71534515d7522de61be47a02c68af` | the same file |
| `work/lut/v1_1d_constants.py` | `e98a7248f243f55fcd01608d5fd5a32412e0912bf0cddfd2f7f2b214ec3b643b` | the same file |
| `work/lut/data/lut_merged.npz` | `e6c90105bfdef2ad00ab303ffebee318952e73a6bfecb9181d1f98678f8e3f79` | the same file |
| `work/lut/data/lut_xkcd.npz` | `47ef2ccc29b551425f479a24fe1d4976a2d3392702ee07fc62afd42e12c3a01c` | the same file |
| `work/lut/data/lut_screenshot.npz` | `639e8514e5eb3fc0c1f1ac606fccc98b567bb92549f72d54dfe9d29b62dce2f0` | the same file |
| `work/lut/data/synonyms_A1.csv` | `626a2acc2f5f92796b38af19a753bb5d8dd143446b499774c840724f85769968` | the same file |
| `work/lut/data/screenshot_queries.csv` | `07da6c922305c9e4df5dd191a240dbb638f5b64361fdccc7fa0d681360409d47` | the same file |
| `work/lut/data/lut_xkcd_cv.csv` | `17553fb51795502bb7e3935de768afd09dfa0ea29e5cbfb8c79575a97862385d` | the same file |
| `work/lut/data/lut_xkcd_A2_selection.csv` | `62e5596e6a1b8c567c5480de2e85f2d9a4c9c895abc2e41e6bd2bcabda1784f0` | the same file |
| `work/lut/data/checkpoints_ensemble.md` | `091a774ab35f6131006a629c24d092c39c0818daf331c6860870d156bafadcdf` | the same file |
| `work/lut/data/checkpoints_screenshot.md` | `88e3536e76095fdab06ae5bfbf5f1189c0dd0847092ed14b653e14c0a23cbfd4` | the same file |
| `work/lut/data/checkpoints_xkcd.md` | `38238e8c1ccdb6631d215102446ee7fbe074c962c04c3381552bcf0ee11ff4fb` | the same file |
| `work/lut/data/prepare_log.md` | `71201c7beb6dbfe864f1eff5b97c4a7f3eefb30d439050ec60ff6b9d282cf9e9` | the same file |
| `work/lut/data/build_xkcd_all_log.md` | `22a1305ac7190f79aa67feab8d17b640809e6c3ebbfa0170e53a4825ad0720ad` | the same file |
| `work/lut/data/build_xkcd_all_cv_log.md` | `da2ef312b9f25fa136c590e32c3c129cfbb1cb7215016250d9ea9b78193ee7a2` | the same file |
| `work/lut/data/cv_h_extend.out` | `61bf4e3d719100379b645671806c0af42fd4c11e4fd0b3f747b8e08d6bc0e519` | the same file |
| `work/lut/data/eval_mylonas_a79e76f966cb965d.md` | `23373cf61c33d307f6afc973e0701afe63f90d3645a6af89d647e0ce06828f20` | the same file |
| `work/lut/data/eval_mylonas_a79e76f966cb965d.json` | `373806b88e5535b4169ce83b3a2f50b3466293c396411073cf54f70d95553500` | the same file |
| `work/image/clip_tiles.py` | `232967989a485f9049c0de5136cadfb600b29b193efef5cf3222b0dd93db1cad` | the same file |
| `work/image/compsyn_method.py` | `0a89aea15e0c69d00c08244b1a66d0a1592867f6dbbdf51caa21d0b240376f24` | the same file |
| `work/image/extract.py` | `511790beb94cd24baccdf61c6fdbefe255a596abfadeffc74cdcb0f5d08bac98` | the same file |
| `work/image/gencolor.py` | `a7e8304c761f8fa4d8f72ec29d6fa418ba254474e084de63f096364f67bd4451` | the same file |
| `work/image/hu2022.py` | `4fe7700e2b0f5796cb4ed9873688e097af8250351069a80a42ee438d85acb8d5` | the same file |
| `work/image/hu2022_repro.py` | `5c70e6f065dd04e1de3e465ff42398cc9558e824a86b5988ad82e8c7c3420f9e` | the same file |
| `work/image/imgcore.py` | `d1ca0a26d78d20f2504eb22fb64740de93257f554cfd283dcd64840c5cdc651c` | the same file |
| `work/image/lin2013.py` | `0fa46e9ad3539884b95478228212f446c855eaa6ec7bfc29be8c412d7fd52bd6` | the same file |
| `work/image/lindner.py` | `f0bc210d8b919010f3781923a811de45f2e9cf1a3a99ab756a3fe3cb7fa0e2f1` | the same file |
| `work/image/pat_check.py` | `7c7e53e9838e9ddd72095611ffe315afcafb3620f04ba83f7a9ddc49604dcfde` | the same file |
| `work/image/rathore.py` | `ce60037e4315a001506b66eda98540db1aa58995b857e38dd671144af7c256d2` | the same file |
| `work/image/sense_images.py` | `0618f966b0037da16b48b8ee35765cbf22f71335517d830017a220928454cd4e` | the same file |
| `work/image/text2colors_run.py` | `537f276de7142bce62c8e431f4c67e449454531123824325f99d23c1476cbbff` | the same file |
| `work/image/to_q.py` | `76c8fa7f490a4e40dc38920af46298203a035c6d530725958939139d08ee7c72` | the same file |
| `work/image/run_hu_repro.sh` | `d8082a4a1e79160501b9ad0918283a51a6668cc38267e7eababb29293bee1494` | the same file |
| `work/image/test_compsyn_lin.py` | `59776bffc4ffd89b55ea9fee220e1c27405e0a94dbd3dabd59ceb21ddb4ec1a4` | the same file |
| `work/image/test_hu2022.py` | `0eb5562018bc1daad3277316b413a66264bfa65d9e439b875599dc2b0b6490b2` | the same file |
| `work/image/test_image.py` | `f5d9e4a3bd48df0af7ab977f876222ebf7731630eb85031d34e6ae2fdf73cff0` | the same file |
| `work/image/test_sense_images.py` | `bea85640124b94892a64fe2079975c54c2c0315739b9ccb5a1cf006af9e1f3c8` | the same file |
| `work/image/test_text2colors.py` | `922b55954dddb121cf02da0bde2733cec760e7eaec9499bfde63d4b5f930f63a` | the same file |
| `work/pilot/lut_w2c.py` | `7b0da2449cf4711111d1d3be9031322f47f523c1ae29ff2e50e035968a9562e3` | the same file |
| `work/ext/sutton2016/parse_sutton.py` | `29f533ddad4302f5649799380e917f8e3db57a003f12707b4b435f258f7ba2f1` | `1981ed85c17f1212c1da78226d6c97aabc9bcbcd2cdd2ced27436a512ad4e2b4` |
| `work/ext/jonauskaite2020/parse_jonauskaite.py` | `181c5a6a0dccab56d38d9db92846e9d3a89b7df04194b6810faf514ee2f9af51` | the same file |
| `work/ext/coda/split_coda.py` | `e8796d0cac9c94f423e029c83075ba0350c39650383967421c11d24ddcbd2682` | `5de024724358e63ede57787869700586bdc3781f8329567607da852273cf0c4e` |
| `work/ext/coda/coda_split.csv` | `7118b26dd3723406645c4ad5d36bad9186381a46d48e5562c402bcb3549ef998` | the same file |
| `work/ext/splits/split_sutton_nrc.py` | `333dc3420ab6c3cc1e3ac92ca68504516ff0fe08690455686ae4e06d3746dba6` | `dc7cb2a007a309356aa9b8c2bdc5d0b9f19131b1f50434a21db15d0ca1276fc3` |
| `work/ext/splits/split_log.md` | `de0a01fc21ad4a76f5df36401868a8563d2c05ddd535f10bff15e2e38f456e22` | the same file |
| `work/ext/roget1911/roget_coverage.py` | `0a5cb13afaedc8ef4e9ded830606003dae3838cba8d9e60c31b532852862585b` | `cc1853a0e317da98b9ce626ec30f92420d0adfaf98899639f2da0349e959b63f` |
| `work/ext/text2colors/pat_original/SHA256.txt` | `550d79e1b690d58130791f02756567270e32e7f0630146b2758920ef36b8c82f` | the same file |
| `work/ext/text2colors/pat_original/SOURCE.md` | `b35f6a5fd4e4b92cb7351558691dd2d9041cf11bb460ca11c0ead530d63dd2b0` | `06a4766c2083fc882b9a8b3f0d7fce3ad7597e41824aebbbfcac1413c522afae` |
| `work/ext/text2colors/pat_cyberagent/SOURCE_COMMIT.txt` | `2d081239c2a4481462995e72b7ed2990156851a454699b75195d02d26803f11d` | the same file |
| `work/design/spec/frozen.json` | `e892fcef7b67e6994acba9458541e1ff7a9cf654ca41d5caf5fe93ae59dbf644` | `83906e792f59c03eda197dd55c06cb537cac41abce1ab8a33dccfa26573619a5` |
| `capture_pkg/capture.py` | `fde87b7df02e7673d33d830bb95934c75b6cd74deb206fd37ae40d377aee098c` | the same file |
| `capture_pkg/paths.py` | `d1d4a2e35793718e9ba166053441dc7fadb664fd50a6ddfeca2b97289a196fa7` | the same file |
| `capture_pkg/run.sh` | `62931484998168e8e521b49926bb57823af35d320d6f5668e7ab1647466b4412` | the same file |
| `capture_pkg/setup.sh` | `b33c261d10d4459c5b23a43c4801720603052f7e40b1155f33202b2a09434bdb` | the same file |
| `capture_pkg/autostart.sh` | `26abf1d0f2d1b59bb2642ef3ac97adae936a06d260661a644d858936e9fdd071` | the same file |
| `capture_pkg/verify.py` | `b34e6a307374849930760a43a3c171ba54c5f4fa2e110e5ca69f92b72dd4e3b7` | the same file |
| `capture_pkg/status.sh` | `33fd7e102e0545ca96780c110defbe641deda1f355d237ae43f806e11476475e` | the same file |
| `capture_pkg/words.txt` | `50da15ae3d1de8ceccaa117700c4f95cd59d5ac3b1dafbbd4df2eb212b30a7d6` | the same file |
| `capture_pkg/sense_queries_new.txt` | `25cddf9dc99607440bb4ac687d5627d303eff2521ab6427c78544254735894a0` | the same file |
| `work/pilot/make_keha_counts.py` | `7e756e26c3e84eea5a723066ec5e70980ce05af6ec7dcae4f5f3b8d8e2ebdd80` | the same file |
| `work/pilot/keha_half.csv` | `b86accf9e922d3bc776d5b83854f2a13cd21415ed6a092879706d9e9fde25c28` | the same file |
| `work/llm/restore_sense_choices.py` | `f848224909f4a7387c9567eed76f34d40468a50faa18a108d0c2dc82cad6728f` | the same file |
| `work/llm/pins.json` | `d7f1006b4e7091dad3b77ad22e5720383a41e06ca21e585b4db2b58a77718109` | the same file |
| `work/llm/sense_all_items.csv` | `ca7ede1180cec4b694d16caafaef4523054cc0166aa500c37d5d3d51e651b999` | the same file |
