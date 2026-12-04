# PAT (Palette-and-Text) — the authors' pickle files

Bahng et al. 2018, "Coloring with Words" (ECCV). Terms: the authors' README says only "For the use of PAT dataset for your research, please cite our paper." (no licence statement; checked 2026-12-03).
Not redistributed with this project.

The Google Drive file of the authors' `install_pre.sh` (id `1CtYnsTASXFZZ4RCJXZaxEWvybz_4AMa4`) no longer exists.
The five files of `data/hexcolor_vf/` are kept, byte for byte the same, in two public places:

- GitHub `martin2421/TRU-COMP`, commit `4bc6850745`, `COMP 3710 - Artificial Intelligence/PAT/data/hexcolor_vf/`
- Google Drive id `1UbucncHTHGCrMGtML5q5gi_Tae5zFaq4` (`hexcolor_vf.zip`, 668,092 bytes), linked from
  `sidvenkatayogi/chromio`, `experiments/preinstall.sh`

Retrieved 2026-11-12. sha256: `SHA256.txt` (also in `work/image/pat_check.py`).

Content check: `pat_check.py --csv-dir ../ext/text2colors/pat_cyberagent` compares the files with the copy of PAT in
`CyberAgentAILab/text2palette` (commit `45948e2f3baddb9bab61921b5d5fbc9b0a8b6809`,
`full_palette_generation/data/colors/palette_and_text_{train,val,test}.csv`): same test rows in the same order, same
training pairs (the copy's train + val).
