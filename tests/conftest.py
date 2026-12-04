import os, sys
from pathlib import Path
import pytest
MOD = Path(__file__).resolve().parents[1]
W = Path(os.environ["WORDCOLOR_PROJECT"]).expanduser() if os.environ.get("WORDCOLOR_PROJECT") else MOD.parent   # the folder with the merged values and the scoring inputs
sys.path.insert(0, str(MOD))

@pytest.fixture(scope="session")
def work():
    """Tests that compare the module with the pipeline's own outputs run only where those outputs are (set WORDCOLOR_PROJECT)."""
    if not (W / "merged_main").is_dir(): pytest.skip("the pipeline outputs are not on this computer")
    return W

@pytest.fixture(scope="session")
def human_folder(tmp_path_factory):
    """the official files held in the project, linked into a temporary human-data folder (nothing is copied or shown)."""
    h = tmp_path_factory.mktemp("human"); osf = W / "pilot/ext/keha/osf_full/twqys-osfstorage-archive"; g = W / "ext/gptcca/gpt-cca-main/data"
    src = {"coda": [MOD / "data/human/coda" / f for f in ("default_train.jsonl", "default_validation.jsonl", "default_test.jsonl", "annotations.jsonl")],
           "keha": [osf / "Supplementary/Full_Item-Level_Data.xlsx"],
           "gptcca": [g / f for f in ("UW71coordinates_long.csv", "uw71_all_concept_ratings.csv", "uw71_set1_redo_raw.csv", "uw71_set2_raw.csv", "uw71_set3_raw.csv")],
           "jonauskaite": [W / "ext/jonauskaite2020/raw/888_ColourEmotion_30countries_Data_Wide_v1.0.csv"],
           "sutton": [(W.parent / "references/pdf/sutton2016_color_emotion_words_BRM.pdf", "sutton2016.pdf")],
           "nrc": [W / "ext/nrc/NRC-color-lexicon-senselevel-v0.92.txt"], "swow": [W / "ext/swow/SWOW-EN18/SWOW-EN.R100.20180827.csv"]}
    for k, fs in src.items():
        (h / k).mkdir()
        for f in fs:
            f, name = f if isinstance(f, tuple) else (f, f.name)
            if f.exists(): os.symlink(f, h / k / name)
    os.environ["WORDCOLOR_HUMAN"] = str(h)
    import wordcolor.human as H; H.load.cache_clear()
    return h
