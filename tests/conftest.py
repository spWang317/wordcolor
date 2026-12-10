import os, sys
from pathlib import Path
import pytest
MOD = Path(__file__).resolve().parents[1]
W = Path(os.environ["WORDCOLOR_PROJECT"]).expanduser() if os.environ.get("WORDCOLOR_PROJECT") else MOD.parent   # the folder with the merged values and the scoring inputs
sys.path.insert(0, str(MOD))

# tests that need no dictionary files (a fresh clone of the repository has none): the others are skipped there
NO_DATA = {"test_extra.py::" + t for t in ("test_image_step_reads_the_tables_the_pipeline_writes", "test_image_step_reports_a_page_that_was_not_captured",
                                          "test_lindner_reference_gives_the_pipelines_z", "test_model_removal_and_reasons")} | \
          {"test_human.py::test_missing_set_says_where_to_get_it",
           "test_server.py::test_page_defines_every_function_it_calls", "test_server.py::test_page_script_parses"} | \
          {"test_setup.py::" + t for t in ("test_wrong_file_is_refused", "test_eta_while_running", "test_norm_from_zip", "test_open_folder_only_known_keys",
                                         "test_downloaded_file_is_recognised_under_any_name", "test_a_file_with_other_content_is_never_taken",
                                         "test_two_starts_do_not_both_run", "test_file_is_taken_out_of_an_archive", "test_havasi_parts_unpack_where_the_method_reads_them")}

def pytest_collection_modifyitems(config, items):
    from wordcolor import data as D
    if (D.data_dir() / "meta.json").is_file(): return
    skip = pytest.mark.skip(reason="the dictionary files are not here: put the files of the archive's cwcd_dictionary.tar in ./data, or set WORDCOLOR_DATA")
    for it in items:
        if f"{it.path.name}::{it.originalname}" not in NO_DATA: it.add_marker(skip)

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
           "nrc": [W / "ext/nrc/NRC-color-lexicon-senselevel-v0.92.txt"], "swow": [W / "ext/swow/SWOW-EN18/SWOW-EN.R100.20180827.csv"],
           "usf": sorted((W / "ext/usf_norms").glob("Cue_Target_Pairs.*")), "memcol": [W / "ext/memory_colors_norlund2021/memory_colors.jsonl"],
           "mcrae": [W / "ext/mcrae2005/x/McRae-BRM-InPress/CONCS_FEATS_concstats_brm.txt"], "buchanan": [W / "ext/buchanan2019/final_words_2017.xlsx"],
           "binder": [W / "ext/binder2016/r/WordSet1_Ratings.xlsx"]}
    for k, fs in src.items():
        (h / k).mkdir()
        for f in fs:
            f, name = f if isinstance(f, tuple) else (f, f.name)
            if f.exists(): os.symlink(f, h / k / name)
    os.environ["WORDCOLOR_HUMAN"] = str(h)
    import wordcolor.human as H; H.load.cache_clear()
    return h
