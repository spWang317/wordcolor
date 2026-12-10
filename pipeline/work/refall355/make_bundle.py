"""words_new.txt and countability.tsv of this folder: the referent words (work/llm/referent_words.txt, written by
llm/make_referent_words.py) that have no referent value yet (not in the main merge's refall_main.parquet), with their
rows of the countability table (work/runs_server/countability.tsv, text/countability.py). Prints counts only.
    python3 make_bundle.py"""
from pathlib import Path
import pandas as pd
H = Path(__file__).parent; W = H.parent
words = (W / "llm/referent_words.txt").read_text().split(); have = set(pd.read_parquet(W / "merged_main/refall_main.parquet", columns=["word"]).word)
new = sorted(set(words) - have); c = pd.read_csv(W / "runs_server/countability.tsv", sep="\t", keep_default_na=False).set_index("word")
(H / "words_new.txt").write_text("\n".join(new) + "\n"); c.loc[new].reset_index().to_csv(H / "countability.tsv", sep="\t", index=False)
print(f"referent words {len(words):,}, with a value {len(have):,}, new {len(new)}")
