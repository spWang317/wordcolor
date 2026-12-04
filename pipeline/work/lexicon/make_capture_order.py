"""Capture order for the screenshot study: the dictionary list shuffled with seed 20261019 → capture_pkg/words.txt.
Any finished prefix is a random sample of the dictionary; the association baseline sample is the first 1,000 words."""
import random, hashlib
from pathlib import Path
import pandas as pd
HERE = Path(__file__).parent; OUT = HERE.parents[1] / "capture_pkg" / "words.txt"
words = pd.read_csv(HERE / "lexicon_words.csv").word.tolist(); random.Random(20261019).shuffle(words)
OUT.write_text("\n".join(words) + "\n"); print(len(words), hashlib.sha256(OUT.read_bytes()).hexdigest()[:16])
