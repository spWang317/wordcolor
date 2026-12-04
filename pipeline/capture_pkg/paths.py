"""Where the pictures go. Default: shots/ in this folder. To keep the pictures elsewhere (e.g. a USB disk), put the
folder path in shots_dir.txt (one line). The program and its .venv always stay on the Mac's own disk.
Pictures are spread over 256 subfolders (first two hex digits of the word's MD5) so that no folder holds more than a
few hundred files — FAT32 allows only about 65,000 entries per folder."""
import hashlib
from pathlib import Path
HERE = Path(__file__).parent
def shots_root():
    f = HERE / "shots_dir.txt"
    return Path(f.read_text().strip()).expanduser() if f.exists() and f.read_text().strip() else HERE / "shots"
def shard(word): return hashlib.md5(word.encode()).hexdigest()[:2]
def word_dir(root, word): return root / shard(word)
def json_path(root, word): return word_dir(root, word) / f"{word}.json"
def all_jsons(root): return sorted(root.glob("??/*.json"))
