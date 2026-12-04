"""Check every finished word: image present and readable, 1920x937; json readable with the dark page background.
Prints counts and writes problems to verify_problems.txt (those words can be re-captured by deleting their .json)."""
import json, sys
from PIL import Image
from pathlib import Path
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE)); from paths import shots_root, all_jsons
S = shots_root(); bad = []
J = all_jsons(S)
for j in J:
    w = j.stem
    try:
        info = json.loads(j.read_text()); p = j.parent / info.get("image", f"{w}.png")
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            if im.size != (1920, 937): raise ValueError(f"size {im.size}")
            im.load()                                                          # decodes every pixel (catches a file zeroed by a power cut)
        if info.get("dark_bg") != "rgb(34, 36, 42)": raise ValueError(f"theme {info.get('dark_bg')}")
    except Exception as e:
        bad.append(f"{w}\t{e}")
(HERE / "verify_problems.txt").write_text("\n".join(bad) + ("\n" if bad else ""))
print(f"checked {len(J)} words, problems {len(bad)}" + (" (see verify_problems.txt)" if bad else ""))
