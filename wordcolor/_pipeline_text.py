"""Runs the pipeline's own text methods for a given list of words (a separate process: the pipeline code is imported
unchanged, with its word list replaced by the words asked for). Prints JSON: {study: {"q": {word: [11 numbers] | null}} | {"error": text}}.

    python _pipeline_text.py <pipeline work folder> <n-gram tables folder> <mode> <study,study,...> <word> [<word> ...]"""
import json, sys
from pathlib import Path

def main():
    work, tables, mode, studies, words = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5:]
    sys.path.insert(0, str(work / "text")); sys.path.insert(0, str(work / "eval"))
    import numpy as np
    import studies as S
    S.words_for = lambda m: list(words)                    # the methods compute "the words of the mode": here, the words asked for
    out = {}
    for name in studies:
        try:
            ws, q, _ = getattr(S, name)(tables); q = np.asarray(q, float)
            out[name] = {"q": {w: (None if not np.isfinite(q[i]).all() else [float(x) for x in q[i]]) for i, w in enumerate(ws)}}
        except BaseException as e:                         # a missing material stops one method, not the others
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    sys.stdout.write("\n@@RESULT@@" + json.dumps(out))

if __name__ == "__main__": main()
