"""Command line:  wordcolor            open the Word | Text screen
                  wordcolor doctor     what is installed, what is missing and how to get it
                  wordcolor lookup WORD [--mode ref] [--exclude llm,zhang] [--human]
                  wordcolor text FILE [--mode ref] [--human]
                  wordcolor setup      fetch and install everything the module can get by itself (--list to only show it)
                  wordcolor human      the human data sets: where to get each and where to put it"""
import argparse, json, sys

def main(argv=None):
    ap = argparse.ArgumentParser(prog="wordcolor", description="Word–colour dictionary: lookup, text profiles and the Word | Text screen.")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("serve", help="open the screen (default)"); s.add_argument("--port", type=int, default=8765); s.add_argument("--no-browser", action="store_true")
    sub.add_parser("doctor", help="check the installation"); sub.add_parser("human", help="human data sets and where they go")
    s = sub.add_parser("setup", help="fetch and install what is missing"); s.add_argument("--list", action="store_true"); s.add_argument("--full", nargs="?", const="all", help="fetch the files for computing words outside the dictionary: all, or small,conceptnet,nodebox,lindner,word2color,survey"); s.add_argument("--only", help="comma-separated keys as printed by --list order: packages,model,wordnet,keha,gptcca,norm_concreteness,norm_zipf,norm_sensorimotor")
    for name in ("lookup", "text"):
        p = sub.add_parser(name); p.add_argument("target"); p.add_argument("--mode", default="assoc"); p.add_argument("--exclude"); p.add_argument("--human", action="store_true")
    a = ap.parse_args(argv); import wordcolor as wc
    from wordcolor.human import HumanDataMissing
    from wordcolor.data import DataMissing
    try: _run(a, wc, sys)
    except (HumanDataMissing, DataMissing) as e: print(e); sys.exit(2)

def _run(a, wc, sys):
    ex = a.exclude.split(",") if getattr(a, "exclude", None) else None
    if a.cmd in (None, "serve"): wc.serve(port=getattr(a, "port", 8765), open_browser=not getattr(a, "no_browser", False))
    elif a.cmd == "doctor": sys.exit(0 if wc.doctor()["ok"] else 1)
    elif a.cmd == "setup":
        if a.full:
            from .full import main as full_main
            sys.exit(full_main(None if a.full == "all" else a.full.split(",")))
        from .setup import main as setup_main
        sys.exit(setup_main(list_only=a.list, keys=set(a.only.split(",")) if a.only else None))
    elif a.cmd == "human":
        for r in wc.human_status().itertuples(): print(f"[{r.state:^14}] {r.label}  ({'association' if r.mode == 'assoc' else 'referent'}; {r.kind})\n{'':17}from  {r.where}\n{'':17}terms {r.terms}\n{'':17}into  {r.put_in}   ({r.files})")
    elif a.cmd == "lookup":
        v = wc.lookup(a.target, a.mode, exclude=ex, prefer="human" if a.human else "computed")
        if not v: print(v.message or v.status); sys.exit(2)
        if v.spelling_changed: print(f"({v.query!r} is shown under its American spelling, {v.word!r})")
        print(f"{v.word} — {'association' if v.mode == 'assoc' else 'referent'} ({v.source})" + ("" if v.S is None else f"   S {v.S:.2f} (above {v.S_pct:.0f}% of words)") + ("" if v.U is None else f"   U {v.U:.2f}") + (f"   groups {v.n_groups}" if v.source == "computed" else ""))
        for c, x in sorted(v.dist.items(), key=lambda t: -t[1]): print(f"  {c:7}{x:6.3f}  {'█' * round(x * 40)}")
    elif a.cmd == "text":
        p = wc.text_profile(open(a.target, encoding="utf-8").read(), a.mode, exclude=ex, prefer="human" if a.human else "computed")
        print(f"{p.n_counted} of {p.n_content} content words counted" + ("" if p.coverage is None else f" ({p.coverage:.0%})") + f"; {len(p.out_of_dictionary)} outside the dictionary")
        if p.profile:
            for c, x in sorted(p.profile.items(), key=lambda t: -t[1]): print(f"  {c:7}{x:6.3f}  {'█' * round(x * 40)}")
            print(p.words.head(12)[["word", "count", "contribution", "top"]].to_string(index=False))

if __name__ == "__main__": main()
