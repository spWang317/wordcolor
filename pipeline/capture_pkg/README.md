# Capturing the image search pages

The image group reads one captured Google Images result page per word. These scripts made the captures on a Mac with
Google Chrome: a visible browser window, English (US) results, a fixed page size, one word after another at a slow,
randomised pace.

```
./setup.sh        # once: a Python environment in this folder (needs Google Chrome and the internet)
./run.sh          # start or resume; words.txt in order, pictures into shots/ (or the folder named in shots_dir.txt)
./status.sh       # progress
python3 verify.py # check every finished word (image present, right size, readable record)
./autostart.sh    # optional: resume by itself after a restart (./autostart.sh off undoes it)
```
`words.txt` is the dictionary's words in capture order; the first words of that order are the baseline words of the
merging step, so the file is also an input of `work/merge/merge.py`. `sense_queries_new.txt` holds the queries of the
sense analysis (a word with a WordNet hypernym). `capture.py` documents the settings and the pacing.

**Terms.** The captures were made for non-commercial research. Google's terms of service apply to the result pages and
to automated access to them; read them before running a capture of your own. The captured images are not published;
what each method read from them is in the archive deposit.
