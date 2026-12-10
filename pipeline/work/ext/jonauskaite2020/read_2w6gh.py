"""Jonauskaite et al. colour–emotion survey, OSF 2w6gh (the cumulative release of the survey of Jonauskaite et al.
2020): DATA.csv has one row per participant × colour term, with the 20 emotion ratings (0 = not chosen, 1–5 =
intensity). read_wide → one row per participant: user, lang, mothertongue, origincountry and <colour>_<emotion>."""
import pandas as pd
ID = ["user", "lang", "mothertongue", "origincountry"]
def read_wide(path):
    d = pd.read_csv(path, low_memory=False)
    emo = list(d.columns[d.columns.get_loc("colour") + 1:])
    assert not d.duplicated(["user", "colour"]).any() and (d.groupby("user")[ID[1:]].nunique(dropna=False) == 1).all().all()
    w = d.pivot(index="user", columns="colour", values=emo)
    w.columns = [f"{c}_{e}" for e, c in w.columns]
    return d.drop_duplicates("user")[ID].merge(w.reset_index(), on="user").reset_index(drop=True)
