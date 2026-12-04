"""British → American spelling, used only for a word that is not in the dictionary (the dictionary's words come from
American-English norms). A converted form is accepted only if it is a dictionary word, and only if the rules give one
such form."""
import re

_RULES = [(r"isation(s?)$", r"ization\1"), (r"ise(s|d|r|rs)?$", r"ize\1"), (r"ising$", "izing"), (r"yse(s|d|r)?$", r"yze\1"), (r"ysing$", "yzing"),
          (r"our(s|ed|ing|ful|fully|less|able|ite|ites|ist|ists|ism)?$", r"or\1"), (r"tre(s)?$", r"ter\1"), (r"bre(s)?$", r"ber\1"),
          (r"ogue(s)?$", r"og\1"), (r"ence(s)?$", r"ense\1"), (r"ll(ed|ing|er|ers|ery)$", r"l\1"), (r"ae", "e"), (r"oe", "e"),
          (r"grey", "gray"), (r"mme(s)?$", r"m\1"), (r"mould", "mold"), (r"plough", "plow"), (r"sulph", "sulf"),
          (r"tyre", "tire"), (r"kerb", "curb"), (r"cheque", "check"), (r"aluminium", "aluminum"), (r"sceptic", "skeptic"), (r"pyjama", "pajama")]

def american(word, dictionary):
    """the one dictionary word the rules lead to, or None."""
    found = set()
    for pat, rep in _RULES:
        cand = re.sub(pat, rep, word)
        if cand != word and cand in dictionary: found.add(cand)
    return found.pop() if len(found) == 1 else None

def rules_for_page():
    """The same rules for the screen's own lookup: [pattern, replacement] with JavaScript's $1 for a group."""
    return [[pat, re.sub(r"\\(\d)", r"$\1", rep)] for pat, rep in _RULES]
