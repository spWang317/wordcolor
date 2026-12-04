"""Word–colour dictionary: 11-colour distributions of English words in two modes (association, referent).

    import wordcolor as wc
    wc.lookup("jealousy")                         # one word
    wc.lookup_many(["sky", "banana"], mode="ref") # a table
    wc.text_profile("The red sun sank into a grey sea.")
    wc.serve()                                    # the Word | Text screen in the browser
"""
from .core import COLOURS, GROUPS, Value, lookup, lookup_many, methods, table
from .text import text_profile
from .human import human_status, join_human, human_values
from .norms import join_norms
from .plot import plot
from .doctor import doctor
from .server import serve

__version__ = "0.1.0.dev0"
__all__ = ["COLOURS", "GROUPS", "Value", "lookup", "lookup_many", "methods", "table", "text_profile", "human_status",
           "join_human", "human_values", "join_norms", "plot", "doctor", "serve"]
