"""One figure for a lookup or a text profile: the 11 shares as bars in the colours themselves."""
from .core import COLOURS

HEX = {"black": "#1a1a1a", "blue": "#2f6fd0", "brown": "#8a5a2b", "grey": "#9a9a9a", "green": "#3a9a4a", "orange": "#f28c28",
       "pink": "#f48fb1", "purple": "#8e4bb8", "red": "#d8342c", "white": "#ffffff", "yellow": "#f4d13d"}

def plot(result, ax=None, title=None):
    """result: a Value (lookup), a TextProfile, or a {colour: share} dict. Returns the matplotlib Axes."""
    import matplotlib.pyplot as plt
    dist = getattr(result, "dist", None) or getattr(result, "profile", None) or (result if isinstance(result, dict) else None)
    if not dist: raise ValueError(getattr(result, "message", "") or "nothing to draw: there is no distribution")
    if ax is None: _, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar(COLOURS, [dist[c] for c in COLOURS], color=[HEX[c] for c in COLOURS], edgecolor="#555", linewidth=0.6)
    ax.set_ylabel("share"); ax.set_ylim(0, max(0.05, max(dist.values()) * 1.15)); ax.tick_params(axis="x", rotation=40)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if title is None and hasattr(result, "word"):
        title = f"{result.word} — {'association' if result.mode == 'assoc' else 'referent'}" + (f"   S {result.S:.2f}" if result.S is not None else "") + (f"   U {result.U:.2f}" if result.U is not None else "")
    if title: ax.set_title(title, loc="left", fontsize=11)
    ax.figure.tight_layout(); return ax
