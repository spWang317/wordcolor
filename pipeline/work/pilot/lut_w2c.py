"""Pilot-only temporary boundary table: van de Weijer et al. (2009) RGB->11 colour names (w2c.mat). Not the final LUT."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat

COLOURS = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]  # w2c column order
W2C = loadmat(Path(__file__).with_name("ext") / "w2c.mat")["w2c"]          # (32768, 11) probabilities

def rgb_to_dist(rgb):
    """rgb: (N,3) uint8 -> (N,11) probabilities (soft)."""
    rgb = np.asarray(rgb, dtype=np.int64)
    idx = rgb[:, 0] // 8 + 32 * (rgb[:, 1] // 8) + 1024 * (rgb[:, 2] // 8)
    return W2C[idx]

def pixels_to_share(rgb):
    """Pixel list -> 11-colour share (mean of soft assignments)."""
    p = rgb_to_dist(rgb)
    return p.mean(0) if len(p) else np.full(11, np.nan)

if __name__ == "__main__":
    test = {"red": (220, 20, 30), "green": (30, 160, 40), "blue": (30, 60, 200), "yellow": (240, 230, 30), "orange": (250, 140, 20),
            "brown": (120, 70, 30), "pink": (250, 160, 190), "purple": (120, 40, 150), "white": (250, 250, 250), "grey": (128, 128, 128), "black": (10, 10, 10)}
    for name, c in test.items():
        d = rgb_to_dist([c])[0]; print(f"{name:7s} -> {COLOURS[d.argmax()]:7s} {d.max():.2f}")
