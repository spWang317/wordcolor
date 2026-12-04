"""v1 PLOS ONE 1D boundaries, copied verbatim from v1-plos-one/repo/color_utils.py (frozen for the LUT comparison in eval_lut.py).
v1 uses 10 colours (no brown)."""
CHROMA_THRESHOLD = 15.930582082686795
HUE_RANGES = {
    "red":    [(19.326959847036328, 45.67667984189723)],
    "orange": [(45.67667984189723, 80.90534979423869)],
    "yellow": [(80.90534979423869, 120.1811320754717)],
    "green":  [(120.1811320754717, 203.28)],
    "blue":   [(203.28, 293.86897590361446)],
    "purple": [(293.86897590361446, 331.2451923076923)],
    "pink":   [(331.2451923076923, 360.0), (0.0, 19.326959847036328)],
}
LIGHT_RANGES = {
    "black": (0.0, 41.65384615384615),
    "grey":  (41.65384615384615, 82.89746682750301),
    "white": (82.89746682750301, 100.0),
}


import numpy as np


def rgb_to_lch(pixels: np.ndarray) -> np.ndarray:
    """pixels: (N, 3) uint8 -> (N, 3) array of (L, C, H). Verbatim from v1 color_utils.py."""
    rgb = pixels.astype(float) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[:, 0], lin[:, 1], lin[:, 2]
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
    # normalize by D65 white point
    x /= 0.95047
    y /= 1.00000
    z /= 1.08883

    def f(t):
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    C = np.sqrt(a * a + bb * bb)
    H = np.degrees(np.arctan2(bb, a))
    H = np.where(H < 0, H + 360.0, H)
    return np.stack([L, C, H], axis=1)
