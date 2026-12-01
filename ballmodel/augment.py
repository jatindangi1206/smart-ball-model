"""Training-only augmentation against background leak. The server never imports this.

swap_background(): keep the ball, put a random new background around it.
With BG_MASK on, the model sees grey there anyway; swap trains it to ignore the edge band
(soft edge, shadow, a few px of grass) and is the main defence when BG_MASK is off (ablation).

Background sources, picked at random:
    "other"  the background of another crop (other ball, other place), flipped/rotated
    "solid"  one random colour
    "noise"  smooth random colour noise (grass/soil-like texture without real content)
"""
from __future__ import annotations

import cv2
import numpy as np

from . import config

KINDS = ("other", "solid", "noise")


def ball_alpha(size: int, margin: float = config.CROP_MARGIN, feather: float = config.MASK_FEATHER) -> np.ndarray:
    """size x size x 1 float: 1 on the ball (centred inscribed circle), 0 outside, soft edge."""
    r = size / (2 * (1 + 2 * margin))
    yy, xx = np.mgrid[:size, :size]
    d = np.sqrt((xx - size / 2 + 0.5) ** 2 + (yy - size / 2 + 0.5) ** 2)
    return np.clip((r - d) / max(feather, 1e-6) + 0.5, 0, 1)[..., None].astype(np.float32)


def _noise(size: int, rng: np.random.Generator) -> np.ndarray:
    small = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)


def random_background(size: int, rng: np.random.Generator, pool: list[np.ndarray] | None = None) -> np.ndarray:
    kinds = KINDS if pool else KINDS[1:]
    kind = kinds[rng.integers(len(kinds))]
    if kind == "solid":
        return np.broadcast_to(rng.integers(0, 256, 3, dtype=np.uint8), (size, size, 3)).copy()
    if kind == "noise":
        return _noise(size, rng)
    bg = pool[rng.integers(len(pool))]
    if bg.shape[0] != size:
        bg = cv2.resize(bg, (size, size), interpolation=cv2.INTER_AREA)
    bg = np.rot90(bg, int(rng.integers(4)))
    return np.ascontiguousarray(bg[:, ::-1] if rng.random() < 0.5 else bg)


def swap_background(crop: np.ndarray, rng: np.random.Generator,
                    pool: list[np.ndarray] | None = None) -> np.ndarray:
    """Stored crop (ball centred) -> same ball, new background. uint8 HxWx3."""
    s = crop.shape[0]
    a = ball_alpha(s)
    bg = random_background(s, rng, pool).astype(np.float32)
    return np.round(crop.astype(np.float32) * a + bg * (1 - a)).astype(np.uint8)
