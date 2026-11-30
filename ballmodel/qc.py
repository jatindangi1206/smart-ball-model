"""Port of the Smart Ball app's on-device photo check (ball-life/PhotoCheck.swift, stats()).

Runs on the decoded upload (long side 1024), on a 192 px wide copy, judging only the
centre square that the guide circle covers. iOS uses CoreGraphics "medium" resampling;
here we use bilinear, so numbers are close, not bit-exact. The app's thresholds are
guesses (PRODUCTION.md); we log the numbers and flag, we do not drop.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from . import config


@dataclass(frozen=True)
class Stats:
    brightness: float
    glare: float
    sharpness: float

    def problem(self) -> str | None:
        """First failing check, same order and limits as the app. None = good."""
        if self.brightness < config.QC_MIN_BRIGHTNESS:
            return "too_dark"
        if self.brightness > config.QC_MAX_BRIGHTNESS:
            return "too_bright"
        if self.glare > config.QC_MAX_GLARE:
            return "glare"
        if self.sharpness < config.QC_MIN_SHARPNESS:
            return "blurry"
        return None


def stats(img: Image.Image, crop: float | None = config.GUIDE_FRACTION) -> Stats:
    w = config.QC_WIDTH
    h = max(1, round(img.height * w / img.width))
    a = np.asarray(img.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float64)

    if crop is not None:
        side = int(crop * min(w, h))
        x0, y0 = (w - side) // 2, (h - side) // 2
        a = a[y0:y0 + side, x0:x0 + side]

    luma = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) / 255
    brightness = float(luma.mean())
    glare = float((luma > config.QC_GLARE_LUMA).mean())

    if luma.shape[0] > 2 and luma.shape[1] > 2:
        c = luma[1:-1, 1:-1]
        lap = 4 * c - luma[1:-1, :-2] - luma[1:-1, 2:] - luma[:-2, 1:-1] - luma[2:, 1:-1]
        sharpness = float(lap.var())
    else:
        sharpness = 0.0
    return Stats(brightness, glare, sharpness)
