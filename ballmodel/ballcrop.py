"""Photo -> model input. Training AND the model server import this file.

Train = serve: the Smart Ball app uploads the FULL frame (no crop), long side 1024 px,
JPEG 0.9 (ball-life/PhotoCheck.swift). So a rig photo is first turned into the same kind
of upload, and from there both paths run the same code:

    rig photo (12 MP) --to_app_upload()--> upload bytes --prepare()--> model input
    app upload (from Supabase)          --> upload bytes --prepare()--> model input

prepare():
    1. decode, apply EXIF rotation, convert the embedded colour profile (Display P3) to sRGB
    2. find the ball (circle detection near the guide circle; fallback = the guide circle)
    3. crop a square around the ball + margin (edges replicated if the square leaves the frame)
    4. resize to the model size (INTER_AREA)

Everything here is deterministic: same bytes in, same pixels out.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

from . import config

_SRGB = ImageCms.createProfile("sRGB")


@dataclass(frozen=True)
class Ball:
    cx: float       # centre and radius in pixels of the decoded upload
    cy: float
    r: float
    method: str     # "hough" or "guide"


# ------------------------------------------------------------------ decoding

def _open_upright(src) -> Image.Image:
    img = Image.open(src if not isinstance(src, (bytes, bytearray)) else io.BytesIO(src))
    img = ImageOps.exif_transpose(img)  # keeps img.info["icc_profile"]
    return img


def to_srgb(img: Image.Image) -> Image.Image:
    """Embedded profile -> sRGB. convert("RGB") alone does NOT do this."""
    icc = img.info.get("icc_profile")
    rgb = img.convert("RGB")
    if not icc:
        return rgb
    src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
    return ImageCms.profileToProfile(rgb, src, _SRGB, outputMode="RGB",
                                     renderingIntent=ImageCms.Intent.PERCEPTUAL)


def decode_upload(data: bytes) -> Image.Image:
    """What the server does with the uploaded JPEG: upright, sRGB."""
    return to_srgb(_open_upright(data))


# ------------------------------------------------------- simulate the app

def to_app_upload(path: str | Path,
                  long_side: int = config.APP_UPLOAD_LONG_SIDE,
                  quality: int = config.APP_JPEG_QUALITY) -> bytes:
    """Rig photo -> bytes shaped like a Smart Ball app upload.

    Same steps as PhotoCheck.prepare(): orientation applied, long side <= 1024,
    JPEG 0.9, colour profile kept. iOS and Pillow JPEG encoders differ slightly;
    the JPEG ablation (framework section 11) covers that gap.
    """
    img = _open_upright(path)
    icc = img.info.get("icc_profile")
    img = img.convert("RGB")
    scale = long_side / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    img.save(out, "JPEG", quality=quality, icc_profile=icc, subsampling="4:2:0")
    return out.getvalue()


# ----------------------------------------------------------- find the ball

def guide_ball(w: int, h: int) -> Ball:
    """The app's guide circle: centred, diameter = 39% of the frame width."""
    return Ball(w / 2, h / 2, config.GUIDE_FRACTION * w / 2, "guide")


def find_ball(img: Image.Image) -> Ball:
    """Strongest circle of plausible size near the centre, else the guide circle."""
    w, h = img.size
    scale = config.HOUGH_WORK_WIDTH / w
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (config.HOUGH_WORK_WIDTH, round(h * scale)), interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 5)
    ww = config.HOUGH_WORK_WIDTH
    circles = cv2.HoughCircles(
        small, cv2.HOUGH_GRADIENT, dp=1.2, minDist=ww,
        param1=100, param2=30,
        minRadius=round(config.BALL_RADIUS_MIN * ww), maxRadius=round(config.BALL_RADIUS_MAX * ww),
    )
    if circles is None:
        return guide_ball(w, h)
    for cx, cy, r in circles[0]:  # strongest first
        # Must sit roughly where the guide circle is: the user aims the ball there.
        if abs(cx - ww / 2) < 0.3 * ww and abs(cy - small.shape[0] / 2) < 0.3 * ww:
            return Ball(float(cx) / scale, float(cy) / scale, float(r) / scale, "hough")
    return guide_ball(w, h)


# ------------------------------------------------------------------- crop

def crop_ball(img: Image.Image, ball: Ball, size: int, margin: float = config.CROP_MARGIN) -> np.ndarray:
    """Square around the ball, side = diameter * (1 + 2*margin), resized to size x size. uint8 HxWx3."""
    a = np.asarray(img)
    half = ball.r * (1 + 2 * margin)
    x0, y0 = round(ball.cx - half), round(ball.cy - half)
    side = max(1, round(2 * half))
    pad = max(0, -x0, -y0, x0 + side - a.shape[1], y0 + side - a.shape[0])
    if pad:
        a = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0 = x0 + pad, y0 + pad
    sq = a[y0:y0 + side, x0:x0 + side]
    interp = cv2.INTER_AREA if side >= size else cv2.INTER_CUBIC
    return np.ascontiguousarray(cv2.resize(sq, (size, size), interpolation=interp))


def mask_background(crop: np.ndarray, margin: float = config.CROP_MARGIN, fill: int = 0) -> np.ndarray:
    """Optional (ablation): set pixels outside the ball circle to `fill`."""
    s = crop.shape[0]
    r = s / (2 * (1 + 2 * margin))
    yy, xx = np.mgrid[:s, :s]
    out = crop.copy()
    out[(xx - s / 2 + 0.5) ** 2 + (yy - s / 2 + 0.5) ** 2 > r * r] = fill
    return out


# ------------------------------------------------------------ entry points

def to_model_size(crop: np.ndarray, size: int) -> np.ndarray:
    """Stored crop (STORE_SIZE) -> model input. Training reads stored crops through this."""
    if crop.shape[0] == size:
        return crop
    return np.ascontiguousarray(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA))


def prepare(upload: bytes, size: int = config.MODEL_SIZE) -> tuple[np.ndarray, Ball]:
    """THE function. Upload bytes -> (size x size x 3 uint8 sRGB, ball found).

    Always crops at STORE_SIZE first, then resizes, so the server gives the same pixels
    as training does from the stored crops.
    """
    img = decode_upload(upload)
    ball = find_ball(img)
    return to_model_size(crop_ball(img, ball, config.STORE_SIZE), size), ball


def prepare_rig_photo(path: str | Path, size: int = config.MODEL_SIZE) -> tuple[np.ndarray, Ball]:
    """Training path for collector photos: simulate the app upload, then prepare()."""
    return prepare(to_app_upload(path), size)
