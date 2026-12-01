"""Photo -> model input. Training AND the model server import this file.

Train = serve: the Smart Ball app uploads the FULL frame (no crop), long side 1024 px,
JPEG 0.9 (ball-life/PhotoCheck.swift). So a rig photo is first turned into the same kind
of upload, and from there both paths run the same code:

    rig photo (12 MP) --to_app_upload()--> upload bytes --prepare()--> model input
    app upload (from Supabase)          --> upload bytes --prepare()--> model input

prepare():
    1. decode, apply EXIF rotation, convert the embedded colour profile (Display P3) to sRGB
    2. find the ball: Hough circle near the guide circle, then a tight fit with GrabCut
       (a colour key that learns the ball and background palettes); fallback = guide circle
    3. crop a square around the ball + margin (edges replicated if the square leaves the frame)
    4. grey out everything outside the ball circle (anti background leak)
    5. resize to the model size (INTER_AREA)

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
    method: str     # "grabcut" (tight), "hough" (loose) or "guide" (not found)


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


def _work_copy(img: Image.Image) -> tuple[np.ndarray, float]:
    """RGB copy HOUGH_WORK_WIDTH wide, and its scale."""
    s = config.HOUGH_WORK_WIDTH / img.width
    a = cv2.resize(np.asarray(img), (config.HOUGH_WORK_WIDTH, round(img.height * s)), interpolation=cv2.INTER_AREA)
    return a, s


def find_ball(img: Image.Image) -> Ball:
    """Find the ball; fall back to the app's guide circle.

    1. Hough circles of plausible size (BALL_RADIUS_MIN..MAX of the width) near the centre.
    2. Pick the candidate whose inside differs most in colour (Lab) from a ring just outside it.
       Grass and soil make many faint ghost circles; the real ball stands out from its background.
    3. Refine the radius to the strongest edge across the circle.
    Checked by eye on ball 1 (48 field photos): centre right on all, radius up to ~20% large on a few.
    """
    w, h = img.size
    rgb, s = _work_copy(img)
    ww = config.HOUGH_WORK_WIDTH
    gray = cv2.medianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 5)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=ww / 16,
        param1=100, param2=config.HOUGH_PARAM2,
        minRadius=round(config.BALL_RADIUS_MIN * ww), maxRadius=round(config.BALL_RADIUS_MAX * ww),
    )
    if circles is None:
        return guide_ball(w, h)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    H, W = gray.shape
    yy, xx = np.mgrid[:H, :W]
    best = None
    for cx, cy, r in circles[0][:30]:
        if abs(cx - W / 2) > config.BALL_MAX_OFFSET * W or abs(cy - H / 2) > config.BALL_MAX_OFFSET * W:
            continue
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        inside = lab[d2 < (0.85 * r) ** 2]
        ring = lab[(d2 > (1.1 * r) ** 2) & (d2 < (1.35 * r) ** 2)]
        if len(inside) < 50 or len(ring) < 50:
            continue
        score = float(np.linalg.norm(inside.mean(0) - ring.mean(0)))
        if best is None or score > best[0]:
            best = (score, float(cx), float(cy), float(r))
    if best is None:
        return guide_ball(w, h)
    _, cx, cy, r = best
    r = _refine_radius(lab[..., 0], cx, cy, r)
    return Ball(cx / s, cy / s, r / s, "hough")


def _refine_radius(L: np.ndarray, cx: float, cy: float, r: float) -> float:
    """Radius (0.6r..1.15r) with the strongest median edge across the circle."""
    L = cv2.GaussianBlur(L, (5, 5), 0)
    gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1)
    th = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    best_v, best_r = -1.0, r
    for rr in np.arange(0.6 * r, 1.15 * r, 0.5):
        x = np.clip(np.round(cx + rr * ct).astype(int), 0, L.shape[1] - 1)
        y = np.clip(np.round(cy + rr * st).astype(int), 0, L.shape[0] - 1)
        v = float(np.median(np.abs(gx[y, x] * ct + gy[y, x] * st)))
        if v > best_v:
            best_v, best_r = v, float(rr)
    return best_r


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


def fit_ball_in_crop(crop: np.ndarray, margin: float = config.CROP_MARGIN) -> tuple[float, float, float, np.ndarray] | None:
    """Tight circle of the ball inside a crop: (cx, cy, r, region) in crop pixels, or None.

    GrabCut = a colour key that learns its own palette: one colour model (GMM) for the ball,
    one for the background, seeded by the Hough circle. Then a circle is fitted around the
    ball region, so a hand or shadow that cuts the region does not shrink the circle.
    Deterministic (fixed RNG seed). None = no believable ball region; keep the Hough circle.
    """
    s = crop.shape[0]
    r0 = s / (2 * (1 + 2 * margin))
    ws = config.MASK_WORK_SIZE
    k = ws / s
    small = cv2.resize(crop, (ws, ws), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[:ws, :ws]
    d = np.sqrt((xx - ws / 2 + 0.5) ** 2 + (yy - ws / 2 + 0.5) ** 2) / (r0 * k)
    seed = np.full((ws, ws), cv2.GC_PR_BGD, np.uint8)
    seed[d < 1.10] = cv2.GC_PR_FGD
    seed[d < 0.40] = cv2.GC_FGD
    seed[d > 1.18] = cv2.GC_BGD
    cv2.setRNGSeed(0)
    try:
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), seed, None,
                    np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    fg = np.isin(seed, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    n, lab, _, _ = cv2.connectedComponentsWithStats(fg)
    keep = lab[ws // 2, ws // 2]
    if n < 2 or keep == 0:
        return None
    blob = (lab == keep).astype(np.uint8)
    pts = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
    (cx, cy), r = cv2.minEnclosingCircle(cv2.convexHull(pts))
    ok = (config.MASK_R_MIN * r0 * k <= r <= config.MASK_R_MAX * r0 * k
          and np.hypot(cx - ws / 2, cy - ws / 2) <= config.MASK_MAX_SHIFT * r0 * k
          and blob.sum() >= config.MASK_MIN_FILL * np.pi * r * r)      # round enough
    if not ok:
        return None
    return cx / k, cy / k, r / k, cv2.resize(blob, (s, s), interpolation=cv2.INTER_NEAREST).astype(bool)


def refine_ball(img: Image.Image, ball: Ball) -> Ball:
    """Hough circle -> tight circle (GrabCut fit), in upload pixels. Unchanged if the fit fails."""
    if ball.method != "hough":
        return ball
    s = config.STORE_SIZE
    fit = fit_ball_in_crop(crop_ball(img, ball, s))
    if fit is None:
        return ball
    cx, cy, r, _ = fit
    scale = 2 * ball.r * (1 + 2 * config.CROP_MARGIN) / s      # crop px -> upload px
    return Ball(ball.cx + (cx - s / 2) * scale, ball.cy + (cy - s / 2) * scale, r * scale, "grabcut")


def locate_ball(img: Image.Image) -> Ball:
    """Hough + GrabCut refine. Training and serving both use this."""
    return refine_ball(img, find_ball(img))


def mask_background(crop: np.ndarray, cx: float, cy: float, r: float,
                    fill: tuple[int, int, int] = config.MASK_FILL,
                    feather: float = config.MASK_FEATHER) -> np.ndarray:
    """Pixels outside the circle -> fill colour, with a soft edge `feather` px wide."""
    s = crop.shape[0]
    yy, xx = np.mgrid[:s, :s]
    d = np.sqrt((xx - cx + 0.5) ** 2 + (yy - cy + 0.5) ** 2)
    a = np.clip((r - d) / max(feather, 1e-6) + 0.5, 0, 1)[..., None]
    out = crop.astype(np.float32) * a + np.array(fill, np.float32) * (1 - a)
    return np.round(out).astype(np.uint8)


def model_input(crop: np.ndarray, size: int = config.MODEL_SIZE, mask: bool = config.BG_MASK) -> np.ndarray:
    """Stored crop (STORE_SIZE, ball centred) -> model input. Training AND serving go through here."""
    if mask:
        s = crop.shape[0]
        crop = mask_background(crop, s / 2, s / 2, s / (2 * (1 + 2 * config.CROP_MARGIN)))
    return to_model_size(crop, size)


# ------------------------------------------------------------ entry points

def to_model_size(crop: np.ndarray, size: int) -> np.ndarray:
    """Plain resize, no mask. Use model_input() for the model."""
    if crop.shape[0] == size:
        return crop
    return np.ascontiguousarray(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA))


def prepare(upload: bytes, size: int = config.MODEL_SIZE) -> tuple[np.ndarray, Ball]:
    """THE function. Upload bytes -> (size x size x 3 uint8 sRGB, ball found).

    Always crops at STORE_SIZE first, then resizes, so the server gives the same pixels
    as training does from the stored crops.
    """
    img = decode_upload(upload)
    ball = locate_ball(img)
    return model_input(crop_ball(img, ball, config.STORE_SIZE), size), ball


def prepare_rig_photo(path: str | Path, size: int = config.MODEL_SIZE) -> tuple[np.ndarray, Ball]:
    """Training path for collector photos: simulate the app upload, then prepare()."""
    return prepare(to_app_upload(path), size)
