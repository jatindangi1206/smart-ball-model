import io

import numpy as np
from PIL import Image

from ballmodel import ballcrop, config, qc
from tests.conftest import BALL_R, H, W, ball_image


def test_finds_ball_off_centre(tmp_path):
    p = tmp_path / "a.jpg"
    ball_image(1, cx=W / 2 + 40, cy=H / 2 - 30).save(p, quality=95)
    img = ballcrop.decode_upload(ballcrop.to_app_upload(p))
    b = ballcrop.find_ball(img)
    s = img.width / W
    assert b.method == "hough"
    assert abs(b.cx - (W / 2 + 40) * s) < 6 and abs(b.cy - (H / 2 - 30) * s) < 6
    assert abs(b.r - BALL_R * s) < 8


def test_falls_back_to_guide_circle():
    img = Image.new("RGB", (768, 1024), (90, 90, 90))
    b = ballcrop.find_ball(img)
    assert b.method == "guide" and abs(b.r - config.GUIDE_FRACTION * 768 / 2) < 1e-6


def test_exif_rotation_applied(raw):
    sideways = next(raw.rglob("R-001/over2_ball0/angle1.jpg"))
    assert Image.open(sideways).size == (H, W)              # stored landscape
    img = ballcrop.decode_upload(ballcrop.to_app_upload(sideways))
    assert img.height > img.width                           # upright portrait


def test_upload_matches_app_shape(tmp_path):
    p = tmp_path / "big.jpg"
    ball_image(2).resize((1512, 2016)).save(p, quality=95)
    up = ballcrop.to_app_upload(p)
    assert max(Image.open(io.BytesIO(up)).size) == config.APP_UPLOAD_LONG_SIDE


def test_parity_training_equals_server(raw):
    """Same photo -> same pixels on the training path and the server path."""
    for path in list(raw.rglob("angle*.jpg"))[:6]:
        upload = ballcrop.to_app_upload(path)
        train, _ = ballcrop.prepare_rig_photo(path, 224)
        # training reads stored 512 crops, then resizes
        img = ballcrop.decode_upload(upload)
        stored = ballcrop.crop_ball(img, ballcrop.locate_ball(img), config.STORE_SIZE)
        png = io.BytesIO(); Image.fromarray(stored).save(png, "PNG")
        from_disk = ballcrop.model_input(np.asarray(Image.open(io.BytesIO(png.getvalue()))), 224)
        served, _ = ballcrop.prepare(upload, 224)            # what /predict will call
        assert np.array_equal(train, served) and np.array_equal(from_disk, served)


def test_crop_is_mostly_ball(raw):
    path = next(raw.rglob("R-001/over1_ball0/angle1.jpg"))
    crop, b = ballcrop.prepare_rig_photo(path, 224)
    centre = crop[92:132, 92:132].reshape(-1, 3).mean(0)
    assert b.method == "grabcut" and centre[0] > 120 and centre[1] < 60   # red ball in the middle


def test_qc_port():
    assert qc.stats(Image.new("RGB", (768, 1024), (5, 5, 5))).problem() == "too_dark"
    assert qc.stats(Image.new("RGB", (768, 1024), (255, 255, 255))).problem() == "too_bright"
    assert qc.stats(Image.new("RGB", (768, 1024), (120, 120, 120))).problem() == "blurry"
    rng = np.random.default_rng(0)                          # textured, mid brightness = good photo
    good = Image.fromarray(rng.integers(60, 200, (1024, 768, 3), dtype=np.uint8))
    assert qc.stats(good).problem() is None


def test_grabcut_tightens_loose_circle(tmp_path):
    """Hough circle 30% too big -> GrabCut fit brings the radius back to the real ball."""
    p = tmp_path / "a.jpg"
    ball_image(1).save(p, quality=95)
    img = ballcrop.decode_upload(ballcrop.to_app_upload(p))
    true = ballcrop.find_ball(img)
    loose = ballcrop.Ball(true.cx + 0.1 * true.r, true.cy, 1.3 * true.r, "hough")
    tight = ballcrop.refine_ball(img, loose)
    assert tight.method == "grabcut"
    assert abs(tight.r - true.r) < 0.08 * true.r and abs(tight.cx - true.cx) < 0.08 * true.r


def test_mask_greys_background_keeps_ball(raw):
    path = next(raw.rglob("R-001/over1_ball0/angle1.jpg"))
    out, b = ballcrop.prepare_rig_photo(path, 224)
    assert b.method == "grabcut"
    assert tuple(out[2, 2]) == config.MASK_FILL                  # corner = background = grey
    assert out[112, 112, 0] > 120 and out[112, 112, 1] < 60      # centre still red ball


def test_mask_is_deterministic(raw):
    path = next(raw.rglob("R-001/over1_ball0/angle1.jpg"))
    up = ballcrop.to_app_upload(path)
    assert np.array_equal(ballcrop.prepare(up)[0], ballcrop.prepare(up)[0])
