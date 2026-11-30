"""Synthetic Ball Life Scan export, small images, same folder and JSON format."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

W, H = 600, 800           # portrait, like 3024 x 4032 but small
BALL_R = 0.17 * W         # ball a bit smaller than the guide circle (0.195 W)


def ball_image(seed: int, color=(150, 20, 25), cx=W / 2, cy=H / 2, r=BALL_R) -> Image.Image:
    rng = np.random.default_rng(seed)
    bg = np.full((H, W, 3), (70, 90, 60), np.float32) + rng.normal(0, 4, (H, W, 3))
    yy, xx = np.mgrid[:H, :W]
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    bg[inside] = np.array(color, np.float32) + rng.normal(0, 6, (int(inside.sum()), 3))
    return Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))


def write_set(phone: Path, ball_id: str, over: int, ball: int, color="Red", final=False, seed=0, rotate=False):
    d = phone / ball_id / f"over{over}_ball{ball}"
    d.mkdir(parents=True)
    for i in range(1, 5):
        img = ball_image(seed * 10 + i, (150, 20, 25) if color == "Red" else (225, 225, 215))
        if rotate:  # store pixels sideways + EXIF orientation 6, like an iPhone can
            ex = Image.Exif()
            ex[0x0112] = 6
            img.rotate(90, expand=True).save(d / f"angle{i}.jpg", quality=95, exif=ex.tobytes())
        else:
            img.save(d / f"angle{i}.jpg", quality=95)
    meta = {"ball_id": ball_id, "color": color, "over": over, "ball": ball,
            "delivery_number": (over - 1) * 6 + ball, "angles": [f"angle{i}.jpg" for i in range(1, 5)],
            "time": f"2026-11-21T12:{over:02d}:00Z", "final_set": final, "phone_id": phone.name,
            "phone_model": "iPhone14,7", "color_space": "Display P3",
            "angle_settings": [{"iso": 100 + i} for i in range(4)]}
    (d / "meta.json").write_text(json.dumps(meta))
    return d


def write_status(phone: Path, ball_id: str, color, status, end_over=None, end_ball=None, reason=None):
    d = phone / ball_id
    d.mkdir(parents=True, exist_ok=True)
    end = (end_over - 1) * 6 + end_ball if status == "Retired" else None
    (d / "ball_status.json").write_text(json.dumps({
        "ball_id": ball_id, "color": color, "status": status, "end_over": end_over, "end_ball": end_ball,
        "end_delivery": end, "reason": reason, "time": "2026-11-21T13:00:00Z"}))


@pytest.fixture
def raw(tmp_path):
    phone = tmp_path / "export1" / "phone-AAAAAA"
    # R-001: retired at delivery 60 for wear; sets at deliveries 0, 6, 12, 60
    write_status(phone, "R-001", "Red", "Retired", 11, 0, "Seam damage")
    for over, seed in [(1, 1), (2, 2), (3, 3)]:
        write_set(phone, "R-001", over, 0, seed=seed, rotate=(over == 2))
    write_set(phone, "R-001", 11, 0, final=True, seed=4)
    write_set(phone, "R-001-H", 2, 0, seed=5)                 # hand-held test set
    # W-002: still Active (censored)
    write_status(phone, "W-002", "White", "Active")
    write_set(phone, "W-002", 1, 0, color="White", seed=6)
    write_set(phone, "W-002", 3, 0, color="White", seed=7)
    # R-003: fixed limit (censored), plus a set after its end -> no error, censored rows keep
    write_status(phone, "R-003", "Red", "Retired", 6, 0, "Fixed limit reached")
    write_set(phone, "R-003", 1, 0, seed=8)
    # R-004: retired at delivery 12, has a set after the end -> that set dropped
    write_status(phone, "R-004", "Red", "Retired", 3, 0, "Shape lost")
    write_set(phone, "R-004", 1, 0, seed=9)
    write_set(phone, "R-004", 5, 0, seed=10)
    # junk: unfinished set, set with wrong delivery number
    (phone / "R-001" / ".over12_ball0.partial").mkdir()
    bad = write_set(phone, "R-004", 2, 3, seed=11)
    m = json.loads((bad / "meta.json").read_text()); m["delivery_number"] = 99
    (bad / "meta.json").write_text(json.dumps(m))
    return tmp_path
