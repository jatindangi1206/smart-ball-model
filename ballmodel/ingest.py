"""Read Ball Life Scan exports and check them.

Input: one or more folders that hold `phone-XXXXXX/` folders (extracted export ZIPs or
copies of the phone's Documents folder). Nesting does not matter.

    <raw>/<anything>/phone-9NJAE3/R-001/ball_status.json
    <raw>/<anything>/phone-9NJAE3/R-001/over1_ball1/angle1..4.jpg + meta.json

Output: three tables (pandas DataFrames) and a list of issues.
    sets    one row per complete set
    balls   one row per Ball ID, status merged across phones and copies
    photos  one row per photo (4 per set)

The format is defined in the ball-life-scan README ("Data format"). Trust that README
over this docstring if they disagree.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import config

SET_DIR = re.compile(r"^over(\d+)_ball(\d+)$")
PHONE_DIR = re.compile(r"^phone-[A-Z0-9]+$")
JPEG_MAGIC = b"\xff\xd8\xff"


@dataclass
class Issue:
    level: str          # "error" drops the set or ball; "warn" keeps it
    where: str          # path relative to the raw root
    message: str


@dataclass
class IngestResult:
    sets: pd.DataFrame
    balls: pd.DataFrame
    photos: pd.DataFrame
    issues: list[Issue] = field(default_factory=list)

    def issues_frame(self) -> pd.DataFrame:
        return pd.DataFrame([i.__dict__ for i in self.issues], columns=["level", "where", "message"])


def delivery_number(over: int, ball: int) -> int:
    """Same formula as the collector app. ball 0 means 'blank' (end of over-1)."""
    return (over - 1) * 6 + ball


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def find_phone_dirs(raw_roots: list[Path]) -> list[Path]:
    found = []
    for root in raw_roots:
        root = Path(root)
        if PHONE_DIR.match(root.name):
            found.append(root)
            continue
        found += [p for p in root.rglob("phone-*") if p.is_dir() and PHONE_DIR.match(p.name)]
    return sorted(set(found))


def _check_set(set_dir: Path, ball_dir: Path, phone_dir: Path, rel, issues: list[Issue]) -> dict | None:
    where = rel(set_dir)
    meta = _read_json(set_dir / "meta.json")
    if meta is None:
        issues.append(Issue("error", where, "meta.json missing or unreadable (interrupted set?)"))
        return None
    for key in ("ball_id", "color", "over", "ball", "delivery_number"):
        if key not in meta:
            issues.append(Issue("error", where, f"meta.json has no '{key}'"))
            return None

    over, ball = int(meta["over"]), int(meta["ball"])
    m = SET_DIR.match(set_dir.name)
    if not m or (int(m[1]), int(m[2])) != (over, ball):
        issues.append(Issue("error", where, f"folder name does not match over={over} ball={ball}"))
        return None
    if not (over >= 1 and 0 <= ball <= 6):
        issues.append(Issue("error", where, f"over/ball out of range: {over}/{ball}"))
        return None
    if int(meta["delivery_number"]) != delivery_number(over, ball):
        issues.append(Issue("error", where, "delivery_number does not match (over-1)*6+ball"))
        return None
    if str(meta["ball_id"]).upper() != ball_dir.name:
        issues.append(Issue("error", where, f"ball_id {meta['ball_id']} does not match folder {ball_dir.name}"))
        return None
    if meta.get("phone_id") and meta["phone_id"] != phone_dir.name:
        issues.append(Issue("warn", where, f"phone_id {meta['phone_id']} differs from folder {phone_dir.name}"))
    if meta["color"] not in ("Red", "White"):
        issues.append(Issue("warn", where, f"unknown color {meta['color']!r}"))

    angles = meta.get("angles") or list(config.ANGLES)
    if len(angles) != 4:
        issues.append(Issue("error", where, f"expected 4 angles, meta lists {len(angles)}"))
        return None
    for name in angles:
        p = set_dir / name
        try:
            with open(p, "rb") as fh:
                ok = fh.read(3) == JPEG_MAGIC
        except OSError:
            ok = False
        if not ok:
            issues.append(Issue("error", where, f"{name} missing or not a JPEG"))
            return None

    settings = meta.get("angle_settings") or []
    return {
        "phone_id": phone_dir.name,
        "ball_id": ball_dir.name,
        "set": set_dir.name,
        "color": meta["color"],
        "over": over,
        "ball": ball,
        "delivery": delivery_number(over, ball),
        "time": meta.get("time"),
        "final_set": bool(meta.get("final_set", False)),
        "notes": meta.get("notes", ""),
        "camera_profile": meta.get("camera_profile"),
        "phone_model": meta.get("phone_model"),
        "ios_version": meta.get("ios_version"),
        "app_version": meta.get("app_version"),
        "color_space": meta.get("color_space"),
        "image_width": meta.get("image_width"),
        "image_height": meta.get("image_height"),
        "set_dir": str(set_dir),
        "_angles": angles,
        "_settings": settings,
    }


def _merge_status(copies: list[tuple[str, dict]], ball_id: str, issues: list[Issue]) -> dict:
    """One status per ball. Copies come from several phones or save locations."""
    retired = [(w, s) for w, s in copies if s.get("status") == "Retired"]
    if not retired:
        return {"status": "Active", "end_over": None, "end_ball": None, "end_delivery": None, "reason": None}
    ends = {(s.get("end_delivery"), s.get("reason")) for _, s in retired}
    if len(ends) > 1:
        issues.append(Issue("error", ball_id, f"copies disagree on end of life: {sorted(map(str, ends))}"))
    if len(retired) < len(copies):
        issues.append(Issue("warn", ball_id, "Retired in one copy, Active in another; using Retired"))
    # Latest saved status wins when copies disagree.
    _, s = max(retired, key=lambda ws: ws[1].get("time") or "")
    return {k: s.get(k) for k in ("status", "end_over", "end_ball", "end_delivery", "reason")}


def ingest(raw_roots: list[Path]) -> IngestResult:
    raw_roots = [Path(r).resolve() for r in raw_roots]
    issues: list[Issue] = []

    def rel(p: Path) -> str:
        for r in raw_roots:
            try:
                return str(p.resolve().relative_to(r))
            except ValueError:
                pass
        return str(p)

    sets: dict[tuple, dict] = {}
    status_copies: dict[str, list[tuple[str, dict]]] = {}

    for phone_dir in find_phone_dirs(raw_roots):
        for ball_dir in sorted(p for p in phone_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
            st = _read_json(ball_dir / "ball_status.json")
            if st is None and ball_role(ball_dir.name) == "rig":
                issues.append(Issue("warn", rel(ball_dir), "no ball_status.json; treating the ball as Active"))
            elif st is not None:
                status_copies.setdefault(ball_dir.name, []).append((rel(ball_dir), st))
            for set_dir in sorted(p for p in ball_dir.iterdir() if p.is_dir()):
                if set_dir.name.startswith("."):
                    continue  # .overN_ballM.partial = unfinished set
                row = _check_set(set_dir, ball_dir, phone_dir, rel, issues)
                if row is None:
                    continue
                key = (row["phone_id"], row["ball_id"], row["set"])
                if key in sets:
                    # Same set from a repeat export. Keep the newer one.
                    old = sets[key]
                    issues.append(Issue("warn", rel(set_dir), "duplicate set (repeat export?); keeping the newer"))
                    if (row["time"] or "") <= (old["time"] or ""):
                        continue
                sets[key] = row

    # The same delivery from two phones = the same ball photographed twice. Keep both, but say so.
    by_delivery: dict[tuple, list] = {}
    for (phone, ball_id, _), row in sets.items():
        by_delivery.setdefault((ball_id, row["delivery"]), []).append(phone)
    for (ball_id, d), phones in by_delivery.items():
        if len(set(phones)) > 1:
            issues.append(Issue("warn", ball_id, f"delivery {d} has sets from several phones: {sorted(set(phones))}"))

    # Balls
    ball_ids = sorted({k[1] for k in sets} | set(status_copies))
    ball_rows = []
    for b in ball_ids:
        merged = _merge_status(status_copies.get(b, []), b, issues)
        colors = {r["color"] for k, r in sets.items() if k[1] == b}
        colors |= {s.get("color") for _, s in status_copies.get(b, []) if s.get("color")}
        if len(colors) > 1:
            issues.append(Issue("error", b, f"ball has several colours: {sorted(colors)}"))
        ball_rows.append({"ball_id": b, "color": next(iter(sorted(colors)), None), **merged,
                          "n_sets": sum(1 for k in sets if k[1] == b),
                          "role": ball_role(b)})
    balls = pd.DataFrame(ball_rows)

    set_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in sets.values()]
    set_df = pd.DataFrame(set_rows).sort_values(["ball_id", "delivery", "phone_id"]).reset_index(drop=True) \
        if set_rows else pd.DataFrame(columns=["phone_id", "ball_id", "set", "delivery"])

    photo_rows = []
    for r in sets.values():
        for i, name in enumerate(r["_angles"], start=1):
            s = r["_settings"][i - 1] if len(r["_settings"]) >= i else {}
            photo_rows.append({
                "phone_id": r["phone_id"], "ball_id": r["ball_id"], "set": r["set"], "angle": i,
                "path": str(Path(r["set_dir"]) / name),
                "iso": s.get("iso"), "shutter": s.get("shutter"), "lens_position": s.get("lens_position"),
                "wb_temperature": s.get("wb_temperature"), "wb_tint": s.get("wb_tint"),
            })
    photos = pd.DataFrame(photo_rows)

    return IngestResult(sets=set_df, balls=balls, photos=photos, issues=issues)


def ball_role(ball_id: str) -> str:
    """rig, handheld (both train and test; scored separately), greycard (colour reference)."""
    if ball_id.startswith(config.GREY_CARD_PREFIX):
        return "greycard"
    if ball_id.endswith(config.HANDHELD_SUFFIX):
        return "handheld"
    return "rig"


def parent_ball(ball_id: str) -> str:
    """R-001-H -> R-001, so hand-held sets get the rig ball's label and split."""
    if ball_id.endswith(config.HANDHELD_SUFFIX):
        return ball_id[: -len(config.HANDHELD_SUFFIX)]
    return ball_id
