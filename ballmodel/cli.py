"""Command line. Every result rebuilds from raw photos with:

    ballmodel all --raw data/raw --data data

Steps:
    ingest   raw exports -> data/sets.csv (with labels), balls.csv, photos.csv, issues.csv
    crop     photos -> data/crops/**.png (STORE_SIZE) + data/crops.csv (ball circle, QC numbers)
    splits   data/sets.csv -> reports/splits.json
    leaktest can the background alone predict life? -> reports/leaktest.json (run after crop)
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from . import ballcrop, config, leaktest, qc
from .ingest import ingest
from .labels import add_labels
from .splits import make_splits, save

# Ball IDs like "1" must stay text, not become numbers.
ID_COLS = {c: str for c in ("phone_id", "ball_id", "set", "label_ball")}


def cmd_ingest(raw: list[str], data: Path) -> int:
    res = ingest([Path(r) for r in raw])
    labelled = add_labels(res.sets, res.balls, res.issues) if len(res.sets) else res.sets
    data.mkdir(parents=True, exist_ok=True)
    labelled.to_csv(data / "sets.csv", index=False)
    res.balls.to_csv(data / "balls.csv", index=False)
    keep = set(zip(labelled.get("phone_id", []), labelled.get("ball_id", []), labelled.get("set", [])))
    photos = res.photos[[k in keep for k in zip(res.photos["phone_id"], res.photos["ball_id"], res.photos["set"])]] \
        if len(res.photos) else res.photos
    photos.to_csv(data / "photos.csv", index=False)
    issues = res.issues_frame()
    issues.to_csv(data / "issues.csv", index=False)

    n_err = int((issues["level"] == "error").sum()) if len(issues) else 0
    known = labelled[labelled["event"] == 1]["label_ball"].nunique() if len(labelled) else 0
    print(f"balls {len(res.balls)} (end known: {known}) · sets {len(labelled)} · photos {len(photos)} · "
          f"errors {n_err} · warnings {len(issues) - n_err}")
    if n_err:
        print(f"see {data / 'issues.csv'}")
    return 0


def _crop_one(args: tuple[str, str]) -> dict:
    src, dst = args
    upload = ballcrop.to_app_upload(src)
    img = ballcrop.decode_upload(upload)
    ball = ballcrop.locate_ball(img)
    crop = ballcrop.crop_ball(img, ball, config.STORE_SIZE)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(crop).save(dst, "PNG")
    s = qc.stats(img)
    return {"path": src, "crop_path": dst, "ball_cx": ball.cx, "ball_cy": ball.cy, "ball_r": ball.r,
            "ball_method": ball.method, "upload_w": img.width, "upload_h": img.height,
            "upload_kb": len(upload) / 1024, "brightness": s.brightness, "glare": s.glare,
            "sharpness": s.sharpness, "qc_problem": s.problem()}


def cmd_crop(data: Path, workers: int) -> int:
    photos = pd.read_csv(data / "photos.csv", dtype=ID_COLS)
    jobs = [(r.path, str(data / "crops" / r.phone_id / r.ball_id / r.set / f"angle{r.angle}.png"))
            for r in photos.itertuples()]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_crop_one, jobs, chunksize=4))
    out = photos.merge(pd.DataFrame(rows), on="path")
    out.to_csv(data / "crops.csv", index=False)
    fallback = (out["ball_method"] == "guide").mean() if len(out) else 0
    flagged = out["qc_problem"].notna().sum()
    print(f"crops {len(out)} · ball not found (guide used) {fallback:.0%} · app QC would flag {flagged}")
    return 0


def cmd_splits(data: Path, out: Path, seed: int) -> int:
    labelled = pd.read_csv(data / "sets.csv", dtype=ID_COLS)
    s = make_splits(labelled, seed=seed)
    save(s, out)
    print(f"{s['scheme']}: {len(s['folds'])} folds · locked test {len(s['locked_test'])} · "
          f"censored (train only) {len(s['censored_train_only'])} -> {out}")
    return 0


def cmd_leaktest(data: Path, out: Path) -> int:
    res = leaktest.run(data)
    leaktest.save(res, out)
    if "background" in res:
        b, k = res["background"], res["ball"]
        print(f"{res['status']} · by {res['group_by']} · sets {res['n_sets']} · "
              f"background MAE {b['mae']:.1f} (mean-only {b['baseline_mae']:.1f}, p {b['p']:.3f}) · "
              f"ball MAE {k['mae']:.1f} (p {k['p']:.3f}) -> {out}")
    else:
        print(res["status"])
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ballmodel")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("ingest", "all"):
        s = sub.add_parser(name)
        s.add_argument("--raw", nargs="+", required=True, help="folders that hold phone-XXXXXX exports")
        s.add_argument("--data", type=Path, default=Path("data"))
    s = sub.add_parser("crop")
    s.add_argument("--data", type=Path, default=Path("data"))
    s = sub.add_parser("splits")
    s.add_argument("--data", type=Path, default=Path("data"))
    s = sub.add_parser("leaktest")
    s.add_argument("--data", type=Path, default=Path("data"))
    s.add_argument("--out", type=Path, default=Path("reports/leaktest.json"))
    for s in sub.choices.values():
        s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
        s.add_argument("--splits-out", type=Path, default=Path("reports/splits.json"))
        s.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    if a.cmd == "ingest":
        return cmd_ingest(a.raw, a.data)
    if a.cmd == "crop":
        return cmd_crop(a.data, a.workers)
    if a.cmd == "leaktest":
        return cmd_leaktest(a.data, a.out)
    if a.cmd == "splits":
        return cmd_splits(a.data, a.splits_out, a.seed)
    return cmd_ingest(a.raw, a.data) or cmd_crop(a.data, a.workers) or cmd_splits(a.data, a.splits_out, a.seed)


if __name__ == "__main__":
    sys.exit(main())
