"""Background-only leak test (framework: data risks).

Question: can the BACKGROUND alone predict ball life? If yes, a model can cheat
(e.g. "soil = late in the ball's life, grass = early") and will fail on real users.

Method:
    1. From each stored crop (unmasked), take colour + texture features from two regions:
       ball  = inside 0.95 r       (the signal we want)
       ring  = outside 1.08 r      (background only)
    2. Average the 4 angles of a set. Target = deliveries_left (balls with a known end).
    3. Ridge regression, grouped CV: by ball when >= MIN_BALLS balls, else by set (weaker).
    4. Compare MAE with the "predict the mean" baseline. Permutation test (labels shuffled
       across groups) gives p. Leak = ring beats baseline with p < 0.05.
The ball features run the same way, as a reference. Numpy + opencv only, no new deps.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from . import config

MIN_BALLS = 3
N_PERM = 500
ALPHA = 10.0                  # strong ridge: few sets, many features


def _regions(size: int) -> tuple[np.ndarray, np.ndarray]:
    r = size / (2 * (1 + 2 * config.CROP_MARGIN))
    yy, xx = np.mgrid[:size, :size]
    d = np.sqrt((xx - size / 2 + 0.5) ** 2 + (yy - size / 2 + 0.5) ** 2)
    return d < 0.95 * r, d > 1.08 * r


def features(crop: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Lab mean + std, 8-bin hue histogram, texture (Laplacian energy). 15 numbers."""
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)[region]
    hue = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[..., 0][region]
    hist = np.bincount((hue.astype(int) * 8) // 180, minlength=8)[:8] / max(len(hue), 1)
    lap = np.abs(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.CV_32F))[region]
    return np.concatenate([lab.mean(0), lab.std(0), hist, [lap.mean()]]).astype(np.float64)


def _ridge_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """MAE of leave-one-group-out ridge regression (features standardised on train folds)."""
    err = np.empty_like(y)
    for g in np.unique(groups):
        te = groups == g
        mu, sd = X[~te].mean(0), X[~te].std(0)
        sd[sd < 1e-6] = np.inf          # feature constant on train -> ignore it
        z = lambda M: np.clip((M - mu) / sd, -3, 3)   # clip: one odd set must not dominate
        A = z(X[~te])
        A1 = np.c_[A, np.ones(len(A))]
        reg = ALPHA * np.eye(A1.shape[1]); reg[-1, -1] = 0
        w = np.linalg.solve(A1.T @ A1 + reg, A1.T @ y[~te])
        err[te] = np.c_[z(X[te]), np.ones(te.sum())] @ w - y[te]
    return float(np.abs(err).mean())


def _baseline(y: np.ndarray, groups: np.ndarray) -> float:
    return float(np.mean([abs(y[i] - y[groups != groups[i]].mean()) for i in range(len(y))]))


def score(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0, n_perm: int = N_PERM) -> dict:
    rng = np.random.default_rng(seed)
    mae = _ridge_cv(X, y, groups)
    perm = np.array([_ridge_cv(X, rng.permutation(y), groups) for _ in range(n_perm)])
    return {"mae": mae, "baseline_mae": _baseline(y, groups),
            "p": float((1 + (perm <= mae).sum()) / (1 + n_perm))}


def run(data: Path, n_perm: int = N_PERM) -> dict:
    ids = {c: str for c in ("phone_id", "ball_id", "set", "label_ball")}
    crops = pd.read_csv(data / "crops.csv", dtype=ids)
    sets = pd.read_csv(data / "sets.csv", dtype=ids)
    sets = sets[(sets["event"] == 1) & (sets["role"].isin(["rig", "handheld"]))]
    df = crops.merge(sets[["phone_id", "ball_id", "set", "label_ball", "deliveries_left"]],
                     on=["phone_id", "ball_id", "set"])
    if df.empty:
        return {"status": "no labelled sets"}
    inner, ring = _regions(config.STORE_SIZE)
    rows = []
    for r in df.itertuples():
        path = Path(r.crop_path)
        c = np.asarray(Image.open(path if path.exists() else data.parent / path).convert("RGB"))
        rows.append((r.phone_id, r.ball_id, r.set, r.label_ball, r.deliveries_left,
                     features(c, ring), features(c, inner)))
    t = pd.DataFrame(rows, columns=["phone_id", "ball_id", "set", "ball", "y", "ring", "inner"])
    g = t.groupby(["phone_id", "ball_id", "set"])
    agg = g.agg(ball=("ball", "first"), y=("y", "first")).reset_index()
    Xr = np.stack([np.mean(np.stack(v), 0) for _, v in g["ring"]])
    Xb = np.stack([np.mean(np.stack(v), 0) for _, v in g["inner"]])
    y = agg["y"].to_numpy(float)
    n_balls = agg["ball"].nunique()
    by = "ball" if n_balls >= MIN_BALLS else "set"
    groups = (agg["ball"] if by == "ball" else agg["set"] + "/" + agg["ball"]).to_numpy()
    ring_s, ball_s = score(Xr, y, groups, n_perm=n_perm), score(Xb, y, groups, n_perm=n_perm)
    leak = ring_s["mae"] < ring_s["baseline_mae"] and ring_s["p"] < 0.05
    return {"status": "LEAK" if leak else "ok", "group_by": by, "n_balls": int(n_balls),
            "n_sets": int(len(agg)), "background": ring_s, "ball": ball_s,
            "note": "grouped by set (< 3 balls): weak test, rerun when more balls exist" if by == "set" else ""}


def save(res: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2) + "\n")
