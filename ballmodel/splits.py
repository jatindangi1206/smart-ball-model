"""Split by BALL, never by photo or set (framework section 7).

- < 50 labelled balls: leave-one-ball-out. Each ball with a known end is the test ball once.
- >= 50: a locked test set (20% of balls, by colour) opened once, + grouped k-fold on the rest.

Rules:
- Censored balls (end unknown) may train, never test (no true label to score).
- Hand-held sets (R-001-H) follow their rig ball: same fold side, train and test.
  Eval scores them apart from rig sets: hand-held is the number that matches real users.
- Grey-card sets are never in a split.
The split file is written to reports/ and committed with the results.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

LOBO_MAX_BALLS = 50


def _ball_table(labelled: pd.DataFrame) -> pd.DataFrame:
    rig = labelled[labelled["role"] == "rig"]
    return (rig.groupby("label_ball")
               .agg(color=("color", "first"), event=("event", "max"))
               .reset_index().rename(columns={"label_ball": "ball"}))


def make_splits(labelled: pd.DataFrame, k: int = 5, seed: int = 0, locked_share: float = 0.2) -> dict:
    balls = _ball_table(labelled)
    known = sorted(balls.loc[balls["event"] == 1, "ball"])
    censored = sorted(balls.loc[balls["event"] == 0, "ball"])
    rng = random.Random(seed)

    if len(known) < LOBO_MAX_BALLS:
        folds = [{"test": [b], "train": sorted(set(known + censored) - {b})} for b in known]
        out = {"scheme": "leave-one-ball-out", "seed": seed, "locked_test": [], "folds": folds}
    else:
        # Locked test: same share of each colour.
        locked = []
        for _, g in balls[balls["event"] == 1].groupby("color"):
            names = sorted(g["ball"])
            rng.shuffle(names)
            locked += names[: max(1, round(locked_share * len(names)))]
        locked = sorted(locked)
        pool = [b for b in known if b not in locked]
        # Deal balls round-robin by colour so every fold has both colours.
        color = dict(zip(balls["ball"], balls["color"]))
        ordered = []
        for c in sorted({color[b] for b in pool}):
            names = sorted(b for b in pool if color[b] == c)
            rng.shuffle(names)
            ordered += names
        groups = [ordered[i::k] for i in range(k)]
        folds = [{"test": sorted(g), "train": sorted((set(pool) - set(g)) | set(censored))} for g in groups]
        out = {"scheme": f"grouped-{k}-fold+locked", "seed": seed, "locked_test": locked, "folds": folds}

    out["censored_train_only"] = censored
    check_no_leak(out)
    return out


def check_no_leak(splits: dict) -> None:
    locked = set(splits["locked_test"])
    for i, f in enumerate(splits["folds"]):
        if set(f["test"]) & set(f["train"]):
            raise AssertionError(f"fold {i}: a ball is in train and test")
        if locked & (set(f["train"]) | set(f["test"])):
            raise AssertionError(f"fold {i}: a locked-test ball is in the folds")


def rows_for(labelled: pd.DataFrame, balls: list[str], side: str) -> pd.DataFrame:
    """Rows of a fold side: rig + hand-held sets of those balls. `side` is kept for clarity."""
    assert side in ("train", "test")
    sel = labelled["label_ball"].isin(balls)
    return labelled[sel & labelled["role"].isin(["rig", "handheld"])]


def save(splits: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(splits, indent=2) + "\n")
