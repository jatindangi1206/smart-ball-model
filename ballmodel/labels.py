"""Labels for each set.

    deliveries_left = end_delivery - delivery      only when the ball's end is known
    life_fraction   = delivery / end_delivery      only when the ball's end is known
    bowled          = delivery                     always (usable for every ball)

A ball's end is known when it is Retired for a wear reason (DECISION 1). It is
right-censored (event = 0) when it is still Active, or Retired for a reason in
config.CENSORED_REASONS. For censored balls we only know a lower bound:
    deliveries_left >= censor_delivery - delivery
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .ingest import Issue, parent_ball


def add_labels(sets: pd.DataFrame, balls: pd.DataFrame, issues: list[Issue] | None = None) -> pd.DataFrame:
    issues = issues if issues is not None else []
    status = balls.set_index("ball_id")
    out = sets.copy()
    out["label_ball"] = out["ball_id"].map(parent_ball)
    out["role"] = out["ball_id"].map(lambda b: status.loc[b, "role"] if b in status.index else "rig")

    last_seen = out.groupby("label_ball")["delivery"].max()

    cols = {k: [] for k in ("event", "end_delivery", "censor_delivery", "deliveries_left",
                            "deliveries_left_lower", "life_fraction", "reason")}
    keep = []
    for _, r in out.iterrows():
        b = r["label_ball"]
        st = status.loc[b] if b in status.index else None
        retired = st is not None and st["status"] == "Retired" and pd.notna(st["end_delivery"])
        reason = st["reason"] if retired else None
        event = int(retired and reason not in config.CENSORED_REASONS)
        end = float(st["end_delivery"]) if retired else np.nan
        censor = end if retired else float(last_seen[b])

        left = end - r["delivery"] if event else np.nan
        if event and left < 0:
            issues.append(Issue("error", f"{r['ball_id']}/{r['set']}",
                                f"set at delivery {r['delivery']} is after end_delivery {int(end)}; dropped"))
            keep.append(False)
        else:
            keep.append(True)
        cols["event"].append(event)
        cols["end_delivery"].append(end)
        cols["censor_delivery"].append(censor)
        cols["deliveries_left"].append(left)
        cols["deliveries_left_lower"].append(max(censor - r["delivery"], 0.0))
        cols["life_fraction"].append(r["delivery"] / end if event and end > 0 else np.nan)
        cols["reason"].append(reason)

    for k, v in cols.items():
        out[k] = v
    out["bowled"] = out["delivery"]
    return out[keep].reset_index(drop=True)
