import math

from ballmodel.ingest import ingest
from ballmodel.labels import add_labels


def test_ingest_finds_sets_and_flags_bad_ones(raw):
    res = ingest([raw])
    assert len(res.sets) == 10                       # 11 written, 1 with a wrong delivery number
    assert len(res.photos) == 40
    msgs = [i.message for i in res.issues if i.level == "error"]
    assert any("delivery_number" in m for m in msgs)
    roles = dict(zip(res.balls.ball_id, res.balls.role))
    assert roles["R-001-H"] == "handheld" and roles["R-001"] == "rig"


def test_labels(raw):
    res = ingest([raw])
    lab = add_labels(res.sets, res.balls, res.issues).set_index(["ball_id", "set"])

    r = lab.loc[("R-001", "over2_ball0")]
    assert r.event == 1 and r.deliveries_left == 54 and math.isclose(r.life_fraction, 6 / 60)
    assert lab.loc[("R-001", "over11_ball0")].deliveries_left == 0

    h = lab.loc[("R-001-H", "over2_ball0")]                 # hand-held gets the rig ball's label
    assert h.label_ball == "R-001" and h.deliveries_left == 54 and h.role == "handheld"

    w = lab.loc[("W-002", "over1_ball0")]                   # Active: censored at last seen set
    assert w.event == 0 and math.isnan(w.deliveries_left) and w.deliveries_left_lower == 12

    f = lab.loc[("R-003", "over1_ball0")]                   # Fixed limit: censored at end
    assert f.event == 0 and f.deliveries_left_lower == 30

    assert ("R-004", "over5_ball0") not in lab.index        # after end of life: dropped
    assert any("after end_delivery" in i.message for i in res.issues)
