import pandas as pd
import pytest

from ballmodel.ingest import ingest
from ballmodel.labels import add_labels
from ballmodel.splits import check_no_leak, make_splits, rows_for


def test_lobo_on_fixture(raw):
    res = ingest([raw])
    lab = add_labels(res.sets, res.balls, res.issues)
    s = make_splits(lab)
    assert s["scheme"] == "leave-one-ball-out"
    assert sorted(f["test"][0] for f in s["folds"]) == ["R-001", "R-004"]   # end known only
    assert set(s["censored_train_only"]) == {"W-002", "R-003"}
    f = next(f for f in s["folds"] if f["test"] == ["R-001"])
    assert "R-001-H" in rows_for(lab, f["test"], "test")["ball_id"].values    # follows its rig ball
    assert "R-001-H" not in rows_for(lab, f["train"], "train")["ball_id"].values
    other = next(f for f in s["folds"] if f["test"] == ["R-004"])
    assert "R-001-H" in rows_for(lab, other["train"], "train")["ball_id"].values


def test_grouped_kfold_at_scale():
    rows = [{"label_ball": f"{c}-{i:03d}", "ball_id": f"{c}-{i:03d}", "color": col, "event": 1, "role": "rig"}
            for c, col in (("R", "Red"), ("W", "White")) for i in range(40)]
    s = make_splits(pd.DataFrame(rows), k=5, seed=1)
    assert s["scheme"].startswith("grouped-5-fold")
    assert len(s["locked_test"]) == 16
    for f in s["folds"]:
        assert {b[0] for b in f["test"]} == {"R", "W"}      # both colours in every fold
    s["folds"][0]["train"].append(s["folds"][0]["test"][0])
    with pytest.raises(AssertionError):
        check_no_leak(s)


def test_numeric_ball_ids_stay_text(tmp_path):
    """Real exports use Ball IDs like "1" and "2"; the CLI must not turn them into numbers."""
    from tests.conftest import write_set, write_status
    from ballmodel.cli import main
    phone = tmp_path / "raw" / "phone-BBBBBB"
    write_status(phone, "1", "White", "Retired", 2, 0, "Surface damage")
    write_set(phone, "1", 1, 0, color="White", seed=1)
    write_set(phone, "1", 2, 0, color="White", seed=2)
    data = tmp_path / "data"
    assert main(["all", "--raw", str(tmp_path / "raw"), "--data", str(data),
                 "--splits-out", str(tmp_path / "s.json"), "--workers", "1"]) == 0
    assert (data / "crops" / "phone-BBBBBB" / "1" / "over2_ball0" / "angle4.png").exists()
