"""Settlement-period times, the power curve and curtailment aggregation."""
import json

import pandas as pd

from curtail import dataset as D


def test_period_start_handles_clock_changes():
    s = D.period_start(pd.Series(["2024-01-15", "2024-07-15", "2024-03-31", "2024-10-27"]), pd.Series([1, 1, 3, 50]))
    assert str(s[0]) == "2024-01-15 00:00:00+00:00"          # GMT: local midnight = UTC midnight
    assert str(s[1]) == "2024-07-14 23:00:00+00:00"          # BST: local midnight = 23:00 UTC the day before
    assert str(s[2]) == "2024-03-31 01:00:00+00:00"          # spring forward (46 periods): period 3 starts 01:00 UTC
    assert str(s[3]) == "2024-10-27 23:30:00+00:00"          # autumn (50 periods): period 50 is the last half hour


def test_power_curve_shape():
    pc = D.power_curve(pd.Series([0, 3, 7.5, 12, 20, 26]))
    assert list(pc.round(3)) == [0, 0, 0.125, 1, 1, 0]


def test_curtailment_sums_bids_per_half_hour(tmp_path, monkeypatch):
    (tmp_path / "acceptances").mkdir()
    rows = [{"bmUnit": "T_A-1", "settlementDate": "2024-01-15", "settlementPeriod": 1, "acceptanceId": 1, "volume": -10},
            {"bmUnit": "T_A-1", "settlementDate": "2024-01-15", "settlementPeriod": 1, "acceptanceId": 2, "volume": -5},
            {"bmUnit": "T_B-1", "settlementDate": "2024-01-15", "settlementPeriod": 1, "acceptanceId": 3, "volume": -2.5},
            {"bmUnit": "T_B-1", "settlementDate": "2024-01-15", "settlementPeriod": 2, "acceptanceId": 4, "volume": 0}]
    (tmp_path / "acceptances" / "2024-01.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(D, "RAW", tmp_path)
    tot, unit = D.curtailment()
    assert tot.curtail_mwh.tolist() == [17.5] and tot.units_curtailed.tolist() == [2]
    assert unit.set_index("bmUnit").mwh.to_dict() == {"T_A-1": 15, "T_B-1": 2.5}
