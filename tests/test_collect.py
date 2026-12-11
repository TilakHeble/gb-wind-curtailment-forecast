"""Collector helpers."""
from datetime import date

from curtail import collect as C


def test_weeks_cover_range_without_gaps():
    w = list(C.weeks(date(2024, 1, 1), date(2024, 1, 20)))
    assert w[0] == (date(2024, 1, 1), date(2024, 1, 8))
    assert w[-1][1] == date(2024, 1, 21)
    assert all(a == b for (_, a), (b, _) in zip(w, w[1:]))


def test_days_inclusive():
    d = list(C.days(date(2024, 2, 27), date(2024, 3, 1)))
    assert len(d) == 4 and d[2] == date(2024, 2, 29)


def test_points_have_unique_file_keys():
    keys = [n.split(" ")[0].lower() for n, _, _ in C.POINTS]
    assert len(set(keys)) == len(keys) == 12
