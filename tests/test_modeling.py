"""Metrics, benchmarks, interval calibration, bias rescaling and the deep model shapes."""
import numpy as np
import pandas as pd
import pytest

from curtail import modeling as M


def frame(n_days=40, seed=0):
    rng = np.random.default_rng(seed)
    start = pd.date_range("2025-01-01", periods=n_days * 48, freq="30min", tz="UTC")
    wind = rng.uniform(0, 20000, len(start))
    y = np.clip((wind - 6000) * 0.12 + rng.normal(0, 100, len(start)), 0, None)
    return pd.DataFrame({"start": start, "day": start.floor("D"), "wind_fc_mw": wind, "curtail_mwh": y,
                         "level_28d": 300.0, "split": np.where(start < "2025-01-21", "valid", "test")})


def test_metrics_perfect_and_heavy():
    y = np.array([0, 500, 1500, 2500])
    m = M.metrics(y, y, day=[1, 1, 2, 2])
    assert m["mae_mwh"] == 0 and m["r2"] == 1 and m["heavy_auc"] == 1 and m["daily_wape"] == 0
    assert M.metrics(y, np.array([-5, 500, 1500, 2500]))["mae_mwh"] == 0   # negative forecasts clipped to zero


def test_wind_curve_is_increasing_in_wind():
    d = frame()
    wc = M.WindCurve().fit(d)
    p = wc.predict(pd.DataFrame({"wind_fc_mw": [1000, 10000, 19000], "level_28d": [300.0] * 3}))
    assert p[0] < p[1] < p[2]


def test_conformal_interval_hits_target_on_fit_period():
    d = frame()
    d["q10"], d["q90"] = d.curtail_mwh * 0.9, d.curtail_mwh * 1.05 + 1      # deliberately too narrow
    d.loc[::3, "curtail_mwh"] *= 1.5
    lo, hi, widen = M.conformal_interval(d, "q10", "q90", cover=0.8)
    v = d.split == "valid"
    cov = ((d.curtail_mwh[v] >= lo[v]) & (d.curtail_mwh[v] <= hi[v])).mean()
    assert widen > 0 and abs(cov - 0.8) < 0.02


def test_rolling_rescale_uses_only_past_days():
    d = frame()
    d["f"] = d.curtail_mwh * 0.5
    r = M.rolling_rescale(d, "f", window=7, lag_days=2)
    first = d.day == d.day.min()
    assert np.allclose(r[first], d.f[first])                     # no history yet: unchanged
    late = d.day > d.day.min() + pd.Timedelta(days=12)
    assert np.allclose(r[late], d.curtail_mwh[late], rtol=1e-6)   # ratio 2 learnt from earlier days


def test_deep_models_output_48_non_negative():
    torch = pytest.importorskip("torch")
    from curtail import deep
    x = torch.randn(3, 48, 5)
    for arch in deep.ARCH.values():
        out = arch(5)(x)
        assert out.shape == (3, 48) and (out >= 0).all()
