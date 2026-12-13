"""Features, benchmarks, gradient-boosted trees and evaluation for the day-ahead curtailment forecast.

Forecast setting: on day D-1 we forecast all 48 half hours of UTC day D. Every input must be known by then:
the system operator's wind and demand forecasts (published 1-3 days ahead), the calendar, and curtailment up to day
D-2 (Elexon publishes acceptance volumes the following day).

Two input sets:
    STRICT   only genuinely day-ahead information
    WEATHER  STRICT plus Open-Meteo area wind forecasts (short-range in the archive: an upper bound)

    PYTHONPATH=src python -m curtail.modeling
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
MODELS = ROOT / "outputs" / "models"

STRICT = ["wind_fc_mw", "wind_share_fc", "demand_fc_mw", "tsd_fc_mw", "hour", "dow", "weekend", "doy_sin", "doy_cos",
          "lag2d_curtail_mwh", "lag2d_daily_curtail_mwh", "level_28d", "level_ratio_wind"]
WEATHER = STRICT + ["ws_caithness", "ws_orkney", "ws_moray", "ws_highlands", "ws_aberdeenshire", "ws_forth",
                    "ws_central", "ws_southern", "ws_ayrshire", "ws_irish", "ws_dogger", "ws_east",
                    "pc_scot", "pc_eng", "pc_scot_minus_eng", "wd_scot_sin", "wd_scot_cos", "gust_scot", "temp_scot"]
HEAVY = 1000.0   # MWh in a half hour: "heavy curtailment"


def load() -> pd.DataFrame:
    d = pd.read_parquet(PROC / "halfhourly.parquet")
    d["day"] = d.start.dt.floor("D")
    # recent level of curtailment: mean half-hourly MWh over the 28 days ending two days before (known ahead).
    daily = d.groupby("day").curtail_mwh.mean()
    level = daily.shift(2).rolling(28, min_periods=7).mean()
    d["level_28d"] = d.day.map(level)
    # how much curtailment recent windy days produced per MW of forecast wind (captures system growth)
    dw = d.groupby("day").wind_fc_mw.mean()
    ratio = (daily / dw.clip(lower=500)).shift(2).rolling(28, min_periods=7).mean()
    d["level_ratio_wind"] = d.day.map(ratio) * d.wind_fc_mw
    d = d[d.level_28d.notna()].reset_index(drop=True)
    return d


def split(d):
    return d[d.split == "train"], d[d.split == "valid"], d[d.split == "test"]


# ----------------------------------------------------------------------------- metrics
def metrics(y, p, day=None) -> dict:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, None)
    from sklearn.metrics import roc_auc_score
    out = {"mae_mwh": np.mean(np.abs(y - p)), "rmse_mwh": np.sqrt(np.mean((y - p) ** 2)),
           "r2": 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2),
           "bias_mwh": np.mean(p - y),
           "heavy_auc": roc_auc_score(y > HEAVY, p) if 0 < (y > HEAVY).mean() < 1 else np.nan}
    if day is not None:
        g = pd.DataFrame({"day": np.asarray(day), "y": y, "p": p}).groupby("day").sum()
        out["daily_mae_gwh"] = np.mean(np.abs(g.y - g.p)) / 1000
        out["daily_wape"] = np.sum(np.abs(g.y - g.p)) / np.sum(g.y)
    return out


def skill(mae, mae_ref):
    return 1 - mae / mae_ref


# ----------------------------------------------------------------------------- benchmarks
def persistence(d):
    """Same half hour two days earlier (the latest published)."""
    return d.lag2d_curtail_mwh.fillna(0).values


class WindCurve:
    """Mean curtailment by GB wind forecast bin (fitted on training data), scaled by recent level vs training level.
    This is roughly what a desk analyst would do with a spreadsheet."""

    def fit(self, d):
        self.bins = np.quantile(d.wind_fc_mw, np.linspace(0, 1, 41))
        self.bins[0], self.bins[-1] = -np.inf, np.inf
        b = np.digitize(d.wind_fc_mw, self.bins[1:-1])
        self.curve = pd.Series(d.curtail_mwh.values).groupby(b).mean()
        self.level = d.level_28d.mean()
        return self

    def predict(self, d, rescale=True):
        b = np.digitize(d.wind_fc_mw, self.bins[1:-1])
        p = self.curve.reindex(b).fillna(0).values
        return p * (d.level_28d.values / self.level) if rescale else p


# ----------------------------------------------------------------------------- gradient-boosted trees
LGB_PARAMS = dict(n_estimators=4000, learning_rate=0.03, num_leaves=63, min_child_samples=40, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=2)


def fit_lgb(tr, va, feats, objective="l1", **kw):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(objective=objective, **{**LGB_PARAMS, **kw})
    m.fit(tr[feats], tr.curtail_mwh, eval_set=[(va[feats], va.curtail_mwh)],
          callbacks=[lgb.early_stopping(200, verbose=False)])
    return m


def run():
    import joblib
    d = load()
    tr, va, te = split(d)
    MODELS.mkdir(parents=True, exist_ok=True)
    preds = d[["start", "day", "split", "curtail_mwh"]].copy()
    preds["persistence"] = persistence(d)
    wc = WindCurve().fit(tr)
    preds["wind_curve"] = wc.predict(d, rescale=False)
    preds["wind_curve_rescaled"] = wc.predict(d)
    info = {}
    for name, feats in (("strict", STRICT), ("weather", WEATHER)):
        best = None
        for obj in ("l1", "l2", "tweedie"):
            m = fit_lgb(tr, va, feats, objective=obj)
            mae = np.mean(np.abs(va.curtail_mwh - np.clip(m.predict(va[feats]), 0, None)))
            print(f"  lgb {name} {obj}: valid MAE {mae:.1f}, {m.best_iteration_} trees", flush=True)
            if best is None or mae < best[0]:
                best = (mae, obj, m)
        mae, obj, m = best
        info[f"lgb_{name}"] = {"objective": obj, "trees": int(m.best_iteration_), "valid_mae": float(mae)}
        preds[f"lgb_{name}"] = np.clip(m.predict(d[feats]), 0, None)
        joblib.dump({"model": m, "features": feats}, MODELS / f"lgb_{name}.joblib", compress=3)
        pd.Series(m.booster_.feature_importance("gain"), feats).sort_values(ascending=False) \
            .rename("gain").to_csv(TABLES / f"importance_lgb_{name}.csv")
        # prediction intervals: 10th and 90th percentiles
        for q in (0.1, 0.9):
            mq = fit_lgb(tr, va, feats, objective="quantile", alpha=q)
            preds[f"lgb_{name}_q{int(q * 100)}"] = np.clip(mq.predict(d[feats]), 0, None)
            joblib.dump({"model": mq, "features": feats}, MODELS / f"lgb_{name}_q{int(q * 100)}.joblib", compress=3)
    preds.to_parquet(TABLES / "predictions.parquet", index=False)
    (TABLES / "lgb_params.json").write_text(json.dumps(info, indent=1))
    print(benchmark().round(3).to_string(index=False))


MODEL_COLS_EXCLUDE = {"start", "day", "split", "curtail_mwh"}


def benchmark() -> pd.DataFrame:
    p = pd.read_parquet(TABLES / "predictions.parquet")
    cols = [c for c in p.columns if c not in MODEL_COLS_EXCLUDE and not c.endswith(("_q10", "_q90"))]
    rows = []
    for s in ("valid", "test"):
        q = p[p.split == s]
        ref = np.mean(np.abs(q.curtail_mwh - q.persistence))
        for c in cols:
            m = metrics(q.curtail_mwh, q[c], q.day)
            rows.append({"model": c, "split": s, **m, "skill_vs_persistence": skill(m["mae_mwh"], ref)})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "benchmark.csv", index=False)
    return out


if __name__ == "__main__":
    run()


def rolling_rescale(p: pd.DataFrame, col: str, window: int = 28, lag_days: int = 2, clip=(0.5, 2.0)) -> np.ndarray:
    """Operational bias correction: multiply the forecast by the ratio of actual to forecast curtailment over the
    `window` days ending `lag_days` before the target day (data that would be published by then)."""
    daily = p.groupby("day")[["curtail_mwh", col]].sum().sort_index()
    ratio = (daily.curtail_mwh.shift(lag_days).rolling(window, min_periods=7).sum()
             / daily[col].shift(lag_days).rolling(window, min_periods=7).sum()).clip(*clip).fillna(1.0)
    return p[col].values * p.day.map(ratio).values


def conformal_interval(p: pd.DataFrame, lo: str, hi: str, cover: float = 0.8, fit_split: str = "valid"):
    """Conformalised quantile regression: widen the [q10, q90] band by the amount that made it cover `cover` of
    the validation period, so the coverage promise holds on later data."""
    v = p[p.split == fit_split]
    e = np.maximum(v[lo] - v.curtail_mwh, v.curtail_mwh - v[hi])
    q = float(np.quantile(e, cover))
    return np.clip(p[lo] - q, 0, None), p[hi] + q, q
