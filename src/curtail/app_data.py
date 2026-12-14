"""Small precomputed tables for the dashboard (no raw data, no deep learning at runtime).

    PYTHONPATH=src python -m curtail.app_data
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import modeling as M

OUT = M.ROOT / "app" / "data"
KEEP = ["persistence", "wind_curve", "lgb_strict", "lstm_strict", "transformer_strict",
        "lgb_weather", "lstm_weather", "transformer_weather"]


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(M.TABLES / "predictions.parquet")
    d = M.load()
    for s in ("strict", "weather"):
        lo, hi, _ = M.conformal_interval(p, f"lgb_{s}_q10", f"lgb_{s}_q90")
        p[f"lo_{s}"], p[f"hi_{s}"] = lo, hi
    f = p[["start", "day", "split", "curtail_mwh"] + KEEP + ["lo_strict", "hi_strict", "lo_weather", "hi_weather"]]
    f = f.merge(d[["start", "wind_fc_mw", "tsd_fc_mw", "pc_scot", "pc_eng"]], on="start", how="left")
    f = f[f.split.isin(["valid", "test"])]
    num = f.select_dtypes("number").columns
    f[num] = f[num].astype("float32")
    f.to_parquet(OUT / "forecasts.parquet", index=False, compression="zstd")

    h = pd.read_parquet(M.PROC / "halfhourly.parquet")
    h["local"] = h.start.dt.tz_convert("Europe/London")
    monthly = h.set_index("local").resample("MS").agg(
        gwh=("curtail_mwh", lambda s: s.sum() / 1000), share=("curtailed", "mean"),
        wind_fc_mw=("wind_fc_mw", "mean")).reset_index()
    monthly["month"] = monthly.local.dt.strftime("%Y-%m")
    monthly.drop(columns="local").to_csv(OUT / "monthly.csv", index=False)
    hm = h.assign(hour=h.local.dt.hour, month=h.local.dt.month, year=h.local.dt.year)
    hm[hm.year >= 2025].pivot_table(index="hour", columns="month", values="curtail_mwh", aggfunc="mean") \
        .round(1).to_csv(OUT / "hour_month.csv")
    r = h[h.local.dt.year >= 2025]
    bins = np.arange(0, 22001, 1000)
    g = r.groupby(pd.cut(r.wind_fc_mw, bins), observed=True).agg(
        mean_mwh=("curtail_mwh", "mean"), share=("curtailed", "mean"), n=("curtailed", "size")).reset_index()
    g["wind_gw"] = [iv.mid / 1000 for iv in g.wind_fc_mw]
    g.drop(columns="wind_fc_mw").to_csv(OUT / "wind_bins.csv", index=False)
    # Scottish vs English expected output (2025-26): mean curtailment on a grid
    r = r.dropna(subset=["pc_scot", "pc_eng"])
    gr = r.groupby([pd.cut(r.pc_scot, np.linspace(0, 1, 11)), pd.cut(r.pc_eng, np.linspace(0, 1, 11))],
                   observed=True).curtail_mwh.agg(["mean", "size"]).reset_index()
    gr = gr[gr["size"] >= 20]
    gr["scot"] = [iv.mid for iv in gr.pc_scot]
    gr["eng"] = [iv.mid for iv in gr.pc_eng]
    gr[["scot", "eng", "mean", "size"]].to_csv(OUT / "scot_eng_grid.csv", index=False)
    # typical demand shape for the what-if tab, and the latest recent-level values (end of the data)
    last = h[h.local.dt.year >= 2025].copy()
    last["hh"] = last.local.dt.hour * 2 + last.local.dt.minute // 30
    shape = last.groupby("hh")[["tsd_fc_mw", "demand_fc_mw"]].mean()
    shape["tsd_rel"] = shape.tsd_fc_mw / shape.tsd_fc_mw.max()
    shape["nd_ratio"] = shape.demand_fc_mw / shape.tsd_fc_mw
    shape[["tsd_rel", "nd_ratio"]].round(4).to_csv(OUT / "demand_shape.csv")
    tail = d.sort_values("start").iloc[-1]
    pd.Series({"level_28d": tail.level_28d, "ratio": tail.level_ratio_wind / max(tail.wind_fc_mw, 1),
               "lag2d_daily": tail.lag2d_daily_curtail_mwh, "as_of": str(tail.start.date())}).to_csv(OUT / "latest.csv")
    print("app data:", sorted(x.name for x in OUT.iterdir()))


if __name__ == "__main__":
    build()
