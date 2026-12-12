"""Build the half-hourly modelling table from the raw downloads.

    PYTHONPATH=src python -m curtail.dataset

One row per settlement period (half hour, UTC start time), January 2022 to November 2026:

target         curtail_mwh   wind energy turned down by accepted bids on wind units (MWh in the half hour)
               curtailed     curtail_mwh > 0
known ahead    wind_fc_mw    system operator's wind generation forecast, earliest version (about 2 days ahead)
               demand_fc_mw  day-ahead national demand forecast (earliest version)
               tsd_fc_mw     day-ahead transmission system demand forecast
               ws_<area>     forecast wind speed at 100 m (m/s) at 12 wind areas, and summaries
               calendar      hour, day of week, month, holiday-free weekend flag
               lag2d_*       curtailment two days earlier (published by then)
for analysis   wind_actual_mw, obs_ws_<area> (observed wind; not used as model inputs)

Splits by date: train 2022-01..2024-12, valid 2025-01..2025-06, test 2025-07..2026-11.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
SPLITS = [("train", "2022-01-01", "2024-12-31 23:59"), ("valid", "2025-01-01", "2025-06-30 23:59"),
          ("test", "2025-07-01", "2026-12-31 23:59")]
SCOTLAND = ["caithness", "orkney", "moray", "highlands", "aberdeenshire", "forth", "central", "southern", "ayrshire"]
ENGLAND = ["irish", "dogger", "east"]


def period_start(settlement_date: pd.Series, period: pd.Series) -> pd.Series:
    """UTC start of a settlement period. Periods count half hours from local (UK) midnight, so clock-change days
    have 46 or 50 periods."""
    midnight = pd.to_datetime(settlement_date).dt.tz_localize("Europe/London").dt.tz_convert("UTC")
    return midnight + pd.to_timedelta((period.astype(int) - 1) * 30, unit="min")


def read_jsonl(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.open() if line.strip()]
    return pd.DataFrame([r for r in rows if not r.get("_marker")])


# ----------------------------------------------------------------------------- sources
def curtailment() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Half-hourly total and per-unit curtailment (MWh) from accepted bids on wind units."""
    a = pd.concat([read_jsonl(f) for f in sorted((RAW / "acceptances").glob("*.jsonl"))], ignore_index=True)
    a = a[a.volume < 0].copy()
    a["mwh"] = -a.volume
    a["start"] = period_start(a.settlementDate, a.settlementPeriod)
    unit = a.groupby(["start", "bmUnit"], as_index=False).mwh.sum()
    tot = unit.groupby("start").agg(curtail_mwh=("mwh", "sum"), units_curtailed=("bmUnit", "nunique"))
    return tot, unit


def wind_forecast() -> pd.Series:
    w = read_jsonl(RAW / "wind_forecast.jsonl")
    w["start"] = pd.to_datetime(w.startTime, utc=True)
    w["lead_h"] = (w.start - pd.to_datetime(w.publishTime, utc=True)).dt.total_seconds() / 3600
    w = w.sort_values("publishTime").drop_duplicates("start", keep="first").set_index("start")
    return w.generation.astype(float).rename("wind_fc_mw"), w.lead_h.rename("wind_fc_lead_h")


def demand_forecast() -> pd.DataFrame:
    d = read_jsonl(RAW / "demand_forecast.jsonl")
    if "boundary" in d:
        d = d[d.boundary.fillna("N") == "N"]
    d["start"] = pd.to_datetime(d.startTime, utc=True)
    d = d.sort_values("publishTime").drop_duplicates("start", keep="first").set_index("start")
    return d[["nationalDemand", "transmissionSystemDemand"]].astype(float).rename(
        columns={"nationalDemand": "demand_fc_mw", "transmissionSystemDemand": "tsd_fc_mw"})


def wind_actual() -> pd.Series:
    g = read_jsonl(RAW / "wind_solar_actual.jsonl")
    g = g[g.businessType.str.contains("Wind", na=False)]
    g["start"] = pd.to_datetime(g.startTime, utc=True)
    g = g.drop_duplicates(["start", "psrType"], keep="last")
    return g.groupby("start").quantity.sum().rename("wind_actual_mw")


def weather(kind: str) -> pd.DataFrame:
    """Hourly wind speed (and direction, temperature for Scotland mean) at each area."""
    frames = []
    for f in sorted((RAW / "weather").glob(f"{kind}_*.json")):
        j = json.loads(f.read_text())
        area = f.name.split("_")[1]
        h = pd.DataFrame(j["hourly"])
        h["start"] = pd.to_datetime(h.time).dt.tz_localize("UTC")
        h["area"] = area
        frames.append(h.drop(columns="time"))
    w = pd.concat(frames).drop_duplicates(["start", "area"])
    ws = w.pivot(index="start", columns="area", values="wind_speed_100m")
    out = ws.add_prefix("ws_" if kind == "forecast" else "obs_ws_")
    if kind == "forecast":
        wd = w.pivot(index="start", columns="area", values="wind_direction_100m")
        rad = np.deg2rad(wd[SCOTLAND].mean(axis=1))
        out["wd_scot_sin"], out["wd_scot_cos"] = np.sin(rad), np.cos(rad)
        out["temp_scot"] = w.pivot(index="start", columns="area", values="temperature_2m")[SCOTLAND].mean(axis=1)
        out["gust_scot"] = w.pivot(index="start", columns="area", values="wind_gusts_10m")[SCOTLAND].mean(axis=1)
    return out


def power_curve(ws: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Generic turbine power curve (share of capacity) from hub-height wind speed: cut-in 3 m/s, rated 12 m/s,
    cut-out 25 m/s. Turns wind speed into something closer to output."""
    x = ((ws - 3) / (12 - 3)).clip(0, 1) ** 3
    return x.where(ws < 25, 0.0)


# ----------------------------------------------------------------------------- assemble
def build() -> pd.DataFrame:
    idx = pd.date_range("2022-01-01", "2026-11-30 23:30", freq="30min", tz="UTC", name="start")
    tot, unit = curtailment()
    wf, lead = wind_forecast()
    df = pd.DataFrame(index=idx)
    df = df.join(tot)
    df[["curtail_mwh", "units_curtailed"]] = df[["curtail_mwh", "units_curtailed"]].fillna(0)
    df["curtailed"] = (df.curtail_mwh > 0).astype(int)
    hourly = pd.concat([wf, lead], axis=1)
    df = df.join(hourly.reindex(idx).interpolate(limit=2))
    df = df.join(demand_forecast().reindex(idx).interpolate(limit=2))
    df = df.join(wind_actual().reindex(idx))
    for kind in ("forecast", "observed"):
        df = df.join(weather(kind).reindex(idx).interpolate(limit=2))
    ws_s = df[[f"ws_{a}" for a in SCOTLAND]]
    ws_e = df[[f"ws_{a}" for a in ENGLAND]]
    df["ws_scot_mean"], df["ws_eng_mean"] = ws_s.mean(axis=1), ws_e.mean(axis=1)
    df["pc_scot"] = power_curve(ws_s).mean(axis=1)
    df["pc_eng"] = power_curve(ws_e).mean(axis=1)
    df["pc_scot_minus_eng"] = df.pc_scot - df.pc_eng
    df["wind_share_fc"] = df.wind_fc_mw / df.tsd_fc_mw
    # calendar (UK local time drives demand)
    local = df.index.tz_convert("Europe/London")
    df["hour"] = local.hour + local.minute / 60
    df["dow"], df["month"] = local.dayofweek, local.month
    df["weekend"] = (local.dayofweek >= 5).astype(int)
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * local.dayofyear / 365.25), np.cos(2 * np.pi * local.dayofyear / 365.25)
    # curtailment two days earlier: the same half hour, and that day's total (both published by forecast time)
    df["lag2d_curtail_mwh"] = df.curtail_mwh.shift(96)
    daily = df.curtail_mwh.groupby(local.date).transform("sum")
    df["lag2d_daily_curtail_mwh"] = daily.shift(96)
    df["split"] = "other"
    for name, a, b in SPLITS:
        df.loc[(df.index >= pd.Timestamp(a, tz="UTC")) & (df.index <= pd.Timestamp(b, tz="UTC")), "split"] = name
    return df, unit


def unit_reference() -> pd.DataFrame:
    u = pd.DataFrame(json.loads((RAW / "bmunits.json").read_text()))
    u = u[u.fuelType.str.upper().eq("WIND")]
    return u[["elexonBmUnit", "bmUnitName", "leadPartyName", "generationCapacity", "gspGroupName", "bmUnitType"]] \
        .rename(columns={"elexonBmUnit": "bmUnit"})


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    df, unit = build()
    df.reset_index().to_parquet(PROC / "halfhourly.parquet", index=False)
    unit.to_parquet(PROC / "unit_curtailment.parquet", index=False)
    unit_reference().to_csv(TABLES / "wind_units.csv", index=False)
    q = pd.DataFrame({"column": df.columns, "missing_share": df.isna().mean().round(4).values})
    q.to_csv(TABLES / "data_quality.csv", index=False)
    print(df.groupby("split").agg(rows=("curtail_mwh", "size"), curtailed_share=("curtailed", "mean"),
                                  gwh=("curtail_mwh", lambda s: s.sum() / 1000)).round(3))
    print(q[q.missing_share > 0].to_string(index=False))


if __name__ == "__main__":
    main()
