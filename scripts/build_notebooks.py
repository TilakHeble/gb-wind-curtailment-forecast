"""Build and execute the analysis notebooks in notebooks/.

    python scripts/build_notebooks.py            # all
    python scripts/build_notebooks.py 01         # selected
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbtools import code, md, write_and_run  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = code("""
import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.figsize": (10, 4), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
T = ROOT / "outputs" / "tables"; FIG = ROOT / "outputs" / "figures"; PROC = ROOT / "data" / "processed"
d = pd.read_parquet(PROC / "halfhourly.parquet")
d["local"] = d.start.dt.tz_convert("Europe/London")
print(f"{len(d):,} half hours from {d.start.min():%d %b %Y} to {d.start.max():%d %b %Y}")
""")

N01 = [
    md("""
# 01. Data: five years of wind curtailment in Great Britain

**Question for the project:** a day ahead, how much wind will the system operator pay wind farms to switch off,
half hour by half hour?

**Why it matters.** Most of Britain's wind capacity is in Scotland, but most demand is in England. When the wind is
strong, the transmission lines south (the "B6 boundary" and others) fill up, so the system operator (NESO) accepts
*bids* from wind farms to reduce output and pays generators further south to increase theirs. Wind farm owners,
traders, battery operators and network planners all want to know when this will happen.

**Data** (`src/curtail/collect.py`), January 2022 to November 2026:

| Source | What | Used as |
|---|---|---|
| Elexon, bid acceptance volumes | every accepted bid on a wind unit, per half hour | **target** |
| Elexon, wind generation forecast (earliest version) | GB wind forecast, published about 54 hours ahead | input |
| Elexon, day-ahead demand forecast | national and transmission demand | input |
| Open-Meteo, historical forecasts | wind at 100 m at 12 wind areas | input (see the caveat in section 5) |
| Elexon actual wind generation; Open-Meteo ERA5 | what actually happened | analysis only |
"""),
    SETUP,
    md("## 1. Does the curtailment total match published figures?"),
    code("""
yearly = d.assign(year=d.local.dt.year).groupby("year").agg(
    twh=("curtail_mwh", lambda s: s.sum() / 1e6), half_hours_with_curtailment=("curtailed", "mean"))
yearly.round(2)
"""),
    code("""
u = pd.read_parquet(PROC / "unit_curtailment.parquet")
ref = pd.read_csv(T / "wind_units.csv").set_index("bmUnit")
u["farm"] = u.bmUnit.str.replace(r"-\\d+$", "", regex=True)
y25 = u[u.start.dt.tz_convert("Europe/London").dt.year == 2025]
names = ref.bmUnitName.groupby(ref.index.str.replace(r"-\\d+$", "", regex=True)).first()
top = (y25.groupby("farm").mwh.sum() / 1e6).sort_values(ascending=False).head(15).rename("TWh in 2025")
top = top.to_frame().join(names.rename("name"))
top.round(2).to_csv(T / "top_curtailed_farms_2025.csv")
top.round(2)
"""),
    md("""
The totals agree with independent analyses of the same market data: about **10 TWh in 2025** for Great Britain, with
**Seagreen** (2.9 TWh here), **Moray East** (1.8) and **Moray West** (1.4) the most curtailed farms. All three are
offshore wind farms off the north-east of Scotland. The target is measured correctly.
"""),
    md("## 2. Curtailment has nearly tripled"),
    code("""
m = d.set_index("local").curtail_mwh.resample("MS").sum() / 1000
fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(m.index, m.values, width=25, color="#2c7fb8")
for name, a, b, c in [("train", "2022-01", "2024-12", "C0"), ("valid", "2025-01", "2025-06", "C1"),
                      ("test", "2025-07", "2026-11", "C2")]:
    ax.axvspan(pd.Timestamp(a, tz="Europe/London"), pd.Timestamp(b, tz="Europe/London") + pd.offsets.MonthEnd(),
               alpha=0.07, color=c)
    ax.text(pd.Timestamp(a, tz="Europe/London"), m.max() * 0.95, name)
ax.set_ylabel("GWh curtailed per month"); ax.set_title("Wind curtailment in Great Britain")
plt.tight_layout(); plt.savefig(FIG / "monthly_curtailment.png", dpi=120); plt.show()
"""),
    md("""
Curtailment grew from about 4 TWh a year in 2022-2023 to over 10 TWh in 2025, as new Scottish offshore wind farms
(Seagreen, Moray East and West, Viking onshore) connected faster than the transmission network south. Two-thirds of
all half hours in 2026 had some wind curtailed.

For modelling this is **strong growth and drift**: a model trained on 2022-2024 sees a smaller system than the one it
is tested on. Part 2 deals with this.
"""),
    md("## 3. What drives it"),
    code("""
recent = d[d.local.dt.year >= 2025]
bins = [0, 3000, 6000, 9000, 12000, 15000, 18000, 30000]
g = recent.groupby(pd.cut(recent.wind_fc_mw, bins), observed=True).agg(
    any_curtailment=("curtailed", "mean"), mean_mwh=("curtail_mwh", "mean"), half_hours=("curtailed", "size"))
g.round(2)
"""),
    code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
s = recent.sample(8000, random_state=0)
ax[0].scatter(s.wind_fc_mw, s.curtail_mwh, s=3, alpha=0.25)
ax[0].set_xlabel("GB wind forecast, published ~54 h ahead (MW)"); ax[0].set_ylabel("curtailment (MWh per half hour)")
ax[0].set_title("2025-2026")
hr = recent.groupby(recent.local.dt.hour + recent.local.dt.minute / 60).curtail_mwh.mean()
ax[1].plot(hr.index, hr.values); ax[1].set_xlabel("hour of day (UK time)"); ax[1].set_ylabel("mean MWh per half hour")
ax[1].set_title("Daily profile: highest overnight, when demand is low")
plt.tight_layout(); plt.savefig(FIG / "drivers.png", dpi=120); plt.show()
"""),
    code("""
cols = ["wind_fc_mw", "wind_share_fc", "pc_scot", "pc_eng", "pc_scot_minus_eng", "tsd_fc_mw", "lag2d_curtail_mwh"]
d[cols + ["curtail_mwh"]].corr(method="spearman")["curtail_mwh"].drop("curtail_mwh").round(2).rename("rank correlation")
"""),
    md("""
* **Wind is the main driver.** Above a GB wind forecast of 15 GW, almost every half hour has curtailment; below
  3 GW, almost none.
* **Where the wind blows matters.** Scottish wind (converted to expected output with a turbine power curve) is more
  closely related to curtailment than the GB total or English wind, because the bottleneck is between Scotland and
  England.
* **Demand matters too.** Curtailment is highest overnight, when demand is lowest.
* **Yesterday is a weak guide.** Curtailment two days earlier has a rank correlation of only 0.25: it depends on
  the weather, not on habit.
"""),
    md("## 4. The target is zero-inflated and heavy-tailed"),
    code("""
fig, ax = plt.subplots(figsize=(9, 3.5))
pos = d.curtail_mwh[d.curtail_mwh > 0]
ax.hist(pos, bins=80, color="#2c7fb8")
ax.set_xlabel("MWh curtailed in a half hour (when > 0)"); ax.set_ylabel("half hours")
plt.tight_layout(); plt.show()
print(f"share of half hours with no curtailment: {(d.curtail_mwh == 0).mean():.0%}; "
      f"95th percentile {d.curtail_mwh.quantile(.95):,.0f} MWh; max {d.curtail_mwh.max():,.0f} MWh")
"""),
    md("""
Many half hours have none, and a few have very large volumes. Part 2 therefore reports error in MWh (MAE), skill
against simple benchmarks, and how well each model spots the half hours with heavy curtailment, not only a single
average error.
"""),
    md("## 5. How good are the inputs?"),
    code("""
err = (d.wind_fc_mw - d.wind_actual_mw)
print(f"GB wind forecast: published {d.wind_fc_lead_h.median():.0f} h ahead on average; "
      f"mean absolute difference from metered wind output {err.abs().mean():,.0f} MW "
      f"(mean output {d.wind_actual_mw.mean():,.0f} MW)")
w = []
for a in ["caithness", "moray", "highlands", "forth", "southern", "dogger", "east"]:
    w.append({"area": a, "corr forecast vs observed": d[f"ws_{a}"].corr(d[f"obs_ws_{a}"]),
              "mean abs error (m/s)": (d[f"ws_{a}"] - d[f"obs_ws_{a}"]).abs().mean()})
pd.DataFrame(w).round(3)
"""),
    md("""
**Caveat for the weather inputs.** The Open-Meteo historical forecast archive stitches together the first hours of
each forecast run, so it is a *short-range* forecast (correlation about 0.9-0.97 with what was later observed). A real
day-ahead forecast would be less accurate. Part 2 therefore reports two settings:

* **strict day-ahead:** only inputs genuinely available the day before (the system operator's wind forecast published
  about 54 hours ahead, the demand forecast, calendar and curtailment two days earlier);
* **with weather:** adds the area wind forecasts, as an upper bound on what better weather information is worth.

The metered wind output is *after* curtailment, so part of its gap from the forecast is curtailment itself; it is not
a model input.
"""),
    code("""
q = pd.read_csv(T / "data_quality.csv")
print(q[q.missing_share > 0].to_string(index=False))
d.groupby("split").agg(half_hours=("curtail_mwh", "size"), with_curtailment=("curtailed", "mean"),
                       twh=("curtail_mwh", lambda s: s.sum() / 1e6)).round(3)
"""),
    md("""
Missing values are rare (under 0.3% for model inputs). The split is by date: train 2022-2024, validation January-June
2025, test July 2025 to November 2026.

**Next (part 2):** benchmarks (persistence, a wind-forecast curve), gradient-boosted trees, and deep learning sequence
models that forecast all 48 half hours of tomorrow at once.
"""),
]

BOOKS = {"01": ("01_data.ipynb", N01)}

if __name__ == "__main__":
    which = sys.argv[1:] or list(BOOKS)
    for k in which:
        name, cells = BOOKS[k]
        write_and_run(cells, NB / name)
