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

# ----------------------------------------------------------------------------- 02
N02 = [
    md("""
# 02. Models: forecasting tomorrow's curtailment, half hour by half hour

**Task.** On day D-1, forecast wind curtailment (MWh) in each of the 48 half hours of day D (UTC).

**Validation through time.** Train on 2022-2024, choose settings on January-June 2025, score once on July 2025 to
November 2026.

**Two input sets** (data notebook, section 5):

| Set | Inputs |
|---|---|
| **strict** | GB wind forecast (published ~54 h ahead), wind share of demand, demand forecasts, calendar, curtailment two days earlier, recent 28-day level |
| **weather** | strict + Open-Meteo wind at 12 areas, Scottish power curve, gusts, direction, temperature. The archived forecasts are short-range, so this is an **upper bound** on day-ahead skill |

**Models**

| Model | Type |
|---|---|
| persistence | same half hour two days earlier |
| wind curve | mean curtailment by GB wind-forecast bin (a desk analyst's spreadsheet) |
| LightGBM | gradient-boosted trees, one row per half hour (loss chosen on validation) |
| MLP | deep network, each half hour on its own |
| LSTM | bidirectional LSTM over the 48 half hours of the day |
| Transformer | Transformer encoder over the 48 half hours |

Deep models are trained with mean absolute error, early stopping on validation, and averaged over 3 seeds.
"""),
    SETUP,
    code("""
from curtail import modeling as M
p = pd.read_parquet(T / "predictions.parquet")
b = M.benchmark()
NAMES = {"persistence": "Persistence (2 days earlier)", "wind_curve": "Wind-forecast curve",
         "wind_curve_rescaled": "Wind-forecast curve, rescaled to recent level",
         "lgb_strict": "LightGBM", "mlp_strict": "MLP", "lstm_strict": "LSTM", "transformer_strict": "Transformer",
         "lgb_weather": "LightGBM", "mlp_weather": "MLP", "lstm_weather": "LSTM", "transformer_weather": "Transformer"}
def setname(m):
    return "weather (upper bound)" if m.endswith("_weather") else "strict day-ahead"
"""),
    md("## 1. Benchmark on the test period (July 2025 to November 2026)"),
    code("""
t = b[b.split == "test"].copy()
t["inputs"] = t.model.map(setname)
t.loc[t.model.isin(["persistence", "wind_curve", "wind_curve_rescaled"]), "inputs"] = "benchmark"
t["name"] = t.model.map(NAMES)
cols = ["inputs", "name", "mae_mwh", "rmse_mwh", "r2", "daily_wape", "heavy_auc", "skill_vs_persistence", "bias_mwh"]
summary = t[cols].sort_values(["inputs", "mae_mwh"])
summary.round(3).to_csv(T / "benchmark_summary.csv", index=False)
summary.style.format({c: "{:.3f}" for c in cols[2:]}).hide(axis="index")
"""),
    code("""
order = ["persistence", "wind_curve", "lgb_strict", "mlp_strict", "lstm_strict", "transformer_strict",
         "lgb_weather", "mlp_weather", "lstm_weather", "transformer_weather"]
v = b[b.split == "valid"].set_index("model").mae_mwh
te = b[b.split == "test"].set_index("model").mae_mwh
lab = [NAMES[m] + ("" if m in ("persistence", "wind_curve") else (" (weather)" if "weather" in m else " (strict)"))
       for m in order]
fig, ax = plt.subplots(figsize=(10, 5))
y = np.arange(len(order))
ax.barh(y - 0.2, v[order], height=0.4, label="valid (H1 2025)", color="#9ecae1")
ax.barh(y + 0.2, te[order], height=0.4, label="test (Jul 2025-Nov 2026)", color="#08519c")
ax.set_yticks(y, lab); ax.invert_yaxis(); ax.set_xlabel("mean absolute error (MWh per half hour)"); ax.legend()
plt.title("Lower is better"); plt.tight_layout(); plt.savefig(FIG / "benchmark.png", dpi=120); plt.show()
"""),
    md("""
* **Every model beats persistence by a wide margin.** Curtailment two days ago is a poor guide; the weather decides.
* **With strict day-ahead inputs, the sequence models win.** The Transformer cuts error by about 8% against LightGBM
  (389 against 421 MWh per half hour) and by 15% against the wind-forecast curve. A feed-forward network that sees each
  half hour on its own (MLP) is in between.
* **With area weather forecasts, all models improve sharply**, because where the wind blows (Scotland or England)
  matters, and the GB total cannot show it. The Transformer again leads (212 against 249 MWh for LightGBM; R² 0.84).
  These weather inputs are short-range, so this is an upper bound, but it puts a value on better regional
  forecasts: roughly halving the error.
* The Transformer is also the best model on the validation period, in both settings.
"""),
    md("## 2. Why the sequence models help"),
    code("""
day = (p[p.split == "test"].groupby("day").curtail_mwh.sum() / 1000).sort_values()
examples = [day.index[int(len(day) * q)] for q in (0.55, 0.85, 0.97)]
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for ax, dd in zip(axes, examples):
    q = p[p.day == dd]
    h = q.start.dt.hour + q.start.dt.minute / 60
    ax.fill_between(h, q.curtail_mwh, color="#bbbbbb", label="actual", step="mid")
    ax.plot(h, q.lgb_strict, label="LightGBM (strict)", lw=1.5)
    ax.plot(h, q.transformer_strict, label="Transformer (strict)", lw=1.5)
    ax.plot(h, q.transformer_weather, label="Transformer (weather)", lw=1.5, ls="--")
    ax.set_title(f"{dd:%a %d %b %Y}: {q.curtail_mwh.sum() / 1000:.0f} GWh"); ax.set_xlabel("hour (UTC)")
axes[0].set_ylabel("MWh per half hour"); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "example_days.png", dpi=120); plt.show()
"""),
    md("""
A day-ahead forecast is used as a **profile**: when will curtailment start, peak and stop. The sequence models see the
whole day's inputs together, so their profiles are smoother and better shaped; LightGBM scores each half hour
separately and can jump between neighbouring half hours.
"""),
    md("## 3. Is it stable through the test period?"),
    code("""
q = p[p.split == "test"].assign(quarter=p.start.dt.tz_convert("Europe/London").dt.to_period("Q").astype(str))
keep = ["wind_curve", "lgb_strict", "transformer_strict", "lgb_weather", "transformer_weather"]
qt = q.groupby("quarter").apply(lambda g: pd.Series({NAMES[c] + (" (w)" if "weather" in c else ""):
                                                     np.mean(np.abs(g.curtail_mwh - g[c])) for c in keep}))
qt["mean actual"] = q.groupby("quarter").curtail_mwh.mean()
qt.round(0)
"""),
    md("""
The Transformer leads in every quarter in both settings. Errors grow with the level of curtailment (autumn 2026 had
record volumes), as expected for a quantity that has nearly tripled.
"""),
    md("## 4. Spotting heavy curtailment and daily totals"),
    code("""
tq = p[p.split == "test"]
g = tq.groupby("day")[["curtail_mwh", "lgb_strict", "transformer_strict", "transformer_weather"]].sum() / 1000
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for c, col in (("transformer_strict", "C1"), ("transformer_weather", "C2")):
    ax[0].scatter(g.curtail_mwh, g[c], s=8, alpha=0.5, color=col, label=NAMES[c] + (" (weather)" if "weather" in c else " (strict)"))
mx = g.max().max(); ax[0].plot([0, mx], [0, mx], "k--", lw=0.8)
ax[0].set_xlabel("actual GWh in the day"); ax[0].set_ylabel("forecast GWh"); ax[0].legend()
from sklearn.metrics import roc_curve
for c in ("wind_curve", "lgb_strict", "transformer_strict", "transformer_weather"):
    fpr, tpr, _ = roc_curve(tq.curtail_mwh > M.HEAVY, tq[c])
    ax[1].plot(fpr, tpr, label=f"{NAMES[c]}{' (w)' if 'weather' in c else ''}: AUC {np.trapezoid(tpr, fpr):.3f}")
ax[1].plot([0, 1], [0, 1], "k--", lw=0.8); ax[1].set_title(f"Half hours over {M.HEAVY:,.0f} MWh")
ax[1].set_xlabel("false alarm rate"); ax[1].set_ylabel("hit rate"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "daily_and_heavy.png", dpi=120); plt.show()
"""),
    md("""
Heavy curtailment (over 1,000 MWh in a half hour) is easy to flag a day ahead: AUC about 0.90 with strict inputs and
0.98 with area weather. Daily totals are within about 46% (strict) and 23% (weather) of the actual volume on average
(weighted absolute percentage error).
"""),
    md("## 5. Why do the forecasts run low, and should we correct it?"),
    code("""
rows = []
for c in ("lgb_strict", "transformer_strict", "transformer_weather"):
    for w in (28, 56):
        r = M.rolling_rescale(p, c, window=w)
        m = p.split == "test"
        rows.append({"model": c, "window (days)": w,
                     "MAE before": np.mean(np.abs(p.curtail_mwh[m] - p[c][m])),
                     "MAE after rescaling": np.mean(np.abs(p.curtail_mwh[m] - r[m])),
                     "bias before": np.mean(p[c][m] - p.curtail_mwh[m]), "bias after": np.mean(r[m] - p.curtail_mwh[m])})
pd.DataFrame(rows).round(1)
"""),
    md("""
All models predict on average 70-150 MWh per half hour less than happened. Part of that is growth, but most of it is
by design: models trained on absolute error aim for the **median**, and for a skewed quantity the median is below the
mean. Rescaling each forecast by the actual-to-forecast ratio over the previous 4-8 weeks removes the bias but makes the
absolute error *worse*, so it is not used. A user who cares about totals (for example, volume over a month) should use a
mean-targeted model or apply this rescaling.
"""),
    md("## 6. How uncertain is a forecast?"),
    code("""
rows = []
for s in ("strict", "weather"):
    lo0, hi0 = p[f"lgb_{s}_q10"], p[f"lgb_{s}_q90"]
    lo, hi, widen = M.conformal_interval(p, f"lgb_{s}_q10", f"lgb_{s}_q90")
    for sp in ("valid", "test"):
        m = p.split == sp; y = p.curtail_mwh[m]
        rows.append({"inputs": s, "period": sp,
                     "raw 10-90% band coverage": ((y >= lo0[m]) & (y <= hi0[m])).mean(),
                     "conformal coverage": ((y >= lo[m]) & (y <= hi[m])).mean(),
                     "mean width (MWh)": (hi[m] - lo[m]).mean(), "widened by (MWh)": widen})
iv = pd.DataFrame(rows)
iv.round(3).to_csv(T / "intervals.csv", index=False)
iv.round(3)
"""),
    md("""
Quantile LightGBM models give a 10th-90th percentile band, but on the test period it covers only about half of
outcomes, because the system kept changing. **Conformal calibration** (widening the band by the amount needed to cover
80% on the validation period) raises test coverage to 73-75%: closer to the promise, still slightly short because of
growth. For trading or battery scheduling, the calibrated band is the honest one to show.
"""),
    md("## 7. What the trees rely on"),
    code("""
imp_s = pd.read_csv(T / "importance_lgb_strict.csv", index_col=0)["gain"]
imp_w = pd.read_csv(T / "importance_lgb_weather.csv", index_col=0)["gain"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
(imp_s / imp_s.sum()).head(10)[::-1].plot.barh(ax=ax[0], color="#6baed6"); ax[0].set_title("strict")
(imp_w / imp_w.sum()).head(10)[::-1].plot.barh(ax=ax[1], color="#08519c"); ax[1].set_title("weather")
for a in ax: a.set_xlabel("share of total gain")
plt.tight_layout(); plt.savefig(FIG / "importance.png", dpi=120); plt.show()
"""),
    md("""
With weather inputs, **expected Scottish wind output** (`pc_scot`, from the power curve) dominates: the location of the
wind, not the GB total, decides curtailment. With strict inputs, the trees lean on the season, the recent level of
curtailment and the GB wind share of demand.

**Conclusions**
1. Deep sequence models are the best day-ahead forecasters here, ahead of gradient-boosted trees in both settings.
2. The biggest gain available is **regional wind information** (error roughly halves), more than any model choice.
3. Forecasts aim for the median; calibrated intervals are needed to express uncertainty honestly.
"""),
]

BOOKS = {"01": ("01_data.ipynb", N01), "02": ("02_models.ipynb", N02)}

if __name__ == "__main__":
    which = sys.argv[1:] or list(BOOKS)
    for k in which:
        name, cells = BOOKS[k]
        write_and_run(cells, NB / name)
